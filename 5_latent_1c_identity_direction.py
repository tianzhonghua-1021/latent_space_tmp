#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 1c: FTIR Item-identity directions, with held-out repeat spectra.
No property values or 4_latent results used to fit or evaluate directions.
One JSON and one 600 dpi PNG; panel_data supports independent redraw.
"""
from __future__ import annotations
import argparse, hashlib, json, tempfile, warnings
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

NAME='5_latent_1c_identity_direction'
DPI=600
PALETTE={'deep_teal':'#458A74','green':'#018B38','gold':'#D9A421','orange':'#F5A216','lime':'#57AF37','cyan':'#41B9C1','teal':'#008B8B','slate':'#4E5689','cornflower':'#6A8EC9','violet':'#652884','taupe':'#8A7355','clay':'#CC5B45','gray':'#848484','red':'#F42320','mauve':'#B46DA9'}
MODES=['Standardized','Centered']; METHODS=['PCA','Identity','Full']
KS=[1,3,5,10,20,32]; EDGES=[0,650,900,1200,1500,1800,2200,2500,2800,3100,3600,4000,np.inf]
BANDS=['<650','650-900','900-1200','1200-1500','1500-1800','1800-2200','2200-2500','2500-2800','2800-3100','3100-3600','3600-4000','>=4000']
MODE_COLOR={'Standardized':PALETTE['cyan'],'Centered':PALETTE['clay']}
METHOD_COLOR={'PCA':PALETTE['cornflower'],'Identity':PALETTE['deep_teal'],'Full':PALETTE['gray']}
EPS=1e-12

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default='CO2',choices=['CO2'])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--pca-dim',type=int,default=32,help='Fixed training-only PCA cap before regularized Fisher analysis')
    p.add_argument('--ridge-fraction',type=float,default=.1,help='Within covariance regularizer relative to average total variance')
    p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'))
    p.add_argument('--input-dir',type=Path,help='Raw Bath root with data/bath1709 and sources/ftir_prior/data')
    p.add_argument('--out-dir',type=Path,default=Path('5_latent_1c_outputs'))
    p.add_argument('--allow-font-fallback',action='store_true',help='Diagnostic only; otherwise require Arial')
    p.add_argument('--self-test',action='store_true');p.add_argument('--replot-json',type=Path)
    a=p.parse_args()
    if a.threads<1 or a.pca_dim<3 or a.ridge_fraction<=0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid configuration')
    return a

def read_inputs(a):
    p=a.input_json.resolve();j=json.loads(p.read_text(encoding='utf-8-sig'));s=j['source'];c=j['cohort']
    if j['experiment']!='5_latent_1a_data_space_audit' or j['target']!=a.target or s['mode']!='fresh_from_original_sources' or s['historical_result_files_read']!=[]:raise ValueError('Require fresh 5_latent 1a JSON')
    ids=np.asarray(c['item_ids'],str);inv=np.asarray(c['spectrum_to_Item_index'],int);sid=np.asarray(s['spectrum_ids'],int);idx=np.asarray(c['common_indices'],int);grid=np.asarray(j['FTIR_grid_cm1'],float)
    if len(sid)!=len(inv) or len(set(sid))!=len(sid) or np.any((inv<0)|(inv>=len(ids))) or ids[idx].tolist()!=c['common_item_ids'] or not np.array_equal(np.bincount(inv,minlength=len(ids)),c['spectra_per_Item']):raise ValueError('Invalid 1a alignment')
    roots=[a.input_dir] if a.input_dir else [Path(s['Bath_root']),Path('2_spec_stage1_reproduction'),Path('2_spec_stage0_preparation'),Path.cwd()]
    base=next((r.resolve() for r in roots if (r/'data/bath1709/Dataset.csv').is_file() and (r/'sources/ftir_prior/data').is_dir()),None)
    if base is None:raise FileNotFoundError('Raw Bath root not found; pass --input-dir')
    for fn,key in [('Dataset.csv','Dataset_sha256'),('graphs.csv','graphs_sha256')]:
        if sha(base/'data/bath1709'/fn)!=s[key]:raise ValueError(f'Raw {fn} changed since 1a')
    folder=base/'sources/ftir_prior/data';rows=[]
    for i in sid:
        f=folder/f'{i}.csv'
        if sha(f)!=s['spectra_sha256'][str(i)]:raise ValueError(f'Spectrum {i} changed since 1a')
        v=np.loadtxt(f,delimiter=',');v=v[np.argsort(v[:,0]),:2]
        if not np.isfinite(v).all() or np.any(np.diff(v[:,0])<=0):raise ValueError(f'Invalid spectrum {i}')
        rows.append(interp1d(v[:,0],v[:,1],kind='nearest',bounds_error=False,fill_value='extrapolate')(grid))
    X=np.stack(rows)
    if j['parameters']['preprocess']=='spectrum_zscore':X=(X-X.mean(1,keepdims=True))/np.maximum(X.std(1,keepdims=True),1e-8)
    elif j['parameters']['preprocess']!='raw':raise ValueError('Unknown 1a preprocessing')
    cent=np.stack([X[inv==i].mean(0) for i in range(len(ids))])
    if not np.allclose(cent,np.asarray(j['reconstructed_Item_blocks']['FTIR'],float),atol=1e-7,rtol=1e-7):raise ValueError('Reconstructed centroids do not match 1a')
    keep=np.isin(inv,idx)
    return X[keep],ids[inv[keep]],sid[keep],grid,{'mode':'fresh raw spectra + 5_latent 1a alignment','input_json':str(p),'sha256':sha(p),'raw_root':str(base),'verified_spectrum_count':len(sid),'matched_items':len(idx),'historical_4_latent_outputs_read':[]}

def synthetic():
    rng=np.random.default_rng(40);n=35;d=100;g=np.repeat(np.arange(n),rng.integers(1,9,n));grid=np.linspace(400,4400,d);X=rng.normal(size=(n,8))[g]@rng.normal(size=(8,d))+.8*rng.normal(size=(len(g),d));X[1]=X[0] if g[1]==g[0] else X[1]
    return X,np.array([str(i) for i in g]),np.arange(len(g)),grid,{'mode':'synthetic','historical_4_latent_outputs_read':[]}

def deduplicate(X,g,sid):
    keep=[];duplicate=[]
    for k in np.unique(g):
        ix=np.flatnonzero(g==k);_,first=np.unique(X[ix],axis=0,return_index=True);use=ix[np.sort(first)];keep.extend(use);duplicate.extend(np.setdiff1d(ix,use))
    keep=np.sort(keep);return X[keep],g[keep],sid[keep],sid[duplicate]

def moments(X,g):
    # Equal Item weights; within covariance uses unbiased per-Item sample covariance.
    ids=np.unique(g);cent=np.stack([X[g==k].mean(0) for k in ids]);mu=cent.mean(0);B=cent-mu
    W=[(X[g==k]-m)/np.sqrt((g==k).sum()-1) for k,m in zip(ids,cent) if (g==k).sum()>1]
    if not W:raise ValueError('No repeated training Items for within covariance')
    return ids,cent,mu,B/np.sqrt(len(ids)),np.vstack(W)/np.sqrt(len(W))

def fit(X,g,mode,a):
    ids,cent,mu,B,W=moments(X,g);total=(B*B).sum(0)+(W*W).sum(0);scale=np.sqrt(total) if mode=='Standardized' else np.ones(X.shape[1]);valid=total>EPS*np.maximum(np.abs(X).max(0),1.)**2;scale=np.where(valid,scale,1.)
    B=B/scale;W=W/scale;B[:,~valid]=0;W[:,~valid]=0
    M=np.vstack([B,W]);_,sv,V=np.linalg.svd(M,full_matrices=False);rank=int((sv>sv[0]*max(M.shape)*np.finfo(float).eps).sum());d=min(a.pca_dim,rank)
    if d<3:raise ValueError('PCA rank too low')
    P=V[:d];bp=B@P.T;wp=W@P.T;Cb=bp.T@bp;Cw=wp.T@wp;reg=a.ridge_fraction*np.trace(Cb+Cw)/d
    ev,U=eigh(Cb,Cw+reg*np.eye(d));order=np.argsort(ev)[::-1];ev=np.maximum(ev[order],0);directions=U[:,order].T@P
    directions=directions/np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),EPS)
    directions*=np.where(directions[np.arange(d),np.argmax(np.abs(directions),axis=1)]<0,-1,1)[:,None]
    # Orthonormal basis of each nested Fisher span for distance metrics.
    Q=np.linalg.qr(directions.T,mode='reduced')[0].T
    return dict(ids=ids,cent=cent,mu=mu,scale=scale,valid=valid,P=P,Q=Q,directions=directions,eigenvalues=ev,rank=rank,d=d,reg=reg,within_train_items=len([k for k in ids if (g==k).sum()>1]),pca_ratio=sv[:rank]**2/np.sum(sv**2))

def transform(X,f):
    Z=(X-f['mu'])/f['scale'];Z[:,~f['valid']]=0;return Z

def ranks(Z,G,g,ids):
    D=cdist(Z,G,'sqeuclidean');lookup={k:i for i,k in enumerate(ids)};truth=np.array([lookup[k] for k in g]);dt=D[np.arange(len(g)),truth]
    # Average rank for ties; exact matching ties must not get an arbitrary advantage.
    tol=1e-10*np.maximum(1.,np.abs(dt));less=(D<dt[:,None]-tol[:,None]).sum(1);equal=(np.abs(D-dt[:,None])<=tol[:,None]).sum(1)
    return 1+less+(equal-1)/2

def evaluate(X,g,sid,a):
    ids=np.unique(g);rngs=[np.random.default_rng(s) for s in a.seeds];records=[]
    for seed,rng in zip(a.seeds,rngs):
        # One independent query per repeated Item; at least one gallery spectrum remains.
        te=np.array([rng.choice(np.flatnonzero(g==k)) for k in ids]);tr=np.setdiff1d(np.arange(len(g)),te)
        fold={'seed':seed,'train_spectrum_ids':sid[tr],'test_spectrum_ids':sid[te],'test_items':g[te],'modes':{}}
        for mode in MODES:
            f=fit(X[tr],g[tr],mode,a);z=transform(X[te],f);gallery=transform(f['cent'],f);m={'pca_dim':f['d'],'within_train_items':f['within_train_items'],'ridge':f['reg'],'methods':{}}
            rr=ranks(z,gallery,g[te],f['ids']);m['methods']['Full']={'full':rr}
            for method,basis in [('PCA',f['P']),('Identity',f['Q'])]:
                m['methods'][method]={str(k):ranks(z@basis[:k].T,gallery@basis[:k].T,g[te],f['ids']) for k in KS if k<=f['d']}
            fold['modes'][mode]=m
        records.append(fold);print(f'[1c] held-out replicate split {seed}: {len(te)} query Items',flush=True)
    return records

def stats(r):
    r=np.asarray(r,float);return [float(np.mean(r<=1)),float(np.mean(r<=5)),float(np.mean(1/r))]

def audit(X,g,sid,grid,source,a):
    allids,cnt=np.unique(g,return_counts=True);Xu,gu,su,dups=deduplicate(X,g,sid);counts=np.array([(gu==k).sum() for k in allids]);eligible=allids[counts>=2];ix=np.isin(gu,eligible);X=Xu[ix];g=gu[ix];sid=su[ix]
    if len(eligible)<10 or sum(counts>=3)<3:raise ValueError('Too few distinct repeated spectra / within covariance Items')
    ids,cent,mu,B,W=moments(X,g);bv=(B*B).sum(0);wv=(W*W).sum(0);ratio=np.divide(bv,bv+wv,out=np.full_like(bv,np.nan),where=bv+wv>EPS)
    band_idx=np.digitize(grid,EDGES[1:-1]);band_ratio=[float(bv[band_idx==b].sum()/(bv[band_idx==b].sum()+wv[band_idx==b].sum())) if (bv[band_idx==b]+wv[band_idx==b]).sum()>EPS else np.nan for b in range(len(BANDS))]
    fits={m:fit(X,g,m,a) for m in MODES};kvalid=[k for k in KS if k<=min(f['d'] for f in fits.values())];band_energy={};overlap={}
    for mode,f in fits.items():
        band_energy[mode]=np.array([[np.sum(f['directions'][i,band_idx==b]**2) for b in range(len(BANDS))] for i in range(min(5,f['d']))])
        overlap[mode]=[np.sum((f['Q'][:k]@f['P'][:k].T)**2)/k for k in kvalid]
    # Training-space PCA includes the balanced within and between covariance, not 1b Item-mean PCA.
    records=evaluate(X,g,sid,a);ks=[k for k in kvalid if all(k<=r['modes'][m]['pca_dim'] for r in records for m in MODES)]
    curves={};summary={};per_item={}
    for mode in MODES:
        curves[mode]={};summary[mode]={};per_item[mode]={}
        for method in METHODS:
            keys=['full'] if method=='Full' else [str(k) for k in ks];rows=[]
            for k in keys:
                R=np.stack([r['modes'][mode]['methods'][method][k] for r in records]);v=np.array([stats(row) for row in R]);rows.append({'k':k,'mean':v.mean(0),'min':v.min(0),'max':v.max(0),'per_seed':v})
                if k=='10' or k=='full':per_item[mode][method]={'k':k,'top1_fraction':(R<=1).mean(0),'mrr':(1/R).mean(0)}
            curves[mode][method]=rows
        summary[mode]={'full':curves[mode]['Full'][0]['mean'],'pca_dim':fits[mode]['d'],'ridge':fits[mode]['reg']}
    delta_distributions={}
    for m,row in per_item.items():
        if 'PCA' in row and 'Identity' in row:
            delta=np.asarray(row['Identity']['top1_fraction'])-np.asarray(row['PCA']['top1_fraction']); vals,n=np.unique(np.round(delta,10),return_counts=True);delta_distributions[m]={'delta':vals,'count':n}
    order=np.argsort(cnt)[::-1]
    pd={'a':{'item_ids':allids,'original_count':cnt,'unique_count':counts,'eligible':np.isin(allids,eligible),'sorted_indices':order,'x_sorted':np.arange(len(allids))},'b':{'wavenumber_cm1':grid,'between_sd':np.sqrt(bv),'within_sd':np.sqrt(wv)},'c':{'wavenumber_cm1':grid,'between_fraction':ratio},'d':{'eigenvalues':{m:f['eigenvalues'] for m,f in fits.items()}},'e':{'wavenumber_cm1':grid,'signed_loadings':fits['Standardized']['directions'][:5]},'f':{'wavenumber_cm1':grid,'signed_loadings':fits['Centered']['directions'][:5]},'g':{'bands':BANDS,'between_fraction':band_ratio,'loading_energy':band_energy},'h':{'k':kvalid,'overlap':overlap},'i':{'metric':'Top-1','metric_index':0,'k':ks,'curves':curves},'j':{'metric':'Top-5','metric_index':1,'k':ks,'curves':curves},'k':{'metric':'MRR','metric_index':2,'k':ks,'curves':curves},'l':{'item_ids':eligible,'per_item':per_item,'k':10,'delta_distributions':delta_distributions}}
    return {'experiment':NAME,'target':a.target,'source':source,'parameters':{'seeds':a.seeds,'pca_dim':a.pca_dim,'ridge_fraction':a.ridge_fraction,'dpi':DPI,'font':'Arial','threads':a.threads},'cohort':{'n_matched_items':len(allids),'n_matched_spectra_before_dedup':int(cnt.sum()),'n_exact_within_item_duplicates_removed':len(dups),'removed_spectrum_ids':dups,'n_repeat_items':len(eligible),'n_distinct_spectra_in_repeat_items':len(X),'repeat_item_ids':eligible,'distinct_spectrum_ids':sid},'methods':{'identity':'regularized generalized eigenvectors of between / within covariance inside training-only PCA; nested span orthonormalized for Euclidean retrieval','covariance':'Item-balanced between centroid covariance and average unbiased within-Item covariance, on distinct spectra of repeated Items','validation':'known-Item closed-set retrieval; one held-out distinct spectrum per Item, all preprocessing and directions fit only on gallery spectra; five overlapping splits, no independence claim','metrics':['Top-1 average-rank accuracy','Top-5 average-rank accuracy','mean reciprocal average rank'],'full_reference':'same preprocessing, all retained wave coordinates, no projection'},'descriptive_fit':{m:{k:v for k,v in f.items() if k not in ('cent',)} for m,f in fits.items()},'retrieval_records':records,'summary':summary,'plot_style':{'palette':PALETTE,'mode_color':MODE_COLOR,'method_color':METHOD_COLOR,'font':'Arial','dpi':DPI,'figsize':[16,11],'axis_units':'ASCII cm^-1','bands':BANDS},'panel_data':pd,'limitations':['Only FTIR has replicate measurements. RDKit, Polymer and Chain are single vectors per Item; duplicating them would create trivial identity retrieval and is not tested.','Item identity is not necessarily chemical identity; acquisition conditions may contribute; distinct interpolated spectra are not guaranteed independent measurements.','Exact within-Item duplicates are removed before splitting; near-duplicate acquisitions may remain.','Only repeated Items are included; no unknown-Item generalization claim.','No CO2 labels used beyond 1a cohort selection.','Descriptive eigenvectors use all eligible spectra, not used for held-out predictions. Fisher directions are restricted to a fixed PCA cap and regularization; not unique physical modes.','Five seed ranges are descriptive, not confidence intervals. Band variance fractions are not property importance.']}

def font(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);family='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial unavailable. Install Arial locally or use --allow-font-fallback for diagnostics only.')
        family='DejaVu Sans';warnings.warn('Arial unavailable; diagnostic fallback')
    plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'mathtext.fontset':'custom','mathtext.rm':family,'mathtext.it':family+':italic','mathtext.bf':family+':bold','font.size':9,'axes.labelcolor':PALETTE['slate'],'xtick.color':PALETTE['slate'],'ytick.color':PALETTE['slate'],'text.color':PALETTE['slate']});return family

def draw(report,path):
    p=report['panel_data'];fig,axs=plt.subplots(3,4,figsize=(16,11),layout='constrained');ax=axs.ravel();P=PALETTE
    def title(i,t):ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=10)
    def wave(i):ax[i].set_xlabel('Wavenumber (cm^-1)');ax[i].invert_xaxis()
    def legend(i):ax[i].legend(frameon=False,fontsize=7)
    title(0,'Replicate coverage');v=p['a'];x=v['x_sorted'];order=np.asarray(v['sorted_indices'],int);ax[0].plot(x,np.asarray(v['original_count'])[order],color=P['gray'],label='Original');ax[0].plot(x,np.asarray(v['unique_count'])[order],color=P['deep_teal'],label='Distinct');ax[0].axhline(2,ls='--',color=P['gold']);ax[0].set(xlabel='Item (sorted by count)',ylabel='Spectra');legend(0)
    title(1,'Within vs between variation');v=p['b'];ax[1].plot(v['wavenumber_cm1'],v['between_sd'],color=P['clay'],label='Between Item');ax[1].plot(v['wavenumber_cm1'],v['within_sd'],color=P['cyan'],label='Within Item');ax[1].set_ylabel('SD (signal units)');wave(1);legend(1)
    title(2,'Identity-associated variance');v=p['c'];ax[2].plot(v['wavenumber_cm1'],v['between_fraction'],color=P['deep_teal']);ax[2].set_ylim(0,1);ax[2].set_ylabel('Between / (between + within)');wave(2)
    title(3,'Regularized identity eigenvalues');v=p['d'];
    for m in MODES:ax[3].plot(np.arange(1,len(v['eigenvalues'][m])+1),v['eigenvalues'][m],color=MODE_COLOR[m],label=m,marker='.',ms=3)
    ax[3].set(xlabel='Identity direction',ylabel='Regularized variance ratio',yscale='symlog',);legend(3)
    cmap=LinearSegmentedColormap.from_list('signed',[P['teal'],'white',P['violet']]);
    for i,key,m in [(4,'e','Standardized'),(5,'f','Centered')]:
        title(i,m+' identity loadings');v=p[key];L=np.asarray(v['signed_loadings']);w=np.asarray(v['wavenumber_cm1']);lim=np.abs(L).max();im=ax[i].imshow(L,aspect='auto',interpolation='nearest',extent=[w[0],w[-1],len(L)+.5,.5],cmap=cmap,vmin=-lim,vmax=lim);ax[i].set_yticks(np.arange(1,len(L)+1));ax[i].set_ylabel('Identity direction');wave(i);fig.colorbar(im,ax=ax[i],shrink=.8,label='Signed loading')
    title(6,'Band identity-associated variance');v=p['g'];ax[6].bar(np.arange(len(v['bands'])),np.asarray(v['between_fraction'],float),color=P['deep_teal']);ax[6].set_xticks(np.arange(len(v['bands'])),v['bands'],rotation=60,ha='right',fontsize=7);ax[6].set_ylim(0,1);ax[6].set_ylabel('Between / total variance')
    title(7,'Identity vs PCA directions');v=p['h'];
    for m in MODES:ax[7].plot(v['k'],v['overlap'][m],marker='o',ms=4,color=MODE_COLOR[m],label=m)
    ax[7].set(xlabel='Top-k directions',ylabel='Mean squared cosine',ylim=(0,1.05));legend(7)
    for i,key in [(8,'i'),(9,'j'),(10,'k')]:
        v=p[key];q=v['metric_index'];title(i,'Held-out '+v['metric']);
        for m in MODES:
            ls='-' if m=='Standardized' else '--'
            for method in ['PCA','Identity']:
                rows=v['curves'][m][method];ks=[int(r['k']) for r in rows];avg=[r['mean'][q] for r in rows];lo=[r['min'][q] for r in rows];hi=[r['max'][q] for r in rows];col=METHOD_COLOR[method];ax[i].plot(ks,avg,ls=ls,marker='o',ms=3,color=col,label=f'{method} / {m[:3]}');ax[i].fill_between(ks,lo,hi,color=col,alpha=.08)
            full=v['curves'][m]['Full'][0]['mean'][q];ax[i].axhline(full,ls=ls,color=METHOD_COLOR['Full'],lw=.9,label=f'Full / {m[:3]}')
        ax[i].set(xlabel='Projection dimensions',ylabel=v['metric'],ylim=(0,1.05));
        if i==8:legend(i)
    title(11,'Per-Item retrieval at k=10');v=p['l'];
    for m in MODES:
        if m in v['delta_distributions']:
            row=v['delta_distributions'][m];ax[11].plot(row['delta'],row['count'],marker='o',color=MODE_COLOR[m],label=m)
    ax[11].axvline(0,ls='--',color=P['gray']);ax[11].set(xlabel='Identity minus PCA Top-1 fraction',ylabel='Items');legend(11)
    for aa in ax:aa.spines[['top','right']].set_visible(False);aa.spines['left'].set_color('#DDDDDD');aa.spines['bottom'].set_color('#DDDDDD');aa.grid(axis='y',alpha=.10,color=P['gray']);aa.set_axisbelow(True)
    fig.suptitle(f"5_latent | Stage 1c: FTIR identity directions | {report['cohort']['n_repeat_items']} repeated Items",fontsize=15,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    a=parse();family=font(a)
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON for replot')
        a.out_dir.mkdir(parents=True,exist_ok=True);draw(r,a.out_dir/(NAME+'.png'));return
    with threadpool_limits(limits=a.threads):
        r=clean(audit(*(synthetic() if a.self_test else read_inputs(a)),a));r['plot_style']['actual_font']=family
        if a.self_test:
            with tempfile.TemporaryDirectory() as td:draw(r,Path(td)/'test.png');assert len(r['panel_data'])==12;json.dumps(r,allow_nan=False)
            print('SELF-TEST PASSED (synthetic only)');return
        a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png');js=a.out_dir/(NAME+'.json');draw(r,png);js.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');print(f'Saved {js}\nSaved {png}',flush=True)
if __name__=='__main__':main()
