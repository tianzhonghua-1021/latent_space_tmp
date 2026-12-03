#!/usr/bin/env python3
"""18a: chain-to-FTIR recovery, conditional complementarity, grouped OOF.
Requires existing 16a loader and fixed 17e JSON; no conformer generation.
All spectral PCA, feature processing and Ridge selection are fold-local.
"""
from __future__ import annotations
import argparse, sys, json, hashlib, importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
NAME='4_latent_18a_chain_ftir_backmapping'
COL=['#4779a9','#927caf','#c57d57','#308e85','#9a9fa5','#b45e63']
VIEWS=['RDKit','Polymer','Chain','RP','RP+Chain','RP+Residual','Mask control','Geometry','Topology']
# Fixed windows; all intervals are in cm^-1, endpoints shared only once.
BANDS=[(400,600),(600,1000),(1000,1300),(1300,1500),(1500,1800),(1800,2200),(2200,2500),(2500,2800),(2800,3100),(3100,3700),(3700,4001)]

def imp(path):
    s=importlib.util.spec_from_file_location('stage18a_ref',path);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default='CO2',choices=['CO2']);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--alphas',nargs='+',type=float,default=[1,10,100,1000]);p.add_argument('--residual-alpha',type=float,default=10);p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--allow-no-manifest',action='store_true');p.add_argument('--self-test',action='store_true')
    for k in ['input-dir','reference-script','reference-14e','reference-14f','manifest','out-dir','checkpoint','embedding-npz','polymer-embeddings','reference-16a','reference-17e']:p.add_argument('--'+k)
    a=p.parse_args()
    if a.self_test:a.seeds=[40,42];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=8;a.bootstrap=100
    if min(a.alphas+[a.residual_alpha])<=0 or min(a.outer_folds,a.inner_folds)<2 or a.bootstrap<1 or a.threads<1 or a.ftir_dim<1:p.error('Invalid configuration')
    return a

def standard(A,B,mask=False):
    A=np.asarray(A,float);B=np.asarray(B,float);keep=np.isfinite(A).any(0);A=A[:,keep];B=B[:,keep]
    if A.shape[1]==0:return np.empty((len(A),0)),np.empty((len(B),0))
    ma=~np.isfinite(A);mb=~np.isfinite(B);med=np.nanmedian(np.where(ma,np.nan,A),0);A=np.where(ma,med,A);B=np.where(mb,med,B);mu=A.mean(0);sd=A.std(0);valid=sd>1e-8*np.maximum(1,np.max(abs(A),0));U=np.clip((A[:,valid]-mu[valid])/sd[valid],-50,50);V=np.clip((B[:,valid]-mu[valid])/sd[valid],-50,50)
    if mask:
        k=ma.any(0)&(~ma).any(0);U=np.c_[U,ma[:,k]];V=np.c_[V,mb[:,k]]
    return U,V

def join(*blocks):return tuple(np.concatenate([b[i] for b in blocks],axis=1) for i in (0,1))
def blocks(d,tr,te):
    R=standard(d['C'][tr],d['C'][te],True);P=standard(d['S'][tr],d['S'][te],True);RP=join(R,P);G=standard(d['G'][tr],d['G'][te],True);T=standard(d['T'][tr],d['T'][te],True);C=join(G,T)
    M=(~np.isfinite(np.c_[d['G'],d['T']])).astype(float);M=standard(M[tr],M[te]);return {'RDKit':R,'Polymer':P,'Chain':C,'RP':RP,'RP+Chain':join(RP,C),'Mask control':join(RP,M),'Geometry':G,'Topology':T}

def pca_target(d,tr,a,seed):
    # Each polymer gets equal weight in PCA and mapping, not each replicate.
    Y=d['Y'][tr];return PCA(n_components=min(a.ftir_dim,len(tr)-1,Y.shape[1]),svd_solver='randomized',random_state=seed).fit(Y)

def predict(A,B,Y,p,alpha):
    if not A.shape[1]:return np.tile(Y.mean(0),(len(B),1))
    z=Ridge(alpha=alpha).fit(A,p.transform(Y)).predict(B);out=p.inverse_transform(z)
    if not np.isfinite(out).all():raise FloatingPointError('Nonfinite prediction')
    return out

def fallback(q,d,tr,te,base):
    for k in ['Chain','Geometry','Topology']:
        arr=d['G'] if k=='Geometry' else d['T'] if k=='Topology' else np.c_[d['G'],d['T']]
        if k in q:q[k][~np.isfinite(arr[te]).any(1)]=d['Y'][tr].mean(0)
    if 'RP+Chain' in q:q['RP+Chain'][~d['chain_ok'][te]]=base[~d['chain_ok'][te]]
    return q

def run(ref,d,a):
    Y=d['Y'];n,w=Y.shape;S=len(a.seeds);pred={k:np.full((S,n,w),np.nan,dtype=np.float32) for k in VIEWS+['Mean','PCA ceiling','RP fixed']};records=[]
    mf={(int(r['seed']),int(r['fold'])):r['test_items'] for r in d['manifest']['outer_folds']} if d['manifest'] else None
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for f,(tr,te) in enumerate(ref.folds(d,seed,a.outer_folds)):
            assert not np.intersect1d(tr,te).size;seen[te]+=1
            if mf is not None and sorted(map(str,mf[(seed,f)]))!=sorted(d['ids'][te].tolist()):raise ValueError('Historical fold mismatch')
            print(f'[18a] seed {seed} fold {f+1}/{a.outer_folds}',flush=True)
            inn=list(ref.folds(d,seed*101+17*f+71,a.inner_folds,tr));names=[k for k in VIEWS if k!='RP+Residual'];loss={k:np.zeros(len(a.alphas)) for k in names};res=np.full_like(Y,np.nan);ic=np.zeros(n,int)
            for j,(it,iv) in enumerate(inn):
                assert not np.intersect1d(it,iv).size and not np.setdiff1d(np.r_[it,iv],tr).size;ic[iv]+=1
                p=pca_target(d,it,a,seed+j);bs=blocks(d,it,iv)
                for ai,alpha in enumerate(a.alphas):
                    q={k:predict(*bs[k],Y[it],p,alpha) for k in names};fallback(q,d,it,iv,q['RP']);
                    for k in names:loss[k][ai]+=np.sum((Y[iv]-q[k])**2)
                # Fixed alpha, inner-fold OOF residuals in original wavenumber coordinates.
                res[iv]=Y[iv]-predict(*bs['RP'],Y[it],p,a.residual_alpha)
            if not np.all(ic[tr]==1) or not np.isfinite(res[tr]).all():raise ValueError('Inner OOF coverage')
            chosen={k:a.alphas[int(np.argmin(loss[k]))] for k in names};p=pca_target(d,tr,a,seed+f);bs=blocks(d,tr,te);q={k:predict(*bs[k],Y[tr],p,chosen[k]) for k in names};fallback(q,d,tr,te,q['RP'])
            base=predict(*bs['RP'],Y[tr],p,a.residual_alpha);rp=PCA(n_components=min(a.ftir_dim,len(tr)-1,w),svd_solver='randomized',random_state=seed+f).fit(res[tr]);delta=predict(*bs['Chain'],res[tr],rp,a.residual_alpha);delta[~d['chain_ok'][te]]=0
            q.update({'RP fixed':base,'RP+Residual':base+delta,'Mean':np.tile(Y[tr].mean(0),(len(te),1)),'PCA ceiling':p.inverse_transform(p.transform(Y[te]))})
            for k,v in q.items():pred[k][si,te]=v
            records.append({'seed':seed,'fold':f,'train_items':d['ids'][tr].tolist(),'test_items':d['ids'][te].tolist(),'alpha':chosen,'residual_alpha':a.residual_alpha})
        if not np.all(seen==1):raise ValueError('Outer OOF coverage')
    if not all(np.isfinite(v).all() for v in pred.values()):raise ValueError('Incomplete/nonfinite OOF')
    return pred,records

def summarize(d,pred,a):
    Y=d['Y'];grid=d['grid'];ok=d['matched'];n=len(Y);rng=np.random.default_rng(1801);bands=[(lo,hi,(grid>=lo)&(grid<hi)) for lo,hi in BANDS];bands=[x for x in bands if x[2].any()];err={k:(v.astype(float)-Y[None])**2 for k,v in pred.items()};var=(Y-Y.mean(0))**2;out={};curves={};pairs={};windows={};bootidx=rng.integers(0,int(ok.sum()),size=(a.bootstrap,int(ok.sum())));bw=np.stack([np.bincount(ix,minlength=int(ok.sum())) for ix in bootidx]).astype(float)/int(ok.sum())
    for cohort,mask in [('all',np.ones(n,bool)),('matched',ok)]:
        # Denominator within the evaluated cohort, pooled over wavelengths; no test labels used in fitting.
        V=(Y[mask]-Y[mask].mean(0))**2;den=V.mean(0);out[cohort]={};curves[cohort]={}
        for k,e in err.items():
            m=e[:,mask].mean(1);r=np.divide(m,den,out=np.full_like(m,np.nan),where=den>1e-14);curves[cohort][k]=1-np.divide(m.mean(0),den,out=np.full_like(den,np.nan),where=den>1e-14);out[cohort][k]={'R2':float(np.mean(1-m.mean(1)/V.mean())),'RMSE':float(np.sqrt(e[:,mask].mean())),'seed_R2':(1-m.mean(1)/V.mean()).tolist()}
    # Paired item bootstrap across seed-averaged squared errors. Descriptive, not retraining CI.
    for label,base,new in [('joint','RP','RP+Chain'),('residual','RP fixed','RP+Residual'),('mask','Mask control','RP+Chain')]:
        gain=(err[base]-err[new]).mean(0)[ok];ym=Y[ok];pair=[]
        for lo,hi,k in [(0,0,np.ones(len(grid),bool))]+bands:
            g=gain[:,k].mean(1);v=ym[:,k];den=np.mean((v-v.mean(0))**2);vc=v-v.mean(0);bden=bw@np.mean(vc**2,axis=1)-np.mean((bw@vc)**2,axis=1);b=np.divide(g[bootidx].mean(1),bden,out=np.full(a.bootstrap,np.nan),where=bden>1e-14);finite=b[np.isfinite(b)];pair.append({'window':'all' if lo==0 else f'{lo}-{hi}','delta_R2':float(g.mean()/den) if den>1e-14 else None,'CI95':np.quantile(finite,[.025,.975]).tolist() if len(finite) else [None,None],'mean_delta_MSE':float(g.mean()),'per_item_delta_MSE':g.tolist()})
        pairs[label]=pair
    for lo,hi,m in bands:
        v=Y[ok][:,m];den=np.mean((v-v.mean(0))**2);windows[f'{lo}-{hi}']={k:float(1-e[:,ok][:,:,m].mean()/den) if den>1e-14 else None for k,e in err.items()}
    return out,curves,pairs,windows,err

def plot(d,pred,summary,curves,pairs,windows,a,path):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True});fig,ax=plt.subplots(3,3,figsize=(10.6,10.1),layout='constrained');ax=ax.ravel();grid=d['grid'];names=['RDKit','Polymer','Chain','RP','RP+Chain','RP+Residual'];colors=[COL[0],COL[1],COL[2],COL[4],COL[3],COL[5]]
    ax[0].bar(range(4),[np.isfinite(d['C']).any(1).sum(),np.isfinite(d['S']).any(1).sum(),d['chain_ok'].sum(),d['matched'].sum()],color=colors[:4]);ax[0].set_xticks(range(4),['RDKit','Polymer','Chain','Matched']);ax[0].set_title('a | Descriptor coverage');ax[0].set_ylabel('Polymer Items')
    for i,co in [(1,'all'),(2,'matched')]:
        vals=[summary[co][k]['R2'] for k in names];ax[i].bar(range(len(names)),vals,color=colors);ax[i].set_xticks(range(len(names)),names,rotation=45,ha='right');ax[i].axhline(0,color='gray',lw=.8);ax[i].set_title(('b | Full cohort' if i==1 else 'c | Matched cohort'));ax[i].set_ylabel('Spectral R²')
    for k,c in zip(names[:3],colors[:3]):ax[3].plot(grid,curves['matched'][k],label=k,color=c,lw=1)
    ax[3].legend(fontsize=7);ax[3].set_title('d | Wavenumber recovery');ax[3].set_ylabel('OOF R²')
    for k,c in [('RP',COL[4]),('RP+Chain',COL[3]),('Mask control',COL[1])]:ax[4].plot(grid,curves['matched'][k],label=k,color=c,lw=1)
    ax[4].legend(fontsize=7);ax[4].set_title('e | Conditional recovery');ax[4].set_ylabel('OOF R²')
    for k,c in [('joint',COL[3]),('residual',COL[5])]:
        base,new=('RP','RP+Chain') if k=='joint' else ('RP fixed','RP+Residual');ax[5].plot(grid,curves['matched'][new]-curves['matched'][base],label=k,color=c,lw=1)
    ax[5].axhline(0,color='gray',lw=.8);ax[5].legend(fontsize=7);ax[5].set_title('f | Incremental recovery');ax[5].set_ylabel('ΔR²')
    for i in [3,4,5]:ax[i].set_xlim(grid.max(),grid.min());ax[i].set_xlabel('Wavenumber (cm⁻¹)')
    q=pairs['joint'][1:];yy=np.arange(len(q));v=np.array([r['delta_R2'] if r['delta_R2'] is not None else np.nan for r in q]);lo=np.array([r['CI95'][0] if r['CI95'][0] is not None else np.nan for r in q]);hi=np.array([r['CI95'][1] if r['CI95'][1] is not None else np.nan for r in q]);ax[6].hlines(yy,lo,hi,color=COL[3]);ax[6].scatter(v,yy,color=COL[3],s=14);ax[6].set_yticks(yy,[r['window'] for r in q],fontsize=7);ax[6].axvline(0,color='gray',ls='--');ax[6].set_title('g | Window ΔR² (95% CI)')
    for k,c in [('joint',COL[3]),('residual',COL[5]),('mask',COL[1])]:
        r=pairs[k][0];i=['joint','residual','mask'].index(k);ax[7].hlines(i,*r['CI95'],color=c);ax[7].scatter(r['delta_R2'],i,color=c,s=22)
    ax[7].set_yticks(range(3),['Joint','Residual','vs mask']);ax[7].axvline(0,color='gray',ls='--');ax[7].set_title('h | Paired global gain');ax[7].set_xlabel('ΔR²')
    # Test-only plot: all matched Items, ordered by improvement (not used in model selection).
    g=np.sort(pairs['joint'][0]['per_item_delta_MSE']);ax[8].bar(np.arange(len(g)),g,color=np.where(g>=0,COL[3],COL[2]),width=1);ax[8].axhline(0,color='gray');ax[8].set_title('i | Per-polymer recovery gain');ax[8].set_ylabel('Δ MSE');ax[8].set_xlabel('Matched Items (sorted)')
    fig.suptitle(f'4_latent_18a | Chain-to-FTIR conditional recovery\n{len(d["ids"])} polymer Items · repeated nested grouped validation',fontsize=13,fontweight='bold');fig.savefig(path,dpi=600);plt.close(fig)

def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(np.integer,np.floating)):return clean(x.item())
    if isinstance(x,float):return round(x,8) if np.isfinite(x) else None
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    return x

def main():
    a=parse();root=Path(__file__).resolve().parent;ref=imp(Path(a.reference_16a) if a.reference_16a else root/'4_latent_16a_pairwise_difference_regression.py');d=ref.load(a,root)
    if a.self_test:
        rng=np.random.default_rng(18);d['grid']=np.linspace(400,4000,d['X'].shape[1]);d['G']=rng.normal(size=(len(d['ids']),81));d['T']=rng.normal(size=(len(d['ids']),210));d['G'][:4]=np.nan;d['T'][:4]=np.nan;d['T'][:,0]=1e-18;source17=None
    else:
        jp=Path(a.reference_17e) if a.reference_17e else root/'4_latent_17e_outputs'/'4_latent_17e_recovered_chain_benchmark.json';j=read(jp)
        if j.get('stability_revision')!='17e-scale-fix-v1':raise ValueError('Use corrected 17e JSON')
        if j['target']!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('17e cohort mismatch')
        for k in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
            if j['source'][k]!=d['source'][k]:raise ValueError('17e source mismatch: '+k)
        d['G']=np.asarray(j['descriptor_values']['G-Multi'],float);d['T']=np.asarray(j['descriptor_values']['T-Multi'],float)
        if d['G'].shape!=(len(d['ids']),81) or d['T'].shape!=(len(d['ids']),210):raise ValueError('Descriptor shape mismatch')
        # 16a loader does not retain grid. Re-read exactly the same source and verify spectra.
        rr=d['ref'];base=rr.locate_source(root,a.input_dir);meta,link,raw=rr.cohort(base,a.target);xx,grid=rr.read_spectra(base,link,meta);xx=np.asarray(xx,float)
        if a.preprocess=='spectrum_zscore':xx=rr.row_zscore(xx)
        if xx.shape!=d['X'].shape or not np.allclose(xx,d['X'],equal_nan=True):raise ValueError('FTIR grid reload mismatch')
        d['grid']=np.asarray(grid,float);source17={'path':str(jp),'sha256':sha(jp)}
    if d['S'] is None:raise RuntimeError('Pretrained Polymer embeddings required; use --embedding-npz or --polymer-embeddings if legacy loader unavailable')
    d['Y']=ref.pool(d['X'],d['inv'],len(d['ids']));d['chain_ok']=np.isfinite(d['G']).any(1)&np.isfinite(d['T']).any(1);d['matched']=d['chain_ok']&np.isfinite(d['S']).all(1)&np.isfinite(d['C']).all(1)
    if not np.isfinite(d['Y']).all() or len(d['grid'])!=d['Y'].shape[1] or not np.isfinite(d['grid']).all() or d['matched'].sum()<10:raise ValueError('Invalid spectrum/matched cohort')
    print(f'[18a] {len(d["ids"])} Items / {len(d["X"])} spectra | chain={d["chain_ok"].sum()} matched={d["matched"].sum()}',flush=True)
    with threadpool_limits(limits=a.threads):pred,records=run(ref,d,a);summary,curves,pairs,windows,err=summarize(d,pred,a)
    out=Path(a.out_dir) if a.out_dir else root/'4_latent_18a_outputs';out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';plot(d,pred,summary,curves,pairs,windows,a,png)
    report={'experiment':NAME,'parameters':vars(a),'source':d['source'],'reference_17e':source17,'cohort':{'Item':d['ids'].tolist(),'n_spectra':len(d['X']),'matched_items':d['ids'][d['matched']].tolist(),'chain_items':d['ids'][d['chain_ok']].tolist()},'wavenumber_cm-1':d['grid'],'summary':summary,'wavenumber_R2':curves,'window_R2_matched':windows,'paired_comparisons_matched':pairs,'outer_folds':records,'caveats':['Polymer-mean spectra and train-polymer PCA (not raw replicate prediction); all and matched metrics share same fitted full-cohort models. Matched cohort is evaluation-only.','PCA ceiling uses measured test spectra for diagnostic reconstruction only, never model training or selection.','Residual model uses fixed alpha for both stages, with training OOF residuals in wavenumber coordinates; compare RP fixed.','Joint versus RP uses independently nested-selected alpha; missing chain items fall back to RP. Mask control separates missingness from numerical descriptors.','Window bootstrap is exploratory, unadjusted for multiple comparisons, does not include retraining uncertainty; duplicate structure IDs may span Item folds.','Recoverability is statistical association, not causal vibrational attribution. No CO2 target prediction or ORDER training in 18a.']}
    raw=json.dumps(clean(report),separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();jp=out/f'{NAME}.json'
    if len(raw)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined output exceeds 10 MB; no data silently removed')
    jp.write_bytes(raw);print(json.dumps(clean(summary),ensure_ascii=False,indent=2));print(f'[18a] Saved {png} and {jp}',flush=True)
if __name__=='__main__':main()
