#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 1b: variance directions, not property prediction.
Uses only freshly generated 5_latent_1a JSON. No historical 4_latent outputs.
Run: python 5_latent_1b_variance_direction.py --target CO2 --threads 4
Outputs exactly one JSON and one 600-dpi multi-panel PNG.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from threadpoolctl import threadpool_limits

NAME='5_latent_1b_variance_direction'
NAMES=['FTIR','RDKit','Polymer','Chain']
PALETTE={'deep_teal':'#458A74','green':'#018B38','gold':'#D9A421','orange':'#F5A216','lime':'#57AF37','cyan':'#41B9C1','teal':'#008B8B','slate':'#4E5689','cornflower':'#6A8EC9','violet':'#652884','taupe':'#8A7355','clay':'#CC5B45','gray':'#848484','red':'#F42320','mauve':'#B46DA9'}
COLORS=[PALETTE[k] for k in ['cyan','lime','violet','orange']]
DPI=600
EPS=1e-12
# Fixed disjoint spectral intervals; not selected from property results.
EDGES=np.array([0,650,900,1200,1500,1800,2200,2500,2800,3100,3600,4000,np.inf])
BANDS=['<650','650–900','900–1200','1200–1500','1500–1800','1800–2200','2200–2500','2500–2800','2800–3100','3100–3600','3600–4000','≥4000']


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default='CO2',choices=['CO2'])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=40)
    p.add_argument('--bootstrap',type=int,default=200)
    p.add_argument('--allow-font-fallback',action='store_true',help='Diagnostic only: permit a substitute if Arial is unavailable')
    p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'))
    p.add_argument('--out-dir',type=Path,default=Path('5_latent_1b_outputs'))
    a=p.parse_args()
    if a.threads<1 or a.bootstrap<20:p.error('threads >= 1; bootstrap >= 20')
    return a


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def load(a):
    p=a.input_json.resolve()
    if not p.is_file():raise FileNotFoundError(f'1a JSON not found: {p}; use --input-json')
    raw=p.read_bytes();j=json.loads(raw.decode('utf-8-sig'))
    if j.get('experiment')!='5_latent_1a_data_space_audit' or j.get('target')!=a.target:raise ValueError('Wrong 1a experiment/target')
    if j['source'].get('mode')!='fresh_from_original_sources' or j['source'].get('historical_result_files_read')!=[]:raise ValueError('Require fresh 5_latent 1a result')
    c=j['cohort'];ids=np.asarray(c['item_ids'],str);idx=np.asarray(c['common_indices'],int)
    if len(set(ids))!=len(ids) or len(set(idx))!=len(idx) or len(idx)<10 or np.any((idx<0)|(idx>=len(ids))) or ids[idx].tolist()!=c['common_item_ids'] or len(idx)!=c['n_common_eligible_Items']:raise ValueError('Invalid matched cohort')
    blocks={k:np.asarray(j['reconstructed_Item_blocks'][k],float) for k in NAMES}
    for k,v in blocks.items():
        if v.ndim!=2 or len(v)!=len(ids) or v.shape[1]!=j['coverage'][k]['raw_dim'] or np.isinf(v).any():raise ValueError(f'Invalid block {k}')
    grid=np.asarray(j['FTIR_grid_cm1'],float)
    if len(grid)!=blocks['FTIR'].shape[1] or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0) or grid[0]<0:raise ValueError('Invalid FTIR grid')
    names={'FTIR':[f'{w:.6g}' for w in grid], 'RDKit':j['source']['RDKit_names'], 'Polymer':[f'emb_{i}' for i in range(blocks['Polymer'].shape[1])], 'Chain':j['source']['chain']['geometry_names']+j['source']['chain']['topology_names']}
    if any(len(names[k])!=blocks[k].shape[1] for k in NAMES):raise ValueError('Feature name alignment failed')
    return j,ids[idx],{k:v[idx] for k,v in blocks.items()},grid,names,hashlib.sha256(raw).hexdigest()


def select(A,threshold):
    idx=np.flatnonzero(np.isfinite(A).mean(0)>=threshold)
    B=A[:,idx]; med=np.nanmedian(B,axis=0); B=np.where(np.isfinite(B),B,med)
    keep=B.std(0)>EPS*np.maximum(np.abs(B).max(0),1.)
    return idx[keep]


def pca(A,standardize=True):
    # Feature support fixed in resampling, but all numerical transforms refitted.
    # A column may be entirely missing in a resample: reject that resample.
    if not np.isfinite(A).any(0).all():raise ValueError('All missing resampled column')
    med=np.nanmedian(A,axis=0);B=np.where(np.isfinite(A),A,med);mu=B.mean(0);sd=B.std(0)
    valid=sd>EPS*np.maximum(np.abs(B).max(0),1.)
    scale=np.where(valid,sd,1.) if standardize else np.ones(len(sd))
    Z=(B-mu)/scale;Z[:,~valid]=0
    U,s,V=np.linalg.svd(Z,full_matrices=False)
    rank=int(np.sum(s>max(Z.shape)*np.finfo(float).eps*s[0])) if len(s) else 0
    if rank<1:raise ValueError('Zero variance')
    U,s,V=U[:,:rank],s[:rank],V[:rank]
    # Deterministic sign, not chemical directionality.
    signs=np.sign(V[np.arange(rank),np.argmax(np.abs(V),axis=1)]);V=V*signs[:,None];U=U*signs
    f=s*s/np.sum(s*s);cum=np.cumsum(f)
    return dict(V=V,score=U*s,ratio=f,cumulative=cum,rank=rank,sd=sd,mean=mu,scale=scale,median=med,d50=int(np.searchsorted(cum,.5)+1),d90=int(np.searchsorted(cum,.9)+1),d95=int(np.searchsorted(cum,.95)+1),effective_rank=float(np.exp(-np.sum(f*np.log(f)))),participation_ratio=float(1/np.sum(f*f)),norm=np.linalg.norm(Z,axis=1),imputed_fraction=float((~np.isfinite(A)).mean()))


def subspace(V,W,k):
    if min(len(V),len(W))<k:return np.nan
    # Mean squared cosine of principal angles (1 identical, 0 orthogonal).
    return float(np.clip(np.sum((V[:k]@W[:k].T)**2)/k,0,1))


def quant(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    return dict(n=len(v),median=float(np.median(v)) if len(v) else None,lo=float(np.quantile(v,.025)) if len(v) else None,hi=float(np.quantile(v,.975)) if len(v) else None)


def bootstrap(A,base,indices,standardize):
    ks=[1,3,5,10];scores={k:[] for k in ks};pcs={k:[] for k in range(min(5,base['rank']))};dims=[];ratios=[];fail=0
    for ix in indices:
        try:r=pca(A[ix],standardize)
        except (ValueError,np.linalg.LinAlgError):fail+=1;continue
        dims.append(r['d90']);ratios.append(r['effective_rank'])
        for k in ks:scores[k].append(subspace(base['V'],r['V'],k))
        # Same ordered PC only; swaps intentionally count as instability.
        for k in pcs:pcs[k].append(abs(float(base['V'][k]@r['V'][k])) if r['rank']>k else np.nan)
    if len(dims)<len(indices)*.8:raise RuntimeError('Too many failed bootstrap resamples')
    return dict(requested=len(indices),valid=len(dims),failed=fail,subspace={str(k):quant(v) for k,v in scores.items()},ordered_pc_abs_cosine={str(k+1):quant(v) for k,v in pcs.items()},d90=quant(dims),effective_rank=quant(ratios))


def band_audit(V,f,w,d90):
    masks=[(w>=lo)&(w<hi) for lo,hi in zip(EDGES[:-1],EDGES[1:])]
    share=np.stack([np.sum(V[:,m]**2,axis=1) for m in masks],axis=1)
    if not np.allclose(share.sum(1),1):raise AssertionError('Band partition failed')
    frac=np.asarray([m.mean() for m in masks]);weighted=(f[:d90]@share[:d90])/f[:d90].sum()
    return dict(bands=BANDS,grid_fraction=frac,pc_loading_energy_share=share[:5],top_d90_variance_share=weighted,top_d90_enrichment=np.divide(weighted,frac,out=np.full_like(frac,np.nan),where=frac>0),all_pc_variance_share=f@share)


def analyze(j,ids,blocks,grid,names,a):
    rng=np.random.default_rng(a.seed);ix=rng.integers(0,len(ids),size=(a.bootstrap,len(ids)));threshold=float(j['parameters']['min_column_coverage'])
    result={};models={};modes=[(k,k,True) for k in NAMES]+[('FTIR_center_only','FTIR',False)]
    for label,k,standard in modes:
        cols=select(blocks[k],threshold);A=blocks[k][:,cols];r=pca(A,standard)
        print(f'[1b] {label}: {len(cols)} features, d90={r["d90"]}; bootstrap {a.bootstrap}',flush=True)
        b=bootstrap(A,r,ix,standard)
        # Sensitivity: exclude largest 5% of Item distances to centroid, label-free.
        n_drop=max(1,int(np.ceil(.05*len(ids))));drop=np.argsort(r['norm'],kind='stable')[-n_drop:];keep=np.ones(len(ids),bool);keep[drop]=False
        q=pca(A[keep],standard)
        record={key:r[key] for key in ['rank','d50','d90','d95','effective_rank','participation_ratio','ratio','cumulative','imputed_fraction','sd']}
        record.update(raw_dim=blocks[k].shape[1],retained_dim=len(cols),retained_indices=cols,retained_names=[names[k][i] for i in cols],standardized=standard,top10_loadings=r['V'][:10],bootstrap=b,outlier_sensitivity=dict(removed_items=ids[drop],d90=q['d90'],effective_rank=q['effective_rank'],subspace={str(v):subspace(r['V'],q['V'],v) for v in [1,3,5,10]}))
        if k=='FTIR':record['band_audit']=band_audit(r['V'],r['ratio'],grid[cols],r['d90'])
        result[label]=record;models[label]=(r,cols)
    # Compare score subspaces in shared Item coordinates (not loadings across different scaling).
    u=models['FTIR'][0]['score'];v=models['FTIR_center_only'][0]['score'];u=u/np.linalg.norm(u,axis=0);v=v/np.linalg.norm(v,axis=0)
    scale_similarity={str(k):subspace(u.T,v.T,k) for k in [1,3,5,10]}
    parity={k:dict(d90_1a=j['geometry'][k]['d90'],d90_1b=result[k]['d90'],retained_dim_1a=j['geometry'][k]['retained_dim'],retained_dim_1b=result[k]['retained_dim'],effective_rank_difference=result[k]['effective_rank']-j['geometry'][k]['effective_rank']) for k in NAMES}
    return result,models,scale_similarity,parity


def draw(result,models,similarity,grid,ids,path,font):
    plt.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False,'savefig.dpi':DPI})
    fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();x=np.arange(4);sl=PALETTE['slate'];gray=PALETTE['gray'];labels=NAMES+['FTIR center'];keys=NAMES+['FTIR_center_only'];cols=COLORS+[PALETTE['clay']]
    def title(i,s):ax[i].set_title(f'({chr(97+i)}) {s}',loc='left',fontweight='bold',color=sl,fontsize=12)
    def legend(i):ax[i].legend(frameon=False,fontsize=8)
    title(0,'Variance spectrum')
    for k,c,l in zip(keys,cols,labels):f=result[k]['ratio'];n=min(30,len(f));ax[0].plot(np.arange(1,n+1),100*f[:n],'.-',color=c,lw=1.5,ms=3,label=l)
    ax[0].set(xlabel='PC index',ylabel='Explained variance (%)');legend(0)
    title(1,'Cumulative variance')
    for k,c,l in zip(keys,cols,labels):f=result[k]['cumulative'];ax[1].plot(np.arange(1,len(f)+1),100*f,color=c,lw=1.8,label=l)
    ax[1].axhline(90,color=gray,ls='--',lw=.8);ax[1].set(xlabel='Number of PCs',ylabel='Explained variance (%)');legend(1)
    title(2,'Variance dimension')
    for i,k in enumerate(keys):ax[2].bar(i-.18,result[k]['d90'],.36,color=PALETTE['gold']);ax[2].bar(i+.18,result[k]['effective_rank'],.36,color=PALETTE['violet'])
    from matplotlib.patches import Patch
    ax[2].legend(handles=[Patch(color=PALETTE['gold'],label='PCs for 90%'),Patch(color=PALETTE['violet'],label='Effective rank')],frameon=False,fontsize=8);ax[2].set(xticks=np.arange(5),xticklabels=labels,ylabel='Dimensions');ax[2].tick_params(axis='x',rotation=20)
    title(3,'Item-mean FTIR variation')
    r,ix=models['FTIR'];ax[3].plot(grid[ix],r['sd'],color=PALETTE['deep_teal'],lw=1.2);ax[3].set(xlabel='Wavenumber (cm⁻¹)',ylabel='Across-Item standard deviation');ax[3].invert_xaxis()
    diverge=LinearSegmentedColormap.from_list('signed',[PALETTE['teal'],'white',PALETTE['violet']]);heat=LinearSegmentedColormap.from_list('energy',['white',PALETTE['cyan'],PALETTE['teal'],PALETTE['slate']])
    for panel,k,lab in [(4,'FTIR','Standardized FTIR'),(5,'FTIR_center_only','Centered FTIR')]:
        title(panel,lab+' loadings');r,ix=models[k];V=r['V'][:5];arr=np.full((len(V),len(grid)),np.nan);arr[:,ix]=V;lim=max(abs(V).max(),EPS)
        im=ax[panel].imshow(arr,aspect='auto',cmap=diverge,vmin=-lim,vmax=lim,extent=[grid[0],grid[-1],len(V)+.5,.5],interpolation='nearest');ax[panel].set(yticks=np.arange(1,len(V)+1),ylabel='PC',xlabel='Wavenumber (cm⁻¹)');ax[panel].invert_xaxis();fig.colorbar(im,ax=ax[panel],shrink=.8,label='Signed loading')
    title(6,'FTIR band loading energy')
    ba=result['FTIR']['band_audit'];arr=100*ba['pc_loading_energy_share'];im=ax[6].imshow(arr,aspect='auto',cmap=heat,vmin=0,interpolation='nearest');ax[6].set(yticks=np.arange(len(arr)),yticklabels=[f'PC{i+1}' for i in range(len(arr))],xticks=np.arange(len(BANDS)),xticklabels=BANDS);ax[6].tick_params(axis='x',rotation=75,labelsize=7);fig.colorbar(im,ax=ax[6],shrink=.8,label='Loading energy (%)')
    title(7,'FTIR variance by band')
    z=np.arange(len(BANDS));ax[7].bar(z-.26,100*ba['grid_fraction'],.26,color=gray,label='Grid fraction');ax[7].bar(z,100*ba['top_d90_variance_share'],.26,color=PALETTE['cyan'],label='Standardized top d90');ax[7].bar(z+.26,100*result['FTIR_center_only']['band_audit']['top_d90_variance_share'],.26,color=PALETTE['clay'],label='Centered top d90');ax[7].set(xticks=z,xticklabels=BANDS,ylabel='Share (%)');ax[7].tick_params(axis='x',rotation=75,labelsize=7);legend(7)
    title(8,'Bootstrap subspace stability')
    for k,c,l in zip(keys,cols,labels):
        qs=result[k]['bootstrap']['subspace'];kk=[int(t) for t,q in qs.items() if q['median'] is not None];m=np.array([qs[str(t)]['median'] for t in kk]);lo=np.array([qs[str(t)]['lo'] for t in kk]);hi=np.array([qs[str(t)]['hi'] for t in kk]);ax[8].plot(kk,m,'o-',color=c,label=l,ms=4);ax[8].fill_between(kk,lo,hi,color=c,alpha=.12)
    ax[8].set(xlabel='Top-k PCs',ylabel='Mean squared cosine',ylim=(0,1.05),xticks=[1,3,5,10]);legend(8)
    title(9,'Bootstrap dimension stability')
    for i,(k,c) in enumerate(zip(keys,cols)):
        q=result[k]['bootstrap']['d90'];ax[9].plot([q['lo'],q['hi']],[i,i],color=c,lw=2);ax[9].scatter(q['median'],i,color=c,s=35);ax[9].scatter(result[k]['d90'],i,color=sl,marker='x',s=35)
    ax[9].set(yticks=np.arange(5),yticklabels=labels,xlabel='PCs for 90% variance');ax[9].invert_yaxis();ax[9].text(.98,.02,'× Full cohort',ha='right',transform=ax[9].transAxes,fontsize=8,color=sl)
    title(10,'FTIR scaling sensitivity')
    kk=[int(t) for t in similarity];ax[10].bar([str(t) for t in kk],[similarity[str(t)] for t in kk],color=PALETTE['deep_teal']);ax[10].set(xlabel='Top-k score PCs',ylabel='Centered vs standardized overlap',ylim=(0,1.05))
    title(11,'High-distance Item sensitivity')
    for k,c,l in zip(keys,cols,labels):q=result[k]['outlier_sensitivity']['subspace'];kk=[int(t) for t,v in q.items() if np.isfinite(v)];ax[11].plot(kk,[q[str(t)] for t in kk],'o-',color=c,label=l,ms=4)
    ax[11].set(xlabel='Top-k PCs (remove highest 5%)',ylabel='Mean squared cosine',ylim=(0,1.05),xticks=[1,3,5,10]);legend(11)
    for aa in ax:
        aa.spines[['top','right']].set_visible(False);aa.spines['left'].set_color(gray);aa.spines['bottom'].set_color(gray);aa.tick_params(colors=sl,labelsize=9);aa.xaxis.label.set_color(sl);aa.yaxis.label.set_color(sl);aa.set_axisbelow(True)
        if aa not in ax[4:7]:aa.grid(axis='y',color=gray,alpha=.15)
    fig.suptitle(f'5_latent | Stage 1b: Variance directions | {len(ids)} matched Items',fontsize=17,fontweight='bold',color=sl)
    fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)


def main():
    a=parse();j,ids,blocks,grid,names,digest=load(a)
    try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial not installed. Install Arial before generating project figures.')
        font='DejaVu Sans';warnings.warn('Diagnostic font fallback: DejaVu Sans, not Arial.')
    with threadpool_limits(limits=a.threads):result,models,similarity,parity=analyze(j,ids,blocks,grid,names,a)
    report=dict(experiment=NAME,target=a.target,source=dict(input_json=str(a.input_json.resolve()),sha256=digest,mode='5_latent_1a_rebuilt_blocks_only',historical_4_latent_outputs_read=[]),parameters=dict(seed=a.seed,bootstrap=a.bootstrap,threads=a.threads,dpi=DPI,font=font,min_column_coverage=j['parameters']['min_column_coverage'],outlier_fraction=.05),cohort=dict(n_items=len(ids),item_ids=ids),FTIR_grid_cm1=grid,spaces=result,FTIR_scaling_score_subspace_overlap=similarity,parity_with_1a=parity,limitations=['Descriptive Item-level analysis; CO2 values are not used to fit directions or rank bands. No property prediction or transfer claims.','Feature support fixed to full matched cohort; bootstrap refits median, centering and scaling; this is conditional descriptive stability, not external-validation uncertainty.','Bootstrap resamples Items, not spectra or chemical families. Duplicate canonical structures are not independent chemical identities.','PC signs arbitrary; individual PC stability can be low when eigenvalues are close; subspace overlap is more informative.','Squared loading energy is not property importance. For standardized PCA total all-PC variance share is proportional to number of retained features; compare top-d90 shares against grid fractions.','Raw-centered and standardized PCA differ in units and weighting; comparison of score subspaces uses common Item coordinates.','FTIR uses 1a nearest interpolation with extrapolation; edge bands may include extrapolated values.','High-distance removal is a diagnostic perturbation, not justification for excluding materials.','Chain uses 1a missingness filtering and median imputation; no new conformer generation.'])
    a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png');js=a.out_dir/(NAME+'.json')
    draw(result,models,similarity,grid,ids,png,font)
    js.write_text(json.dumps(clean(report),ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
    print(f'Saved: {js}\nSaved: {png}',flush=True)

if __name__=='__main__':main()
