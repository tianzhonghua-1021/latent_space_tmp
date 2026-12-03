#!/usr/bin/env python3
"""21b | FTIR intensity–shape decomposition and controlled substitution.
Place beside the successfully executed 21a script and existing 19h/19a/19b/19g
helpers. Rebuilds raw spectral profiles from CSV; no Stage 20 files or 21a JSON
required. Uses one common canonical-SMILES cohort and repeated group CV.
Historical processed FTIR deletion is retained as reference; raw ALS replacement
is a separate intervention (not claimed to reproduce historical processing).
"""
from __future__ import annotations
import argparse, importlib.util, json, os, sys, time, warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STEM='4_latent_21b_intensity_shape_substitution_audit'
WINDOWS=('1120-1200','1740-1800','3200-3400')
SUPPORT=((1060,1250),(1650,1850),(3050,3650))
SPACES=('RDKit','Polymer','Chain')
ALPHA=30.; MAP_ALPHA=.1; CHAIN_WEIGHT=.1

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--dpi',type=int,default=600);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--self-test',action='store_true');p.add_argument('--check-inputs',action='store_true');p.add_argument('--plot-only',nargs='?',const='',default=None);p.add_argument('--out-dir',type=Path)
    p.add_argument('--data-dir',type=Path);p.add_argument('--graphs',type=Path);p.add_argument('--dataset');p.add_argument('--reference-21a');p.add_argument('--ordinate',choices=['absorbance','transmittance-percent','transmittance-fraction'],default='absorbance');p.add_argument('--step',type=float,default=5.);p.add_argument('--min-area-snr',type=float,default=1.,help='Area must exceed this multiple of local noise times median native step; fixed before fitting.');p.add_argument('--max-gap-steps',type=float,default=None)
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19g','reference-19h','reference-19g-json','checkpoint','embedding-npz','polymer-embeddings'):p.add_argument('--'+k)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    a=p.parse_args();a.allow_no_manifest=False;a.permutations=200;a.learning_repeats=3
    if min(a.threads,a.dpi,a.bootstrap)<1 or min(a.outer_folds,a.inner_folds)<2 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or not 0<a.step<=10 or not 0<a.min_area_snr: p.error('Invalid settings')
    if a.max_gap_steps is not None and a.max_gap_steps<1:p.error('Invalid max gap')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(a.threads)
    return a

def imports():
    global np,pd,plt,tqdm,solve,cdist,spearmanr,threadpool_limits
    import numpy as np
    import pandas as pd
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.linalg import solve
    from scipy.spatial.distance import cdist
    from scipy.stats import spearmanr
    from tqdm import tqdm
    from threadpoolctl import threadpool_limits

def module(path,name):
    path=Path(path).resolve()
    if not path.is_file():raise FileNotFoundError(f'{path} required; see --reference options')
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float):return v if np.isfinite(v) else None
    if isinstance(v,Path):return str(v)
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    return v

def write_json(p,v):
    data=json.dumps(clean(v),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)>10_000_000:raise ValueError('JSON exceeds 10 MB')
    p.write_bytes(data)

def grid_weights(grid):
    d=np.diff(grid);return np.r_[d[0]/2,(d[1:]+d[:-1])/2,d[-1]/2]

def grids(a):
    return {w:np.linspace(*map(float,w.split('-')),int(np.ceil((float(w.split('-')[1])-float(w.split('-')[0]))/a.step))+1) for w in WINDOWS}

def raw_profiles(a,h,x,y,gg):
    # Native-grid ALS from 21a, then nonnegative piecewise-linear profiles on
    # declared common window grids. Interpolation is not extra resolution.
    z0,conv=h.als(x,y);z=y-z0;out={};why={};gap={}
    if not np.isfinite(z).all():return out,{'ALS':'nonfinite baseline'},gap,conv
    for w,sup in zip(WINDOWS,SUPPORT):
        lo,hi=map(float,w.split('-'));q=(x>=sup[0])&(x<=sup[1]);xx=x[q];zz=z[q];core=(xx>=lo)&(xx<=hi)
        if len(xx)<8 or core.sum()<5 or x[0]>sup[0] or x[-1]<sup[1]:why[w]='insufficient coverage';continue
        dx=np.median(np.diff(xx));edges=(x[:-1]<hi)&(x[1:]>lo);gap[w]=float(np.max(np.diff(x)[edges])/dx)
        if a.max_gap_steps is not None and gap[w]>a.max_gap_steps:why[w]='native gap threshold';continue
        d=zz[1:-1]-(zz[:-2]+(zz[2:]-zz[:-2])*(xx[1:-1]-xx[:-2])/(xx[2:]-xx[:-2]));noise=1.4826*np.median(abs(d-np.median(d)))/np.sqrt(1.5)
        gx=gg[w];gxv=np.maximum(np.interp(gx,x,z),0);area=float(gxv@grid_weights(gx))
        if area<=max(a.min_area_snr*noise*dx,1e-12):why[w]='low positive area';continue
        out[w]=gxv
    return out,why,gap,conv

def load_raw(a,h,ids,expected_counts,expected_hash):
    data,gp=h.raw_paths(a,expected_hash)
    if expected_hash and sha(gp)!=expected_hash:raise ValueError('Graph mapping hash differs from historical loader')
    mapping=h.read_graphs(gp);lookup={i:k for k,i in enumerate(ids)};rows=sorted([(g,i) for g,i in mapping.items() if i in lookup],key=lambda r:int(r[0]));gg=grids(a);V={w:np.full((len(rows),len(gg[w])),np.nan) for w in WINDOWS};G=np.array([lookup[i] for g,i in rows],int);issues=[];gaplog=[];digests={};converged=0
    for k,(gid,item) in enumerate(tqdm(rows,desc='Raw FTIR → profiles',unit='spectrum')):
        try:
            p=data/(gid+'.csv');digests[gid]=sha(p);x,y=h.read_spectrum(p,a.ordinate);out,why,gap,conv=raw_profiles(a,h,x,y,gg);converged+=int(conv)
            for w in out:V[w][k]=out[w]
            if why:issues.append({'Graph':gid,'Item':item,'reason':why})
            if gap:gaplog.append({'Graph':gid,'max_gap_in_native_steps':gap})
        except (OSError,ValueError,ArithmeticError) as e:issues.append({'Graph':gid,'Item':item,'reason':str(e)})
    n=len(ids);counts=np.bincount(G,minlength=n);valid=np.logical_and.reduce([np.isfinite(V[w]).all(1) for w in WINDOWS]);keep=np.array([counts[i]>0 and counts[i]==expected_counts[i] and valid[G==i].all() for i in range(n)]);means={w:np.full((n,len(gg[w])),np.nan) for w in WINDOWS}
    for i in np.flatnonzero(keep):
        for w in WINDOWS:means[w][i]=V[w][G==i].mean(0)
    audit={'source_items':n,'source_spectra':len(rows),'individually_complete_spectra':int(valid.sum()),'complete_items':int(keep.sum()),'complete_item_spectra':int(counts[keep].sum()),'spectral_exclusions':[{'Item':ids[i],'n_graphs':int(counts[i]),'n_invalid':int((~valid[G==i]).sum()),'expected_count':int(expected_counts[i])} for i in np.flatnonzero(~keep)],'invalid_spectra':issues,'gap_audit':gaplog,'ALS_converged':converged,'raw_directory':data,'graphs':gp,'graphs_sha256':sha(gp),'raw_hashes':digests,'graph_item_pairs':rows}
    return means,gg,keep,counts,audit

def factors(profiles,gg):
    out={}
    for w in WINDOWS:
        wt=grid_weights(gg[w]);P=profiles[w];I=P@wt
        if not np.isfinite(P).all() or np.any(I<=1e-12):raise ValueError('Invalid profile factorization '+w)
        S=P/I[:,None];assert np.allclose(S@wt,1.) and np.allclose(I[:,None]*S,P)
        out[w]={'I':I,'S':S,'P':P,'weights':wt}
    return out

def split(groups,k,seed):
    u,inv,c=np.unique(groups,return_inverse=True,return_counts=True)
    if len(u)<k:raise ValueError('Too few canonical groups')
    rng=np.random.default_rng(seed);order=rng.permutation(len(u));order=order[np.argsort(-c[order],kind='stable')];lab=np.empty(len(u),int);size=np.zeros(k,int)
    for i in order:j=int(np.argmin(size));lab[i]=j;size[j]+=c[i]
    f=lab[inv];r=[(np.flatnonzero(f!=j),np.flatnonzero(f==j)) for j in range(k)]
    for tr,te in r:assert len(tr) and len(te) and not set(groups[tr])&set(groups[te])
    return r

def pair(A,B):
    A=np.asarray(A,float);B=np.asarray(B,float);mu=A.mean(0);A=A-mu;B=B-mu;return A@A.T,B@A.T

def plus(*p):return tuple(sum(x[j] for x in p) for j in (0,1))
def scale(p,s):return tuple(x*s for x in p)
def normalize(p,target=1.):
    t=np.trace(p[0]);return scale(p,target/t) if t>1e-14 else scale(p,0.)

def predict(p,y,alpha):
    K,Q=p;u=y.mean(0);return u+Q@solve((K+K.T)/2+alpha*np.eye(len(K)),y-u,assume_a='pos',check_finite=False)

def score(y,p):
    den=np.sum((y-y.mean(0))**2);return float(1-np.mean(np.sum((p-y)**2,axis=tuple(range(1,p.ndim))))/den) if den>1e-14 else np.nan

def boot_idx(groups,B):
    rng=np.random.default_rng(21002);u=np.unique(groups);ix=[np.flatnonzero(groups==x) for x in u];return [np.concatenate([ix[k] for k in rng.integers(0,len(u),len(u))]) for _ in range(B)]

def contrast(y,diff,inds):
    # diff is per-item reduction in squared error, averaged across seeds.
    if y.ndim>1:diff=diff.sum(axis=tuple(range(1,diff.ndim)))
    den=np.sum((y-y.mean(0))**2);point=float(diff.sum()/den) if den>1e-14 else np.nan;v=[]
    for ix in inds:
        z=y[ix];d=np.sum((z-z.mean(0))**2)
        if d>1e-14:v.append(diff[ix].sum()/d)
    return {'delta_R2':point,'CI95':np.quantile(v,[.025,.975]) if v else [np.nan,np.nan]}

def gain(y,ref,est,inds):return contrast(y,np.mean((ref-y)**2-(est-y)**2,axis=0),inds)

def structure_distance(X,tr,te):
    A=X[tr].copy();B=X[te].copy();A[~np.isfinite(A)]=np.nan;B[~np.isfinite(B)]=np.nan;sel=np.isfinite(A).any(0);A=A[:,sel];B=B[:,sel]
    if not A.shape[1]:return np.zeros((len(te),len(te)))
    med=np.nanmedian(A,0);A=np.where(np.isfinite(A),A,med);B=np.where(np.isfinite(B),B,med);sd=A.std(0);ok=sd>1e-10;B=np.clip((B[:,ok]-A.mean(0)[ok])/sd[ok],-50,50);return cdist(B,B)/np.sqrt(max(1,B.shape[1]))

def chemistry(groups):
    from rdkit import Chem
    patterns={'carbonyl':'[CX3]=[OX1]','ester':'[CX3](=[OX1])[OX2][#6]','amide':'[CX3](=[OX1])[#7]','imide':'[#7]([CX3](=[OX1]))[CX3](=[OX1])','carbonate':'[OX2][CX3](=[OX1])[OX2]','acid':'[CX3](=[OX1])[OX2H1]','ether':'[#6;!$(C=O)][OX2][#6;!$(C=O)]','OH':'[OX2H1][#6;!$(C=O)]','NH':'[N;!H0]','CF':'[#6]-[F]','sulfone':'[SX4](=[OX1])(=[OX1])','nitrile':'[CX2]#[NX1]','siloxane':'[Si]-[OX2]-[Si]','aromatic':'[a]'}
    pats=[Chem.MolFromSmarts(s) for s in patterns.values()];assert all(p is not None for p in pats)
    G=[]
    for s in groups:
        m=Chem.MolFromSmiles(str(s));G.append(tuple(len(m.GetSubstructMatches(p)) for p in pats))
    return np.asarray(G,int),patterns

def raw_pair(P,Q,wt):return pair(P*np.sqrt(wt),Q*np.sqrt(wt))

def project_shape(S,wt,fallback):
    S=np.maximum(S,0);a=S@wt;ok=a>1e-14;S[ok]/=a[ok,None];S[~ok]=fallback;return S

def recovery_target(f):return np.c_[np.log(f['I']),f['S']*np.sqrt(f['weights'])]

def prediction_to_parts(P,f,tr):
    # log-area prediction is bounded by observed outer-training range; avoids overflow.
    I=np.exp(np.clip(P[:,0],np.log(f['I'][tr]).min(),np.log(f['I'][tr]).max()));S=project_shape(P[:,1:]/np.sqrt(f['weights']),f['weights'],f['S'][tr].mean(0));return I,S

def run(X,F,grid,fac,y,groups,FG,a,base,kernel_builder):
    n=len(y);ns=len(a.seeds);inds=boot_idx(groups,a.bootstrap);modekeys=('Historical full','Removed','Raw full','Intensity only','Shape only','Intensity trace matched','Shape trace matched','Recovered Chain intensity','Recovered Chain shape','Recovered Chain full')
    prop={w:{k:{arm:np.full((ns,n),np.nan) for arm in ('Mask','Chain')} for k in modekeys} for w in WINDOWS};rec={w:{s:{k:np.full((ns,n,len(fac[w]['weights'])+1),np.nan) for k in ('Linear','RBF')} for s in SPACES} for w in WINDOWS};mean={w:np.full((ns,n,len(fac[w]['weights'])+1),np.nan) for w in WINDOWS};hist={w:np.full((ns,n,((grid>=float(w.split('-')[0]))&(grid<=float(w.split('-')[1]))).sum()),np.nan) for w in WINDOWS};hist_obs={w:F[:,(grid>=float(w.split('-')[0]))&(grid<=float(w.split('-')[1]))] for w in WINDOWS};foldlog=[];matched={};trace=[]
    for si,seed in enumerate(a.seeds):
        mseed={w:{s:{'dist':[],'intensity':[],'shape':[]} for s in SPACES} for w in WINDOWS};pair_ids=set()
        for fi,(tr,te) in enumerate(tqdm(split(groups,a.outer_folds,seed),desc=f'21b seed {seed}',unit='fold')):
            foldlog.append({'seed':seed,'fold':fi,'train':tr,'test':te});full,mask,chain,drops,historical_recovery=base(tr,te)
            K={s:kernel_builder(s,tr,te) for s in SPACES};inner=split(groups[tr],min(a.inner_folds,len(np.unique(groups[tr]))),seed+9001+fi);ik=[(it,iv,kernel_builder('Chain',tr[it],tr[iv])['RBF']) for it,iv in inner]
            ti,tj=np.triu_indices(len(te),1);ok=(groups[te[ti]]!=groups[te[tj]])&np.all(FG[te[ti]]==FG[te[tj]],axis=1);ti,tj=ti[ok],tj[ok];pair_ids.update((int(te[i]),int(te[j])) for i,j in zip(ti,tj));dist={s:structure_distance(X[s],tr,te)[ti,tj] for s in SPACES}
            for w in WINDOWS:
                f=fac[w];T=recovery_target(f);mean[w][si,te]=T[tr].mean(0)
                for s in SPACES:
                    for md in ('Linear','RBF'):rec[w][s][md][si,te]=predict(K[s][md],T[tr],MAP_ALPHA)
                # Historical pointwise recovery uses the frozen 19h numeric Chain kernel.
                Y=hist_obs[w][tr].copy();med=np.nanmedian(np.where(np.isfinite(Y),Y,np.nan),0);med=np.where(np.isfinite(med),med,0);Y=np.where(np.isfinite(Y),Y,med);hist[w][si,te]=predict(historical_recovery,Y,MAP_ALPHA)
                # Common remainder and nuisance masks; Chain increment fixed from full historical model.
                drop=drops[w];historical_band=plus(full,scale(drop,-1));target_trace=float(np.trace(historical_band[0]));wt=f['weights'];I,S,P=f['I'],f['S'],f['P'];muI=I[tr].mean();muS=S[tr].mean(0)
                raw=raw_pair(P[tr],P[te],wt);rawtrace=np.trace(raw[0]);factor=target_trace/rawtrace if rawtrace>1e-14 and target_trace>1e-14 else 0.
                ip=raw_pair(I[tr,None]*muS,I[te,None]*muS,wt);sp=raw_pair(muI*S[tr],muI*S[te],wt)
                # Inner group-cross-fitted Chain reconstructions (no outer labels or test profiles).
                oh=np.full((len(tr),T.shape[1]),np.nan)
                for it,iv,kp in ik:oh[iv]=predict(kp,T[tr[it]],MAP_ALPHA)
                assert np.isfinite(oh).all();ih,sh=prediction_to_parts(oh,f,tr);iv,sv=prediction_to_parts(rec[w]['Chain']['RBF'][si,te],f,tr)
                # Train inner predictions use outer-training bounds/reference only; no CO2 labels.
                rp={'Recovered Chain intensity':raw_pair(ih[:,None]*muS,iv[:,None]*muS,wt),'Recovered Chain shape':raw_pair(muI*sh,muI*sv,wt),'Recovered Chain full':raw_pair(ih[:,None]*sh,iv[:,None]*sv,wt)}
                choices={'Historical full':full,'Removed':drop,'Raw full':plus(drop,scale(raw,factor)),'Intensity only':plus(drop,scale(ip,factor)),'Shape only':plus(drop,scale(sp,factor)),'Intensity trace matched':plus(drop,normalize(ip,target_trace)),'Shape trace matched':plus(drop,normalize(sp,target_trace)),**{k:plus(drop,scale(p,factor)) for k,p in rp.items()}}
                for key,p in choices.items():
                    prop[w][key]['Mask'][si,te]=predict(plus(p,mask),y[tr],ALPHA);prop[w][key]['Chain'][si,te]=predict(plus(p,mask,chain),y[tr],ALPHA)
                trace.append({'seed':seed,'fold':fi,'window':w,'historical_band':target_trace,'raw_scale':factor,'raw_full':float(rawtrace*factor),'intensity':float(np.trace(ip[0])*factor),'shape':float(np.trace(sp[0])*factor)})
                for s in SPACES:
                    q=mseed[w][s];q['dist'].extend(dist[s]);q['intensity'].extend(np.abs(np.log(I[te[ti]])-np.log(I[te[tj]])));q['shape'].extend(np.linalg.norm((S[te[ti]]-S[te[tj]])*np.sqrt(wt),axis=1))
        matched[str(seed)]={'n_pairs':len(pair_ids),'pairs':[[int(i),int(j)] for i,j in sorted(pair_ids)],'rho':{}}
        for w in WINDOWS:
            matched[str(seed)]['rho'][w]={}
            for s in SPACES:
                q=mseed[w][s];rr={}
                for k in ('intensity','shape'):
                    rr[k]=float(spearmanr(q['dist'],q[k]).statistic) if len(q[k])>=10 and np.ptp(q['dist'])>0 and np.ptp(q[k])>0 else np.nan
                matched[str(seed)]['rho'][w][s]=rr
    if not all(np.isfinite(p).all() for z in prop.values() for q in z.values() for p in q.values()):raise RuntimeError('Incomplete property OOF')
    report={'recovery':{},'historical_recovery':{},'property':{},'matched_pairs':matched,'folds':foldlog,'trace_audit':trace,'oof':prop}
    for w in WINDOWS:
        f=fac[w];T=recovery_target(f);report['recovery'][w]={}
        for s in SPACES:
            report['recovery'][w][s]={}
            for md,p in rec[w][s].items():
                report['recovery'][w][s][md]={k:{'R2':score(T[:,sl],p[:,:,sl]),'gain_vs_fold_mean':gain(T[:,sl],mean[w][:,:,sl],p[:,:,sl],inds)} for k,sl in [('intensity',slice(0,1)),('shape',slice(1,None))]}
        Y=hist_obs[w];valid=np.isfinite(Y);ym=np.divide(np.where(valid,Y,0).sum(0),valid.sum(0),out=np.zeros(Y.shape[1]),where=valid.sum(0)>0);den=np.where(valid,(Y-ym)**2,0).sum(0);err=np.mean(np.where(valid,(hist[w]-Y)**2,0).sum(1),0);r=np.divide(den-err,den,out=np.full_like(den,np.nan),where=den>1e-12);report['historical_recovery'][w]={'mean_pointwise_R2':float(np.nanmean(r)),'pointwise_R2':r,'wavenumbers':grid[(grid>=float(w.split('-')[0]))&(grid<=float(w.split('-')[1]))]}
        q=prop[w];d0=np.mean((q['Historical full']['Mask']-y)**2-(q['Historical full']['Chain']-y)**2,0);dd=np.mean((q['Removed']['Mask']-y)**2-(q['Removed']['Chain']-y)**2,0);rows={}
        for key,p in q.items():
            d=np.mean((p['Mask']-y)**2-(p['Chain']-y)**2,0);rows[key]={'R2':{k:score(y,v) for k,v in p.items()},'conditional_chain_gain':contrast(y,d,inds),'chain_gain_change_vs_historical_full':contrast(y,d-d0,inds),'chain_gain_reduction_vs_removed':contrast(y,dd-d,inds),'mask_gain_vs_removed':gain(y,q['Removed']['Mask'],p['Mask'],inds)}
        report['property'][w]=rows
        report.setdefault('direct_intensity_shape_contrasts',{})[w]={'shape_vs_intensity_no_chain':gain(y,q['Intensity only']['Mask'],q['Shape only']['Mask'],inds),'shape_vs_intensity_with_chain':gain(y,q['Intensity only']['Chain'],q['Shape only']['Chain'],inds),'shape_vs_intensity_trace_matched_no_chain':gain(y,q['Intensity trace matched']['Mask'],q['Shape trace matched']['Mask'],inds),'chain_gain_shape_minus_intensity':contrast(y,np.mean((q['Shape only']['Mask']-y)**2-(q['Shape only']['Chain']-y)**2-(q['Intensity only']['Mask']-y)**2+(q['Intensity only']['Chain']-y)**2,0),inds)}
    return report

def draw(r,cohort,path,dpi):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'axes.linewidth':.85,'xtick.major.width':.8,'ytick.major.width':.8})
    fig,ax=plt.subplots(3,2,figsize=(15,13),layout='constrained');ax=ax.ravel();colors=['#4f81b4','#28897e','#c77c54'];labels=[w.replace('-','–') for w in WINDOWS];xx=np.arange(3)
    for ai,k in enumerate(('intensity','shape')):
        a=ax[ai];v=np.array([[r['recovery'][w][s]['RBF'][k]['R2'] for s in SPACES] for w in WINDOWS],float);lin=np.array([[r['recovery'][w][s]['Linear'][k]['R2'] for s in SPACES] for w in WINDOWS],float);im=a.imshow(np.clip(v,-1,1),vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto');a.set_xticks(xx,SPACES);a.set_yticks(xx,labels);a.set_title(('a | Log-area recovery' if ai==0 else 'b | Unit-area shape recovery')+'\nRBF (linear below)');
        for i in range(3):
            for j in range(3):a.text(j,i-.13,f'{v[i,j]:.2f}',ha='center',va='center',fontweight='semibold',color='white' if abs(v[i,j])>.65 else '#202020');a.text(j,i+.18,f'({lin[i,j]:.2f})',ha='center',va='center',fontsize=9,color='white' if abs(v[i,j])>.65 else '#202020')
        fig.colorbar(im,ax=a,fraction=.045,pad=.02,label='OOF $R^2$')
    a=ax[2];a.bar(xx-.18,[r['historical_recovery'][w]['mean_pointwise_R2'] for w in WINDOWS],.36,color='#4f81b4',label='Spectral recovery $R^2$');a.bar(xx+.18,[r['property'][w]['Removed']['chain_gain_change_vs_historical_full']['delta_R2'] for w in WINDOWS],.36,color='#28897e',label='Chain gain change ΔR²');a.set_xticks(xx,labels);a.set_title('c | Historical-window mismatch\nSame cohort and folds');a.axhline(0,color='.5',lw=.7);a.legend(fontsize=9,frameon=False)
    a=ax[3];keys=['Historical full','Removed','Raw full','Intensity only','Shape only'];offsets=np.linspace(-.32,.32,len(keys));cols=['#999999','#404040','#4f81b4','#c77c54','#28897e']
    for j,k in enumerate(keys):
        for i,w in enumerate(WINDOWS):
            q=r['property'][w][k]['conditional_chain_gain'];v=q['delta_R2'];lo,hi=q['CI95'];a.plot([i+offsets[j]]*2,[lo,hi],color=cols[j],lw=1.1);a.scatter(i+offsets[j],v,color=cols[j],s=25,label=k if i==0 else None,zorder=3)
    a.set_xticks(xx,labels);a.axhline(0,color='.5',lw=.7);a.set_title('d | Conditional Chain gain\nAfter controlled window replacement');a.set_ylabel('$R^2$(FTIR+mask+Chain) − $R^2$(FTIR+mask)');a.legend(fontsize=8,ncol=2,frameon=False)
    a=ax[4];keys=['Intensity only','Shape only','Recovered Chain intensity','Recovered Chain shape'];offs=np.linspace(-.27,.27,4);cols=['#c77c54','#28897e','#d7ad97','#8abdb5']
    for j,k in enumerate(keys):
        for i,w in enumerate(WINDOWS):
            q=r['property'][w][k]['mask_gain_vs_removed'];v=q['delta_R2'];lo,hi=q['CI95'];a.plot([i+offs[j]]*2,[lo,hi],color=cols[j],lw=1.1);a.scatter(i+offs[j],v,color=cols[j],s=25,label=k if i==0 else None,zorder=3)
    a.set_xticks(xx,labels);a.axhline(0,color='.5',lw=.7);a.set_title('e | Measured vs recovered information\nGain over removed-window baseline (no numeric Chain)');a.set_ylabel('Paired ΔR²');a.legend(fontsize=8,ncol=2,frameon=False)
    a=ax[5];a.set_title('f | FG-count matched pairs\nStructure distance vs relative shape distance');vals=np.array([[[d['rho'][w][s]['shape'] if d['rho'][w][s]['shape'] is not None else np.nan for s in SPACES] for w in WINDOWS] for d in r['matched_pairs'].values()],float)
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);v=np.nanmedian(vals,axis=0)
    im=a.imshow(np.ma.masked_invalid(v),vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto');a.set_xticks(xx,SPACES);a.set_yticks(xx,labels)
    for i in range(3):
        for j in range(3):a.text(j,i,'N/A' if not np.isfinite(v[i,j]) else f'{v[i,j]:.2f}',ha='center',va='center',color='white' if abs(v[i,j])>.65 else '#222222')
    fig.colorbar(im,ax=a,fraction=.045,pad=.02,label='Median Spearman ρ');a.set_xlabel('Pairs per seed: '+', '.join(str(d['n_pairs']) for d in r['matched_pairs'].values()))
    for a in ax[2:5]:a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
    fig.suptitle(f'4_latent_21b | FTIR intensity–shape substitution\n{cohort["final_items"]} Items / {cohort["final_spectra"]} spectra · canonical-group CV · nominal paired 95% CI',fontsize=16,fontweight='bold');fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)

def standalone_kernel(X,tr,te):
    A=X[tr].copy();B=X[te].copy();A[~np.isfinite(A)]=np.nan;B[~np.isfinite(B)]=np.nan;ok=np.isfinite(A).any(0);A=A[:,ok];B=B[:,ok]
    if A.shape[1]:
        med=np.nanmedian(A,0);A=np.where(np.isfinite(A),A,med);B=np.where(np.isfinite(B),B,med);mu=A.mean(0);sd=A.std(0);ok=sd>1e-10;A=np.clip((A[:,ok]-mu[ok])/sd[ok],-50,50);B=np.clip((B[:,ok]-mu[ok])/sd[ok],-50,50)
    L=normalize(pair(A,B),len(tr));D=cdist(A,A,'sqeuclidean');E=cdist(B,A,'sqeuclidean');d=D[np.triu_indices(len(tr),1)];d=d[d>1e-12]
    if not len(d):return {'Linear':L,'RBF':scale(L,0.)}
    K=np.exp(-D/np.median(d));Q=np.exp(-E/np.median(d));mu=K.mean(0);g=K.mean();K=K-mu[None,:]-mu[:,None]+g;Q=Q-Q.mean(1,keepdims=True)-mu[None,:]+g
    return {'Linear':L,'RBF':normalize((K,Q),len(tr))}

def selftest(a):
    import tempfile
    h=module(ROOT/'4_latent_21a_calculated_ftir_descriptor_learnability.py','stage21b_test21a');h.imports();x=np.arange(380.,4001.,5.);yy=.01+.00001*x
    for center in (1155,1770,3300):yy+=np.exp(-.5*((x-center)/20)**2)
    pp,why,_,_=raw_profiles(a,h,x,yy,grids(a));assert len(pp)==3 and not why
    pp,why,_,_=raw_profiles(a,h,x[x<3100],yy[x<3100],grids(a));assert WINDOWS[-1] in why
    rng=np.random.default_rng(21);n=48;groups=np.array([str(i) for i in range(n)]);z=rng.normal(size=(n,4));gg=grids(a);P={}
    for w in WINDOWS:
        g=gg[w];t=(g-g.min())/np.ptp(g);shape=np.exp(-((t[None,:]-(.5+.1*np.tanh(z[:,1,None])))/.17)**2);P[w]=np.exp(.6*z[:,0,None])*shape
    fac=factors(P,gg);grid=np.concatenate(list(gg.values()));F=np.concatenate(list(P.values()),axis=1);X={'RDKit':z,'Polymer':z+.03*rng.normal(size=z.shape),'Chain':z.copy()};y=z[:,0]+.5*z[:,1]+.05*rng.normal(size=n);FG=np.zeros((n,2),int);a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.bootstrap=40
    def kb(s,tr,te):return standalone_kernel(X[s],tr,te)
    def base(tr,te):
        full=pair(F[tr],F[te]);zero=scale(full,0.);ch=scale(kb('Chain',tr,te)['RBF'],.1);drops={w:plus(full,scale(pair(F[tr][:,(grid>=gg[w][0])&(grid<=gg[w][-1])],F[te][:,(grid>=gg[w][0])&(grid<=gg[w][-1])]),-1)) for w in WINDOWS};return full,zero,ch,drops,kb('Chain',tr,te)['RBF']
    r=run(X,F,grid,fac,y,groups,FG,a,base,kb);assert r['recovery'][WINDOWS[0]]['Chain']['RBF']['intensity']['R2']>.5;assert r['recovery'][WINDOWS[0]]['Chain']['RBF']['shape']['R2']>.3;assert r['matched_pairs']['40']['n_pairs']>0
    with tempfile.TemporaryDirectory() as d:draw(r,{'final_items':n,'final_spectra':n},Path(d)/'test.png',100);write_json(Path(d)/'test.json',r)
    print('SELF-TEST PASSED (synthetic only; no scientific result).')

def main():
    a=parse();imports();t=time.time();dst=Path(a.out_dir or ROOT/'4_latent_21b_outputs');dst.mkdir(parents=True,exist_ok=True)
    if a.plot_only is not None:
        src=Path(a.plot_only) if a.plot_only else dst/(STEM+'.json');j=json.loads(src.read_text(encoding='utf-8-sig'));assert j['experiment']==STEM;draw(j['results'],j['cohort'],dst/(STEM+'.png'),a.dpi);print('Redrawn PNG; JSON unchanged.');return
    with threadpool_limits(limits=a.threads):
        if a.self_test:return selftest(a)
        hpath=Path(a.reference_21a or ROOT/'4_latent_21a_calculated_ftir_descriptor_learnability.py');h=module(hpath,'stage21b_21a');h.imports()
        hp=h.locate('4_latent_19h_overfitting_audit_and_ftir_landscape.py',a.reference_19h);native=h.load_module(hp);m,mp=native.imp(a.reference_19a or ROOT/'4_latent_19a_property_learnability_audit.py','stage21b_19a');b,bp=native.imp(a.reference_19b or ROOT/'4_latent_19b_full_spectrum_conditional_learnability.py','stage21b_19b');g,gp=native.imp(a.reference_19g or ROOT/'4_latent_19g_kernel_latent_space_interpretation.py','stage21b_19g')
        _,raw,cache=m.load(a,ROOT);ids=[h.idstr(i) for i in raw['ids']];blocks=m.blocks(raw);y=np.asarray(raw['y'],float);grid=np.asarray(raw['grid'],float);source=raw['source'];counts=np.bincount(np.asarray(raw['inv'],int),minlength=len(ids));P,gg,good,c,audit=load_raw(a,h,ids,counts,source.get('graphs_sha256'))
        ds=Path(a.dataset or Path(source['Bath_root'])/'data'/'bath1709'/'Dataset.csv');
        if source.get('Dataset_sha256') and sha(ds)!=source['Dataset_sha256']:raise ValueError('Dataset hash mismatch')
        groups=h.canonical(ds,ids);cols=np.unique(np.r_[m.groups()['N3'],m.groups()['N5']]).astype(int);X={'RDKit':np.asarray(blocks['RDKit'],float),'Polymer':np.asarray(blocks['Polymer'],float),'Chain':np.asarray(blocks['Chain'][:,cols],float)}
        if len(cols)!=194:raise ValueError('Unexpected N3+N5 definition')
        avail=(groups!='')&np.isfinite(y)
        for s in SPACES:avail&=np.isfinite(X[s]).any(1)
        keep=good&avail;ix=np.flatnonzero(keep);audit.update(final_items=len(ix),final_spectra=int(c[keep].sum()),independent_canonical_groups=int(len(np.unique(groups[keep]))),retained_item_ids=np.asarray(ids)[keep],retained_spectrum_counts=c[keep],additional_excluded_items=np.asarray(ids)[good&~avail],final_graph_ids=[gid for gid,item in audit['graph_item_pairs'] if item in set(np.asarray(ids)[keep])]);print(f'Final cohort: {len(ix)}/{len(ids)} Items; {audit["final_spectra"]}/{sum(c)} spectra; {audit["independent_canonical_groups"]} canonical groups',flush=True)
        if a.check_inputs or len(ix)<max(20,a.outer_folds*3) or audit['independent_canonical_groups']<a.outer_folds:
            write_json(dst/(STEM+'_input_audit.json'),audit)
            if not a.check_inputs:raise ValueError('Insufficient complete structures; see input audit')
            return
        X={s:v[ix] for s,v in X.items()};F=blocks['FTIR'][ix];fac=factors({w:v[ix] for w,v in P.items()},gg);FG,patterns=chemistry(groups[ix])
        def kb(s,tr,te):return standalone_kernel(X[s],tr,te)
        def base(tr,te):
            pairs,windows,CR,CM,meta=native.build(m,b,g,blocks,grid,ix[tr],ix[te]);full=pairs['FTIR B'];s=meta['chain_to_ftir_scale']*CHAIN_WEIGHT;mask=scale(CM,s);chain=scale(CR,s);assert all(np.allclose(v,z,atol=1e-7,rtol=1e-8) for v,z in zip(plus(full,mask,chain),pairs['Model B'])), 'Historical Model B kernel mismatch';drops={w:plus(full,windows[w]['Model B'],scale(pairs['Model B'],-1)) for w in WINDOWS};return full,mask,chain,drops,normalize(CR,len(tr))
        r=run(X,F,grid,fac,y[ix],groups[ix],FG,a,base,kb)
        report={'experiment':STEM,'revision':'v1.0','parameters':vars(a),'source_hashes':{'21a':sha(hpath),'19h':sha(hp),'19a':sha(mp),'19b':sha(bp),'19g':sha(gp),'Dataset':sha(ds)},'representation_source':source,'representation_cache':cache,'cohort':audit,'canonical_groups':groups[ix],'CO2_log10_Barrer':y[ix],'FG_SMARTS':patterns,'FG_counts':FG,'chain_columns':cols,'spectral_factors':{w:{'grid':gg[w],'integrated_area':fac[w]['I'],'unit_area_shape':fac[w]['S'],'quadrature_weights':fac[w]['weights']} for w in WINDOWS},'results':r,'limitations':['Raw positive ALS-corrected absorption profiles are linearly sampled at a fixed grid; no resolution enhancement. Assumes positive-up absorbance unless explicitly changed. Low area threshold is operational, not proof of signal quality. Whole Item excluded for any invalid mapped spectrum; common cohort differs from 19h/19i.','Intensity is log integrated positive absorption for recovery; raw area for reconstructing profiles. Shape is full unit-area profile; recovery R2 is pooled quadrature-weighted error; historical recovery is mean per-wavenumber R2 on historical processed FTIR, not directly comparable.','Property arms remove only historical numeric window; all historical FTIR masks and Chain nuisance masks retained. Fixed Chain kernel and regularization from full Model B. Raw full profile replaces removed historical band with a different preprocessing/linear kernel; its trace matches removed band. Intensity-only fixes shape to training mean; shape-only fixes intensity to training mean. Primary replacement uses the same raw-full multiplier; separately report trace-matched sensitivity. Not exact historical factorization.','Recovered Chain replacement uses inner group-cross-fitted training and outer test predictions without CO2 labels; projection clips log area to outer-training range and shape to nonnegative unit area. These are functions of Chain, not new experimental information.','FG matched pairs share exact counts of listed overlapping SMARTS in repeat units and differ in canonical structure; pair distances evaluated in same held-out fold with training-only scaling; Spearman descriptive, dependent pairs; fewer than ten pairs returns null. No claim of bond-specific origin or causal mediation.','Five canonical-group splits are internal tests, not family or external validation. Nominal group bootstrap conditional on OOF; no multiple-test correction. Historical mismatch is retested qualitatively on common cohort, not exact original split parity.'], 'elapsed_seconds':time.time()-t}
        write_json(dst/(STEM+'.json'),report);draw(r,audit,dst/(STEM+'.png'),a.dpi);print(f'PNG + JSON saved to {dst}',flush=True)

if __name__=='__main__':main()
