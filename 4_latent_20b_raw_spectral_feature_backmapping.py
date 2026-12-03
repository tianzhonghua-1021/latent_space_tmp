#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Restarted 20b: native-grid spectral feature recovery, no CO2 regression.
Requires 19i/19h/19a/19b/19g loaders and restarted 20a JSON.
Run beside the existing project scripts. --self-test does not need project data.
"""
import os,sys,argparse,json,hashlib,importlib.util,warnings,time,tempfile
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
STEM='4_latent_20b_raw_spectral_feature_backmapping'
PRIMARY='local_strict'
ARMS=('local_strict','local_moderate','local_relaxed','als_strict','als_moderate','als_relaxed')
WINDOWS=('860-920','1120-1200','1740-1800','2200-2280','2800-3000','3200-3400')
FEATURES=('area','signed_area','centroid','rms_width','skewness','quantile_width_10_90','effective_width','spectral_entropy','peak_count','peak_position','peak_height','prominence','fwhm_isolated','fwhm_apparent','asymmetry')
DISPLAY=('area','centroid','rms_width','quantile_width_10_90','effective_width','peak_position','fwhm_isolated','fwhm_apparent','spectral_entropy')
LABEL={'area':'Area','signed_area':'Signed area','centroid':'Centroid','rms_width':'RMS width','skewness':'Skewness','quantile_width_10_90':'Q10–90','effective_width':'Eff. width','spectral_entropy':'Entropy','peak_count':'Peak count','peak_position':'Position','peak_height':'Height','prominence':'Prominence','fwhm_isolated':'Iso. FWHM','fwhm_apparent':'App. FWHM','asymmetry':'Asymmetry'}
FOCUS='1740-1800'; CAND=('area','centroid','effective_width','rms_width','quantile_width_10_90','fwhm_isolated','fwhm_apparent')

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def imp(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def parse():
    pre=argparse.ArgumentParser(add_help=False);pre.add_argument('--threads',type=int,default=4);pre.add_argument('--self-test',action='store_true');pre.add_argument('--reference-19i');z,_=pre.parse_known_args()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(z.threads)
    if z.self_test:
        p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=50);h=None;hp=None
    else:
        hp=Path(z.reference_19i or ROOT/'4_latent_19i_chain_recoverable_residual_audit.py');h=imp(hp,'stage20b_native19i');p=h.parser();p.add_argument('--reference-19i');p.add_argument('--reference-20a-json');p.add_argument('--reference-19i-json');p.add_argument('--dataset')
    p.description=__doc__;p.add_argument('--dpi',type=int,default=600);p.add_argument('--min-items',type=int,default=25);p.add_argument('--min-train',type=int,default=15);p.add_argument('--alpha',type=float,default=.1);p.add_argument('--alpha-sensitivity',type=float,default=1.)
    a=p.parse_args()
    if min(a.threads,a.bootstrap,a.dpi,a.min_items,a.min_train)<1 or min(a.alpha,a.alpha_sensitivity)<=0:p.error('Invalid parameters')
    if h and (a.bundle or a.skip_reference_check or a.allow_generated_splits or a.allow_other_cohort or a.preprocess!='raw' or 'canonical' in a.protocols):p.error('Exact 19h cohort and split protocols required')
    return a,h,hp

def imports():
    global np,pd,cdist,solve,plt,tqdm,threadpool_limits
    import numpy as np
    import pandas as pd
    from scipy.spatial.distance import cdist
    from scipy.linalg import solve
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from threadpoolctl import threadpool_limits

def prep(X,tr,te):
    # Fit all numeric transformations on target-observed training rows only.
    x=np.asarray(X[tr],float).copy();z=np.asarray(X[te],float).copy();x[~np.isfinite(x)]=np.nan;z[~np.isfinite(z)]=np.nan
    keep=np.isfinite(x).any(0);x=x[:,keep];z=z[:,keep];M=(~np.isfinite(x)).astype(float);N=(~np.isfinite(z)).astype(float)
    if x.shape[1]:
        med=np.nanmedian(x,0);x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med);mu=x.mean(0);sd=x.std(0);k=sd>1e-10;x=np.clip((x[:,k]-mu[k])/sd[k],-50,50);z=np.clip((z[:,k]-mu[k])/sd[k],-50,50)
    return x,z,M,N

def normalized(K,Q):
    # Train-centered Gram, normalized to mean training diagonal=1.
    m=K.mean(0);g=K.mean();K=K-m[None,:]-m[:,None]+g;Q=Q-Q.mean(1,keepdims=True)-m[None,:]+g;t=np.trace(K)/len(K)
    if t<=1e-12:return np.zeros_like(K),np.zeros_like(Q)
    return K/t,Q/t

def kernels(X,tr,te):
    x,z,M,N=prep(X,tr,te);L=normalized(x@x.T,z@x.T);mask=normalized(M@M.T,N@M.T)
    D=cdist(x,x,'sqeuclidean');E=cdist(z,x,'sqeuclidean');v=D[np.triu_indices(len(x),1)];v=v[v>1e-12]
    R=normalized(np.exp(-D/np.median(v)),np.exp(-E/np.median(v))) if len(v) else (np.zeros_like(D),np.zeros_like(E))
    return {'Linear':L,'RBF':R,'mask':mask}

def add(*p):return tuple(sum(q[i] for q in p) for i in (0,1))
def predict(p,Y,alpha):
    K,Q=p;u=Y.mean(0);b=solve((K+K.T)*.5+alpha*np.eye(len(K)),Y-u,assume_a='pos',check_finite=False);return u+Q@b

def score(y,p):
    y=np.asarray(y);p=np.asarray(p);v=np.sum((y-y.mean())**2);return float(1-np.mean(np.sum((p-y)**2,axis=1))/v) if v>1e-14 else None

def paired(y,p,q,inds):
    # p is reference; q is candidate. Pair by Item and average squared errors across seeds.
    v=np.sum((y-y.mean())**2)
    if v<=1e-14:return {'delta_r2':None,'ci95':[None,None]}
    diff=np.mean((p-y)**2-(q-y)**2,axis=0);b=y[inds];den=np.sum((b-b.mean(1,keepdims=True))**2,axis=1);ok=den>1e-14;vals=diff[inds[ok]].sum(1)/den[ok]
    return {'delta_r2':float(diff.sum()/v),'ci95':np.quantile(vals,[.025,.975]).tolist() if len(vals) else [None,None]}


def native_targets(j,ids):
    if j['revision']!='raw-native-v2' or tuple(j['feature_order'])!=FEATURES or tuple(j['window_order'])!=WINDOWS:raise ValueError('Expected restarted 20a raw-native-v2 schema')
    old=list(map(str,j['cohort']['item_ids']));ids=list(map(str,ids))
    if len(set(old))!=len(old) or set(old)!=set(ids):raise ValueError('20a Item mismatch')
    if j['cohort']['n_primary_spectra']!=854 or j['source']['read_errors'] or j['source']['missing_primary_items']:raise ValueError('Incomplete raw spectra audit')
    order=[old.index(i) for i in ids];T={};counts={}
    for arm in ARMS:
        r=j['arms'][arm];v=np.asarray(r['item_mean'],float);c=np.asarray(r['valid_count'],int)
        if v.shape!=(len(ids),6,15) or c.shape!=v.shape or not np.array_equal(np.isfinite(v),c>0):raise ValueError('Invalid feature/count matrix: '+arm)
        T[arm]=v[order];counts[arm]=c[order]
    return T,counts

def validate_reference(d,j,a):
    if j['experiment']!='4_latent_19h_overfitting_audit_and_ftir_landscape' or j['cohort']['Item']!=d['item_ids'].tolist():raise ValueError('19h cohort mismatch')
    for k in ('Dataset_sha256','graphs_sha256','manifest_sha256'):
        if j['source'][k]!=d['native_source'][k]:raise ValueError('19h source changed: '+k)
    for k in ('19a','19b','19g'):
        if j['reference_scripts'][k]['sha256']!=d['native_hashes'][k]:raise ValueError('19h script changed: '+k)
    if j['reference_18c_17e']['sha256']!=d['native_cache']['sha256']:raise ValueError('19h chain cache changed')
    for k in ('seeds','fresh_seeds','outer_folds','preprocess','polymer_dim'):
        if j['parameters'][k]!=getattr(a,k):raise ValueError('19h setting changed: '+k)
    for p in a.protocols:
        old={(int(z['seed']),int(z['fold'])):z for z in j['fold_metrics'][p.capitalize()]}
        for seed,folds in d['native_sets'][p]:
            for fi,(tr,te) in enumerate(folds):
                r=old[int(seed),fi]
                if sorted(r['train_items'])!=sorted(d['item_ids'][tr]) or sorted(r['test_items'])!=sorted(d['item_ids'][te]):raise ValueError('19h fold mismatch '+p)

def chemistry(path,ids):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    # Explicit candidate motifs; repeat-unit counts do not include all cross-boundary bonds.
    smarts={'carbonyl':'[CX3]=[OX1]','ester':'[CX3](=[OX1])[OX2][#6]','ether':'[#6;!$(C=O)][OX2][#6;!$(C=O)]','amide':'[CX3](=[OX1])[#7]','imide':'[#7]([CX3](=[OX1]))[CX3](=[OX1])','carbonate':'[OX2][CX3](=[OX1])[OX2]','OH':'[OX2H1][#6;!$(C=O)]','NH':'[N;H1,H2]','CF':'[#6]-[F]','nitrile':'[CX2]#[NX1]','sulfone':'[SX4](=[OX1])(=[OX1])','aromatic':'[a]','siloxane':'[Si]-[OX2]-[Si]'}
    pats=[Chem.MolFromSmarts(s) for s in smarts.values()];gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    df=pd.read_csv(path,dtype={'Item':str});df['Item']=df.Item.str.strip();df=df.set_index('Item',verify_integrity=True)
    FG=[];FP=[];valid=[]
    for i in ids:
        s=df.loc[i,'SMILES'];m=Chem.MolFromSmiles(str(s)) if pd.notna(s) else None;valid.append(m is not None)
        if m is None:FG.append([np.nan]*(2*len(pats)+9));FP.append(np.full(2048,np.nan));continue
        atoms=[z.GetAtomicNum() for z in m.GetAtoms()];heavy=max(1,sum(z>1 for z in atoms));c=np.array([len(m.GetSubstructMatches(p)) for p in pats]);FG.append(np.r_[c,c/heavy,heavy,[atoms.count(z) for z in (6,7,8,9,14,15,16,17)]]);FP.append(gen.GetFingerprintAsNumPy(m))
    return np.asarray(FG,float),np.asarray(FP,float),np.asarray(valid,bool),smarts

def fp_kernel(X,tr,te):
    x=X[tr];z=X[te];D=x@x.T;E=z@x.T
    return normalized(D/np.maximum(x.sum(1)[:,None]+x.sum(1)[None,:]-D,1e-12),E/np.maximum(z.sum(1)[:,None]+x.sum(1)[None,:]-E,1e-12))

def native_chain_pair(native,X,tr,te):
    h,m,b,g=native;A,Z,_,_,ix=m.prep(X['Chain'],tr,te);sel=np.r_[m.groups()['N3'],m.groups()['N5']];keep=np.isin(ix,sel);A,Z=A[:,keep],Z[:,keep]
    D=cdist(A,A,'sqeuclidean');E=cdist(Z,A,'sqeuclidean');v=D[np.triu_indices(len(A),1)];v=v[v>1e-12];gamma=1/np.median(v) if len(v) else 0.
    R=g.rbf(D,E,gamma);L=b.gram(A,Z);return b.scale(R,np.trace(L[0])/max(np.trace(R[0]),1e-12))

def evaluate(data,Y,raw,subset,sets,a,mode='full',native=None,X=None):
    # All output columns share EXACT target-observed rows. No target imputation.
    ids=np.flatnonzero(subset);n=len(ids);k=Y.shape[1];r={'n':n,'item_indices':ids.tolist()}
    if n<a.min_items:return {**r,'status':'insufficient Items'}
    for _,folds in sets:
        for tr,te in folds:
            if subset[te].any() and subset[tr].sum()<a.min_train:return {**r,'status':'insufficient train Items'}
    O={};R=None if raw is None else np.full((len(sets),n,raw.shape[1]),np.nan);idx=np.full(len(subset),-1,int);idx[ids]=np.arange(n)
    for si,(_,folds) in enumerate(sets):
        seen=np.zeros(n,int)
        for tr,te in folds:
            tr=np.asarray(tr,int);te=np.asarray(te,int);tr=tr[subset[tr]];te=te[subset[te]]
            if not len(te):continue
            if np.intersect1d(tr,te).size:raise ValueError('Split leakage')
            ix=idx[te];seen[ix]+=1;yt=Y[tr]
            keys=list(data) if mode=='full' else ['Chain'] if mode=='sensitivity' else ['Chain','RDKit','FG','Morgan']
            ks={z:kernels(data[z],tr,te) for z in keys if z!='Morgan'}
            P={z+'/'+typ:pair for z,kv in ks.items() for typ,pair in kv.items() if typ!='mask'}
            P['Chain mask']=ks['Chain']['mask']
            if mode=='chem':
                fp=fp_kernel(data['Morgan'],tr,te);chem=add(ks['RDKit']['RBF'],ks['FG']['RBF'],fp);base=add(chem,ks['Chain']['mask']);P={'Chain/RBF':ks['Chain']['RBF'],'Morgan/Tanimoto':fp,'Strong2D+mask':base,'Strong2D+mask+Chain':add(base,ks['Chain']['RBF']),'Strong2D+mask+capacity':add(base,ks['RDKit']['RBF'])}
            for name,pair in P.items():
                O.setdefault(name,np.full((len(sets),n,k),np.nan))[si,ix]=predict(pair,yt,a.alpha)
                if name in ('Chain/RBF','Strong2D+mask','Strong2D+mask+Chain'):
                    O.setdefault(name+' alpha1',np.full((len(sets),n,k),np.nan))[si,ix]=predict(pair,yt,a.alpha_sensitivity)
            O.setdefault('Fold mean',np.full((len(sets),n,k),np.nan))[si,ix]=yt.mean(0)
            if R is not None:R[si,ix]=predict(ks['Chain']['RBF'],raw[tr],a.alpha)
        if not np.all(seen==1):raise ValueError('OOF coverage mismatch')
    if not all(np.isfinite(p).all() for p in O.values()) or (R is not None and not np.isfinite(R).all()):raise ValueError('Nonfinite OOF')
    rng=np.random.default_rng(20261130);boot=rng.integers(0,n,size=(a.bootstrap,n));cols=[]
    for j in range(k):
        y=Y[ids,j];p=O['Chain/RBF'][:,:,j];base=O['Fold mean'][:,:,j];met={z:score(y,v[:,:,j]) for z,v in O.items()};ci=paired(y,base,p,boot)
        row={'r2':met,'chain_gain_vs_fold_mean':ci,'chain_rmse':float(np.sqrt(np.mean((p-y)**2))),'chain_r2_seed':[score(y,v[None,:]) for v in p]}
        if mode=='chem':
            row['conditional']={z:paired(y,O[ref][:,:,j],O[new][:,:,j],boot) for z,ref,new in [('vs_2D_mask','Strong2D+mask','Strong2D+mask+Chain'),('vs_capacity','Strong2D+mask+capacity','Strong2D+mask+Chain'),('alpha_sensitivity','Strong2D+mask alpha1','Strong2D+mask+Chain alpha1')]}
        cols.append(row)
    rr=None
    if R is not None:
        v=[score(raw[ids,i],R[:,:,i]) for i in range(raw.shape[1])];ok=[z for z in v if z is not None];rr={'mean_wavenumber_r2':float(np.mean(ok)) if ok else None,'per_wavenumber_r2':v}
    return {**r,'status':'ok','columns':cols,'matched_grid_intensity':rr}

def batch(data,T,sets,grid,F,valid,a,mode):
    # Group tasks with the same window and observed subset to reuse train kernels.
    groups=defaultdict(list)
    for w,f,arm,vs,Y in T:
        mask=valid&np.isfinite(Y).all(1)
        if F is not None:
            lo,hi=map(int,w.split('-'));raw=F[:,(grid>=lo)&(grid<=hi)];mask &= np.isfinite(raw).all(1)
        groups[(w,mask.tobytes())].append((f,arm,vs,Y,mask))
    out={}
    for (w,_),tasks in tqdm(groups.items(),desc=mode+' matched cohorts',unit='cohort',leave=False):
        raw=None
        if F is not None:
            lo,hi=map(int,w.split('-'));raw=F[:,(grid>=lo)&(grid<=hi)]
            if raw.shape[1]==0:raise ValueError('No historical intensity grid points in '+w)
        r=evaluate(data,np.column_stack([z[3] for z in tasks]),raw,tasks[0][4],sets,a,mode);i=0
        for f,arm,vs,Y,mask in tasks:
            q={k:v for k,v in r.items() if k!='columns'}
            if r['status']=='ok':q['arms']={name:r['columns'][i+j] for j,name in enumerate(vs)}
            i+=len(vs);out[w+'/'+f+'/'+arm]=q
    return out

def run(data,T,sets,grid,F,valid,a):
    output={};n=len(valid);allrows=np.ones(n,bool)
    primary=[(w,f,PRIMARY,[PRIMARY],T[PRIMARY][:,i,j,None]) for i,w in enumerate(WINDOWS) for j,f in enumerate(FEATURES)]
    # Pairwise intersections preserve primary coverage; sensitivity never compared across different cohorts.
    sens=[(w,f,arm,[PRIMARY,arm],np.column_stack([T[PRIMARY][:,i,j],T[arm][:,i,j]])) for i,w in enumerate(WINDOWS) for j,f in enumerate(FEATURES) for arm in ARMS[1:]]
    for protocol,sp in sets.items():
        print('Protocol:',protocol,flush=True)
        output[protocol]={'primary':batch({k:v for k,v in data.items() if k not in ('FG','Morgan')},primary,sp,grid,F,allrows,a,'full'),
                          'sensitivity':batch(data,sens,sp,grid,None,allrows,a,'sensitivity'),
                          'chemistry':batch(data,primary,sp,grid,None,valid,a,'chem')}
    return output

def draw(output,ref,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
    fig,axs=plt.subplots(2,3,figsize=(17,9.5),layout='constrained');ax=axs.ravel();pr='fresh' if 'fresh' in output else next(iter(output));q=output[pr];colors=['#4779a9','#29877e','#c57d57'];fs=DISPLAY
    def get(w,f,block='primary',model='Chain/RBF',arm=PRIMARY,as_arm=None,protocol=pr):
        r=output[protocol][block][w+'/'+f+'/'+arm]
        if r['status']!='ok':return np.nan
        v=r['arms'][as_arm or arm]['r2'].get(model);return np.nan if v is None else v
    def heat(aa,A,rows,cols,title,vmin,vmax,cmap):
        A=np.asarray(A,float);im=aa.imshow(np.ma.masked_invalid(A),aspect='auto',vmin=vmin,vmax=vmax,cmap=cmap);aa.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows,title=title);plt.setp(aa.get_xticklabels(),rotation=42,ha='right');
        for i,j in np.ndindex(A.shape):
            v=A[i,j];aa.text(j,i,'–' if not np.isfinite(v) else f'{v:.0f}' if cmap=='Blues' else f'{v:.2f}',ha='center',va='center',fontsize=7.5,color='white' if np.isfinite(v) and (v>80 if cmap=='Blues' else abs(v)>.65) else '#222')
        fig.colorbar(im,ax=aa,shrink=.75)
    labs=[LABEL[f] for f in fs]
    heat(ax[0],[[q['primary'][w+'/'+f+'/'+PRIMARY]['n'] for f in fs] for w in WINDOWS],WINDOWS,labs,'a | Observed Items',0,129,'Blues')
    heat(ax[1],[[get(w,f) for f in fs] for w in WINDOWS],WINDOWS,labs,'b | Chain RBF recovery R²',-1,1,'RdBu_r')
    models=['RDKit/RBF','Polymer/RBF','Chain/Linear','Chain/RBF','N3/RBF','N5/RBF','Geometry/RBF','Torsion/RBF','Contacts/RBF','Topology/RBF'];models=[m for m in models if any(np.isfinite(get(FOCUS,f,model=m)) for f in fs)] or ['Chain/RBF']
    heat(ax[2],[[get(FOCUS,f,model=m) for f in fs] for m in models],models,labs,'c | Carbonyl-window structure views',-1,1,'RdBu_r')
    aa=ax[3];xs=np.arange(len(CAND));bw=.25
    for i,w in enumerate(('1120-1200','1740-1800','3200-3400')):
        vv=[];rv=[]
        for f in CAND:
            t=q['primary'][w+'/'+f+'/'+PRIMARY];vv.append(get(w,f));rr=t.get('matched_grid_intensity');rv.append(rr['mean_wavenumber_r2'] if rr and rr['mean_wavenumber_r2'] is not None else np.nan)
        aa.bar(xs+(i-1)*bw,vv,bw,color=colors[i],label=w);aa.scatter(xs+(i-1)*bw,rv,marker='D',s=19,facecolors='white',edgecolors=colors[i],zorder=4)
    aa.axhline(0,color='.5',lw=.8);aa.set(xticks=xs,xticklabels=[LABEL[f] for f in CAND],title='d | Feature vs grid intensity (same Items)',ylabel='Recovery R²');plt.setp(aa.get_xticklabels(),rotation=35,ha='right');aa.legend(fontsize=8,title='Diamonds: grid R²',title_fontsize=8);aa.grid(axis='y',alpha=.15)
    # Differences of paired-cohort recovery scores, not differences across changing samples.
    arms=ARMS[1:];A=[]
    for f in CAND:
        vals=[]
        for arm in arms:
            x=get(FOCUS,f,'sensitivity',arm=arm);y=get(FOCUS,f,'sensitivity',arm=arm,as_arm=PRIMARY);vals.append(x-y)
        A.append(vals)
    heat(ax[4],A,[LABEL[f] for f in CAND],['Local M','Local R','ALS S','ALS M','ALS R'],'e | Carbonyl extraction sensitivity ΔR²',-.7,.7,'RdBu_r')
    aa=ax[5];fs2=['effective_width','centroid','fwhm_isolated','fwhm_apparent'];entries=[(w,f) for w in ('1120-1200','1740-1800','3200-3400') for f in fs2]
    for i,protocol in enumerate(output):
        first=True
        for y,(w,f) in enumerate(entries):
            r=output[protocol]['chemistry'][w+'/'+f+'/'+PRIMARY]
            if r['status']!='ok':continue
            d=r['arms'][PRIMARY]['conditional']['vs_2D_mask'];v=d['delta_r2'];ci=d['ci95']
            if v is None or ci[0] is None:continue
            yy=y+(i-(len(output)-1)/2)*.20;aa.hlines(yy,ci[0],ci[1],color=colors[i%3],lw=1.2);aa.scatter(v,yy,s=15,color=colors[i%3],label=protocol if first else None);first=False
    aa.axvline(0,color='.5',ls='--');aa.set(yticks=range(len(entries)),yticklabels=[w+' '+LABEL[f] for w,f in entries],title='f | Gain beyond strong 2D + mask',xlabel='Δ recovery R² (nominal 95% CI)');aa.invert_yaxis();aa.grid(axis='x',alpha=.15)
    if aa.get_legend_handles_labels()[0]:aa.legend(fontsize=8)
    fig.suptitle('4_latent_20b | Native-grid spectral feature backmapping\nStrict / local primary · '+pr+' · matched grid benchmark · no CO₂ prediction',fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi,facecolor='white');plt.close(fig)

def selftest(a):
    from sklearn.model_selection import KFold
    rng=np.random.default_rng(44);n=48;c=rng.normal(size=(n,5));chem=rng.normal(size=(n,4));data={'Chain':c,'RDKit':chem,'Polymer':chem,'FG':chem,'Morgan':(rng.random((n,32))>.8).astype(float),'N3':c[:,:3]};y=2*c[:,0]+rng.normal(size=n)*.05;T={arm:np.broadcast_to(y[:,None,None],(n,6,15)).copy()+i*.03 for i,arm in enumerate(ARMS)};T[PRIMARY][:3,:,:]=np.nan;T['als_strict'][3:5,:,:]=np.nan
    grid=np.concatenate([np.linspace(*map(int,w.split('-')),4) for w in WINDOWS]);F=rng.normal(size=(n,len(grid)));sets={'fresh':[(1,list(KFold(4,shuffle=True,random_state=1).split(y)))]};out=run(data,T,sets,grid,F,np.ones(n,bool),a);r=out['fresh']['primary'][FOCUS+'/area/'+PRIMARY];assert r['n']==45 and r['arms'][PRIMARY]['r2']['Chain/Linear']>.9;assert out['fresh']['sensitivity'][FOCUS+'/area/als_strict']['n']==43
    with tempfile.TemporaryDirectory() as td:draw(out,{},a,Path(td)/'test.png');json.dumps(out,allow_nan=False)
    print('SELF-TEST PASSED (synthetic only)',flush=True)

def main():
    a,h,hp=parse();imports();start=time.time()
    with threadpool_limits(limits=a.threads):
        if a.self_test:return selftest(a)
        # Existing 19i loads structure representations and split membership; no property model is fitted.
        requested_dpi=a.dpi;h.args=a;d,masks=h.load_native();a.dpi=requested_dpi;native=h.NATIVE;_,m,b,g=native
        ref=Path(a.reference_19h_json or ROOT/'4_latent_19h_outputs'/'4_latent_19h_overfitting_audit_and_ftir_landscape.json');r19=load_json(ref);validate_reference(d,r19,a)
        src=Path(a.reference_20a_json or ROOT/'4_latent_20a_outputs'/'4_latent_20a_raw_ftir_feature_extraction_audit.json');j=load_json(src)
        if j['source']['reference_sha256']!=digest(ref) or j['source']['graphs_sha256']!=r19['source']['graphs_sha256']:raise ValueError('20a reference/mapping differs from 19h')
        ids=d['item_ids'].tolist();T,counts=native_targets(j,ids);X=d['native_blocks'];data={'RDKit':np.asarray(X['RDKit'],float),'Polymer':np.asarray(X['Polymer'],float),'Chain':np.asarray(X['Chain'][:,masks['N3+N5']],float)};groupmeta={'Chain':np.flatnonzero(masks['N3+N5']).tolist()};groups={str(k).lower():v for k,v in m.groups().items()}
        for key in ('N3','N5','Geometry','Torsion','Contacts','Topology'):
            if key.lower() not in groups:warnings.warn(key+' not returned by 19a; skipped');continue
            v=np.asarray(groups[key.lower()]);ix=np.flatnonzero(v) if v.dtype==bool else v.astype(int).ravel();ix=np.intersect1d(ix,np.flatnonzero(masks['N3+N5']))
            if len(ix):data[key]=X['Chain'][:,ix];groupmeta[key]=ix.tolist()
        ds=Path(a.dataset or Path(d['native_source']['Bath_root'])/'data'/'bath1709'/'Dataset.csv')
        if digest(ds)!=d['native_source']['Dataset_sha256']:raise ValueError('Dataset hash differs from 19h')
        data['FG'],data['Morgan'],valid,smarts=chemistry(ds,ids)
        print(f'Native target cohort: {len(ids)} Items; chemistry valid: {valid.sum()}; models: {list(data)}',flush=True)
        sp={p:d['native_sets'][p] for p in a.protocols};out=run(data,T,sp,d['wavenumbers'],d['ftir'],valid,a)
        # Reproduce historical 19h Chain raw-intensity score without any CO2 regression.
        grid=d['wavenumbers'];F=d['ftir'];historical=d['native_sets']['historical'];oof=np.full((len(historical),len(ids),len(grid)),np.nan)
        for si,(_,folds) in enumerate(tqdm(historical,desc='19h intensity parity')):
            for tr,te in folds:
                pair=native_chain_pair(native,X,tr,te);Y=F[tr].copy();med=np.nanmedian(np.where(np.isfinite(Y),Y,np.nan),axis=0);Y=np.where(np.isfinite(Y),Y,np.where(np.isfinite(med),med,0));oof[si,te]=g.translate(pair,Y,alpha=.1)
        if not np.isfinite(oof).all():raise ValueError('Incomplete historical grid OOF')
        rr=np.asarray(g.spectral_r2(F,oof),float);old=np.asarray(r19['spectral_recovery']['Chain RBF']['R2_wavenumber'],float);common=np.isfinite(rr)&np.isfinite(old)
        if not common.any() or not np.array_equal(np.isfinite(rr),np.isfinite(old)):raise ValueError('19h recovery score availability mismatch')
        error=float(np.max(np.abs(rr[common]-old[common])));parity={'max_abs_r2_difference':error,'pass':error<=1e-6,'stored_window_R2':r19['spectral_recovery']['Chain RBF']['window_R2']}
        if not parity['pass']:warnings.warn('19h exact raw-intensity parity did not pass; matched-cohort new kernel comparison still valid, historical comparison descriptive only')
    # Optional stored 19i property substitution reference; no refitting or property target use.
    p19i=Path(a.reference_19i_json or ROOT/'4_latent_19i_outputs'/'4_latent_19i_chain_recoverable_residual_audit.json');sub=None
    if p19i.is_file():
        v=load_json(p19i)
        if v.get('cohort',{}).get('item_ids')==ids:
            sub={p:{w:val.get('conditional_gain_change') for w,val in q.get('window_audit',{}).items()} for p,q in v['protocols'].items()}
    report={'experiment':STEM,'revision':'native-v2-backmapping','parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'reference_hashes':{'20a_json':digest(src),'19h_json':digest(ref),'19i_script':digest(hp),'Dataset':digest(ds),'native_scripts':d['native_hashes']},'cohort':{'item_ids':ids,'valid_chemistry':valid.tolist()},'windows':WINDOWS,'features':FEATURES,'primary_arm':PRIMARY,'focus_window':FOCUS,'focus_features':CAND,'arms':ARMS,'chain_groups':groupmeta,'chemical_SMARTS':smarts,'coverage':{arm:(counts[arm]>0).sum(0).tolist() for arm in ARMS},'historical_19h_reference':parity,'stored_19i_property_substitution':sub,'protocols':out,'elapsed_seconds':time.time()-start,'notes':['All regression targets are observed Item mean spectral descriptors from native-grid 20a. No CO2 regression, property-dependent tuning or target imputation. CO2 selects inherited cohort only. Primary Local strict; sensitivity paired on intersection of two extraction arms, not whole-cohort score differences.','Primary and chemistry analyses use different observed cohorts if SMILES invalid. Strong2D contrasts compared only inside chemistry cohort. Morgan radius 2 2048-bit Tanimoto; FG counts and relative counts use repeat unit proxy. Additive kernels fixed equal trace-normalized components; alpha=.1 default, sensitivity 1.0. Not a causal conformation test.','New comparison uses same train/test rows and same normalized Chain RBF for descriptor and old-grid intensities. Old grid is ONLY a Stage19 benchmark, not used to compute peak descriptors. Historical exact parity separately uses original 19h translator; new recovery is not required to reproduce 19h numeric kernel or preprocessing. Polymer uses full embedding, not old fold PCA24.','All transforms train-only. R2 pooled per seed then averaged; fold mean baseline included. Nominal paired Item bootstrap fixed OOF, no multiple-testing correction. Nonpositive/constant targets cannot support learnability; report null if variance zero. Sensitivity uses Chain-only regressions and same sample subsets.','Native spectral descriptors may reflect overlapping modes, baseline, intensity scaling and sampling. Matched R2 of distinct targets does not measure information content. Stored 19i substitution gains descriptive only, not matched feature subsets.']}
    dest=Path(a.out_dir or ROOT/'4_latent_20b_outputs');dest.mkdir(parents=True,exist_ok=True);png=dest/(STEM+'.png');js=dest/(STEM+'.json');draw(out,parity,a,png);payload=json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
    if len(payload)+png.stat().st_size>10_000_000:raise ValueError('Output exceeds 10 MB; reduce JSON detail before scientific use')
    js.write_bytes(payload);print(f'PNG: {png}\nJSON: {js}\n19h intensity parity: {parity}',flush=True)
if __name__=='__main__':main()
