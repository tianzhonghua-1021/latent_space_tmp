#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""17b: geometry/flexibility descriptors from 17a cached conformers.
Requires 16a and its existing data helpers in the project directory. No new
simulation, package or encoder training. All primary scores on all 129 Items,
using original outer folds. Missing geometry -> corresponding direct prediction.
Imputation/scaling/selection fit inside training folds only. No target in geometry.
"""
from __future__ import annotations
import argparse, base64, zlib, json, time, sys
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from scipy.spatial.distance import pdist

NAME='4_latent_17b_chain_geometry_flexibility'
STEM='4_latent_17a_oligomer_conformer_generation'
BASE='Historical FTIR ensemble'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
GEOM=('Rg_heavy_A','Rg_mass_A','end_to_end_A','extension_ratio','asphericity','NPR1','NPR2','backbone_Rg_A','backbone_turn_cos','backbone_torsion_cos','backbone_torsion_sin','inter_repeat_contact_fraction_4A')
# No absolute energies across different molecules, no thermodynamic claim.
NAMES=[f'{x}_{stat}' for x in GEOM for stat in ('mean','sd')]+['energy_range_per_repeat','energy_sd_per_repeat','heavy_atom_RMSD_mean']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default='CO2',choices=['CO2'])
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--iterations',type=int,default=400);p.add_argument('--depth',type=int,default=6);p.add_argument('--learning-rate',type=float,default=.05);p.add_argument('--l2',type=float,default=5.)
    p.add_argument('--pair-iterations',type=int,default=200);p.add_argument('--pair-depth',type=int,default=4);p.add_argument('--ridge-alpha',type=float,default=10.);p.add_argument('--low-threshold',type=float,default=-2.)
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--encoder-mode',choices=['off','auto','require'],default='off');p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--batch-size',type=int,default=64)
    for k in ('input-dir','reference-script','reference-14e','reference-14f','reference-16a','reference-17a','reference-16c','manifest','out-dir','checkpoint','embedding-npz','polymer-embeddings'):p.add_argument('--'+k)
    p.add_argument('--lengths',nargs='+',type=int,default=[1,3,5]);p.add_argument('--min-conformers',type=int,default=1);p.add_argument('--models',nargs='+',choices=['Ridge','GP','CatBoost'],default=['Ridge','GP','CatBoost']);p.add_argument('--allow-no-manifest',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if min(a.lengths)<1 or len(set(a.lengths))!=len(a.lengths) or min(a.min_conformers,a.threads,a.bootstrap)<1 or len(set(a.seeds))!=len(a.seeds) or min(a.outer_folds,a.inner_folds)<2:p.error('Invalid arguments')
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=8;a.polymer_dim=6;a.iterations=15;a.pair_iterations=10;a.bootstrap=100
    return a

def decode(r):
    c=r['coordinates'];assert c['encoding']=='base64+zlib+int16-le-C-order'
    x=np.frombuffer(zlib.decompress(base64.b64decode(c['data'],validate=True)),dtype='<i2').reshape(c['shape']).astype(float)*float(c['step_A'])
    assert x.shape==(len(r['conformers']),r['n_atoms'],3) and np.isfinite(x).all();return x

def rg(x,w=None):
    c=x-np.average(x,axis=0,weights=w);return float(np.sqrt(np.average(np.sum(c*c,axis=1),weights=w)))

def torsion(x):
    if len(x)<4:return np.nan,np.nan
    v=np.diff(x,axis=0);a=np.cross(v[:-2],v[1:-1]);b=np.cross(v[1:-1],v[2:]);n=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);ok=n>1e-10
    if not ok.any():return np.nan,np.nan
    c=np.sum(a*b,axis=1)[ok]/n[ok];s=np.sum(np.cross(a,b)*v[1:-1],axis=1)[ok]/(n[ok]*np.linalg.norm(v[1:-1],axis=1)[ok]);return float(c.mean()),float(s.mean())

def rmsd(a,b):
    a=a-a.mean(0);b=b-b.mean(0);u,_,v=np.linalg.svd(a.T@b);u[:,-1]*=np.linalg.det(u@v);return float(np.sqrt(np.mean(np.sum((a@u@v-b)**2,axis=1))))

def one(r,min_conf):
    if r.get('converged',0)<min_conf:return None
    x=decode(r);ix=[i for i,c in enumerate(r['conformers']) if c['converged'] and np.isfinite(c['energy_kcal_mol'])];assert len(ix)==r['converged']
    z=np.asarray(r['atoms']['atomic_number']);heavy=z>1;rep=np.asarray(r['atoms']['repeat_index']);path=np.asarray(r['shortest_backbone_path'],int);ends=r['endpoint_atom_indices']
    from rdkit import Chem
    pt=Chem.GetPeriodicTable();w=np.array([pt.GetAtomicWeight(int(i)) for i in z]);H=np.flatnonzero(heavy);i,j=np.triu_indices(len(H),1);ii,jj=H[i],H[j];cross=rep[ii]!=rep[jj];bond={tuple(sorted(b[:2])) for b in r['bonds']};valid=cross & np.array([tuple(sorted((i,j))) not in bond for i,j in zip(ii,jj)],dtype=bool)
    values=[]
    for t in ix:
        q=x[t];h=q[heavy];c=h-h.mean(0);ev=np.maximum(np.linalg.eigvalsh(c.T@c/len(h)),0);s=ev.sum();asph=1.5*np.sum((ev-s/3)**2)/s**2 if s>1e-12 else 0.
        inertia=s-ev;NPR1=inertia[2]/inertia[0] if inertia[0]>1e-12 else 0.;NPR2=inertia[1]/inertia[0] if inertia[0]>1e-12 else 0.
        bb=q[path];v=np.diff(bb,axis=0);norm=np.linalg.norm(v,axis=1);contour=norm.sum();end=np.linalg.norm(q[ends[0]]-q[ends[1]])
        turn=np.sum(v[:-1]*v[1:],axis=1)/(np.maximum(norm[:-1]*norm[1:],1e-12));tc,ts=torsion(bb)
        contact=np.mean(np.linalg.norm(q[ii[valid]]-q[jj[valid]],axis=1)<4.) if valid.any() else np.nan
        values.append([rg(h),rg(q,w),end,end/contour if contour>1e-12 else np.nan,asph,NPR1,NPR2,rg(bb),turn.mean() if len(turn) else np.nan,tc,ts,contact])
    V=np.asarray(values);feat=[]
    for c in V.T:
        c=c[np.isfinite(c)];feat.extend([float(c.mean()) if len(c) else np.nan,float(c.std(ddof=1)) if len(c)>=3 else np.nan])
    E=np.array([r['conformers'][t]['energy_kcal_mol'] for t in ix]);N=r['N'];feat.extend([np.ptp(E)/N if len(E)>=3 else np.nan,E.std(ddof=1)/N if len(E)>=3 else np.nan,np.mean([rmsd(x[i][heavy],x[j][heavy]) for k,i in enumerate(ix) for j in ix[k+1:]]) if len(ix)>=3 else np.nan]);return np.array(feat,float)

def descriptors(j,ids,a):
    lookup={str(p['Item']):p['structure_id'] for p in j['polymers']};assert len(lookup)==len(j['polymers']);assert set(lookup)==set(ids)
    D={};coverage={};counts={}
    for n in a.lengths:
        tag=f'N{n}';cache={sid:one(s['lengths'][str(n)],a.min_conformers) for sid,s in j['structures'].items()};cnt=np.array([j['structures'][lookup[g]]['lengths'][str(n)]['converged'] if lookup[g] else 0 for g in ids]);mat=np.stack([cache[lookup[g]] if lookup[g] and cache[lookup[g]] is not None else np.full(len(NAMES),np.nan) for g in ids]);ok=np.isfinite(mat).any(1);assert np.array_equal(ok,cnt>=a.min_conformers);D[tag]=mat;counts[tag]=cnt;coverage[tag]={'Items':int(ok.sum()),'unique_structures':len({lookup[g] for g in ids[ok]}),'at_least_three':int((cnt>=3).sum()),'used_items':ids[ok].tolist()}
    if len(D)>1:D['Multi']=np.concatenate(list(D.values()),axis=1);ok=np.isfinite(D['Multi']).any(1);coverage['Multi']={'Items':int(ok.sum()),'complete_all_lengths':int(np.logical_and.reduce([np.isfinite(v).any(1) for k,v in D.items() if k!='Multi']).sum()),'used_items':ids[ok].tolist()}
    return D,coverage,counts

def feature_block(ref,A,B):
    keep=np.isfinite(A).any(0)
    if not keep.any():return np.empty((len(A),0)),np.empty((len(B),0)),np.empty((len(A),0)),np.empty((len(B),0))
    A=A[:,keep];B=B[:,keep];maskA=(~np.isfinite(A)).astype(float);maskB=(~np.isfinite(B)).astype(float)
    u,v=ref.standard(A,B);return u,v,maskA,maskB

def pred(ref,a,m,A,B,y,seed):
    if m=='Ridge':return Ridge(alpha=a.ridge_alpha).fit(A,y).predict(B)
    if m=='GP':return ref.gp(A,B,y)
    if not np.any(np.ptp(A,axis=0)>1e-12):return np.full(len(B),y.mean())
    return ref.cat(a,seed).fit(A,y).predict(B)

def evaluate(ref,d,D,a,tr,te,seed,with_history=False):
    b,rs=ref.features(d,tr,te,a,seed);y=d['y'];p={};masks={}
    # Primary models use full training cohort, fold median filling plus missing flags.
    # Missing-geometry query predictions revert exactly to same-view direct model.
    for v,(A,B) in b.items():
        for m in a.models:p[f'{v}/{m}']=pred(ref,a,m,A,B,y[tr],seed)
        for tag,G in D.items():
            U,V,ma,mb=feature_block(ref,G[tr],G[te]);available=np.isfinite(G[te]).any(1);masks[tag]=available
            for m in a.models:
                base=p[f'{v}/{m}'];key=f'{v}/{m}+{tag}'
                if U.shape[1]:
                    q=pred(ref,a,m,np.c_[A,U,ma],np.c_[B,V,mb],y[tr],seed);mask=pred(ref,a,m,np.c_[A,ma],np.c_[B,mb],y[tr],seed)
                    p[key]=np.where(available,q,base);p[key+'/mask-only']=np.where(available,mask,base)
                else:p[key]=base.copy();p[key+'/mask-only']=base.copy()
    if with_history:
        rt,rv,zt,zv=rs;yr=y[d['inv'][rt]]
        if d['e'] is not None:q=d['e'].predict_cat(a,zt.astype(np.float32),zv.astype(np.float32),yr,seed)
        else:
            from catboost import CatBoostRegressor
            q=CatBoostRegressor(iterations=a.iterations,depth=a.depth,learning_rate=a.learning_rate,l2_leaf_reg=a.l2,thread_count=a.threads,random_seed=seed,verbose=False,allow_writing_files=False).fit(zt,yr).predict(zv)
        h=ref.ordered_pool(q,d['inv'][rv],te);r=Ridge(alpha=a.ridge_alpha).fit(b['FTIR'][0],y[tr]).predict(b['FTIR'][1]);p[BASE]=.5*(h+r)
    return p

def run(ref,d,D,a):
    ids,y=d['ids'],d['y'];P={};records=[];mf={(int(r['seed']),int(r['fold'])):r['test_items'] for r in d['manifest']['outer_folds']} if d['manifest'] else None
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(len(y),int)
        for f,(tr,te) in enumerate(ref.folds(d,seed,a.outer_folds)):
            print(f'[17b] seed {seed} fold {f+1}/{a.outer_folds}',flush=True);assert not np.intersect1d(tr,te).size;seen[te]+=1
            if mf is not None and sorted(map(str,mf.get((seed,f),[])))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            # Selection on inner held-out polymers only. Mask-only controls not eligible.
            loss={};inner_seed=seed*101+17*f+71
            for k,(it,iv) in enumerate(ref.folds(d,inner_seed,a.inner_folds,tr)):
                q=evaluate(ref,d,D,a,it,iv,inner_seed+1093*k)
                for name,v in q.items():
                    if not name.endswith('/mask-only'):loss[name]=loss.get(name,0.)+np.sum((y[iv]-v)**2)
            direct=min((k for k in loss if '+' not in k),key=loss.get);aug=min((k for k in loss if '+' in k),key=loss.get)
            q=evaluate(ref,d,D,a,tr,te,seed+1001*f,True);q['Nested/direct']=q[direct];q['Nested/geometry']=q[aug];q['Nested/matched-direct']=q[aug.split('+')[0]];q['Nested/mask-only']=q[aug+'/mask-only'];q['Historical+geometry']=.5*q[BASE]+.5*q[aug]
            for key,v in q.items():P.setdefault(key,np.full((len(a.seeds),len(y)),np.nan))[si,te]=v
            records.append({'seed':seed,'fold':f,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'selected_direct':direct,'selected_geometry':aug,'inner_SSE':loss,'metrics':{k:ref.metrics(y[te],v) for k,v in q.items()}})
        assert np.all(seen==1) and all(np.isfinite(v[si]).all() for v in P.values());print('[17b]',seed,{k:round(ref.metrics(y,P[k][si])['R2'],4) for k in [BASE,'Nested/direct','Nested/geometry','Historical+geometry']},flush=True)
    return P,records

def boot(y,b,p,n):
    # Paired resampling of polymer Items, maintaining all repeated-seed predictions.
    rng=np.random.default_rng(1702);gain=np.mean((y[None,:]-b)**2-(y[None,:]-p)**2,axis=0);z=[]
    for _ in range(n):
        i=rng.integers(len(y),size=len(y));var=np.var(y[i]);
        if var>1e-12:z.append(gain[i].mean()/var)
    return np.quantile(z,[.025,.975]).tolist() if z else None

def summarize(ref,d,D,P,a):
    y=d['y'];out={};b=P[BASE]
    for k,p in P.items():
        ms=[ref.metrics(y,v) for v in p];r=np.mean([v['R2'] for v in ms]);s={'mean_R2':r,'per_seed':ms,'delta_R2_vs_historical':r-np.mean([ref.metrics(y,v)['R2'] for v in b]),'CI95_vs_historical':boot(y,b,p,a.bootstrap),'mean_prediction_ensemble':ref.metrics(y,p.mean(0))}
        if '+' in k and k.split('+')[0] in P:
            tag=k.split('+')[1].split('/')[0];base=P[k.split('+')[0]];ok=np.isfinite(D[tag]).any(1);s['matched_direct']={'mean_delta_R2':r-np.mean([ref.metrics(y,v)['R2'] for v in base]),'CI95':boot(y,base,p,a.bootstrap),'n_available':int(ok.sum()),'available_subset_mean_R2':np.mean([ref.metrics(y[ok],v[ok])['R2'] for v in p]) if ok.sum()>1 and np.var(y[ok])>1e-12 else None,'available_subset_direct_mean_R2':np.mean([ref.metrics(y[ok],v[ok])['R2'] for v in base]) if ok.sum()>1 and np.var(y[ok])>1e-12 else None}
        if k=='Nested/geometry':
            s['matched_nested_direct']={'delta_R2':r-np.mean([ref.metrics(y,v)['R2'] for v in P['Nested/matched-direct']]),'CI95':boot(y,P['Nested/matched-direct'],p,a.bootstrap)}
            s['matched_nested_mask_only']={'delta_R2':r-np.mean([ref.metrics(y,v)['R2'] for v in P['Nested/mask-only']]),'CI95':boot(y,P['Nested/mask-only'],p,a.bootstrap)}
        out[k]=s
    return out

def plot(d,D,C,counts,P,S,records,path):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9});fig,ax=plt.subplots(3,3,figsize=(10.5,10.5),layout='constrained');ax=ax.ravel();tags=list(D);y=d['y'];base=S[BASE]['mean_R2'];x=np.arange(len(tags));
    ax[0].bar(x,[C[t]['Items'] for t in tags],color=COL[1]);ax[0].axhline(len(y),ls='--',color='gray');ax[0].set(xticks=x,xticklabels=tags,ylabel='Polymer Items',title='a | Descriptor coverage')
    for k,t in enumerate(counts):ax[1].bar(k-.16,np.sum(counts[t]>=1),.32,color=COL[0]);ax[1].bar(k+.16,np.sum(counts[t]>=3),.32,color=COL[2]);ax[1].set(xticks=np.arange(len(counts)),xticklabels=list(counts),ylabel='Items',title='b | Conformer coverage');
    ax[1].legend(['≥1','≥3'],frameon=False,fontsize=8)
    keys=[BASE,'Nested/direct','Nested/geometry','Nested/matched-direct','Historical+geometry'];ax[2].bar(np.arange(len(keys)),[S[k]['mean_R2'] for k in keys],color=[COL[4],COL[0],COL[1],COL[3],COL[2]]);ax[2].set(xticks=np.arange(len(keys)),xticklabels=['Hist.','Direct','Geometry','Matched','Hist.+Geo'],ylabel='Mean seed OOF R²',title='c | Nested prediction');ax[2].tick_params(axis='x',rotation=25)
    views=sorted({k.split('/')[0] for k in S if '+' in k and '/mask-only' not in k and k.split('+')[0] in S});best=[]
    for t in tags:
        ks=[k for k in S if k.endswith('+'+t) and k.split('+')[0] in S];best.append(max(ks,key=lambda k:S[k]['mean_R2']))
    ax[3].bar(x-.18,[S[k.split('+')[0]]['mean_R2'] for k in best],.36,color=COL[0],label='Matched direct');ax[3].bar(x+.18,[S[k]['mean_R2'] for k in best],.36,color=COL[1],label='Best observed geometry');ax[3].axhline(base,ls='--',color='gray');ax[3].set(xticks=x,xticklabels=tags,ylabel='Mean seed OOF R²',title='d | Length comparison (post hoc)');ax[3].legend(fontsize=7,frameon=False)
    for i,k in enumerate(best):
        s=S[k]['matched_direct'];lo,hi=s['CI95'];ax[4].plot([lo,hi],[i,i],color=COL[1]);ax[4].scatter(s['mean_delta_R2'],i,color=COL[1],s=16)
    ax[4].axvline(0,ls='--',color='gray');ax[4].set(yticks=x,yticklabels=tags,xlabel='ΔR² vs matched direct',title='e | Paired polymer bootstrap')
    for k,c in [(BASE,COL[4]),('Nested/geometry',COL[1])]:ax[5].scatter(y,P[k].mean(0),s=10,alpha=.65,color=c,label=k)
    lo=min(y.min(),P['Nested/geometry'].min());hi=max(y.max(),P['Nested/geometry'].max());ax[5].plot([lo,hi],[lo,hi],ls='--',color='gray');ax[5].set(xlabel='Measured log10 P',ylabel='Mean OOF prediction',title='f | Unseen-polymer predictions');ax[5].legend(fontsize=7,frameon=False)
    gain=np.mean((y-P[BASE])**2-(y-P['Nested/geometry'])**2,axis=0);g=np.sort(gain);ax[6].bar(np.arange(len(g)),g,color=np.where(g>=0,COL[1],COL[2]),width=1);ax[6].set(xlabel='Polymers sorted by gain',ylabel='Δ squared error',title='g | Per-polymer gain')
    for i,k in enumerate([BASE,'Nested/direct','Nested/geometry']):
        low=y<-2.;ax[7].bar(np.arange(2)+(i-1)*.23,[np.mean((P[k][:,m]-y[m])**2) if m.any() else 0 for m in [low,~low]],.23,color=[COL[4],COL[0],COL[1]][i],label=k)
    ax[7].set(xticks=[0,1],xticklabels=['Low P','Other'],ylabel='Mean OOF MSE',title='h | Low-permeability robustness');ax[7].legend(fontsize=7,frameon=False)
    ax[8].bar(x-.18,[S[k]['mean_R2'] for k in best],.36,color=COL[1],label='Geometry');ax[8].bar(x+.18,[S[k+'/mask-only']['mean_R2'] for k in best],.36,color=COL[3],label='Missingness only');ax[8].axhline(base,ls='--',color='gray');ax[8].set(xticks=x,xticklabels=tags,ylabel='Mean seed OOF R²',title='i | Missingness control');ax[8].legend(fontsize=7,frameon=False)
    for a in ax:a.set_box_aspect(1);a.grid(axis='y',alpha=.13);a.set_axisbelow(True)
    fig.suptitle(f'4_latent_17b | Oligomer geometry and flexibility — CO2\n{len(y)} polymer Items · repeated nested grouped validation',fontsize=14,fontweight='bold');fig.savefig(path,dpi=600);plt.close(fig)

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(float,np.floating)):return round(float(x),8) if np.isfinite(x) else None
    if isinstance(x,np.bool_):return bool(x)
    return x

def main():
    a=parse();root=Path(__file__).resolve().parent;path=Path(a.reference_16a or root/'4_latent_16a_pairwise_difference_regression.py');import importlib.util
    sp=importlib.util.spec_from_file_location('stage17b_ref',path);ref=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ref;sp.loader.exec_module(ref)
    jp=Path(a.reference_17a or root/'4_latent_17a_outputs'/f'{STEM}.json');j=json.loads(jp.read_text(encoding='utf-8-sig'));assert j['target']==a.target
    ids=np.array(j['cohort']['Item']);D,C,counts=descriptors(j,ids,a);print('[17b] real cache coverage:',{k:v['Items'] for k,v in C.items()},flush=True)
    with threadpool_limits(limits=a.threads):
        d=ref.load(a,root)
        if a.self_test:
            # Real coordinate extraction verified above; exercise predictors on synthetic data with analogous missingness.
            rng=np.random.default_rng(17);D={k:rng.normal(size=(len(d['ids']),v.shape[1])) for k,v in D.items()};counts={k:rng.choice([0,1,3,10],size=len(d['ids'])) for k in counts};
            for k in counts:D[k][counts[k]==0]=np.nan
            if 'Multi' in D:D['Multi']=np.concatenate([D[k] for k in counts],axis=1)
            C={k:{'Items':int(np.isfinite(v).any(1).sum())} for k,v in D.items()}
        else:
            if not np.array_equal(ids,d['ids']):raise ValueError('17a / 16a Item order mismatch')
            if j['source']['dataset_sha256']!=d['source']['Dataset_sha256']:raise ValueError('Dataset hash mismatch')
            if j['source']['n_spectra_reference']!=len(d['X']):raise ValueError('Spectrum count mismatch')
        P,R=run(ref,d,D,a);S=summarize(ref,d,D,P,a)
    history_check={'checked':False}
    if not a.self_test:
        hp=Path(a.reference_16c or root/'4_latent_16c_outputs'/'4_latent_16c_local_retrieval_regression.json')
        if not hp.is_file():raise FileNotFoundError(f'16c historical benchmark required: {hp}')
        old=json.loads(hp.read_text(encoding='utf-8-sig'))
        if old['target']!=a.target or old['cohort']['Item']!=d['ids'].tolist():raise ValueError('16c cohort mismatch')
        oldm=dict(zip(old['parameters']['seeds'],old['summary'][BASE]['per_seed']))
        differences=[abs(float(oldm[seed]['R2'])-S[BASE]['per_seed'][i]['R2']) for i,seed in enumerate(a.seeds)]
        history_check={'checked':True,'path':str(hp),'sha256':ref.hashfile(hp),'max_abs_R2_difference':max(differences)}
        if max(differences)>2e-5:raise ValueError(f'Historical benchmark mismatch {history_check}; use original 16c parameters/environment')
    out=Path(a.out_dir or root/('17b_synthetic_outputs' if a.self_test else '4_latent_17b_outputs'));out.mkdir(parents=True,exist_ok=True)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_17a':{'path':str(jp),'sha256':ref.hashfile(jp)},'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_polymers':len(d['ids']),'n_spectra':len(d['X'])},'historical_benchmark_check':history_check,'coverage':C,'descriptor_names_per_length':NAMES,'descriptor_values':D,'converged_counts':counts,'summary':S,'outer_folds':R,'OOF_predictions':P,'caveats':['17a geometries are isolated regular H-capped oligomers, not real film morphologies. Unspecified stereo can affect geometry and RMSD.','Only converged conformers; SD/energy spread/RMSD require at least three. No equilibrium Boltzmann interpretation. No topology triangles or Betti numbers in this stage.','Primary metrics retain all Items; fold-only imputation and missing indicators; missing geometry query uses matched direct prediction. Mask-only control uses same fallback.','Multi combines partially available lengths; no complete-case filtering. Identical source structures share descriptors; original Item folds may split identical SMILES across folds.','Best observed length arms are descriptive, not independently selected; nested arms selected in training only. Bootstrap resamples Items, not independent data sets.']}
    raw=json.dumps(clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();png=out/f'{NAME}.png';plot(d,D,C,counts,P,S,R,png)
    if len(raw)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined output exceeds 10 MB')
    (out/f'{NAME}.json').write_bytes(raw);print('[17b] outputs:',out,flush=True)
if __name__=='__main__':main()
