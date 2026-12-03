#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""4_latent_13b | Pretraining objective -> CO2 transfer and multimodal utility.

FROZEN P0/P1/P2/P3 Stage-1.3 Transformers, evaluated on the same 111-group
unseen-polymer CO2 dataset and repeated nested grouped CV. The 13a checkpoint
loader and exact 1_3_transformer_pretraining.py tokenizer are reused.

CRITICAL INPUT CONTRACT:
Stage 1.3 tokenizes monomers_json + fractions_json + architecture, whereas the
11c dataset uses audited PSMILES. These are NOT interchangeable. For a research-
quality comparison, supply a verified group mapping CSV (group_id,
monomers_json,fractions_json,architecture) with --mapping-csv.
--mapping-mode psmiles_proxy provides a deliberately non-equivalent exploration:
it treats each unambiguous repeat-unit PSMILES as ONE homopolymer component.
These results must NOT be interpreted as validated pretraining transfer.

Required sibling files in polybench2026:
  13a_pretraining_latent_geometry_audit.py
  1_3_transformer_pretraining.py
  1_3_checkpoints/1_3_P{0,1,2,3}_...best.pt
  4_latent_11c_outputs/4_latent_11c_matched_polymer_latent_change_audit.json

Recommended PowerShell command (verified chemical mapping):
  python .\4_latent_13b_pretraining_transfer_audit.py --mapping-csv .\13b_group_monomer_mapping.csv --threads 4

Exploratory PSMILES proxy (scientific caveat permanently recorded in PNG/JSON):
  python .\4_latent_13b_pretraining_transfer_audit.py --mapping-mode psmiles_proxy --threads 4

Generate a mapping template only (no scientific results):
  python .\4_latent_13b_pretraining_transfer_audit.py --write-mapping-template .\13b_group_monomer_mapping.csv

Real-checkpoint, synthetic-cohort functional test:
  python .\4_latent_13b_pretraining_transfer_audit.py --self-test --seeds 40 --folds 3 --inner-folds 2 --bootstrap 100 --dpi 110

Output EXACTLY one PNG + one compact JSON (<10MB) in 4_latent_13b_outputs.
No Transformer training or downstream target leakage into encoder weights.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
import sys
import csv
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_13b_pretraining_transfer_audit'
VARIANTS=('P0_SIX_160','P1_SIX_256','P2_MD5_256','P3_SIX_WEIGHTED_256')
SHORT={'P0_SIX_160':'P0','P1_SIX_256':'P1','P2_MD5_256':'P2','P3_SIX_WEIGHTED_256':'P3'}
MD5=('Cp','Cv','Rg','density','refractive_index')
ALPHAS=(.03,.3,3.,30.)
COL=('#5283ac','#278876','#b58a50','#8972a5')
EPS=1e-12


def parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--root',default=None,help='Project root, normally script directory')
    p.add_argument('--reference-11c',default=None,help='Exact real 11c JSON')
    p.add_argument('--mapping-csv',default=None,help='Verified group_id,monomers_json,fractions_json,architecture CSV')
    p.add_argument('--mapping-mode',choices=['strict','psmiles_proxy'],default='strict',help='Strict requires verified mapping CSV; proxy is exploratory only')
    p.add_argument('--write-mapping-template',default=None,help='Export 11c group_id and PSMILES references for human curation, then exit')
    p.add_argument('--checkpoint-dir',default='1_3_checkpoints')
    p.add_argument('--legacy-script',default=None)
    p.add_argument('--audit-13a',default=None,help='Optional 13a JSON for pretraining macro NRMSE/CKA annotations')
    p.add_argument('--output-dir',default=None)
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--s-dim',type=int,default=32)
    p.add_argument('--f-dim',type=int,default=24)
    p.add_argument('--map-alpha',type=float,default=1.,help='Fixed descriptive cross-view map Ridge penalty')
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--dpi',type=int,default=240)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--no-progress',action='store_true')
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or a.folds<2 or a.inner_folds<2 or min(a.threads,a.batch_size,a.bootstrap,a.s_dim,a.f_dim,a.dpi)<1 or a.map_alpha<=0:
        p.error('Invalid numeric configuration or duplicate seeds')
    return a


def dynload(p,name):
    if not p.is_file():raise FileNotFoundError(f'Required dependency: {p}')
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod


def resolve(root,path,default=None):
    q=Path(path) if path else Path(default or '')
    if not q.is_absolute():q=root/q
    return q.resolve()


def jsonclean(o):
    if isinstance(o,dict):return {str(k):jsonclean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):return [jsonclean(v) for v in o]
    if isinstance(o,np.ndarray):return jsonclean(o.tolist())
    if isinstance(o,np.generic):return jsonclean(o.item())
    if isinstance(o,float):return round(o,8) if np.isfinite(o) else None
    return o


def raw11c(path):
    if not path.is_file():raise FileNotFoundError(f'11c group-level JSON not found: {path}')
    j=json.loads(path.read_text(encoding='utf-8-sig'))
    if j.get('stage')!='4_latent_11c_matched_polymer_latent_change_audit':raise ValueError('Wrong 11c stage')
    if j.get('checks',{}).get('synthetic_representations') is not False:raise ValueError('11c JSON must be genuine, not synthetic')
    if j.get('reference_11b',{}).get('status')!='matched':raise ValueError('11c must have matched 11b provenance')
    if j.get('config',{}).get('target')!='CO2':raise ValueError('11c target must be CO2')
    g=np.array(j['group_ids'],dtype=int);C=np.array(j['rdkit_raw_group_descriptors'],float)
    F=np.array(j['group_FTIR_measured'],float);y=np.array(j['CO2_log10_reference'],float)
    m=j['group_metadata'];assert len(m)==len(g)==len(y)==len(C)==len(F)
    if len(set(g.tolist()))!=len(g):raise ValueError('Nonunique group IDs')
    if not np.isfinite(y).all():raise ValueError('Nonfinite target')
    # Input views are standalone observational features; no test-label filtering.
    return g,C,F,y,m,{'reference_11c':str(path),'n_groups':len(g),'from_11c_source':j['source'],'spectral_grid':j.get('spectral_grid',[])}


def synthetic(seed=14,n=54):
    rng=np.random.default_rng(seed)
    mons=['CC','CO','C=C','C(=O)O','c1ccccc1','NCC','CCO','CC(F)C','CC(=O)C']
    meta=[];C=[];F=[];y=[];rows=[]
    for i in range(n):
        ii=int(rng.integers(0,len(mons)));jj=int(rng.integers(0,len(mons)))
        feat=rng.normal(size=12);feat[0]=ii/8;feat[1]=jj/8
        C.append(feat)
        spec=rng.normal(size=75)*.3+feat[0]*np.sin(np.arange(75)/8)+feat[1]*np.cos(np.arange(75)/9)
        F.append(spec)
        y.append(1.5*feat[0]+0.8*feat[1]+.15*float(rng.normal()))
        record={'group':i,'ambiguous_group':False,'items':[{'psmiles':'*CC*','Item':i}]}
        meta.append(record)
        rows.append({'group_id':i,'monomers_json':json.dumps([mons[ii],mons[jj]]),
                     'fractions_json':json.dumps([.5,.5]),'architecture':'random'})
    return (np.arange(n),np.array(C),np.array(F),np.array(y),meta,
            {'mode':'synthetic_test','n_groups':n}),pd.DataFrame(rows)


def export_template(path,meta,g):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['group_id','reference_psmiles','monomers_json','fractions_json','architecture','review_status'])
        for gid,mm in zip(g,meta):
            ref=' | '.join(sorted({str(x.get('psmiles','')) for x in mm.get('items',[])}))
            w.writerow([int(gid),ref,'','','','UNVERIFIED'])
    print(f'[13b] Mapping template created: {path} ; fill monomers/fractions/architecture and review_status=VERIFIED')


def mapping(root,a,g,meta,self_frame=None):
    if self_frame is not None:
        df=self_frame.copy();status='synthetic_verified_mapping';qual='synthetic'
    elif a.mapping_csv:
        mp=resolve(root,a.mapping_csv)
        df=pd.read_csv(mp,encoding='utf-8-sig')
        status='user_supplied_mapping';qual='verified' if 'review_status' in df and df['review_status'].astype(str).str.upper().eq('VERIFIED').all() else 'user_supplied_unverified'
        if qual!='verified':raise ValueError('Mapping CSV must have review_status=VERIFIED for each group. Correct and verify before running.')
    elif a.mapping_mode=='psmiles_proxy':
        print('\n'+'!'*80+'\n[13b] EXPLORATORY NON-EQUIVALENT INPUT: one PSMILES as homopolymer monomer proxy. NOT VALIDATED TRANSFER.\n'+'!'*80,flush=True)
        raw=[]
        for gid,mm in zip(g,meta):
            items=mm.get('items',[])
            if mm.get('ambiguous_group') or not items:raise ValueError(f'Group {gid} ambiguous/no PSMILES: proxy prohibited; use curated CSV')
            xs={str(r.get('psmiles','')) for r in items}
            if len(xs)!=1 or not next(iter(xs)):raise ValueError(f'Group {gid} has multiple PSMILES: use curated mapping')
            ps=next(iter(xs));raw.append({'group_id':int(gid),'monomers_json':json.dumps([ps]),
                    'fractions_json':'[1.0]','architecture':'homopolymer'})
        df=pd.DataFrame(raw);status='psmiles_single_repeat_proxy';qual='EXPLORATORY_NOT_EQUIVALENT'
    else:
        raise ValueError('Stage 1.3 monomer mapping is required! Supply --mapping-csv VERIFIED.csv or explicitly choose --mapping-mode psmiles_proxy (exploratory only). To create template: --write-mapping-template filename.csv')
    req={'group_id','monomers_json','fractions_json','architecture'}
    if not req.issubset(df.columns):raise ValueError('Mapping must contain '+str(sorted(req)))
    if df.group_id.duplicated().any():raise ValueError('Duplicate group_id in mapping')
    df=df.set_index('group_id').reindex(g)
    if df[list(req-{'group_id'})].isna().any().any():raise ValueError('Every 11c group must have verified record')
    for gid,r in df.iterrows():
        try:
            ms=json.loads(r.monomers_json);fr=json.loads(r.fractions_json)
        except Exception as e:raise ValueError(f'Invalid JSON lists at group {gid}') from e
        if not isinstance(ms,list) or not ms or len(ms)>4 or not all(isinstance(x,str) and x for x in ms):raise ValueError(f'Invalid monomers group {gid}')
        if not isinstance(fr,list) or len(fr)!=len(ms) or not np.isfinite(np.asarray(fr,float)).all() or any(float(x)<0 for x in fr) or abs(sum(map(float,fr))-1)>.02:
            raise ValueError(f'Invalid fractions at group {gid}')
        if str(r.architecture).lower() not in ['homopolymer','alternating','random','block','unspecified']:raise ValueError(f'Unknown architecture at group {gid}')
    return df.reset_index(),{'policy':status,'mapping_quality':qual,'n_matched':int(len(df)),'group_ids_match':True}


def get_checkpoint_embedding(a,root,frame):
    aa=dynload(resolve(root,'13a_pretraining_latent_geometry_audit.py'),'stage13a13b')
    leg=dynload(resolve(root,a.legacy_script or '1_3_transformer_pretraining.py'),'stage13orig13b')
    args0=argparse.Namespace(checkpoint_zip=None,checkpoint_dir=a.checkpoint_dir,no_progress=a.no_progress,batch_size=a.batch_size)
    ck,src=aa.checkpoints(args0,root);info=aa.verify_ckpts(ck)
    S={};P={};enc={}
    for name in tqdm(VARIANTS,desc='[13b] Frozen checkpoint embedding',disable=a.no_progress):
        z,p,diag=aa.embeddings(leg,frame,ck[name],args0)
        S[name]=np.asarray(z,dtype=np.float64)
        tgt=ck[name]['targets'];mean=np.asarray(ck[name]['target_mean'],float);sd=np.asarray(ck[name]['target_std'],float)
        pp=np.asarray(p,float)*sd[None,:]+mean[None,:]
        m={k:pp[:,list(tgt).index(k)] for k in tgt}
        P[name]={**{t:m[t] for t in MD5},**({'Tg_K':m['Tg_K']} if 'Tg_K' in m else {})}
        enc[name]=diag
        if not np.isfinite(S[name]).all() or any(not np.isfinite(v).all() for v in P[name].values()):raise ValueError(f'Nonfinite outputs in {name}')
        print(f'[13b] {name}: S {S[name].shape}; pretraining head outputs {list(P[name])}; truncated={diag["truncated_count"]}/{len(frame)}')
    return S,P,{'checkpoint_source':src,'checkpoint_architecture':info,'encoding':enc}


def impute(A,t,v):
    x=np.asarray(A[t],float);z=np.asarray(A[v],float)
    ok=np.isfinite(x);count=ok.sum(0);keep=count>=2
    if not keep.any():raise ValueError('No finite columns available')
    x=x[:,keep];z=z[:,keep]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
    x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med)
    ss=x.std(0);keep=ss>1e-10
    if not keep.any():raise ValueError('All feature columns are constant')
    return x[:,keep],z[:,keep]


def normalize(x,z,columns=False):
    mu=x.mean(0);x=x-mu;z=z-mu
    if columns:
        sd=np.maximum(x.std(0),1e-9);x=x/sd;z=z/sd
    rms=max(np.sqrt(np.mean(np.sum(x*x,axis=1))),EPS)
    return x/rms,z/rms


def fit_pca(x,z,k,seed=42):
    dim=min(k,len(x)-2,x.shape[1]);
    if dim<1:raise ValueError('Too few training rows for PCA')
    solver='randomized' if dim<min(x.shape)-1 else 'full'
    p=PCA(n_components=dim,svd_solver=solver,random_state=seed)
    return p.fit_transform(x),p.transform(z)


def features(C,F,S,P,tr,te,a):
    x,z=impute(C,tr,te);x,z=normalize(x,z,columns=True)
    blocks={'C':(x,z)}
    ft,fv=impute(F,tr,te);ft,fv=fit_pca(ft,fv,a.f_dim,seed=71);blocks['F']=normalize(ft,fv)
    for name in VARIANTS:
        st,sv=impute(S[name],tr,te);blocks[SHORT[name]+':S']=normalize(st,sv)
        st32,sv32=fit_pca(st,sv,a.s_dim,seed=31);blocks[SHORT[name]+':S32']=normalize(st32,sv32)
        p5=np.column_stack([P[name][target] for target in MD5]);pt,pv=impute(p5,tr,te);blocks[SHORT[name]+':P5']=normalize(pt,pv,columns=True)
        if 'Tg_K' in P[name]:
            p6=np.column_stack([P[name][target] for target in (*MD5,'Tg_K')]);pt,pv=impute(p6,tr,te)
            blocks[SHORT[name]+':P6']=normalize(pt,pv,columns=True)
    return blocks


def join(blocks,names):
    n=len(names)
    return (np.hstack([blocks[k][j] for k in names])/math.sqrt(n) for j in (0,1))


def method_spec():
    result={'C':['C'],'F':['F'],'C+F':['C','F']}
    for v in VARIANTS:
        k=SHORT[v]
        result.update({k+':S':[k+':S'],k+':P5':[k+':P5'],
                k+':C+S':['C',k+':S'],k+':C+P5':['C',k+':P5'],
                k+':C+F+S':['C','F',k+':S'],k+':C+F+P5':['C','F',k+':P5']})
        if k!='P2':result[k+':C+P6']=['C',k+':P6']
    return result


def ridge_fit(x,y,alpha):
    # Inputs already center on fit-set train. Do not center on held-out labels.
    y=np.asarray(y,float);mu=float(y.mean());x=np.asarray(x,float)
    xx=x-x.mean(0);k=xx.shape[1]
    if k<=len(x):coef=np.linalg.solve(xx.T@xx+alpha*np.eye(k),xx.T@(y-mu))
    else:coef=xx.T@np.linalg.solve(xx@xx.T+alpha*np.eye(len(x)),y-mu)
    return mu,coef,x.mean(0)


def ridge_predict(x,z,y,alpha):
    mu,coef,center=ridge_fit(x,y,alpha)
    return (z-center)@coef+mu


def multilabel_ridge(x,z,Y,alpha):
    xx=x-x.mean(0);mu=Y.mean(0);n,d=xx.shape
    if d<=n:W=np.linalg.solve(xx.T@xx+alpha*np.eye(d),xx.T@(Y-mu))
    else:W=xx.T@np.linalg.solve(xx@xx.T+alpha*np.eye(n),Y-mu)
    return (z-x.mean(0))@W+mu


def recovery(X,Y,alpha):
    # Returns held-out multi-target skill against TRAIN mean, not independent MI.
    x,z=X;y,yy=Y
    hat=multilabel_ridge(x,z,y,alpha)
    den=float(np.sum((yy-y.mean(0))**2));num=float(np.sum((yy-hat)**2))
    return 1-num/max(den,EPS)


def diagnostic(blocks,a):
    diag={}
    for v in VARIANTS:
        k=SHORT[v];diag[k]={}
        c=blocks['C'];s=blocks[k+':S32'];f=blocks['F']
        diag[k]['C_to_S32']=recovery(c,s,a.map_alpha)
        diag[k]['S32_to_F24']=recovery(s,f,a.map_alpha)
        cs=tuple(np.hstack([c[j],s[j]])/math.sqrt(2) for j in (0,1))
        diag[k]['CS_to_F24']=recovery(cs,f,a.map_alpha)
    diag['C_to_F24']=recovery(blocks['C'],blocks['F'],a.map_alpha)
    return diag


def evaluate(C,F,S,P,y,a):
    models=method_spec();n=len(y);ns=len(a.seeds)
    pred={m:np.full((ns,n),np.nan) for m in models};coverage=np.zeros((ns,n),dtype=int);base_mean=np.full((ns,n),np.nan)
    chosen=[];diag_records=[]
    for ii,seed in enumerate(tqdm(a.seeds,desc='[13b] Seeds',disable=a.no_progress)):
        sp=KFold(a.folds,shuffle=True,random_state=seed)
        for fold,(tr,te) in enumerate(tqdm(list(sp.split(y)),desc=f'  Seed {seed} outer folds',leave=False,disable=a.no_progress)):
            innerloss={m:{al:0. for al in ALPHAS} for m in models}
            inner=KFold(a.inner_folds,shuffle=True,random_state=seed*1337+fold)
            for i,(t0,v0) in enumerate(inner.split(tr)):
                ti=tr[t0];vi=tr[v0]
                b=features(C,F,S,P,ti,vi,a)
                for m,names in models.items():
                    x,z=join(b,names);yt=y[ti];yv=y[vi]
                    for alpha in ALPHAS:
                        q=ridge_predict(x,z,yt,alpha)
                        innerloss[m][alpha]+=float(np.sum((yv-q)**2))
            best={m:min(ALPHAS,key=lambda al:(innerloss[m][al],al)) for m in models}
            b=features(C,F,S,P,tr,te,a)
            for m,names in models.items():
                x,z=join(b,names);pred[m][ii,te]=ridge_predict(x,z,y[tr],best[m])
            rec=diagnostic(b,a)
            diag_records.append({'seed':seed,'fold':fold,'train_n':len(tr),'test_n':len(te),'recoverability':rec})
            chosen.append({'seed':seed,'fold':fold,'alphas':best})
            base_mean[ii,te]=float(y[tr].mean());coverage[ii,te]+=1
    if not np.all(coverage==1):raise AssertionError('OOF coverage !=1')
    if any(not np.isfinite(p).all() for p in pred.values()):raise ValueError('Incomplete OOF predictions')
    truth=y[None,:]
    base_den=np.sum((truth-base_mean)**2,axis=1)
    var_den=np.sum((y-y.mean())**2)
    results={}
    for m,p in pred.items():
        se=np.sum((truth-p)**2,axis=1)
        results[m]={'R2':float(np.mean(1-se/max(var_den,EPS))),
                    'OOF_skill':float(np.mean(1-se/np.maximum(base_den,EPS))),
                    'MAE':float(np.mean(np.abs(truth-p))),
                    'R2_by_seed':list(1-se/max(var_den,EPS))}
    rng=np.random.default_rng(1313);resample=rng.multinomial(n,np.ones(n)/n,size=a.bootstrap)
    den=np.mean((truth-base_mean)**2,axis=0)
    gains={}
    for m,p in pred.items():
        if m=='C':continue
        delta=np.mean((truth-pred['C'])**2-(truth-p)**2,axis=0)
        samp=(resample@delta)/np.maximum(resample@den,EPS)
        gains[m]={'OOF_gain':float(np.sum(delta)/max(np.sum(den),EPS)),
                  'CI95':np.quantile(samp,[.025,.975]).tolist(),
                  'positive_seeds':int(np.sum(np.sum((truth-pred['C'])**2-(truth-p)**2,axis=1)>0))}
    return results,gains,chosen,diag_records,pred


def report_ckpt_pretrain(a,root):
    # Prior checkpoint accuracy is from original Stage 1.3 training; don't treat
    # as independent unseen-polymer CO2 evidence.
    pre={'P0':.3584210485,'P1':.3515509278,'P2':.3450155064,'P3':.3670233637}
    return pre


def plot(report,out,dpi):
    results=report['metrics'];gains=report['paired_gains_vs_C'];rr=report['cross_view_recoverability'];names=['P0','P1','P2','P3']
    fig,ax=plt.subplots(3,4,figsize=(19,13));axs=ax.ravel();i=np.arange(4)
    def bars(ax,vals,title,baseline=None):
        ax.bar(i,vals,color=COL);ax.set_xticks(i,names);ax.set_title(title)
        if baseline is not None:ax.axhline(baseline,color='0.35',ls='--',lw=1,label='RDKit C');ax.legend(fontsize=8)
    bars(axs[0],[results[k+':S']['R2'] for k in names],'a  S128 -> CO2 | held-out R2',results['C']['R2'])
    bars(axs[1],[results[k+':P5']['R2'] for k in names],'b  Predicted physical P5 -> CO2 R2',results['C']['R2'])
    bars(axs[2],[results[k+':C+S']['R2'] for k in names],'c  RDKit + latent R2',results['C']['R2'])
    bars(axs[3],[results[k+':C+P5']['R2'] for k in names],'d  RDKit + predicted P5 R2',results['C']['R2'])
    ci=lambda m:gains[m]['CI95']
    for j,k in enumerate(names):
        for v,m in enumerate([k+':C+S',k+':C+P5']):
            yy=2*j+v;x=gains[m]['OOF_gain'];lo,hi=ci(m)
            axs[4].plot([lo,hi],[yy,yy],color=COL[j],lw=2);axs[4].plot(x,yy,'o',color=COL[j])
    axs[4].axvline(0,c='0.45',lw=1);axs[4].set_yticks(range(8),[f'{k} '+s for k in names for s in ['C+S','C+P5']]);axs[4].invert_yaxis();axs[4].set_title('e  Relative gain vs C | group bootstrap')
    bars(axs[5],[rr[k]['C_to_S32'] for k in names],'f  C -> S32 recoverability')
    bars(axs[6],[rr[k]['S32_to_F24'] for k in names],'g  S32 -> FTIR24 recoverability',rr['C_to_F24'])
    bars(axs[7],[results[k+':C+F+S']['R2'] for k in names],'h  C+F+S R2',results['C+F']['R2'])
    nm=['C','F','C+F']+[f'{k}:{q}' for k in names for q in ('S','P5','C+S','C+P5','C+F+S')]
    v=[results[m]['R2'] for m in nm]
    axs[8].bar(np.arange(len(v)),v,color=['#999999']*3+[COL[j//5] for j in range(20)]);axs[8].set_xticks(np.arange(len(v)),nm,rotation=70,fontsize=7)
    axs[8].set_title('i  Same-split predictive performance')
    for j,k in enumerate(names):
        opt=f'{k}:C+P6'
        axs[9].bar(j,results[opt]['R2'] if opt in results else 0.,color=COL[j],alpha=.9 if opt in results else .17)
    axs[9].axhline(results['C']['R2'],ls='--',color='0.4');axs[9].set_xticks(i,names)
    axs[9].set_title('j  C+P6 (includes Tg); P2 has NO Tg head')
    pre=report['pretrain_macro_nrmse_md5'];co=[results[k+':S']['R2'] for k in names]
    for j,k in enumerate(names):axs[10].scatter(pre[k],co[j],s=90,c=COL[j],label=k)
    axs[10].set_xlabel('Pretrain common-5 test NRMSE ↓');axs[10].set_ylabel('CO2 S128 R2 ↑');axs[10].set_title('k  Pretraining accuracy vs downstream transfer');axs[10].legend(fontsize=8)
    axs[11].axis('off');scope=report['mapping'];txt=['l  Protocol / interpretation limits',f'111 groups? N = {report["n_groups"]}',f'Mapping: {scope["policy"]}',f'Quality: {scope["mapping_quality"]}',f'{len(report["seeds"])} seeds × {report["folds"]} outer folds, nested {report["inner_folds"]}',
      'All four original Stage 1.3 tokenizers', 'P0 has 160-token truncation risk', 'P1/P2 differ also in training samples', 'Original pretraining is NOT monomer-disjoint', 'Probes / C->S/F are predictive, not information theory', 'FTIR is nominally matched, not same membrane', 'Bootstrap CIs exploratory, repeated seeds dependent', 'No fine-tuning or external validation']
    if scope['mapping_quality']!='verified':txt.append('WARNING: proxy/unverified input -- NOT validated transfer')
    axs[11].text(.01,.99,'\n'.join(txt),fontsize=9,va='top',transform=axs[11].transAxes)
    for a in axs[:11]:a.grid(axis='y',alpha=.12)
    fig.suptitle('4_latent_13b | Pretraining objective → CO2 transfer and conditional multimodal utility',fontsize=16,weight='bold')
    fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(out,dpi=dpi,bbox_inches='tight');plt.close(fig)


def main():
    a=parse();torch.set_num_threads(a.threads)
    root=resolve(Path(__file__).resolve().parent,a.root or '.')
    t=resolve(root,a.reference_11c,'4_latent_11c_outputs/4_latent_11c_matched_polymer_latent_change_audit.json')
    if a.self_test:
        (g,C,F,y,meta,source),synthetic_mapping=synthetic()
    else:
        g,C,F,y,meta,source=raw11c(t);synthetic_mapping=None
    if a.write_mapping_template:
        export_template(resolve(root,a.write_mapping_template),meta,g)
        return
    map_df,mi=mapping(root,a,g,meta,synthetic_mapping)
    legacy_path=resolve(root,a.legacy_script or '1_3_transformer_pretraining.py')
    if not legacy_path.is_file():raise FileNotFoundError(f'Missing original Stage 1.3 script: {legacy_path}')
    with threadpool_limits(limits=a.threads):
        S,P,ckinfo=get_checkpoint_embedding(a,root,map_df)
        results,gains,chosen,diags,preds=evaluate(C,F,S,P,y,a)
    # Mean fold recoverability across same outer splits; per-checkpoint scores,
    # NOT mutual information. Always evaluated on held-out group IDs.
    rec={name:float(np.mean([d['recoverability'][name] for d in diags])) for name in ['C_to_F24']}
    for v in VARIANTS:
        k=SHORT[v];rec[k]={key:float(np.mean([d['recoverability'][k][key] for d in diags])) for key in ('C_to_S32','S32_to_F24','CS_to_F24')}
    report={'stage':STAGE,'revision':'v1.0_cpu_tqdm_strict_mapping','self_test':a.self_test,
      'target':'CO2_log10_permeability','n_groups':len(g),'seeds':a.seeds,'folds':a.folds,'inner_folds':a.inner_folds,
      'source':source,'mapping':mi,'architecture_and_encoding':ckinfo,
      'metrics':results,'paired_gains_vs_C':gains,'cross_view_recoverability':rec,
      'pretrain_macro_nrmse_md5':report_ckpt_pretrain(a,root),
      'alpha_selection_by_cell':chosen,
      'group_ids':g.tolist(),
      'OOF_predictions':{k:np.round(v,6).tolist() for k,v in preds.items()},
      'protocol':{'split':'Identical group-level shuffled KFold across P0/P1/P2/P3; nested 3fold ridge selection (same 12b absolute task protocol).',
                  'encoder':'Stage 1.3 original exact tokenizer + checkpoint-specific 160/256 positional embeddings; ALL weights frozen.',
                  'physical_heads':'Original Stage1.3 standardized head predictions are converted to physical units using checkpoint target_mean / target_std. Common 5 are comparable; P2 has no Tg head.',
                  'mapping':'Curated original Stage1.3 monomers_json/fractions_json/architecture recommended. PSMILES proxy is chemically NOT equivalent and results exploratory only.',
                  'preprocessing':'C columns standardized; F train-only PCA24; S128 native centered/RMS; head features standardized; each block train-RMS normalized; all transformations train fold only.',
                  'recoverability':'Outer-train-only linear mapping to S32/F24 with alpha fixed, evaluated on test data; conditional decomposition is descriptive, not information theory.',
                  'pretraining_caution':'P1/P2 supervision sets and training row composition differ. Original pretrain original split is not monomer-disjoint. No causal Tg conclusion.',
                  'evaluation':'111 group-level supervised CO2 labels; 5 seeds 5fold repeated CV; no independent external holdout; group bootstrap over 111 shared polymer IDs; unadjusted exploratory CI.'}}
    out=resolve(root,a.output_dir or '4_latent_13b_outputs');out.mkdir(parents=True,exist_ok=True)
    png=out/(STAGE+'.png');js=out/(STAGE+'.json');print('[13b] Plotting 12 panels...',flush=True)
    plot(report,png,a.dpi)
    buf=json.dumps(jsonclean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(buf)>=10_000_000:
        report.pop('OOF_predictions',None);buf=json.dumps(jsonclean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(buf)>=10_000_000:raise ValueError('Output JSON exceeds 10MB; no oversized file written')
    js.write_bytes(buf)
    print(f'[13b] Done. R² C-only={results["C"]["R2"]:.4f}, S128='+str({k:round(results[k+':S']['R2'],4) for k in ['P0','P1','P2','P3']}))
    print(f'[13b] PNG: {png} | JSON: {js} ({len(buf)/1e6:.3f} MB)',flush=True)

if __name__=='__main__':main()
