#!/usr/bin/env python
"""Fold-local orthogonal shared/private decomposition for Bath FTIR / CO2.
Requires Stage 4_latent_2c and its original dependencies. One PNG + JSON.
Shared directions are cross-covariance SVD directions, NOT identified unique
or synergistic information in an information-theoretic sense.
"""
from __future__ import annotations
import argparse, json, hashlib, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import importlib.util

STAGE='4_latent_3_shared_private_decomposition'
POLICIES=['D3_recovered','D4_mask_D','D5_mask_CD']
LABELS={'D3_recovered':'Recovered','D4_mask_D':'Mask D','D5_mask_CD':'Mask C+D','D0_original':'Original'}
COLORS={'D3_recovered':'#406D9B','D4_mask_D':'#228577','D5_mask_CD':'#B75C61','D0_original':'#8D73AD'}

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or not path.is_file(): raise FileNotFoundError(path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def config():
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('root','input-dir','checkpoint','output-dir','audit-json'):p.add_argument('--'+s)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026]);p.add_argument('--shared-dims',type=int,nargs='+',default=[2,4,8]);p.add_argument('--lambdas',type=float,nargs='+',default=[0,.1,1,5,10]);p.add_argument('--modes',nargs='+',choices=['sample','centroid'],default=['sample','centroid']);p.add_argument('--policies',nargs='+',choices=POLICIES+['D0_original'],default=POLICIES)
    for k,v in {'folds':5,'epochs':200,'threads':4,'batch-size':64,'ftir-dim':24,'poly-dim':32,'latent-dim':16,'dpi':600,'primary-k':4}.items():p.add_argument('--'+k,type=int,default=v)
    for k,v in {'alpha':10.,'learning-rate':.02,'primary-lambda':1.,'kernel-alpha':1.}.items():p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--primary-mode',choices=['sample','centroid'],default='centroid');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed');p.add_argument('--skip-shuffle',action='store_true');p.add_argument('--skip-full16',action='store_true')
    a=p.parse_args();a.regressor='ridge';a.iterations=400;a.inner_folds=4;a.mapping_alpha=10.
    if min(a.folds,a.epochs,a.threads,a.batch_size,a.dpi)<1 or a.folds<2 or not 0<a.latent_dim<=a.ftir_dim<=a.poly_dim or not all(0<k<a.ftir_dim for k in a.shared_dims):p.error('Invalid dimensions or counts')
    if a.primary_k not in a.shared_dims or a.primary_lambda not in a.lambdas or a.primary_mode not in a.modes or 0 not in a.lambdas:p.error('Primary condition must be included, as must lambda=0')
    if any(len(set(x))!=len(x) for x in (a.seeds,a.shared_dims,a.lambdas,a.modes,a.policies)) or not np.isfinite(a.lambdas).all() or min(a.lambdas)<0 or not all(np.isfinite(v) and v>0 for v in (a.alpha,a.kernel_alpha,a.learning_rate)):p.error('Invalid sweep or hyperparameters')
    a.shared_dims=sorted(a.shared_dims);a.lambdas=sorted(a.lambdas);return a

def predict(x,y,xe,a,kind='ridge'):
    if kind=='ridge':m=make_pipeline(StandardScaler(),Ridge(alpha=a.alpha))
    elif kind=='iso':m=Ridge(alpha=a.alpha)
    elif kind=='rbf':m=make_pipeline(StandardScaler(),KernelRidge(alpha=a.kernel_alpha,kernel='rbf',gamma=1/x.shape[1]))
    else:raise ValueError(kind)
    return m.fit(x,y).predict(xe)

def joint(st,se,ft,fe,y,mt,me,a,kind='ridge',extra=None):
    # Fit only on allowed structural items; FTIR fallback uses all training items.
    pred=predict(ft,y,fe,a,kind)
    if me.any():
        xt=np.c_[st[mt],ft[mt]];xe=np.c_[se[me],fe[me]]
        if extra is not None:xt=np.c_[xt,extra[0][mt]];xe=np.c_[xe,extra[1][me]]
        pred[me]=predict(xt,y[mt],xe,a,kind)
    return pred

def bases(f,a2,k,permutation=None):
    """SVD of training-only paired cross covariance. Full orthogonal bases.
    No whitening: directions emphasize high covariance, not necessarily high
    correlation; avoids ill-conditioned small-sample CCA inversions.
    """
    mt=f['mt'];s=f['zt']/a2.scalar_scale(f['zt'][mt]);t=f['ze']/a2.scalar_scale(f['zt'][mt]);x=f['fct'][mt];z=s[mt]
    if permutation is not None:z=z[permutation]
    cross=(z-z.mean(0)).T@(x-x.mean(0))/max(len(x)-1,1)
    U,sv,Vt=np.linalg.svd(cross,full_matrices=True);V=Vt.T
    assert np.allclose(U.T@U,np.eye(U.shape[1]),atol=1e-9) and np.allclose(V.T@V,np.eye(V.shape[1]),atol=1e-9)
    S=s@U;E=t@U;F=f['ft']@V;G=f['fe']@V;C=f['fct']@V;D=f['fce']@V
    if not np.allclose(F@V.T,f['ft'],atol=1e-9):raise RuntimeError('Orthogonal decomposition not lossless')
    return dict(S=S,E=E,F=F,G=G,C=C,D=D,U=U,V=V,sv=sv,k=k)

def apply_shared(a2c,f,b,k,lam,mode,a,device,permutation=None):
    anchor=b['S'][:,:k].copy()
    if permutation is not None:anchor[f['mt']]=anchor[f['mt']][permutation]
    ff=dict(f,ft=b['F'][:,:k],at=anchor,k=k)
    if lam==0:W=np.eye(k);hist={'identity_control':True}
    else:W,hist=a2c.train_masked(ff,lam,mode,a,device)
    # Private dimensions bypass every alignment gradient. Dimension is fixed.
    tr=np.c_[b['C'][:,:k]@W.T,b['C'][:,k:]];te=np.c_[b['D'][:,:k]@W.T,b['D'][:,k:]];rows=np.c_[b['G'][:,:k]@W.T,b['G'][:,k:]]
    dec=np.c_[rows[:,:k]@W,rows[:,k:]]@b['V'].T
    assert np.array_equal(rows[:,k:],b['G'][:,k:])
    return tr,te,rows,dec,W,hist

def ratios(a1,rows,ref,dec,ite,teids,mask,anchor=None,k=None,private=None):
    # Same A+B test Items are used across policies. Equal weight per Item.
    ids=teids[mask];r=np.isin(ite,ids)
    if len(ids)<2:return {}
    z=rows[r];x=ref[r];d=dec[r];g=ite[r];cent=a1.mean_by(z,g,ids)
    v=a1.decompose(z,g,ids);v0=a1.decompose(x,g,ids)
    def div(x,y):return float(x/y) if y>1e-14 else None
    energy=float(a1.mean_by(np.mean(x*x,axis=1)[:,None],g,ids).mean());error=float(a1.mean_by(np.mean((d-x)**2,axis=1)[:,None],g,ids).mean())
    out={'rank':a1.spectrum(cent)['effective_rank'],'within_retention':div(v['within'],v0['within']),'between_retention':div(v['between'],v0['between']),'reconstruction_nmse':div(error,energy)}
    if anchor is not None:
        aa=anchor[mask];zz=cent[:,:k];out['shared_mse']=float(np.mean((zz-aa)**2))
        num=np.sum((zz-zz.mean(0))*(aa-aa.mean(0)),axis=0);den=np.sqrt(np.sum((zz-zz.mean(0))**2,axis=0)*np.sum((aa-aa.mean(0))**2,axis=0));out['shared_corr_by_direction']=np.divide(num,den,out=np.full_like(num,np.nan),where=den>1e-12).tolist();out['shared_corr_mean']=float(np.nanmean(out['shared_corr_by_direction'])) if np.any(den>1e-12) else None
    if private is not None:
        pr=private[r];pv=a1.decompose(pr,g,ids);out['private_within_fraction_input']=div(pv['within'],v0['within']);out['private_between_fraction_input']=div(pv['between'],v0['between'])
    return out

def baseline(f,y,a,a2):
    mt,me=f['mt'],f['me'];s,e=f['zt'],f['ze'];x,z=f['fct'],f['fce'];scale=a2.scalar_scale(s[mt]);p=np.full(len(me),np.nan)
    if me.any():p[me]=predict(s[mt],y[mt],e[me],a)
    return {'structure':p,'raw_ftir':predict(x,y,z,a),'raw_concat':joint(s,e,x,z,y,mt,me,a),'raw_concat_rbf':joint(s,e,x,z,y,mt,me,a,'rbf'),'raw_ftir_iso':predict(x,y,z,a,'iso'),'raw_concat_iso':joint(s/scale,e/scale,x,z,y,mt,me,a,'iso')}

def shared_probes(f,b,tr,te,y,k,a):
    S,E=b['S'],b['E'];mt,me=f['mt'],f['me'];sx,ex=S[:,:k],E[:,:k];sp,ep=S[:,k:],E[:,k:]
    # Standardized linear probes by default; matched nonlinear additive+interaction control.
    yt,ye=tr[:,:k],te[:,:k];pt,pe=tr[:,k:],te[:,k:]
    # Center/scale each component using trusted training only before interaction.
    def std(x,z):
        sc=StandardScaler().fit(x[mt]);return sc.transform(x),sc.transform(z)
    st,se=std(sx,ex);ft,fe=std(yt,ye);extra=(st*ft,se*fe)
    return {'shared_ftir':predict(yt,y,ye,a),'private_ftir':predict(pt,y,pe,a),'all_ftir':predict(tr,y,te,a),
            'shared_joint':joint(sx,ex,yt,ye,y,mt,me,a),'private_joint':joint(sp,ep,pt,pe,y,mt,me,a),
            'all_joint':joint(S,E,tr,te,y,mt,me,a),'interaction_joint':joint(S,E,tr,te,y,mt,me,a,extra=extra),
            'rbf_joint':joint(S,E,tr,te,y,mt,me,a,'rbf'),'all_ftir_iso':predict(tr,y,te,a,'iso'),'all_joint_iso':joint(S,E,tr,te,y,mt,me,a,'iso')}

def key(kind,k,mode,lam):return f'{kind}|{k}|{mode}|{lam:g}'

def conditions(a):
    out=[]
    for m in a.modes:
        for l in a.lambdas:
            for k in a.shared_dims:out.append(('selective',k,m,l))
            out.append(('full',a.ftir_dim,m,l))
            out.append(('rotated_full',a.ftir_dim,m,l))
            if not a.skip_full16 and a.latent_dim!=a.ftir_dim:out.append(('full',a.latent_dim,m,l))
    if not a.skip_shuffle:out.append(('shuffled',a.primary_k,a.primary_mode,a.primary_lambda))
    return out

def run(a1,a2,a2c,ids,grades,y,policies,raw,items,embs,groups,a,device):
    n=len(ids);common=np.logical_and.reduce([policies[p][0] for p in a.policies]);trusted=common&np.isin(grades,['A','B']);conds=conditions(a);runs=[];geometry=[];folds=[];oof=[];checks=[]
    for seed in a.seeds:
        parts=list(a1.split_group(groups,seed,a.folds));base_store={}
        for policy in a.policies:
            pop,allow,version=policies[policy];preds=defaultdict(dict)
            def put(name,p,te):
                for model,v in p.items():
                    if model not in preds[name]:preds[name][model]=np.full(n,np.nan)
                    preds[name][model][te]=v
            for fold,(tr0,te0) in enumerate(parts):
                tr=tr0[pop[tr0]];te=te0[pop[te0]]
                if not len(te):continue
                assert not set(groups[tr])&set(groups[te]);f=a2c.fold_features(a1,a2,raw,items,ids,tr,te,embs[version],allow,a,a.ftir_dim);yy=y[tr];
                if f['zt'].shape[1]!=a.poly_dim or f['ft'].shape[1]!=a.ftir_dim:raise ValueError('Requested fixed PCA dimensions unavailable in fold')
                base=baseline(f,yy,a,a2);put('baseline',base,te);b=bases(f,a2,a.primary_k)
                perm=np.random.default_rng(seed*1009+fold).permutation(int(f['mt'].sum()));shuffle=bases(f,a2,a.primary_k,perm) if not a.skip_shuffle else None
                foldlogs={'seed':seed,'policy':policy,'fold':fold,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'train_groups':groups[tr].tolist(),'test_groups':groups[te].tolist(),'trusted_train_items':ids[tr[f['mt']]].tolist(),'cross_cov_singular_values':b['sv'].tolist(),'preprocessing':{k:f[k] for k in ('edge_train','edge_test','fp_var','zp_var')},'conditions':[]}
                cached={}
                for typ,k,mode,lam in conds:
                    name=key(typ,k,mode,lam);cachekey=(typ,k,'zero' if lam==0 else mode,lam)
                    if cachekey in cached:p,g,h=cached[cachekey]
                    elif typ=='rotated_full':
                        # Full alignment in the IDENTICAL orthogonal SVD bases as selective.
                        ff=dict(f,ft=b['F'],at=b['S'][:,:k],k=k)
                        W,h=a2c.train_masked(ff,lam,mode,a,device) if lam else (np.eye(k),{'identity_control':True})
                        st=b['C']@W.T;se=b['D']@W.T;row=b['G']@W.T;dec=(row@W)@b['V'].T
                        p={'all_ftir':predict(st,yy,se,a),'all_joint':joint(b['S'],b['E'],st,se,yy,f['mt'],f['me'],a),'rbf_joint':joint(b['S'],b['E'],st,se,yy,f['mt'],f['me'],a,'rbf'),'all_ftir_iso':predict(st,yy,se,a,'iso'),'all_joint_iso':joint(b['S'],b['E'],st,se,yy,f['mt'],f['me'],a,'iso')}
                        g=ratios(a1,row,f['fe'],dec,f['ite'],ids[te],trusted[te],b['E'][:,:k],k)
                    elif typ in ('selective','shuffled'):
                        bb=b if typ=='selective' else shuffle;pp=None if typ=='selective' else perm
                        st,se,row,dec,W,h=apply_shared(a2c,f,bb,k,lam,mode,a,device,pp);p=shared_probes(f,bb,st,se,yy,k,a)
                        g=ratios(a1,row,f['fe'],dec,f['ite'],ids[te],trusted[te],bb['E'][:,:k],k,row[:,k:]);g['private_identity_max_error']=float(np.max(np.abs(row[:,k:]-bb['G'][:,k:])))
                        g['private_reconstruction_max_error']=float(np.max(np.abs((dec@bb['V'])[:,k:]-bb['G'][:,k:])))
                        if typ=='selective' and lam==0:
                            for m,ref in [('all_ftir_iso','raw_ftir_iso'),('all_joint_iso','raw_concat_iso')]:
                                err=float(np.max(np.abs(p[m]-base[ref])));checks.append({'policy':policy,'seed':seed,'fold':fold,'k':k,'model':m,'max_abs':err})
                                if err>1e-7:raise AssertionError('Rotation-only isotropic ridge prediction changed')
                    else:
                        # Historical full-space alignment, same k-dimensional PCA anchor convention.
                        ff=f if k==a.ftir_dim else a2c.fold_features(a1,a2,raw,items,ids,tr,te,embs[version],allow,a,k)
                        W,h=a2c.train_masked(ff,lam,mode,a,device) if lam or k!=a.ftir_dim else (np.eye(ff['ft'].shape[1])[:k],{'identity_control':True})
                        st=ff['fct']@W.T;se=ff['fce']@W.T;row=ff['fe']@W.T;dec=row@W
                        p={'all_ftir':predict(st,yy,se,a),'all_joint':joint(ff['zt'],ff['ze'],st,se,yy,ff['mt'],ff['me'],a),'rbf_joint':joint(ff['zt'],ff['ze'],st,se,yy,ff['mt'],ff['me'],a,'rbf')}
                        g=ratios(a1,row,ff['fe'],dec,ff['ite'],ids[te],trusted[te],ff['ae'],k)
                    cached[cachekey]=(p,g,h);put(name,p,te);geometry.append({'seed':seed,'policy':policy,'fold':fold,'condition':name,**g});foldlogs['conditions'].append({'condition':name,'loss':h})
                folds.append(foldlogs);print(f'[CV] {policy} seed={seed} fold={fold+1}/{a.folds}',flush=True)
            base_store[policy]=preds['baseline']['raw_ftir'].copy()
            for scope,mask in [('native',pop),('common',common&pop),('trusted_common',trusted&pop)]:
                for name,pp in preds.items():
                    mm={}
                    for model,v in pp.items():
                        m=mask&np.isfinite(v)
                        if model!='structure' and m.sum()!=mask.sum():raise RuntimeError(f'Missing OOF predictions {name}/{model}')
                        if m.sum():mm[model]={**a1.score(y[m],v[m]),'n':int(m.sum())}
                    runs.append({'seed':seed,'policy':policy,'scope':scope,'condition':name,'metrics':mm})
            oof.append({'seed':seed,'policy':policy,'items':ids[pop].tolist(),'y':y[pop].tolist(),'predictions':{name:{m:v[pop].tolist() for m,v in pp.items()} for name,pp in preds.items()}})
        for i,p in enumerate(a.policies):
            for q in a.policies[i+1:]:
                if np.array_equal(policies[p][0],policies[q][0]):
                    mask=policies[p][0];err=float(np.max(np.abs(base_store[p][mask]-base_store[q][mask])));checks.append({'seed':seed,'policies':[p,q],'model':'raw_ftir_negative_control','max_abs':err})
                    if err>1e-8:raise AssertionError('Raw FTIR changed under structural-only policy')
    return runs,geometry,folds,oof,checks,ids[common],ids[trusted]

def summarize(a1,runs,geo):
    bins=defaultdict(list);gb=defaultdict(list);lookup={(r['seed'],r['policy'],r['scope'],r['condition']):r['metrics'] for r in runs}
    for r in runs:
        for m,v in r['metrics'].items():
            for stat in ('R2','MAE','RMSE'):bins[r['policy'],r['scope'],r['condition'],m,stat].append(v[stat])
        met=r['metrics'];base=lookup[r['seed'],r['policy'],r['scope'],'baseline'];name=r['condition']
        if name=='baseline':continue
        pairs=[('joint_vs_raw_ftir','all_joint',base,'raw_ftir'),('joint_vs_aligned_ftir','all_joint',met,'all_ftir'),('interaction_gain','interaction_joint',met,'all_joint'),('private_increment','all_joint',met,'shared_joint'),('rbf_vs_raw_rbf','rbf_joint',base,'raw_concat_rbf')]
        for label,m,ref,rm in pairs:
            if m in met and rm in ref and met[m]['R2'] is not None and ref[rm]['R2'] is not None:bins[r['policy'],r['scope'],name,label,'delta_R2'].append(met[m]['R2']-ref[rm]['R2'])
    # Geometry first averages folds within each seed, then summarizes seeds.
    for g in geo:
        for m,v in g.items():
            if m not in ('seed','policy','fold','condition') and isinstance(v,(float,int)) and np.isfinite(v):gb[g['seed'],g['policy'],g['condition'],m].append(v)
    outg=defaultdict(list)
    for (s,p,c,m),v in gb.items():outg[p,c,m].append(float(np.mean(v)))
    return [{'policy':p,'scope':sc,'condition':c,'model':m,'metric':t,**a1.stats(v),'per_seed':v} for (p,sc,c,m,t),v in bins.items()],[{'policy':p,'condition':c,'metric':m,**a1.stats(v),'per_seed':v} for (p,c,m),v in outg.items()]

def paired(a1,runs,a):
    lookup={(r['seed'],r['policy'],r['scope'],r['condition']):r['metrics'] for r in runs};out=defaultdict(list)
    for r in runs:
        typ,*rest=r['condition'].split('|')
        if typ!='selective':continue
        k,m,l=rest;refs={'full_same_dim':key('full',a.ftir_dim,m,float(l)),'full_same_basis':key('rotated_full',a.ftir_dim,m,float(l)),'rotation_only':key('selective',int(k),m,0)}
        sh=key('shuffled',int(k),m,float(l))
        if (r['seed'],r['policy'],r['scope'],sh) in lookup:refs['shuffled_pairing']=sh
        for label,c in refs.items():
            other=lookup[r['seed'],r['policy'],r['scope'],c]
            for model in ('all_ftir','all_joint','all_ftir_iso','all_joint_iso'):
                if model not in other or model not in r['metrics']:continue
                x=r['metrics'][model]['R2'];z=other[model]['R2']
                if x is not None and z is not None:out[r['policy'],r['scope'],r['condition'],label,model].append(x-z)
    return [{'policy':p,'scope':s,'condition':c,'reference':r,'model':m,**a1.stats(v),'per_seed':v} for (p,s,c,r,m),v in out.items()]

def plot(path,report,a):
    plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'axes.linewidth':1.2,'xtick.major.width':1.1,'ytick.major.width':1.1,'legend.fontsize':8,'font.family':'DejaVu Sans'});fig,axs=plt.subplots(3,3,figsize=(15,10),constrained_layout=True);ax=axs.ravel();p='D4_mask_D' if 'D4_mask_D' in a.policies else a.policies[0];k=a.primary_k;mode=a.primary_mode;l=a.primary_lambda;c=key('selective',k,mode,l);scope='common';ss={(r['policy'],r['scope'],r['condition'],r['model'],r['metric']):r for r in report['summary']};gg={(r['policy'],r['condition'],r['metric']):r for r in report['geometry_summary']}
    def stat(pol,cond,model,metric='R2'):return ss.get((pol,scope,cond,model,metric),{})
    def val(d):return d.get('mean',np.nan) if d.get('mean') is not None else np.nan
    def bar(axis,names,ds,colors):
        axis.bar(range(len(names)),[val(d) for d in ds],yerr=[d.get('sd',0) or 0 for d in ds],color=colors,capsize=3);axis.set_xticks(range(len(names)),names,rotation=25,ha='right');axis.axhline(0,color='.5',lw=.7)
    names=['Structure','Raw FTIR','Raw concat','Shared FTIR','Private FTIR','All FTIR','All joint','Interaction','RBF joint'];ms=[('baseline','structure'),('baseline','raw_ftir'),('baseline','raw_concat'),(c,'shared_ftir'),(c,'private_ftir'),(c,'all_ftir'),(c,'all_joint'),(c,'interaction_joint'),(c,'rbf_joint')];bar(ax[0],names,[ss.get((p,'trusted_common',cc,mm,'R2'),{}) for cc,mm in ms],['#406D9B','#228577','#BE8844','#8D73AD','#637580','#228577','#BE8844','#B75C61','#8D73AD']);ax[0].set_ylabel('Item OOF $R^2$')
    # Primary condition across reliability strategies.
    names2=[LABELS[x] for x in a.policies];xx=np.arange(len(names2));
    for j,(mm,label,col) in enumerate([('raw_ftir','Raw FTIR','#228577'),('all_joint','Joint','#BE8844'),('interaction_joint','Interaction','#8D73AD')]):
        ds=[stat(x,'baseline' if mm=='raw_ftir' else c,mm) for x in a.policies];ax[1].bar(xx+(j-1)*.25,[val(d) for d in ds],.24,yerr=[d.get('sd',0) or 0 for d in ds],capsize=2,color=col,label=label)
    ax[1].set_xticks(xx,names2,rotation=20,ha='right');ax[1].legend();ax[1].set_ylabel('OOF $R^2$')
    # Fold-local held-out shared correlations, direction rank (not same physical axis across folds).
    for kd,col in zip(a.shared_dims,plt.cm.viridis(np.linspace(.15,.85,len(a.shared_dims)))):
        vs=[g['shared_corr_by_direction'] for g in report['geometry'] if g['policy']==p and g['condition']==key('selective',kd,mode,l) and 'shared_corr_by_direction' in g];v=np.asarray(vs,float);ax[2].plot(np.arange(1,kd+1),np.nanmean(v,axis=0),'-o',color=col,label=f'k={kd}') if len(v) else None
    ax[2].axhline(0,color='.5',ls=':');ax[2].set_xlabel('Fold-local shared direction rank');ax[2].set_ylabel('Held-out Pearson r');ax[2].legend()
    x=np.arange(len(a.lambdas));series=[('selective',k,'#228577','Selective'),('rotated_full',a.ftir_dim,'#B75C61','Full same basis'),('full',a.ftir_dim,'#BE8844',f'Full PCA {a.ftir_dim}D')]
    if not a.skip_full16 and a.latent_dim!=a.ftir_dim:series.append(('full',a.latent_dim,'#406D9B',f'Full {a.latent_dim}D'))
    for j,metric in [(3,'rank'),(4,'within_retention'),(5,'reconstruction_nmse')]:
        for typ,dim,col,label in series:
            for md in a.modes:
                ds=[gg.get((p,key(typ,dim,md,ll),metric),{}) for ll in a.lambdas];v=np.array([val(d) for d in ds]);sd=np.array([d.get('sd',0) or 0 for d in ds]);ax[j].plot(x,v,'--o' if md=='centroid' else '-o',color=col,label=f'{label}/{md}');
                if md==mode:ax[j].fill_between(x,v-sd,v+sd,color=col,alpha=.08)
        ax[j].set_xticks(x,[f'{ll:g}' for ll in a.lambdas]);ax[j].set_xlabel('Alignment weight λ');ax[j].set_ylabel({'rank':'Effective rank','within_retention':'Within variance / input','reconstruction_nmse':'Reconstruction NMSE'}[metric]);
    ax[3].legend(ncol=2,fontsize=7)
    for j,model in [(6,'all_ftir'),(7,'all_joint')]:
        for typ,dim,col,label in series:
            for md in a.modes:
                ds=[stat(p,key(typ,dim,md,ll),model) for ll in a.lambdas];v=np.array([val(d) for d in ds]);sd=np.array([d.get('sd',0) or 0 for d in ds]);ax[j].plot(x,v,'--o' if md=='centroid' else '-o',color=col,label=f'{label}/{md}');
                if md==mode:ax[j].fill_between(x,v-sd,v+sd,color=col,alpha=.08)
        ax[j].axhline(val(stat(p,'baseline','raw_ftir')),color='.3',ls=':',label='Raw FTIR');ax[j].set_xticks(x,[f'{ll:g}' for ll in a.lambdas]);ax[j].set_xlabel('Alignment weight λ');ax[j].set_ylabel('OOF $R^2$')
    for kd,col in zip(a.shared_dims,plt.cm.viridis(np.linspace(.15,.85,len(a.shared_dims)))):
        ds=[stat(p,key('selective',kd,mode,ll),'interaction_gain','delta_R2') for ll in a.lambdas];ax[8].plot(x,[val(d) for d in ds],'-o',color=col,label=f'Interaction k={kd}')
    ds=[stat(p,key('selective',k,mode,ll),'private_increment','delta_R2') for ll in a.lambdas];ax[8].plot(x,[val(d) for d in ds],'--s',color='#B75C61',label=f'Private increment k={k}');ax[8].axhline(0,color='.5',ls=':');ax[8].set_xticks(x,[f'{ll:g}' for ll in a.lambdas]);ax[8].set_xlabel('Alignment weight λ');ax[8].set_ylabel('Paired Δ$R^2$');ax[8].legend(fontsize=7)
    titles=['Primary probes (A+B test)','Reliability sensitivity','Held-out shared directions','Effective information dimension','Within-Item variance retention','Spectral reconstruction','FTIR prediction','Joint prediction','Interaction / private contribution']
    for j,b in enumerate(ax):b.set_title(f'{chr(97+j)}  {titles[j]}',loc='left',fontweight='medium');b.spines[['top','right']].set_visible(False);b.grid(axis='y',alpha=.15);b.set_axisbelow(True)
    fig.suptitle(f'4_latent_3 | CO2 | Shared–private decomposition | {LABELS[p]}\nPrimary k={k}, λ={l:g}, {mode}; common Items; geometry on common A+B; SD across seeds',fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def main():
    a=config();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/'4_latent_3_outputs';auditpath=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';audit=json.loads(auditpath.read_text(encoding='utf-8-sig'));assert audit['target']==a.target
    a1=load(root/'4_latent_1_information_audit.py','latent1_3');a2=load(root/'4_latent_2_alignment_strength_sweep.py','latent2_3');a2c=load(root/'4_latent_2c_corrected_structure_ablation.py','latent2c_3');base=load(root/'2_spec_3_polymer_rep_fusion.py','legacy_3')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(a.threads);records,ids,grades,y,counts,policies,raw,items,embs,groups,source=a2c.read_inputs(root,a,audit,a1,a2,base,device)
    runs,geo,folds,oof,checks,common,trusted=run(a1,a2,a2c,ids,grades,y,policies,raw,items,embs,groups,a,device);summary,gs=summarize(a1,runs,geo)
    report={'stage':STAGE,'target':a.target,'target_transform':'log10','config':vars(a),'source':source,'audit_sha256':a2c.sha(auditpath),'coverage':{p:{'items':int(pol[0].sum()),'spectra':int(counts[pol[0]].sum()),'structure_items':int((pol[0]&pol[1]).sum())} for p,pol in policies.items() if p in a.policies},'union_groups':dict(zip(map(str,ids),groups.tolist())),'common_items':common.tolist(),'trusted_common_items':trusted.tolist(),'summary':summary,'geometry_summary':gs,'paired_deltas':paired(a1,runs,a),'negative_controls':checks,'runs':runs,'geometry':geo,'folds':folds,'oof_predictions':oof,'protocol':{'decomposition':'Training paired centroid cross covariance SVD, complete orthogonal basis; no whitening. Shared k highest covariance directions; private orthogonal complement retained exactly. Full spectral 24 and structure 32 PCA dimensions retained for selective method.','alignment':'Train square tied linear AE on shared spectral coordinates only; private untouched. Full PCA alignment historical control plus rotated full alignment in the identical SVD basis (directions outside shared block are aligned only for this control). Equal Item weights. Lambda scale differs across subspace sizes; compare matched lambda and achieved reconstruction/rank.','probes':'Ridge standardization per coordinate; orthogonal rotation may change regularization. Isotropic ridge control uses scalar-scaled blocks and proves rotation-only invariance. RBF fixed alpha and gamma=1/d. Interaction adds k paired products of train-standardized shared coordinates; not proof of information-theoretic synergy.','reliability':'D3 B-only correction + PE, retains original D strings; D4 masks D, D5 masks C+D; all spectra used for FTIR, masked test falls back to corresponding FTIR-only predictor.','primary':'Prespecified k/lambda/mode; sweeps exploratory; no best-condition selection reported as independent test.','limits':['Shared/private are operational covariance subspaces, not identifiable redundant/unique information.','No sample-level property labels; cannot test within-Item target relevance.','No independent confirmation of name-derived PSMILES.','Repeated CV seeds are dependent; SD is descriptive, not independent confidence interval.','Nonlinear interactions may improve generalization without proving synergy.','Fixed regularization and covariance direction selection are model-dependent.']}}
    out.mkdir(parents=True,exist_ok=True);stem='4_latent_3_co2_shared_private_decomposition';plot(out/(stem+'.png'),report,a);(out/(stem+'.json')).write_text(json.dumps(a2.clean(report),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');print('[done]',out,flush=True)

if __name__=='__main__':main()
