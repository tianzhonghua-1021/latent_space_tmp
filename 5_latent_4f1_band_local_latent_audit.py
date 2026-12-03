#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4f: fold-local spectral anchor experiments. Requires unchanged Stage 3e."""
from __future__ import annotations
import argparse, importlib.util, itertools, json, warnings
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PARENT='5_latent_3e_property_aligned_latent_manifold.py'
COL=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']; EPS=1e-12
BANDS=[(1120,1200),(1740,1800),(3200,3400)]; BL=['1120-1200','1740-1800','3200-3400','Joint']
SRC=['RDKit','Polymer','Chain']; COMB=[(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
CN=['+'.join(SRC[i] for i in c) for c in COMB]

def parent():
    p=Path(__file__).resolve().with_name(PARENT)
    s=importlib.util.spec_from_file_location('stage3e',p);e=importlib.util.module_from_spec(s);s.loader.exec_module(e);return e

def args(e):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--input-1a',type=Path);p.add_argument('--input-3a',type=Path);p.add_argument('--out-dir',type=Path)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=e.SEEDS);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=e.ALPHAS);p.add_argument('--translator-alphas',nargs='+',type=float,default=[.01,.1,1.,10.]);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.);p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--reference-4e',type=Path);p.add_argument('--replot-json',type=Path)
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_'+STAGE+('_self_test_outputs' if a.self_test else '_outputs'))
    for k in ['alphas','translator_alphas']:
        v=sorted(set(getattr(a,k)));setattr(a,k,v)
        if not v or not np.isfinite(v).all() or min(v)<=0:p.error('Invalid '+k)
    if min(a.outer_folds,a.inner_folds)<2 or a.bootstrap<0 or a.threads<1 or a.plot_dpi<72 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0:p.error('Invalid parameters')
    return a

def data(a,e):
    if a.self_test:
        d=e.synthetic();wn=np.linspace(400,4400,401);rng=np.random.default_rng(31);u=d['A'][3][:,0];v=d['A'][5][:,0];d['A'][0]=rng.normal(0,.08,(len(u),len(wn)))+u[:,None]*np.exp(-((wn-1160)/30)**2)+v[:,None]*np.exp(-((wn-1770)/20)**2)+(u+v)[:,None]*np.exp(-((wn-3300)/55)**2)
    else:
        d=e.load(a);j=e.read(a.input_1a);wn=np.asarray(j['FTIR_grid_cm1'],float);ix={str(k):i for i,k in enumerate(j['cohort']['item_ids'])};rows=[ix[str(k)] for k in d['ids']]
        if not np.array_equal(np.asarray(j['reconstructed_Item_blocks']['FTIR'],float)[rows],d['A'][0],equal_nan=True):raise ValueError('FTIR row/column mapping mismatch')
    if wn.shape!=(d['A'][0].shape[1],) or not np.isfinite(wn).all() or np.any(np.diff(wn)<=0):raise ValueError('Invalid exact FTIR grid')
    bands=[np.flatnonzero((wn>=lo)&(wn<hi)) for lo,hi in BANDS]
    if min(map(len,bands))<3:raise ValueError('Too few anchor grid points')
    ref=a.reference_4e or a.root/'5_latent_4e_outputs/5_latent_4e_band_resolved_property_information_audit.json';audit={'status':'not supplied','path':str(ref)}
    if not a.self_test and (a.reference_4e or ref.is_file()):
        r=e.read(ref);c=r['cohort'];p=r['parameters'];same=(list(d['ids'])==c['item_ids'] and list(d['groups'])==c['canonical_groups'] and np.allclose(d['y'],c['CO2_log10_barrer'],atol=1e-8,rtol=0))
        if not same:raise ValueError('4e cohort mismatch')
        for k in ['seeds','outer_folds','inner_folds','scaling_mode','scale_floor_relative','z_limit']:
            if p[k]!=getattr(a,k):raise ValueError('4e setting mismatch: '+k)
        fold=np.full((len(a.seeds),len(d['y'])),-1,int)
        for s,seed in enumerate(a.seeds):
            for f,(_,te) in enumerate(e.splits(d['groups'],np.arange(len(d['y'])),a.outer_folds,seed)):fold[s,te]=f
        if not np.array_equal(fold,r['oof']['outer_fold_id']):raise ValueError('4e split mismatch')
        if not np.allclose(wn,r['spectral_grid']['wavenumbers_cm_inverse'],rtol=0,atol=1e-4):raise ValueError('4e grid mismatch')
        audit={'status':'cohort/grid/folds/settings matched','path':str(ref),'sha256':e.sha(ref),'source_hash_match':{k:r['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']}}
        if not all(audit['source_hash_match'].values()):warnings.warn('4e source hashes differ; comparison is matched cohort/folds only')
    return d,wn,bands,audit

def gram(z,t):return z@z.T,t@z.T,np.sum(t*t,axis=1)
def center(k):
    K,C,d=k;m=K.mean(0);v=m.mean();return K-m[:,None]-m[None,:]+v,C-C.mean(1)[:,None]-m[None,:]+v,d-2*C.mean(1)+v

def unit(k):
    q=np.trace(k[0])/len(k[0]);return tuple(x/max(q,EPS) for x in k)
def mix(ks,weights=None):
    w=np.ones(len(ks))/len(ks) if weights is None else np.asarray(weights);return tuple(sum(v*k[j] for v,k in zip(w,ks)) for j in range(3))
def rbf(z,t):
    dis=pdist(z,'sqeuclidean');pos=dis[dis>EPS];gamma=1/max(np.median(pos) if len(pos) else 1.,EPS)
    return np.exp(-gamma*cdist(z,z,'sqeuclidean')),np.exp(-gamma*cdist(t,z,'sqeuclidean')),np.ones(len(t))
def eig(k):return np.linalg.eigh((k+k.T)/2)
def multi(k,yy,alpha):
    K,C,_=k;l,u=eig(K);m=yy.mean(0);dual=u@((u.T@(yy-m))/(np.maximum(l,0)[:,None]+alpha));return K@dual+m,C@dual+m

def path(k,y,a,e):return e.ridge_path(k[0],k[1],y,a.alphas)[0]
def source_kernels(d,tr,te,a,e):
    z=[e.prepare(d['A'][i],tr,te,d['coverage'][i],a)['hd'] for i in (3,4,5)]
    return [[unit(center(gram(*q))),unit(center(rbf(*q)))] for q in z]
def target(d,bands,tr,te,a,e):
    out=[]
    for ix in bands:
        q=e.prepare(d['A'][0][:,ix],tr,te,d['coverage'][0],a);z,t=q['hd'];_,s,V=np.linalg.svd(z,full_matrices=False);out.append((z,t,V,q['feature_indices'],s))
    return out

def ad_pct(k,g):
    K,C,diag=k;dist=np.maximum(0,np.diag(K)[:,None]+np.diag(K)[None,:]-2*K);dist[g[:,None]==g[None,:]]=np.inf;near=np.sqrt(dist.min(1));ref=np.sort([np.median(near[g==v]) for v in np.unique(g)]);test=np.sqrt(np.maximum(0,diag[:,None]+np.diag(K)[None,:]-2*C).min(1));return np.searchsorted(ref,test,side='right')/len(ref)

def ad_summary(y,P,AD,tail,e,ref=0,selected=-1):
    # P,AD [seed,context,model,item], same baseline masks for all model comparisons.
    ns,nc,nm,n=P.shape;cuts=np.array([.25,.5,.75,.9,.95,1.]);drops=[0,1,3,5,10];cov=np.zeros((ns,nc,len(cuts)));risk=np.full((ns,nc,nm,len(cuts),2),np.nan);quart=np.full((ns,nc,nm,4),np.nan);bias=np.full((ns,nc,nm,3),np.nan);rho=np.full((ns,nc,nm),np.nan);post=np.full((ns,nc,nm,len(drops)),np.nan);err=P-y;se=err**2;share=np.zeros((nc,nm,3));item=se.mean(0);item/=np.maximum(item.sum(-1,keepdims=True),EPS);top=np.argsort(-item[:,selected],axis=1)
    for s in range(ns):
        for c in range(nc):
            r=AD[s,c,ref];q=np.minimum((r*4).astype(int),3)
            for j,cut in enumerate(cuts):
                m=r<=cut;cov[s,c,j]=m.mean()
                for k in range(nm):
                    if m.sum()>=2:risk[s,c,k,j]=e.metrics(y[m],P[s,c,k,m])[:2]
            for k in range(nm):
                rho[s,c,k]=e.rho(AD[s,c,k],abs(err[s,c,k]))
                for j in range(4):
                    if (q==j).any():quart[s,c,k,j]=abs(err[s,c,k,q==j]).mean()
                for j in range(3):
                    m=tail[s]==j;share[c,k,j]+=se[s,c,k,m].sum()
                    if m.any():bias[s,c,k,j]=err[s,c,k,m].mean()
                for j,drop in enumerate(drops):
                    m=np.ones(n,bool);m[top[c,:drop]]=False
                    if m.sum()>1:post[s,c,k,j]=e.metrics(y[m],P[s,c,k,m])[0]
    share/=np.maximum(share.sum(-1,keepdims=True),EPS)
    return dict(cuts=cuts,coverage=e.mean_sd(cov),risk=e.mean_sd(risk),quartile_MAE=e.mean_sd(quart),target_SSE_share=share,target_bias=e.mean_sd(bias),AD_error_rho=e.mean_sd(rho),item_SSE_share=item,top_item_indices=top[:,:10],posthoc_drops=drops,posthoc_R2=e.mean_sd(post))

def base_result(d,wn,bands,a,e,ref,folds,tail):
    return dict(experiment=NAME,revision='1',target=a.target,source=d['source'],reference_4e=ref,parent_sha256=e.sha(Path(__file__).with_name(PARENT)),parameters={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','translator_alphas','bootstrap','scaling_mode','scale_floor_relative','z_limit']},cohort=dict(item_ids=d['ids'],canonical_groups=d['groups'],CO2_log10_barrer=d['y'],n_items=len(d['y']),n_canonical_groups=len(np.unique(d['groups']))),spectral_grid=dict(wavenumbers_cm_inverse=wn,anchors=BANDS,indices=bands),oof=dict(outer_fold_id=folds,target_tail=tail))

def summary(P,y,g,e,a):
    met=np.array([[[e.metrics(y,p) for p in c] for c in s] for s in P]);delta=met[:,:,:,0]-met[:,:,0:1,0];ci=[e.group_boot(y,g,P[:,i],np.broadcast_to(P[:,i,0:1],P[:,i].shape),a.bootstrap) for i in range(P.shape[1])];return dict(metrics_per_seed=met,metrics=e.mean_sd(met),delta_R2=e.mean_sd(delta),ci95_vs_baseline=ci)

def heat(ax,z,xt,yt,title,fmt='.2f',cmap='RdBu_r',vmin=None,vmax=None):
    z=np.asarray(z,float);im=ax.imshow(z,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax);ax.set_xticks(range(len(xt)),xt,rotation=30,ha='right');ax.set_yticks(range(len(yt)),yt);ax.set_title(title,loc='left');ax.figure.colorbar(im,ax=ax,fraction=.04,pad=.02)
    for i,j in np.ndindex(z.shape):
        if np.isfinite(z[i,j]):ax.text(j,i,format(z[i,j],fmt),ha='center',va='center',fontsize=7,color='#222222',bbox=dict(facecolor='white',alpha=.45,edgecolor='none',pad=.4))
def plot_ad(ax,r,ctx,models):
    p=r['panel_data']['application_domain'];m=np.array(p['risk']['mean'],float);sd=np.array(p['risk']['sd'],float);cov=np.array(p['coverage']['mean'],float);c=ctx;colors=[COL[0],COL[2]];inds=[0,len(models)-1]
    for jj,k in enumerate(inds):
        for q in range(2):
            x=cov[c]*100;y=m[c,k,:,q];s=sd[c,k,:,q];ax[q].plot(x,y,'o-',color=colors[jj],label=models[k]);ax[q].fill_between(x,y-s,y+s,color=colors[jj],alpha=.12)
        ax[2].plot(np.arange(4),np.array(p['quartile_MAE']['mean'],float)[c,k], 'o-',color=colors[jj],label=models[k])
        ax[5].plot(p['posthoc_drops'],np.array(p['posthoc_R2']['mean'],float)[c,k], 'o-',color=colors[jj],label=models[k])
    for q,lab in enumerate(['Subset R$^2$','Subset MAE']):ax[q].set(xlabel='Retained coverage (%)',ylabel=lab);ax[q].legend();ax[q].set_title(f'AD | {lab}',loc='left')
    ax[2].set_xticks(range(4),['Q1 near','Q2','Q3','Q4 far']);ax[2].set(ylabel='MAE',title='AD | Error by reference distance');ax[2].legend()
    z=np.asarray(p['target_SSE_share'])[c,inds]*100;bottom=np.zeros(2)
    for j,l in enumerate(['Low tail','Central','High tail']):ax[3].bar(range(2),z[:,j],bottom=bottom,color=COL[[0,2,1][j]],label=l);bottom+=z[:,j]
    ax[3].set_xticks(range(2),[models[k] for k in inds]);ax[3].set(ylabel='SSE share (%)',title='Target extremes');ax[3].legend()
    ids=np.asarray(r['cohort']['item_ids']);top=np.asarray(p['top_item_indices'])[c];ax[4].bar(range(len(top)),np.asarray(p['item_SSE_share'])[c,-1,top]*100,color=COL[3]);ax[4].set_xticks(range(len(top)),ids[top],rotation=45);ax[4].set(ylabel='SSE share (%)',title='Largest-error Items | selected')
    ax[5].set(xlabel='Highest-error Items omitted (post hoc)',ylabel='Subset R$^2$',title='Error influence (not validation)');ax[5].legend()
    for q in [0,5]:ax[q].axhline(.7,color=COL[0],ls=':',lw=.8)

def main():
    e=parent();a=args(e);font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png');js=a.out_dir/(NAME+'.json')
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Wrong JSON experiment')
        draw(r,png,a);return
    with threadpool_limits(limits=a.threads):
        d,wn,bands,ref=data(a,e);r=fit(d,wn,bands,ref,a,e)
    r['plot_style']=dict(palette=COL,font_requested='Arial',font_actual=font,dpi=a.plot_dpi);r=e.clean(r);buf=json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(buf)>10_000_000:raise ValueError(f'JSON exceeds 10 MB: {len(buf)}')
    draw(r,png,a);js.write_bytes(buf);print(f'Wrote {png} and {js} ({len(buf):,} bytes)',flush=True)
STAGE='4f1';NAME='5_latent_4f1_band_local_latent_audit'
REPS=['PCA1','PCA3','HD']; CONF=[(r,k) for r in range(3) for k in range(2)]; CONFIG=[f'{REPS[r]} { ["Linear","RBF"][k]}' for r,k in CONF]
MODELS=['Source HD','Measured oracle']+CONFIG+['Recovery-selected']

def eval_fold(d,bands,tr,te,a,e):
    ts=target(d,bands,tr,te,a,e);ks=source_kernels(d,tr,te,a,e);y=d['y'];na=len(a.alphas);nt=len(a.translator_alphas);nc=len(COMB)
    # All target columns are trained in common fold-local standardized spectral coordinates.
    z=[q[0] for q in ts];t=[q[1] for q in ts];ytr=y[tr];truth=np.concatenate(t,axis=1);dims=[q.shape[1] for q in z];edges=np.r_[0,np.cumsum(dims)]
    zjoint=np.concatenate(z,axis=1)/np.sqrt(3);tjoint=np.concatenate(t,axis=1)/np.sqrt(3);oracle=path(gram(zjoint,tjoint),ytr,a,e)
    # Readout fitted only to measured training anchors. No in-sample translated feature stacking.
    readouts=[]
    for Z in z+[zjoint]:
        K=Z@Z.T;l,u=eig(K);du=u@((u.T@(ytr-ytr.mean()))[:,None]/(np.maximum(l,0)[:,None]+np.array(a.alphas)[None,:]));readouts.append(Z.T@du)
    rec=np.empty((nc,6,nt,len(te),3));pred=np.empty((nc,6,nt,len(te),4,na));base=np.empty((nc,2,len(te),na));recovered={};spectral_base=np.stack([np.sum(v*v,axis=1) for v in t],axis=1)
    # Precompute projected measured training targets; PCA uses fold-local SVD only.
    proj=[]
    for rr in range(3):
        blocks=[]
        for Z,T,V,_,_ in ts:
            B=V[:min((1,3)[rr],len(V))] if rr<2 else None;blocks.append(Z@B.T@B if B is not None else Z)
        proj.append(np.concatenate(blocks,axis=1))
    for c,comb in enumerate(COMB):
        for k in range(2):
            K=mix([ks[i][k] for i in comb]);base[c,k]=path(K,ytr,a,e);l,u=eig(K[0]);cross=K[1]@u
            for rr in range(3):
                ci=rr*2+k;Y=proj[rr];mu=Y.mean(0);U=u.T@(Y-mu)
                for aa,al in enumerate(a.translator_alphas):
                    F=cross@(U/(np.maximum(l,0)[:,None]+al))+mu;parts=[F[:,edges[j]:edges[j+1]] for j in range(3)];recovered[c,ci,aa]=parts
                    for b,(f,v) in enumerate(zip(parts,t)):rec[c,ci,aa,:,b]=np.sum((f-v)**2,axis=1);pred[c,ci,aa,:,b]=f@readouts[b]+ytr.mean()
                    pred[c,ci,aa,:,3]=(F/np.sqrt(3))@readouts[3]+ytr.mean()
    return dict(ts=ts,ks=ks,rec=rec,pred=pred,base=base,oracle=oracle,recovered=recovered,spectral_base=spectral_base)

def fit(d,wn,bands,ref,a,e):
    y,g=d['y'],d['groups'];n=len(y);ns=len(a.seeds);nc=len(COMB);nm=len(MODELS);nt=len(a.translator_alphas);na=len(a.alphas)
    P=np.full((ns,nc,nm,n),np.nan);AD=P.copy();R=np.full((ns,nc,7,n,3),np.nan);SB=np.full((ns,n,3),np.nan);single=np.full((ns,nc,4,n),np.nan);folds=np.full((ns,n),-1,int);tail=folds.copy();records=[];point_num=np.zeros((ns,nc,3,max(map(len,bands))));point_den=point_num.copy();point_count=point_num.copy();var=[]
    for s,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            rec_loss=np.zeros((nc,6,nt));prop_loss=np.zeros((nc,6,nt,4,na));base_loss=np.zeros((nc,2,na));oracle_loss=np.zeros(na)
            for it,iv in e.splits(g,tr,a.inner_folds,seed*1009+fi*37+17):
                q=eval_fold(d,bands,it,iv,a,e);rec_loss+=q['rec'].sum((3,4));prop_loss+=((q['pred']-y[iv][None,None,None,:,None,None])**2).sum(3);base_loss+=((q['base']-y[iv][None,None,:,None])**2).sum(2);oracle_loss+=((q['oracle']-y[iv,None])**2).sum(0)
            ta=rec_loss.argmin(2);choice=np.argmin(rec_loss.min(2),axis=1);q=eval_fold(d,bands,tr,te,a,e);folds[s,te]=fi;lo,hi=np.quantile(y[tr],[.1,.9]);tail[s,te]=np.where(y[te]<lo,0,np.where(y[te]>hi,2,1));SB[s,te]=q['spectral_base'];vr=[]
            for z,t,V,ix,sv in q['ts']:vr.append([np.sum(sv[:k]**2)/np.sum(sv**2) for k in [1,3]])
            var.append(vr);record={'seed':seed,'fold':fi,'chosen':[]}
            for c,comb in enumerate(COMB):
                bk,ba=np.unravel_index(base_loss[c].argmin(),base_loss[c].shape);basek=mix([q['ks'][i][bk] for i in comb]);basead=ad_pct(basek,g[tr]);P[s,c,0,te]=q['base'][c,bk,:,ba];AD[s,c,0,te]=basead;oa=oracle_loss.argmin();P[s,c,1,te]=q['oracle'][:,oa];AD[s,c,1,te]=basead
                info=[]
                for ci,(rr,k) in enumerate(CONF):
                    aa=ta[c,ci];pa=prop_loss[c,ci,aa].argmin(-1);P[s,c,ci+2,te]=q['pred'][c,ci,aa,:,3,pa[3]];AD[s,c,ci+2,te]=ad_pct(mix([q['ks'][i][k] for i in comb]),g[tr]);R[s,c,ci,te]=q['rec'][c,ci,aa];info.append(dict(translator_alpha=a.translator_alphas[aa],property_alphas=[a.alphas[z] for z in pa]))
                    if ci==choice[c]:
                        P[s,c,-1,te]=P[s,c,ci+2,te];AD[s,c,-1,te]=AD[s,c,ci+2,te];R[s,c,-1,te]=R[s,c,ci,te]
                        for b in range(4):single[s,c,b,te]=q['pred'][c,ci,aa,:,b,pa[b]]
                        for b,(f,(_,t,_,ix,_)) in enumerate(zip(q['recovered'][c,ci,aa],q['ts'])):
                            point_num[s,c,b,ix]+=((f-t)**2).sum(0);point_den[s,c,b,ix]+=(t*t).sum(0);point_count[s,c,b,ix]+=len(te)
                record['chosen'].append(dict(source=CN[c],base_kernel=['Linear','RBF'][bk],base_alpha=a.alphas[ba],oracle_alpha=a.alphas[oa],selected_config=CONFIG[choice[c]],configs=info))
            records.append(record);print(f'[{STAGE}] seed {seed}, fold {fi+1}/{a.outer_folds}',flush=True)
    assert np.isfinite(P).all() and np.isfinite(R).all() and np.isfinite(AD).all()
    recovery=1-R.sum(3)/np.maximum(SB.sum(1)[:,None,None,:],EPS);point=1-np.divide(point_num,point_den,out=np.full_like(point_num,np.nan),where=point_den>EPS);singmet=np.array([[[e.metrics(y,p) for p in cc] for cc in ss] for ss in single]);r=base_result(d,wn,bands,a,e,ref,folds,tail);r['fold_records']=records;r['oof'].update(predictions=P,AD_percentiles=AD,recovery_SSE=R,spectral_mean_reference_SSE=SB,band_property_predictions=single);r['panel_data']=dict(contexts=CN,models=MODELS,configs=CONFIG+['Recovery-selected'],bands=BL,recovery_R2=e.mean_sd(recovery),recovery_R2_per_seed=recovery,point_recovery_R2=e.mean_sd(point),point_counts=point_count,point_SSE=point_num,point_reference_SSE=point_den,PCA_energy=e.mean_sd(var),band_property_metrics=e.mean_sd(singmet),**summary(P,y,g,e,a),application_domain=ad_summary(y,P,AD,tail,e));r['limitations']=['Spectral R2 uses fold-local standardized/clipped target coordinates and training-mean reference, not raw absorbance R2. PCA candidates reconstruct the entire local window; directions fit only on training rows.','Translator kernel and alpha selected by joint spectral reconstruction error, not by held-out CO2; property alpha independently chosen in inner CV. Readout trained on measured anchors and applied to translated test anchors, deliberately testing transfer without stacked train predictions. Measured oracle uses real test spectra and is a diagnostic, not structure-only prediction.','Equal-weight additive source kernels; centered and trace-normalized Linear/RBF, fixed median RBF bandwidth. No claim of matching 4e Chain mixture.','Fixed historical anchors are hypotheses on reused cohort; conditional group bootstrap ignores refitting/selection uncertainty. AD uses train group nearest-neighbor reference; oracle shares baseline source AD. Posthoc deletion not validation.'];return r

def draw(r,png,a):
    p=r['panel_data'];fig,ax=plt.subplots(5,3,figsize=(16,19),constrained_layout=True);ax=ax.ravel();m=np.array(p['metrics']['mean']);s=np.array(p['metrics']['sd']);rec=np.array(p['recovery_R2']['mean']);
    heat(ax[0],rec[:,-1],BL[:3],CN,'(a) Selected spectral recovery R$^2$',vmin=-1,vmax=1)
    heat(ax[1],rec[:,:6].mean(-1),CONFIG,CN,'(b) Recovery | mean across anchors',vmin=-1,vmax=1)
    heat(ax[2],m[:,:,0],MODELS,CN,'(c) CO2 OOF R$^2$ | structure vs oracle',vmin=-.2,vmax=.7)
    heat(ax[3],np.array(p['band_property_metrics']['mean'])[:,:,0],BL,CN,'(d) Translated anchor property R$^2$',vmin=-.2,vmax=.7)
    ci=np.asarray(p['ci95_vs_baseline'],float);v=m[:,-1,0]-m[:,0,0];ax[4].bar(range(len(CN)),v,color=COL[2]);
    if ci.ndim==3:
        ax[4].vlines(range(len(CN)),ci[:,-1,0],ci[:,-1,1],color=COL[3]);ax[4].scatter(range(len(CN)),v,color=COL[3],s=10)
    ax[4].set_xticks(range(len(CN)),CN,rotation=30,ha='right');ax[4].axhline(0,color=COL[3],lw=.8);ax[4].set_title('(e) Transfer minus source HD | paired CI',loc='left');ax[4].set_ylabel('Delta R$^2$')
    v=np.array(p['PCA_energy']['mean']);ax[5].bar(np.arange(3)-.18,v[:,0],.35,color=COL[0],label='PCA1');ax[5].bar(np.arange(3)+.18,v[:,1],.35,color=COL[1],label='PCA3');ax[5].set_xticks(range(3),BL[:3]);ax[5].set_title('(f) Local PCA energy',loc='left');ax[5].legend();ax[5].set_ylim(0,1.05)
    pts=np.array(p['point_recovery_R2']['mean'],float);wn=np.array(r['spectral_grid']['wavenumbers_cm_inverse']);
    for b in range(3):
        ix=r['spectral_grid']['indices'][b];x=wn[ix];q=ax[6+b];
        for c in [0,1,2,6]:q.plot(x,pts[c,b,:len(ix)],'o-',ms=2,label=CN[c],color=COL[c if c<3 else 3]);
        q.axhline(0,color=COL[3],lw=.6);q.set(xlabel=r'Wavenumber (cm$^{-1}$)',ylabel='Spectral R$^2$',title=f'({chr(103+b)}) {BL[b]} | point recovery');q.legend(fontsize=7)
    plot_ad(ax[9:15],r,6,MODELS)
    for i,q in enumerate(ax[9:],9):q.set_title(f'({chr(97+i)}) '+q.get_title(),loc='left')
    fig.suptitle(f'5_latent | Stage 4f1: Band-local latent recovery and property transfer | {r["cohort"]["n_items"]} Items / {r["cohort"]["n_canonical_groups"]} groups\nNested grouped CV | AD panels: all three source spaces; fixed OOF group CI',fontweight='bold',fontsize=14);fig.savefig(png,dpi=a.plot_dpi);plt.close(fig)

if __name__=='__main__':main()
