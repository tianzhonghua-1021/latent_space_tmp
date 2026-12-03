#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3f: validate property axes using genuine held-out polymer pairs.
Requires the unchanged 3e Python script alongside this file. Reuses its exact
fold preprocessing and fitted teacher hyperparameters, verified against 3e OOF.
No new tuning, no pairwise regression, no cross-fold coordinate subtraction.
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, LinearSegmentedColormap
from matplotlib.patches import Patch
import importlib.util

NAME='5_latent_3f_property_direction_differential_validation'
E_NAME='5_latent_3e_property_aligned_latent_manifold'
SPACES=['FTIR full','FTIR fine_core','FTIR fine_full','RDKit','Polymer','Chain']
SHORT=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain']
PALETTE=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']
INK='#3C5488'; EPS=1e-12; LIMIT=10_000_000
AXES=['Active1','Ridge1','PCA1']; SUBSETS=['All','Local','Far','Local large delta']
FIELDS=['delta_active_sd','delta_ridge_sd','delta_pca_sd','distance_over_train_median','orthogonal_distance_over_train_median','active_cosine','ridge_cosine','local','far']

def module(path):
    if not path.is_file():raise FileNotFoundError(f'Require original 3e script: {path}')
    spec=importlib.util.spec_from_file_location('latent3e',path);e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e);return e

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4)
    for k in ['1a','3a','3e']:p.add_argument('--input-'+k,type=Path)
    p.add_argument('--script-3e',type=Path,default=Path(__file__).resolve().with_name(E_NAME+'.py'))
    p.add_argument('--out-dir',type=Path);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--local-quantile',type=float,default=.25);p.add_argument('--far-quantile',type=float,default=.75)
    p.add_argument('--large-delta',type=float,default=1.,help='Local large-property-difference pair threshold, log10 Barrer')
    p.add_argument('--min-delta',type=float,default=1e-8,help='Exclude property ties from directional metrics only')
    p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--replot-json',type=Path)
    a=p.parse_args();a.root=a.root.resolve()
    if not (0<a.local_quantile<a.far_quantile<1) or a.bootstrap<0 or a.threads<1 or not 0<=a.min_delta<a.large_delta or a.plot_dpi<72:p.error('Invalid settings')
    for k,n in [('1a','5_latent_1a_data_space_audit'),('3a','5_latent_3a_common_scale_geometry'),('3e',E_NAME)]:
        if getattr(a,'input_'+k) is None:setattr(a,'input_'+k,a.root/('5_latent_'+k+'_outputs')/(n+'.json'))
    a.out_dir=a.out_dir or a.root/('5_latent_3f_self_test_outputs' if a.self_test else '5_latent_3f_outputs');return a

def reference(e,a):
    if a.self_test:
        a.seeds=[40,42];a.outer_folds=4;a.inner_folds=3;a.teacher_folds=3;a.alphas=[.01,.1,1.,10.];a.gamma_factors=[.125,.5,2.];a.scaling_mode='stable';a.scale_floor_relative=.001;a.z_limit=5.;a.tangent_neighbors=25
        return e.synthetic(),None
    j=e.read(a.input_3e);p=j['parameters']
    if j['experiment']!=E_NAME or j['target']!=a.target or p['scaling_mode']!='stable':raise ValueError('Require stable 3e reference')
    for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit','tangent_neighbors']:setattr(a,k,p[k])
    d=e.load(a);c=j['cohort']
    if c['item_ids']!=d['ids'].tolist() or c['canonical_groups']!=d['groups'].tolist() or not np.allclose(c['CO2_log10_barrer'],d['y'],atol=1e-10,rtol=0):raise ValueError('3e cohort mismatch')
    if any(j['source'][k]['sha256']!=d['source'][k]['sha256'] for k in ['1a','3a']):raise ValueError('3e source hash mismatch')
    return d,j

def symmetric_rho(x,y):
    """Both orientations of every pair, so arbitrary Item ordering cannot change rho."""
    if len(x)<2:return np.nan
    x=np.r_[x,-x];y=np.r_[y,-y];rx=rankdata(x);ry=rankdata(y);rx-=rx.mean();ry-=ry.mean();den=np.linalg.norm(rx)*np.linalg.norm(ry)
    return float(rx@ry/den) if den>EPS else np.nan

def rho(x,y):
    if len(x)<3:return np.nan
    x=rankdata(x);y=rankdata(y);x-=x.mean();y-=y.mean();den=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/den) if den>EPS else np.nan

def hit(ds,dy):
    z=np.sign(ds)*np.sign(dy);return np.where(abs(ds)<=EPS,.5,(z>0).astype(float))

def masks(v,dy,a):
    valid=abs(dy)>a.min_delta;local=v[:,7]>.5;far=v[:,8]>.5
    return [valid,valid&local,valid&far,valid&local&(abs(dy)>=a.large_delta)]

def nanmean(x,axis=0):
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);return np.nanmean(x,axis=axis)

def summary(pairs,values,y,g,a):
    """Seed-level metrics; bootstrap entire canonical nodes with product endpoint weights.
    Same node weights across all seeds and spaces; fixed axes, fixed observed pairs.
    """
    S=len(pairs);M=np.full((S,6,4,3,2),np.nan);counts=np.zeros((S,6,4),int);rel=np.full((S,6,3),np.nan);cos=np.full((S,6,2),np.nan)
    uniq,gi=np.unique(g,return_inverse=True);rng=np.random.default_rng(3106)
    B=a.bootstrap;draws=rng.multinomial(len(uniq),np.full(len(uniq),1/len(uniq)),size=B) if B else None
    boot=np.full((B,S,6,4,3),np.nan)
    for s,(ij,V) in enumerate(zip(pairs,values)):
        ii,jj=ij.T;dy=y[jj]-y[ii];valid=abs(dy)>a.min_delta
        for k in range(6):
            v=V[:,k,:];dist=v[:,3];orth=v[:,4]
            rel[s,k]=[rho(dist,abs(dy)),rho(orth,abs(dy)),rho(abs(v[:,0]),abs(dy))]
            for j in range(2):
                m=valid&np.isfinite(v[:,5+j]);cos[s,k,j]=nanmean(v[m,5+j]*np.sign(dy[m])) if m.any() else np.nan
            for u,m in enumerate(masks(v,dy,a)):
                counts[s,k,u]=m.sum()
                if not m.any():continue
                H=np.column_stack([hit(v[m,j],dy[m]) for j in range(3)])
                M[s,k,u,:,0]=H.mean(0)
                M[s,k,u,:,1]=[symmetric_rho(v[m,j],dy[m]) for j in range(3)]
                if B:
                    # Group/node bootstrap, repeated pairs never independently resampled.
                    for start in range(0,B,128):
                        W=draws[start:start+128,gi[ii[m]]]*draws[start:start+128,gi[jj[m]]];den=W.sum(1)
                        boot[start:start+len(W),s,k,u,:]=np.divide(W@H,den[:,None],out=np.full((len(W),3),np.nan),where=den[:,None]>0)
    mu=nanmean(M);sd=np.nanstd(M,axis=0,ddof=1 if S>1 else 0)
    ci=None;contrast=None
    if B:
        bb=nanmean(boot,axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);ci=np.nanquantile(bb,[.025,.975],axis=0).transpose(1,2,3,0)
            contrast=np.nanquantile(bb[:,:,:,0]-bb[:,:,:,1],[.025,.975],axis=0).transpose(1,2,0)
    # Compare only identically defined all-pair subsets across spaces.
    agree=np.zeros((S,6,6));rank=np.zeros_like(agree)
    for s,(ij,V) in enumerate(zip(pairs,values)):
        for k in range(6):
            for l in range(6):
                x=V[:,k,0];z=V[:,l,0];agree[s,k,l]=np.mean(np.where((abs(x)<=EPS)|(abs(z)<=EPS),.5,np.sign(x)==np.sign(z))) if k!=l else 1.;rank[s,k,l]=symmetric_rho(x,z)
    return {'metrics_per_seed':M,'mean':mu,'seed_sd':sd,'pair_counts':counts,'accuracy_CI':ci,'active_minus_ridge_accuracy_CI':contrast,'distance_property_rho_per_seed':rel,'distance_property_rho_mean':nanmean(rel),'oriented_cosine_mean':nanmean(cos),'cross_space_active_direction_agreement':nanmean(agree),'cross_space_delta_rho':nanmean(rank)}

def fit(e,d,j,a):
    y=d['y'];g=d['groups'];n=len(y);pairs=[];values=[];fold_ids=[];records=[];audit=[];profiles=[]
    byfold={(r['seed'],r['fold']):r for r in j['outer_folds']} if j else {}
    if j and len(byfold)!=len(a.seeds)*a.outer_folds:raise ValueError('Unexpected 3e fold count')
    refpred=np.asarray(j['oof']['predictions'],float) if j else None;refscore=np.asarray(j['panel_data']['OOF_axis_scores'],float) if j else None
    maxdiff=np.zeros(3)
    for si,seed in enumerate(a.seeds):
        ip=[];vp=[];fp=[];pro=[{key:np.zeros(d['A'][k].shape[1]) for key in ['diff_sum','contrib_sum','count']} for k in range(3)];fd=np.full(n,-1,int)
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            print(f'[3f] seed={seed} fold={fi+1}/{a.outer_folds}',flush=True);fd[te]=fi
            ref=byfold.get((seed,fi));
            if j and (ref is None or ref['train_indices']!=tr.tolist() or ref['test_indices']!=te.tolist()):raise ValueError('3e fold mismatch')
            ia,ib=np.triu_indices(len(te),1);ok=g[te[ia]]!=g[te[ib]];ia=ia[ok];ib=ib[ok];ij=np.c_[te[ia],te[ib]];dy=y[ij[:,1]]-y[ij[:,0]];V=np.empty((len(ia),6,len(FIELDS)))
            for k,name in enumerate(SPACES):
                X=d['A'][k];q=e.prepare(X,tr,te,d['coverage'][k],a);Z,T=q['hd']
                if ref:
                    rr=ref['spaces'][name];f,al,la=rr['teacher_gamma_factor'],rr['teacher_alpha'],rr['linear_alpha']
                else:
                    h,l,ll,_,_=e.tune_teacher(X,y,g,tr,d['coverage'][k],a,seed*1009+fi*37+17,a.inner_folds);f,al,la=a.gamma_factors[h],a.alphas[l],a.alphas[ll]
                b=e.coordinates(Z,T,y[tr],f,al,la);u,w=b['u'],b['w'];pc=e.orient(b['P'][0],Z,y[tr]);axes=np.vstack([u,w,pc]);sc=(Z@axes.T).std(0)
                if np.any(sc<=EPS):raise ValueError('Degenerate property axis')
                ts=(T@axes.T-(Z@axes.T).mean(0))/sc
                if j:
                    delta=[np.max(abs(b['hd_pred']-refpred[si,k,0,te])),np.max(abs(b['linear_pred']-refpred[si,k,8,te])),np.max(abs(ts[:,0]-refscore[si,k,te]))];maxdiff=np.maximum(maxdiff,delta)
                    if max(delta)>1e-7:raise ValueError(f'3e reproduction failed {name}: {delta}')
                dz=T[ib]-T[ia];dist=np.linalg.norm(dz,axis=1);proj=dz@axes.T;orth=np.sqrt(np.maximum(0,dist*dist-proj[:,0]**2));i0,i1=np.triu_indices(len(tr),1);train_d=pdist(Z)[g[tr[i0]]!=g[tr[i1]]];med=np.median(train_d)
                if med<=EPS:raise ValueError('Zero cross-group training median distance')
                lo,hi=np.quantile(train_d,[a.local_quantile,a.far_quantile]);cc=np.divide(proj[:,:2],dist[:,None],out=np.full((len(ia),2),np.nan),where=dist[:,None]>EPS)
                V[:,k]=np.c_[ts[ib]-ts[ia],dist/med,orth/med,cc,dist<=lo,dist>=hi]
                records.append({'seed':seed,'fold':fi,'space':name,'alpha':al,'gamma_factor':f,'linear_alpha':la,'training_distance_median':med,'local_cutoff':lo/med,'far_cutoff':hi/med,'test_pair_count':len(ia)})
                if k<3:
                    # Observed-feature-only differential profile; no imputed endpoints.
                    # Orient each real pair low -> high measured CO2 for descriptive analysis only.
                    ix=q['feature_indices'];valid=(abs(dy)>a.min_delta)[:,None]&np.isfinite(X[ij[:,0]][:,ix])&np.isfinite(X[ij[:,1]][:,ix]);dd=dz*np.sign(dy)[:,None]*q['hd_norm']
                    pro[k]['diff_sum'][ix]+=np.where(valid,dd,0).sum(0);pro[k]['contrib_sum'][ix]+=np.where(valid,dd*u,0).sum(0);pro[k]['count'][ix]+=valid.sum(0)
            ip.append(ij);vp.append(V);fp.append(np.full(len(ij),fi,int))
        if j and not np.array_equal(fd,j['oof']['outer_fold_id'][si]):raise ValueError('3e outer fold ID mismatch')
        ij=np.concatenate(ip);v=np.concatenate(vp);fids=np.concatenate(fp);assert np.all(fd[ij[:,0]]==fd[ij[:,1]]) and np.all(g[ij[:,0]]!=g[ij[:,1]]) and len(np.unique(ij,axis=0))==len(ij)
        pairs.append(ij);values.append(v);fold_ids.append(fids);profiles.append(pro)
    sm=summary(pairs,values,y,g,a);prof=[]
    for k in range(3):
        ds=[];cs=[];ct=[]
        for p in profiles:
            z=p[k];c=z['count'];ct.append(c);ds.append(np.divide(z['diff_sum'],c,out=np.full_like(c,np.nan),where=c>0));cs.append(np.divide(z['contrib_sum'],c,out=np.full_like(c,np.nan),where=c>0))
        prof.append({'space':SPACES[k],'names':d['names'][k],'mean_guarded_delta_low_to_high':nanmean(ds),'mean_active_signed_contribution':nanmean(cs),'observed_pair_counts_per_seed':ct})
    return {'experiment':NAME,'target':a.target,'source':d['source'],'reference_3e':None if j is None else {'path':str(a.input_3e),'sha256':e.sha(a.input_3e),'script_sha256':e.sha(a.script_3e),'max_abs_difference_HD_RBF_HD_Ridge_Active1':maxdiff},'parameters':{k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','gamma_factors','scale_floor_relative','z_limit','scaling_mode','bootstrap','local_quantile','far_quantile','large_delta','min_delta']},'cohort':{'item_ids':d['ids'],'canonical_groups':g,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(set(g))},'panel_data':{'space_order':SPACES,'axis_order':AXES,'subset_order':SUBSETS,'metric_order':['direction_accuracy','symmetric_spearman'],'summary':sm,'differential_profiles':prof,'pairs_by_seed':[{'indices':ij,'fold_id':f,'values':np.round(v,7)} for ij,f,v in zip(pairs,fold_ids,values)],'pair_value_fields':FIELDS},'fold_records':records,'plot_style':{'font':'Arial','dpi':a.plot_dpi,'palette':PALETTE,'hatch_linewidth':.8},'limitations':['Pair differences use the SAME outer-training axis for both unseen endpoints; repeated seeds and pairs are dependent. Different canonical groups only. All labels used for evaluation or descriptive low-to-high orientation, never pair-model training.','3e hyperparameters reused and predictions/scores verified; same historical cohort, not independent external confirmation.','Local/far use per-space training cross-group distance quartiles; subsets differ across spaces. Local large delta is a descriptive property-cliff proxy, not matched chemical edits.','Direction accuracy excludes property ties; axis ties receive half credit. Symmetric Spearman uses both pair orientations; axis differences standardized by training score SD.','Node bootstrap uses product of resampled canonical endpoint counts, same weights across seeds/spaces, fixed models/pairs; conditional intervals not full training uncertainty. Seed SD is descriptive.','Differential profiles are observed-only differences in guarded, fold-standardized features, not raw absorbance differences or causal perturbations. Mean signed contribution is direction weight times guarded change (before HD block normalization); it does not sum to standardized axis scores across folds.','No formal permutation significance test: reusing tuned supervised axes with shuffled test labels would not be a full nested null.']}

def draw(r,path):
    p=r['panel_data'];s=p['summary'];mu=np.asarray(s['mean'],float);sd=np.asarray(s['seed_sd'],float);ci=np.asarray(s['accuracy_CI'],float) if s['accuracy_CI'] is not None else None
    y=np.asarray(r['cohort']['CO2_log10_barrer']);x=np.arange(6);fig,axs=plt.subplots(4,3,figsize=(16,16),layout='constrained');axs=axs.ravel();hatches=['','//','xx','..'];plt.rcParams['hatch.linewidth']=.8
    def title(i,t):axs[i].set_title(f'({chr(97+i)}) {t}',loc='left');axs[i].grid(axis='y',alpha=.16)
    def xt(i):axs[i].set_xticks(x,SHORT,rotation=35,ha='right')
    def edge(c):
        rgb=np.array(to_rgb(c));lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);lum=lin@np.array([.2126,.7152,.0722]);return 'white' if lum<.29 else '#3C5488'
    def bars(i,vals,labels,err=None,interval=None):
        ax=axs[i];width=.8/len(vals)
        for j,v in enumerate(vals):
            for k,c in enumerate(PALETTE):
                pos=k+(j-(len(vals)-1)/2)*width
                if not np.isfinite(v[k]):continue
                ax.bar(pos,v[k],width*.94,color=c,edgecolor=edge(c),linewidth=.6,hatch=hatches[j%4],zorder=2)
                if interval is not None and np.isfinite(interval[j][k]).all():
                    lo,hi=interval[j][k];ax.vlines(pos,lo,hi,color=INK,lw=.8,zorder=3);ax.hlines([lo,hi],pos-.035,pos+.035,color=INK,lw=.8,zorder=3)
                elif err is not None and np.isfinite(err[j][k]):ax.errorbar(pos,v[k],yerr=err[j][k],color=INK,fmt='none',capsize=2,lw=.8,zorder=3)
        xt(i);ax.legend(handles=[Patch(facecolor=PALETTE[3],edgecolor='white',hatch=hatches[j%4],label=l) for j,l in enumerate(labels)],frameon=False,ncol=2,fontsize=8)
    def acc(i,u):
        bars(i,[mu[:,u,j,0] for j in range(3)],AXES,err=[sd[:,u,j,0] for j in range(3)],interval=None if ci is None else [ci[:,u,j,:] for j in range(3)]);axs[i].axhline(.5,color=PALETTE[0],ls='--',lw=.8);axs[i].set(ylabel='Directional accuracy',ylim=(0,1.04))
    title(0,'All held-out pairs: direction accuracy');acc(0,0)
    title(1,'Local pairs: direction accuracy');acc(1,1)
    title(2,'Far pairs: direction accuracy');acc(2,2)
    title(3,'All pairs: signed delta rank correlation');bars(3,[mu[:,0,j,1] for j in range(3)],AXES,err=[sd[:,0,j,1] for j in range(3)]);axs[3].set(ylabel='Symmetric Spearman rho',ylim=(-1,1.04));axs[3].axhline(0,color=INK,lw=.6)
    title(4,'Local large property differences');acc(4,3)
    title(5,'Active1 minus Ridge1 accuracy');delta=mu[:,:,0,0]-mu[:,:,1,0];dc=s['active_minus_ridge_accuracy_CI'];dc=np.asarray(dc,float) if dc is not None else None;bars(5,[delta[:,j] for j in range(4)],SUBSETS,interval=None if dc is None else [dc[:,j,:] for j in range(4)]);axs[5].axhline(0,color=INK,lw=.8);axs[5].set_ylabel('Delta accuracy')
    title(6,'Property differences vs geometric distances');z=np.asarray(s['distance_property_rho_mean'],float);bars(6,[z[:,j] for j in range(3)],['Full distance','Orthogonal distance','Absolute Active1 delta']);axs[6].axhline(0,color=INK,lw=.8);axs[6].set_ylabel('Spearman rho')
    title(7,'Observed low-to-high direction cosine');z=np.asarray(s['oriented_cosine_mean'],float);bars(7,[z[:,0],z[:,1]],AXES[:2]);axs[7].set_ylabel('Mean signed cosine');axs[7].axhline(0,color=INK,lw=.8)
    title(8,'Cross-space Active1 direction agreement');m=np.asarray(s['cross_space_active_direction_agreement'],float);cm=LinearSegmentedColormap.from_list('seq',[PALETTE[3],'white',PALETTE[0]]);im=axs[8].imshow(m,cmap=cm,vmin=0,vmax=1);xt(8);axs[8].set_yticks(x,SHORT)
    for i in range(6):
        for j in range(6):axs[8].text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if m[i,j]>.85 or m[i,j]<.15 else INK)
    fig.colorbar(im,ax=axs[8],shrink=.78)
    title(9,'FTIR full: observed differential spectrum');z=p['differential_profiles'][0];v=np.asarray(z['mean_guarded_delta_low_to_high'],float)
    try:wn=np.asarray(z['names'],float);xlabel=r'Wavenumber (cm$^{-1}$)'
    except ValueError:wn=np.arange(len(v));xlabel='Feature index'
    axs[9].plot(wn,v,color=PALETTE[0],lw=1);axs[9].axhline(0,color=INK,lw=.6);axs[9].set(xlabel=xlabel,ylabel='Mean guarded feature delta')
    if xlabel.startswith('Wave'):
        for lo,hi in [(1120,1200),(1740,1800),(3200,3400)]:axs[9].axvspan(lo,hi,color=PALETTE[0],alpha=.10)
    for i,k in [(10,1),(11,2)]:
        title(i,SHORT[k]+': observed differential features');z=p['differential_profiles'][k];v=np.asarray(z['mean_guarded_delta_low_to_high'],float);names=z['names']
        if all(' | ' in name for name in names):
            bands=list(dict.fromkeys(name.split(' | ')[0] for name in names));fs=list(dict.fromkeys(name.split(' | ')[1] for name in names));m=np.full((len(fs),len(bands)),np.nan)
            for name,value in zip(names,v):b,f=name.split(' | ');m[fs.index(f),bands.index(b)]=value
            lim=max(np.nanmax(abs(m)),EPS);im=axs[i].imshow(m,aspect='auto',cmap=cm,vmin=-lim,vmax=lim);axs[i].set_xticks(range(len(bands)),bands,rotation=45,ha='right',fontsize=7);axs[i].set_yticks(range(len(fs)),fs,fontsize=8);axs[i].set_xlabel(r'Window (cm$^{-1}$)');fig.colorbar(im,ax=axs[i],shrink=.78)
        else:axs[i].bar(np.arange(len(v)),v,color=PALETTE[k]);axs[i].set_xlabel('Feature index')
    fig.suptitle(f'5_latent | Stage 3f: Held-out property-direction differential validation | {len(y)} Items / {r["cohort"]["n_canonical_groups"]} groups\nSame-fold cross-group pairs | Accuracy bars: conditional node-bootstrap CI; rank bars: seed SD',fontsize=14,fontweight='bold');fig.savefig(path,dpi=r['plot_style']['dpi'],facecolor='white');plt.close(fig)
    # Direct scatter diagnostics, with each seed plotted separately (dependent repeated pairs).
    fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained');axs=axs.ravel()
    for k,ax in enumerate(axs):
        for j,z in enumerate(p['pairs_by_seed']):
            ij=np.asarray(z['indices'],int);dy=y[ij[:,1]]-y[ij[:,0]];ds=np.asarray(z['values'],float)[:,k,0];m=abs(dy)>r['parameters']['min_delta'];ax.scatter(ds[m],dy[m],s=7,alpha=.17,color=PALETTE[k],edgecolors='none')
        ax.axhline(0,color=INK,lw=.6);ax.axvline(0,color=INK,lw=.6);ax.set_title(f'({chr(97+k)}) {SHORT[k]} | accuracy={mu[k,0,0,0]:.3f}',loc='left');ax.set(xlabel='Delta Active1 (train SD units)',ylabel=r'Delta log$_{10}$ CO$_2$ (Barrer)');ax.grid(alpha=.12)
    fig.suptitle('Real held-out polymer pairs: property differences vs active-axis differences\nPair orientation follows Item index; repeated seeds are not independent',fontsize=13,fontweight='bold');fig.savefig(path.with_name(path.stem+'_pairs.png'),dpi=r['plot_style']['dpi'],facecolor='white');plt.close(fig)

def main():
    a=parse();e=module(a.script_3e);font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Wrong replot experiment')
        r['plot_style']['dpi']=a.plot_dpi
    else:
        with threadpool_limits(limits=a.threads):
            d,j=reference(e,a);r=fit(e,d,j,a)
        r=e.clean(r);r['plot_style']['font_actual']=font
        buf=json.dumps(r,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        if len(buf)>LIMIT:raise ValueError(f'JSON {len(buf):,} exceeds {LIMIT:,} bytes; no truncation')
        (a.out_dir/(NAME+'.json')).write_bytes(buf);print(f'[3f] JSON {len(buf):,} bytes',flush=True)
    draw(r,a.out_dir/(NAME+'.png'))
    s=r['panel_data']['summary'];print('[3f] All-pair accuracy (Active1, Ridge1, PCA1):')
    for k,name in enumerate(SPACES):print(name,np.asarray(s['mean'],float)[k,0,:,0])
if __name__=='__main__':main()
