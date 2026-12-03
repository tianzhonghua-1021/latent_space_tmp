#!/usr/bin/env python
"""10f: carbonyl fine structure, type-aware transfer, variance-matched deletion.
Requires 10e and its upstream modules. One PNG + compact JSON, grouped nested CV.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
STAGE='4_latent_10f_carbonyl_spectral_fine_structure_audit'
MODELS=('Ridge','KRR','CatBoost'); SOURCES=('C','S','CS'); EPS=1e-10
COL=['#406D9B','#228577','#BE8844']; OBS=('area_per_cm','centroid_cm','width_cm','skewness')
TYPES=('ester','amide','ketone','imide','carbonate','urethane','carboxylic_acid')
BANDS=('1600-1650','1650-1700','1700-1750','1750-1800')
LOCAL=('Moments','Profile','D1','D2','Profile+D1+D2')

def load(p,n):
    import importlib.util
    if not p.is_file():raise FileNotFoundError(f'Required upstream: {p}')
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def local_data(E,M,grid,items,rg,groups,eligible,polarity):
    _,ok,h,g=E.band_moments(M,grid,polarity);profiles=[]
    for k in groups[eligible]:
        ix=np.flatnonzero((rg==k)&ok);assert len(ix)>0
        profiles.append(np.mean([h[ix[items[ix]==q]].mean(0) for q in np.unique(items[ix])],0))
    x=np.stack(profiles);d1=savgol_filter(x,7,2,deriv=1,delta=5.,axis=1,mode='interp');d2=savgol_filter(x,7,2,deriv=2,delta=5.,axis=1,mode='interp')
    return g,x,d1,d2

def types(C,names):
    # RDKit SMARTS overlap: e.g. amide includes imide and urethane; ester can include carbonate.
    # Assign explicit composite signatures rather than pretending atom-level exclusive counts.
    cols={k:C[:,names.index(k)] for k in TYPES if k in names};labels=[];flags=[]
    for i in range(len(C)):
        present=[k for k in TYPES if k in cols and np.isfinite(cols[k][i]) and cols[k][i]>EPS];flags.append(present)
        if any(not np.isfinite(v[i]) for v in cols.values()):labels.append('unknown');continue
        display=present.copy()
        if 'imide' in display or 'urethane' in display:
            if 'amide' in display:display.remove('amide')
        if 'carbonate' in display and 'ester' in display:display.remove('ester')
        labels.append('+'.join(display) if display else 'other carbonyl')
    return np.asarray(labels),flags

def feature_build(E,up,A,S,C,blocks,labels,t,e,a,seed,diag=False):
    B=E.struct(up,A,S,C,t,e,a);P={k:B[k] for k in SOURCES};keys=LOCAL[:4]
    mat=np.column_stack([blocks[k] for k in keys]);sizes=np.cumsum([0]+[blocks[k].shape[1] for k in keys]);slices={k:slice(sizes[i],sizes[i+1]) for i,k in enumerate(keys)}
    # Cross-fit structure-to-spectrum predictions, including source preprocessing, in every training split.
    pp={k:np.full((len(t),mat.shape[1]),np.nan) for k in SOURCES};test={};kd=a.residual_translator
    for it,iv in KFold(a.audit_inner_folds,shuffle=True,random_state=seed%2**32).split(t):
        sb=E.struct(up,A,S,C,t[it],t[iv],a)
        for k in SOURCES:pp[k][iv]=E.mapping(*sb[k],mat[t[it]],kd,a)
    def combine(bs):return A.combo(*bs)
    for k in SOURCES:
        test[k]=E.mapping(*B[k],mat[t],kd,a);assert np.isfinite(pp[k]).all()
    for state in ('Obs','Pred_C','Res_C','Pred_S','Res_S','Pred_CS','Res_CS'):
        if state=='Obs':tr,te=mat[t],mat[e]
        elif state.startswith('Pred_'):k=state[5:];tr,te=pp[k],test[k]
        else:k=state[4:];tr,te=mat[t]-pp[k],mat[e]-test[k]
        zz={k:E.scale_obs(tr[:,sl],te[:,sl]) for k,sl in slices.items()};zz['Profile+D1+D2']=combine([zz[k] for k in ('Profile','D1','D2')])
        for k in LOCAL:
            # Full set for measured and CS residual, compact comparison for other translators.
            if state not in ('Obs','Res_CS') and k not in ('Moments','Profile','Profile+D1+D2'):continue
            name=state+'/'+k;P[name]=zz[k]
            if state in ('Obs','Res_CS'):P['CS+'+name]=A.cat(B['CS'],zz[k]);P['C+'+name]=A.cat(B['C'],zz[k])
            if state=='Res_S' and k=='Profile':P['S+'+name]=A.cat(B['S'],zz[k])
    D=None
    if diag:
        tm=np.full((len(e),mat.shape[1]),np.nan)
        for k in np.unique(labels[e]):
            tr=t[labels[t]==k];mask=labels[e]==k
            if len(tr)>=a.min_type_train:tm[mask]=mat[tr].mean(0)
        D={'mean':mat[t].mean(0),'type_mean':tm,'predict':{k:{m:E.mapping(*B[k],mat[t],m,a) for m in ('Ridge','KRR')} for k in SOURCES}}
    return P,D

def band_masks(grid):
    edges=[1600,1650,1700,1750,1800];out={}
    for i,k in enumerate(BANDS):out[k]=np.flatnonzero((grid>=edges[i])&((grid<edges[i+1]) if i<3 else (grid<=edges[i+1])))
    full=np.flatnonzero((grid>=1600)&(grid<=1800));assert np.array_equal(np.concatenate(list(out.values())),full)
    return out,full

def matched_windows(F,grid,t,a,seed):
    # Only training groups determine variance and coverage. Matched windows are outside the entire carbonyl band.
    masks,full=band_masks(grid);z=F[t];valid=np.isfinite(z);n=valid.sum(0);means=np.divide(np.nansum(z,0),n,out=np.zeros(z.shape[1]),where=n>0);v=np.divide(np.where(valid,(z-means)**2,0).sum(0),n,out=np.zeros(z.shape[1]),where=n>0)
    out={'Carbonyl':full};diag={};rng=np.random.default_rng(seed%2**32)
    def stat(ii):return float(v[ii].mean()),float(valid[:,ii].mean())
    for k,ii in masks.items():
        out[k]=ii;vt,ct=stat(ii);l=len(ii);cands=[]
        for start in range(len(grid)-l+1):
            jj=np.arange(start,start+l)
            if jj[-1]>=full[0] and jj[0]<=full[-1]:continue
            if not np.isclose(grid[jj[-1]]-grid[jj[0]],grid[ii[-1]]-grid[ii[0]]):continue
            vc,cc=stat(jj)
            if cc<max(.5,ct-.10):continue
            dist=abs(np.log((vc+EPS)/(vt+EPS)))+4*abs(cc-ct);cands.append((dist,float(rng.random()),jj,vc,cc))
        cands.sort(key=lambda x:(x[0],x[1]));used=set()
        for j in range(a.matched_controls):
            cand=next((r for r in cands if not set(r[2])&used),None)
            if cand is None:raise ValueError('Too few nonoverlapping matched windows')
            dist,_,jj,vc,cc=cand;used.update(jj);name=f'{k}/Match{j+1}';out[name]=jj;diag[name]={'bounds':[grid[jj[0]],grid[jj[-1]]],'bins':len(jj),'variance_ratio':(vc+EPS)/(vt+EPS),'target_variance':vt,'control_variance':vc,'target_coverage':ct,'control_coverage':cc,'match_distance':dist}
        diag[k]={'bounds':[grid[ii[0]],grid[ii[-1]]],'bins':len(ii),'variance':vt,'coverage':ct}
    return out,diag

def ablation_build(E,up,A,b,c,d,S,F,C,grid,t,e,a,seed,diag):
    win,info=matched_windows(F,grid,t,a,seed);P,err=E.ablation_build(up,A,b,c,d,S,F,C,t,e,a,win);return P,{'error':err,'windows':info}

def safe_mean(x,axis=0):
    x=np.asarray(x,float);valid=np.isfinite(x);n=valid.sum(axis=axis);return np.divide(np.where(valid,x,0).sum(axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)

def transfer_stats(E,blocks,labels,diags,a):
    mat=np.column_stack([blocks[k] for k in LOCAL[:4]]);n,p=mat.shape;ns=len(a.seeds);den=np.zeros((ns,n,p));td=np.full_like(den,np.nan);pred={k:{m:np.zeros_like(den) for m in ('Ridge','KRR')} for k in SOURCES}
    for si,e,d in diags:
        den[si,e]=(mat[e]-d['mean'])**2;td[si,e]=(mat[e]-d['type_mean'])**2
        for k in SOURCES:
            for m in ('Ridge','KRR'):pred[k][m][si,e]=d['predict'][k][m]
    slices={};st=0
    for k in LOCAL[:4]:slices[k]=slice(st,st+blocks[k].shape[1]);st+=blocks[k].shape[1]
    slices['Profile+D1+D2']=slice(slices['Profile'].start,st)
    def skill(er,de):
        a0=er.sum(axis=1);b0=de.sum(axis=1);return np.divide(b0-a0,b0,out=np.full_like(b0,np.nan),where=b0>EPS)
    def scalar(er,de,sl):
        x=er[:,:,sl].sum((1,2));z=de[:,:,sl].sum((1,2));return float(np.mean(np.divide(z-x,z,out=np.full_like(z,np.nan),where=z>EPS)))
    out={};typeout={};typebaseline={};dr=E.draws(n,a)
    for k in SOURCES:
        out[k]={};typeout[k]={}
        for m in ('Ridge','KRR'):
            er=(pred[k][m]-mat)**2;axis=skill(er,den);vals={}
            for name,sl in slices.items():
                if name=='Moments':continue
                if name=='Profile+D1+D2': # units differ; equal weight of separate block skills
                    vals[name]=float(np.mean([scalar(er,den,slices[q]) for q in ('Profile','D1','D2')]))
                else:vals[name]=scalar(er,den,sl)
            out[k][m]={'moments_skill':safe_mean(axis[:,:4],0),'profile_axis_skill':safe_mean(axis[:,slices['Profile']],0),'block_skill':vals}
            typeout[k][m]={}
            for lab in np.unique(labels):
                ix=np.flatnonzero(labels==lab);good=np.isfinite(td[:,ix,0]);num=good.sum(1);ee=np.where(good[:,:,None],er[:,ix],0);dd=np.where(good[:,:,None],td[:,ix],0);v=skill(ee,dd)
                # within-type metric relative to training type mean, only if sufficient matched support per seed.
                if len(ix)<a.min_type_groups or min(num)<a.min_type_groups:continue
                typeout[k][m][str(lab)]={'groups':len(ix),'support_per_seed':num,'within_type_moments_skill':safe_mean(v[:,:4],0),'within_type_profile_skill':scalar(ee,dd,slices['Profile'])}
            good=np.isfinite(td[:,:,0]);ee=np.where(good[:,:,None],er,0);dd=np.where(good[:,:,None],td,0);out[k][m]['type_adjusted_moments_skill']=safe_mean(skill(ee,dd)[:,:4],0);out[k][m]['type_adjusted_profile_skill']=scalar(ee,dd,slices['Profile']);out[k][m]['type_adjusted_support_per_seed']=good.sum(1)
    for lab in np.unique(labels):
        ix=labels==lab;typebaseline[str(lab)]={'groups':int(ix.sum()),'moment_mean':mat[ix,:4].mean(0),'moment_sd':mat[ix,:4].std(0),'mean_profile':blocks['Profile'][ix].mean(0)}
    return out,typeout,typebaseline

def run(E,up,A,b,c,d,S,F,C,y,groups,outer,names,grid,O,eligible,qc,profiles,a):
    ids=np.flatnonzero(eligible);idx=np.full(len(y),-1,int);idx[ids]=np.arange(len(ids));sub={seed:[(idx[t[eligible[t]]],idx[e[eligible[e]]]) for t,e in fs] for seed,fs in outer.items()}
    if len(ids)<max(18,3*a.folds) or any(len(t)<max(12,2*a.audit_inner_folds) or len(e)<1 for fs in sub.values() for t,e in fs):raise ValueError('Insufficient positive groups in inherited folds')
    Y=y[ids];s=S[ids];cc=C[ids];labels,flags=types(cc,names);g,x,d1,d2=profiles;blocks={'Moments':O[ids],'Profile':x,'D1':d1,'D2':d2}
    fm,fp,fb,fd=E.evaluate(up,A,d,Y,sub,lambda t,e,se,di:feature_build(E,up,A,s,cc,blocks,labels,t,e,a,se,di),a,'10f local')
    transfer,typetr,typestats=transfer_stats(E,blocks,labels,fd,a)
    pairs=[(base+'+'+state+'/'+k,base+'+'+state+'/'+k,base) for base in ('C','CS') for state in ('Obs','Res_CS') for k in LOCAL]
    pairs += [(state+'/'+k+' vs '+state+'/Moments',state+'/'+k,state+'/Moments') for state in ('Obs','Res_CS') for k in LOCAL if k!='Moments']
    pairs += [('CS+'+state+'/'+k+' vs CS+'+state+'/Moments','CS+'+state+'/'+k,'CS+'+state+'/Moments') for state in ('Obs','Res_CS') for k in LOCAL if k!='Moments']
    fg=E.compare(A,fp,Y,fb,a,pairs)
    am,ap,ab,ad=E.evaluate(up,A,d,y,outer,lambda t,e,se,di:ablation_build(E,up,A,b,c,d,S,F,C,grid,t,e,a,se,di),a,'10f ablation')
    masks=['Carbonyl',*BANDS];allkeys=[*masks,*[f'{k}/Match{j+1}' for k in BANDS for j in range(a.matched_controls)]];pp=[(pre+'/'+k,pre+'/Full',pre+'/'+k) for pre in ('F','CS+PF') for k in allkeys];ag=E.compare(A,ap,y,ab,a,pp);agpos=E.compare(A,ap,y,ab,a,pp,eligible);contrast={};dr=E.draws(len(y),a)
    for m in MODELS:
        contrast[m]={}
        for pre in ('F','CS+PF'):
            contrast[m][pre]={}
            for k in BANDS:
                et=(ap[m][pre+'/'+k]-y)**2;ec=np.mean([(ap[m][pre+'/'+k+f'/Match{j+1}']-y)**2 for j in range(a.matched_controls)],0);contrast[m][pre][k]=A.gain(ec,et,ab,dr)
    return {'local':{'groups':groups[ids],'grid':g,'moments':O[ids],'profiles':x,'D1':d1,'D2':d2,'type_labels':labels.tolist(),'type_flags':flags,'type_summary':typestats,'transfer':transfer,'type_transfer':typetr,'property':fm,'conditional_gains':fg,'OOF_prediction':{m:{k:fp[m][k] for k in ('CS','Obs/Moments','Obs/Profile','Obs/Profile+D1+D2','CS+Obs/Profile+D1+D2','CS+Res_CS/Profile+D1+D2')} for m in MODELS}},'ablation':{'property':am,'deletion_loss':ag,'positive_deletion_loss':agpos,'matched_contrast':contrast,'outer_window_matches':[{'seed_index':si,'test_groups':groups[e],'windows':z['windows']} for si,e,z in ad],'OOF_prediction':{m:{k:ap[m][k] for k in ('CS','F/Full','CS+PF/Full','CS+PF/Carbonyl',*[f'CS+PF/{k}' for k in BANDS])} for m in MODELS}},'checks':{'group_isolation':True,'complete_oof':True,'inner_refit':True,'max_reconstruction_error':max(z['error'] for _,_,z in ad),'cohort_count':len(y),'carbonyl_group_count':len(ids)}}

def plot(r,a,path):
    l=r['local'];ab=r['ablation'];g=l['grid'];fig,axs=plt.subplots(3,4,figsize=(22,14),layout='constrained');ax=axs.ravel();fig.suptitle('4_latent_10f | Carbonyl spectral fine structure audit',fontsize=18,fontweight='bold')
    def title(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold',fontsize=11)
    def heat(i,rows,cols,v,s,lim=(-.35,.65)):
        z=np.asarray(v,float);im=ax[i].imshow(z,aspect='auto',cmap='RdBu_r',vmin=lim[0],vmax=lim[1]);ax[i].set_xticks(range(len(cols)),cols,rotation=30,ha='right',fontsize=8);ax[i].set_yticks(range(len(rows)),rows,fontsize=8);title(i,s);fig.colorbar(im,ax=ax[i],shrink=.7)
        for y,x in np.ndindex(z.shape):ax[i].text(x,y,f'{z[y,x]:.2f}' if np.isfinite(z[y,x]) else 'NA',ha='center',va='center',fontsize=7)
    ts=l['type_summary'];labs=list(ts);counts=[ts[k]['groups'] for k in labs];ax[0].barh(labs,counts,color=COL[0]);ax[0].invert_yaxis();title(0,'Carbonyl type signatures');ax[0].set_xlabel('Structure groups');ax[0].tick_params(axis='y',labelsize=8)
    for k in labs:
        if ts[k]['groups']>=a.min_type_groups:ax[1].plot(g,ts[k]['mean_profile'],label=f'{k} (n={ts[k]["groups"]})')
    ax[1].plot(g,np.mean(l['profiles'],0),color='black',ls='--',label='All positive');ax[1].invert_xaxis();ax[1].legend(fontsize=7);title(1,'Type-specific mean profiles');ax[1].set_xlabel('cm$^{-1}$')
    rows=[k+' '+m for k in SOURCES for m in ('Ridge','KRR')];heat(2,rows,['Area','Center','Width','Skew','Profile','D1','D2'],[list(l['transfer'][k][m]['moments_skill'])+[l['transfer'][k][m]['block_skill'][q] for q in ('Profile','D1','D2')] for k in SOURCES for m in ('Ridge','KRR')],'Held-out spectral learnability',(-1,1))
    heat(3,rows,['Area','Center','Width','Skew','Profile'],[list(l['transfer'][k][m]['type_adjusted_moments_skill'])+[l['transfer'][k][m]['type_adjusted_profile_skill']] for k in SOURCES for m in ('Ridge','KRR')],'Skill beyond training type mean',(-1,1))
    labs2=sorted(set().union(*(set(l['type_transfer'][k]['KRR']) for k in SOURCES)))
    if labs2:heat(4,labs2,SOURCES,[[l['type_transfer'][k]['KRR'].get(q,{}).get('within_type_profile_skill',np.nan) for k in SOURCES] for q in labs2],'Within-type profile skill | KRR',(-1,1))
    else:ax[4].text(.5,.5,'Insufficient subtype support',ha='center');title(4,'Within-type profile skill')
    for i,k in enumerate(SOURCES):ax[5].plot(g,l['transfer'][k]['KRR']['profile_axis_skill'],label=k,color=COL[i]);
    ax[5].axhline(0,color='gray',lw=.7);ax[5].invert_xaxis();ax[5].legend();title(5,'Wavenumber-resolved learnability');ax[5].set_xlabel('cm$^{-1}$');ax[5].set_ylabel('KRR skill')
    rows=[state+'/'+k for state in ('Obs','Res_CS') for k in LOCAL];heat(6,rows,MODELS,[[l['property'][m][k]['R2'] for m in MODELS] for k in rows],'Local features | grouped R²')
    heat(7,rows,MODELS,[[l['conditional_gains'][m]['CS+'+k]['mean'] for m in MODELS] for k in rows],'Increment over C+S | Δskill',(-.15,.15))
    keys=['Full','Carbonyl',*BANDS];xx=np.arange(len(keys))
    for i,m in enumerate(MODELS):ax[8].plot(xx,[ab['property'][m]['CS+PF/'+k]['R2'] for k in keys],marker='o',label=m,color=COL[i]);ax[8].axhline(ab['property'][m]['CS']['R2'],color=COL[i],ls=':',alpha=.6)
    ax[8].set_xticks(xx,keys,rotation=35,ha='right');ax[8].legend(fontsize=8);title(8,'Refitted C+S+Private F | deletion');ax[8].set_ylabel('Grouped OOF R²')
    def forest(i,keys,func,s):
        for j,m in enumerate(MODELS):
            for h,k in enumerate(keys):
                z=func(m,k);v=z['mean'];ax[i].errorbar(v,h+(j-1)*.20,xerr=[[max(0,v-z['lo95'])],[max(0,z['hi95']-v)]],fmt='o',color=COL[j],label=m if h==0 else None,ms=4)
        ax[i].axvline(0,color='gray',lw=.8);ax[i].set_yticks(range(len(keys)),keys,fontsize=8);ax[i].invert_yaxis();ax[i].legend(fontsize=8);ax[i].set_xlabel('Paired Δskill');title(i,s)
    forest(9,['Carbonyl',*BANDS],lambda m,k:ab['deletion_loss'][m]['CS+PF/'+k],'Deletion loss | positive = useful')
    forest(10,list(BANDS),lambda m,k:ab['matched_contrast'][m]['CS+PF'][k],'Loss beyond variance-matched controls')
    ratios=[v['variance_ratio'] for z in ab['outer_window_matches'] for k,v in z['windows'].items() if '/Match' in k];ax[11].axis('off');title(11,'Protocol / scope');ax[11].text(0,.96,f"Groups: {r['checks']['cohort_count']} | C=O valid: {r['checks']['carbonyl_group_count']}\n{len(a.seeds)} × {a.folds} outer; inner {a.audit_inner_folds}\n10d: {r['reference_10d']['status']} | 10e: {r['reference_10e']['status']}\nBand: endpoint baseline, polarity {a.band_polarity}\nDerivatives: Savitzky–Golay 7/2, step 5\nType signatures: heuristic, not peak assignments\nWithin-type: held-out error vs train type mean\nControls: train-only variance and coverage, {a.matched_controls}/band\nMedian matched variance ratio: {np.median(ratios):.3f}\nMask before PCA/shared/private; refit all\nReconstruction error: {r['checks']['max_reconstruction_error']:.2e}\nFixed OOF exploratory CIs; no causal inference",va='top',fontsize=10,linespacing=1.55)
    fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--primary-rank',type=int,default=4);p.add_argument('--cca-reg10',type=float,default=.25);p.add_argument('--audit-inner-folds',type=int,default=3);p.add_argument('--map-alpha',type=float,default=.1);p.add_argument('--map-gamma',type=float,default=1.);p.add_argument('--cat-iterations-scale',type=float,default=1.);p.add_argument('--grid-step',type=float,default=5.);p.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');p.add_argument('--band-polarity',choices=['up','down'],default='up');p.add_argument('--residual-translator',choices=['KRR','Ridge'],default='KRR');p.add_argument('--band-controls',type=int,default=4);p.add_argument('--window-seed',type=int,default=190611);p.add_argument('--reference-10d');p.add_argument('--allow-unmatched-reference',action='store_true');p.add_argument('--upstream-dir');p.add_argument('--reference-10e');p.add_argument('--matched-controls',type=int,default=2);p.add_argument('--min-type-train',type=int,default=3);p.add_argument('--min-type-groups',type=int,default=8);extra,rest=p.parse_known_args()
    if '--self-test' in rest:
        pa=argparse.ArgumentParser(parents=[p]);pa.add_argument('--self-test',action='store_true');pa.add_argument('--root');pa.add_argument('--output-dir');pa.add_argument('--seeds',nargs='+',type=int,default=[40]);pa.add_argument('--folds',type=int,default=3);pa.add_argument('--threads',type=int,default=2);pa.add_argument('--bootstrap',type=int,default=100);pa.add_argument('--dpi',type=int,default=110);pa.add_argument('--poly-dim',type=int,default=32);pa.add_argument('--ftir-dim',type=int,default=24);pa.add_argument('--target',default='CO2');pa.add_argument('--device',default='cpu');a=pa.parse_args()
    else:
        ud=Path(extra.upstream_dir).resolve() if extra.upstream_dir else here;sys.argv=[sys.argv[0],*rest];u=load(ud/'4_latent_7a_task_specific_latent_sensitivity.py','up7a10e');a=u.parse();vars(a).update(vars(extra))
    if not (a.primary_rank>0 and min(a.cca_reg10,a.map_alpha,a.map_gamma,a.cat_iterations_scale)>0 and a.audit_inner_folds>=2 and a.matched_controls>=1 and a.min_type_train>=2 and a.min_type_groups>=3 and a.grid_step==5 and a.target=='CO2'):raise ValueError('Invalid config; 5 cm^-1 grid required for equal-width ablation.')
    root=Path(a.root).resolve() if a.root else here;ud=Path(a.upstream_dir).resolve() if a.upstream_dir else root
    up=load(ud/'4_latent_9a_shared_private_descriptor_extraction.py','up9a10e');A=load(ud/'4_latent_10a_full_private_property_utility_audit.py','up10a10e');b10=load(ud/'4_latent_10b_property_relevant_private_direction_extraction.py','up10b10e');c10=load(ud/'4_latent_10c_trimodal_learnability_property_attribution.py','up10c10e');d10=load(ud/'4_latent_10d_model_comparison_spectral_mapping.py','up10d10e')
    E=load(ud/'4_latent_10e_carbonyl_shared_private_spectral_audit.py','up10e10f');out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_10f_self_test_outputs' if a.self_test else '4_latent_10f_outputs');out.mkdir(parents=True,exist_ok=True);hashes={};ref={'status':'synthetic' if a.self_test else 'missing'};prev=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(19);n=111;h,cf,cs,sf,pc,ps,pf=[rng.normal(size=(n,4)) for _ in range(7)];grid=np.arange(600.,3601.,5.)
            def view(*v,dim=20):return np.column_stack(v)@rng.normal(size=(sum(x.shape[1] for x in v),dim))+.15*rng.normal(size=(n,dim))
            C=view(h,cf,cs,pc,dim=35);C[:,0]=np.where(np.arange(n)%5!=0,np.exp(.2*h[:,0]),0.);S=view(h,cs,sf,ps,dim=48);F=.08*view(h,cf,sf,pf,dim=len(grid));groups=np.arange(n);ids=groups.copy();items=rg=np.repeat(groups,2);M=np.repeat(F,2,axis=0)+rng.normal(0,.03,(2*n,len(grid)));cent=np.repeat(1730+8*pf[:,0],2);amp=np.repeat(C[:,0]+.25,2);M+=amp[:,None]*np.exp(-.5*((grid-cent[:,None])/18.)**2);F=M.reshape(n,2,-1).mean(1);O,eligible,qc=E.make_observables(M,grid,items,rg,groups,C[:,0]>0,1 if a.band_polarity=='up' else -1);y=.6*h[:,0]+1.1*pf[:,0]+.8*pc[:,0]*pf[:,1]+.15*rng.normal(size=n);outer={s:d10.folds(n,a.folds,s) for s in a.seeds};source={'synthetic':True};cov={'common_groups':n,'common_items':n,'common_item_ids':ids.tolist()};names=['carbonyl',*TYPES]+[f'C{i}' for i in range(27)]; C[:,1:8]=0.; C[np.arange(n),1+np.arange(n)%3]=.2
        else:
            d8=load(ud/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d10e');b=load(ud/'4_latent_4b_paper_benchmark_reassessment.py','up4b10e');pr=load(ud/'4_latent_5a_chemical_latent_probing.py','up5a10e');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=pr.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc;ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rr=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rr];items=d.items[rr];raw=[d.raw[i] for i in rr];names=list(pr.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.linspace(600,3600,601);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);M=M if a.spectral_view=='raw' else N;F=d8.group_items(M,items,rg,groups)
            carbon=X[common,names.index('carbonyl')];positive=np.array([np.isfinite(carbon[ig==k]).all() and (carbon[ig==k]>EPS).all() for k in groups]);O,eligible,qc=E.make_observables(M,grid,items,rg,groups,positive,1 if a.band_polarity=='up' else -1)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rr],seed,a.folds):
                    H.update(np.asarray(rr[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=Path(a.reference_10d).resolve() if a.reference_10d else root/'4_latent_10d_outputs'/'4_latent_10d_model_comparison_spectral_mapping.json';rp=rp if rp.is_file() or a.reference_10d else root/rp.name;ref['path']=str(rp)
            if rp.is_file():
                rawref=rp.read_bytes();prev=json.loads(rawref);checks={'partition_hashes':prev.get('partition_hashes')==hashes,'items':prev.get('coverage',{}).get('common_item_ids')==ids.tolist(),'groups':prev.get('group_ids')==groups.tolist(),'concept_names':prev.get('concept_names')==names,'label_hash':prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256'),'spectral_grid':np.array_equal(prev.get('spectral_grid'),grid),'target_values':len(prev.get('CO2_log10_reference',[]))==len(y) and np.allclose(prev.get('CO2_log10_reference',[]),np.asarray(y).reshape(-1),atol=1e-12)};checks.update({k:bool(source.get(k)) and prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')});checks.update({k:prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim','primary_rank','cca_reg10','audit_inner_folds','seeds','folds','gases','cat_iterations_scale')});ref.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=hashlib.sha256(rawref).hexdigest())
            if ref['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'10d reference mismatch: {ref}. --allow-unmatched-reference for exploratory runs only.')
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted groups')
        y=np.asarray(y,float).reshape(-1);assert len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all() and np.var(y)>EPS
        print(f'[10f] groups={len(groups)}; positive valid={int(eligible.sum())}; positive structure={qc["positive_groups"]}',flush=True)
        refE={'status':'synthetic' if a.self_test else 'missing'};prevE=None
        if not a.self_test:
            ep=Path(a.reference_10e).resolve() if a.reference_10e else root/'4_latent_10e_outputs'/'4_latent_10e_carbonyl_shared_private_spectral_audit.json';ep=ep if ep.is_file() or a.reference_10e else root/ep.name;refE['path']=str(ep)
            if ep.is_file():
                rawE=ep.read_bytes();prevE=json.loads(rawE);eo=prevE['observables'];checks={'groups':prevE.get('group_ids')==groups.tolist(),'partition_hashes':prevE.get('partition_hashes')==hashes,'positive_groups':eo.get('group_ids')==groups[eligible].tolist(),'moments':np.shape(eo.get('values'))==O[eligible].shape and np.allclose(eo['values'],O[eligible],atol=1e-10),'concept_names':prevE.get('concept_names')==names};checks.update({k:prevE.get('config',{}).get(k)==getattr(a,k) for k in ('band_polarity','residual_translator','spectral_view','map_alpha','map_gamma','primary_rank','poly_dim','ftir_dim','cca_reg10','cat_iterations_scale','audit_inner_folds','seeds','folds')});refE.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=hashlib.sha256(rawE).hexdigest())
            if refE['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'10e reference mismatch: {refE}')
        profiles=local_data(E,M,grid,items,rg,groups,eligible,1 if a.band_polarity=='up' else -1)
        r=run(E,up,A,b10,c10,d10,S,F,C,y,groups,outer,names,grid,O,eligible,qc,profiles,a)
        if refE['status']=='matched':
            refE['baseline_comparison']={m:{k:{'10e_R2':prevE['ablation']['property'][m][k]['R2'],'10f_R2':r['ablation']['property'][m][k]['R2'],'delta':r['ablation']['property'][m][k]['R2']-prevE['ablation']['property'][m][k]['R2']} for k in ('C','CS','F/Full','PF/Full','CS+PF/Full','CS+PF/Carbonyl')} for m in MODELS}
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,group_ids=groups,CO2_log10_reference=y,partition_hashes=hashes,reference_10d=ref,reference_10e=refE,concept_names=names,spectral_grid=grid,protocol={
            'cohort':'Identical 10e splits and positive moment eligibility; local spectra are positive baseline-corrected profiles averaged equally across valid spectra per item then items per structure. Moments averaged per spectrum as in 10e. Ablation uses all groups; positive-only losses are evaluation slices.',
            'local':'Positive clipped endpoint-baseline profile, first and second Savitzky-Golay derivatives (7 bins, order 2, 5 cm^-1 spacing). Features scaled train-only per block; no PCA on local profiles; union balances blocks. Derivatives can amplify noise. Raw ordinate units/polarity not independently verified.',
            'types':'Group-mean RDKit positive motif signatures. Overlapping SMARTS: suppress generic amide when imide/urethane present, ester when carbonate present; compound signatures retained; heuristic not atom-level exclusive subtypes. Type means computed on training groups; within-type metrics compare pooled held-out predictions with training type mean on supported groups, not independent type-only model. Small types descriptive only.',
            'transfer':'Fixed Ridge/KRR mapping C/S/CS to moments and local spectra, per-feature or summed SSE skill vs train mean. KRR (default) or Ridge residual features cross-fitted inside each train split and mapped separately to test. Combined derivative/profile skill averages block skills because units differ. Predicted features only inherit structure information.',
            'ablation':'Four disjoint nominal 50 cm^-1 windows [1600,1650), [1650,1700), [1700,1750), [1750,1800]; 10/10/10/11 grid bins. Match each with same number of bins and endpoint span outside carbonyl using training-only mean spectral variance and finite coverage; greedy nearest nonoverlapping windows within each target, ties seeded. Controls are adaptive matched windows, not fixed randomized frequencies. Match quality logged per outer fold. Delete bins before PCA/GCCA/rCCA and tune all models again. Whole-band removal is reference. Subband losses need not sum to total. Bootstrap on fixed OOF errors, unadjusted exploratory CIs.',
            'limits':'No sample-level matched permeability or molecular-weight metadata; no unique attribution to carbonyl vibrations, no causal attribution, no external validation. Type stratification reduces sample size. Geometry-defined private is not independence.'})
        payload=json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');js=out/(STAGE+'.json');png=out/(STAGE+'.png')
        if len(payload)>=10_000_000:raise RuntimeError('JSON exceeds 10 MB hard cap')
        tmp=js.with_suffix('.json.tmp');tmp.write_bytes(payload);tmp.replace(js);plot(r,a,png);print(f'[saved] {js} ({len(payload)/1e6:.3f} MB) | {png}',flush=True)
if __name__=='__main__':main()
