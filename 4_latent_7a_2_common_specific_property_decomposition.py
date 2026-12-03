#!/usr/bin/env python
"""7a_2: Common permeability vs gas-specific deviations, grouped OOF.
Requires 7a, 6a, 6c, 4b, 5a and their upstream files beside this script.
Uses 7a CLI, cohort, features and partitions. Outputs ONE PNG + compact JSON.
All transformations and model fitting are outer-training-only; test gas labels
are used ONLY to define evaluation targets, never supplied as predictors.
--self-test exercises the pipeline with synthetic labels/representations.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import importlib.util
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_7a_2_common_specific_property_decomposition'
EPS=1e-10
MODS=('S','F','C'); LABEL={'S':'Polymer','F':'PCA-FTIR','C':'RDKit'}
COL=['#406D9B','#228577','#BE8844']
PAIR_CANDIDATES=[('CO2','CH4'),('CO2','N2'),('O2','N2'),('H2','CH4'),('He','CH4'),('H2','He')]

def load(path,name):
    if not path.is_file(): raise FileNotFoundError(f'Required script: {path}')
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def property_transform(ytr,yte,gas,pairs):
    """Fit standardization and PC1 on TRAIN groups only. Fold-specific residual
    is returned in log10 permeability units, common score in standardized units.
    All test targets are computed for evaluation, not feature construction.
    """
    mu=ytr.mean(0);sd=ytr.std(0)
    if np.any(sd<=EPS):raise ValueError('Constant outer-training gas target')
    z=(ytr-mu)/sd;ze=(yte-mu)/sd
    _,s,vh=np.linalg.svd(z,full_matrices=False);v=vh[0].copy()
    if v.sum()<0:v=-v
    if s[0]<=EPS:raise ValueError('Undefined property PC1')
    if len(s)>1 and s[1]/s[0]>.999999:raise ValueError('Degenerate property PC1; not identifiable')
    q=z@v;qe=ze@v;r=(z-q[:,None]*v)*sd;re=(ze-qe[:,None]*v)*sd
    np.testing.assert_allclose(mu+q[:,None]*v*sd+r,ytr,atol=1e-9)
    np.testing.assert_allclose(mu+qe[:,None]*v*sd+re,yte,atol=1e-9)
    np.testing.assert_allclose((r/sd)@v,0,atol=1e-9)
    np.testing.assert_allclose((re/sd)@v,0,atol=1e-9)
    def ratios(y):return np.column_stack([y[:,gas.index(a)]-y[:,gas.index(b)] for a,b in pairs]) if pairs else np.empty((len(y),0))
    # raw gas tasks kept to reproduce 7a exactly; q, residuals, log ratios next.
    T=np.column_stack([ytr,q,r,ratios(ytr)]);E=np.column_stack([yte,qe,re,ratios(yte)])
    k=len(gas);ev=s*s/np.sum(s*s)
    meta={'pc1_fraction':ev[0],'explained_variance_ratio':ev,'pc1_loading':v,'raw_sd_log10':sd,'residual_sd_log10':r.std(0),'residual_fraction_per_gas':np.var(r,0)/sd**2,'test_residual_fraction':np.sum((re/sd)**2)/max(EPS,np.sum(ze**2)),'pc1_score_sd':q.std()}
    return T,E,mu,sd,v,meta

def fit(x,y,a):return Ridge(alpha=a).fit(x,y)

def summary(h,v):
    v=np.asarray(v,float);return {'mean':h.avg(v),'seed_sd':np.nanstd(v,axis=0,ddof=1) if len(v)>1 else np.zeros_like(v[0]),'per_seed':v}

def foldmean(h,rec,key,seeds):return summary(h,[h.avg([r[key] for r in rec if r['seed']==s]) for s in seeds])

def score(h,u,base):return summary(h, np.divide(base.sum(-2)-u.sum(-2),base.sum(-2),out=np.full_like(u.sum(-2),np.nan),where=base.sum(-2)>EPS))

def gain(h,u,v,base,draws):
    # skill(u)-skill(v), conditional on fixed OOF loss; matched group draws across seeds.
    den=np.einsum('bg,sgt->sbt',draws,base);num=np.einsum('bg,sgt->sbt',draws,v-u)
    vals=h.avg(np.divide(num,den,out=np.full_like(num,np.nan),where=den>EPS));q=score(h,u,base)['mean']-score(h,v,base)['mean']
    return {'mean':q,'lo95':np.nanquantile(vals,.025,axis=0),'hi95':np.nanquantile(vals,.975,axis=0)}

def run(a,u,h,c,b,p,d,X,Y,common,pairs):
    gas=a.gases;k=len(gas);names=list(p.NAMES);Tn=2*k+1+len(pairs); raw=slice(0,k); rs=slice(k+1,2*k+1); ci=k
    labels=gas+['Common PC1']+['res '+g for g in gas]+[x+'/'+y for x,y in pairs]
    groups=np.unique(d.groups[common]);G=len(groups);idx={v:i for i,v in enumerate(groups)}
    row=np.flatnonzero(np.isin(d.items,d.ids[common]));YY=h.centroids(Y[common],d.groups[common]);corr=np.corrcoef(YY,rowvar=False)
    if not np.isfinite(corr).all():raise ValueError('Constant complete-cohort target')
    evals=np.linalg.eigvalsh(corr)[::-1]/k
    records={m:[] for m in MODS};props=[];spec=[];hashes={};allbase=[];allloss=[];logs=[]
    for seed in a.seeds:
        H=hashlib.sha256();seen=np.zeros(G,int);base=np.full((G,Tn),np.nan)
        loss={m:{key:np.full((G,Tn),np.nan) for key in ('full','shuffle','common1','orthogonal','random1')} for m in MODS}
        for m in MODS:
            loss[m]['alphas']=np.full((len(a.robust_alphas),G,Tn),np.nan)
            loss[m]['cross_res']=np.full((k,G,k),np.nan)
        for fold,(tri,tei) in enumerate(b.splits(d.rg[row],seed,a.folds)):
            tr,te=row[tri],row[tei];assert not set(d.rg[tr])&set(d.rg[te]);H.update(np.asarray(te,dtype='<i8').tobytes())
            f,it,ie,xt,xe,verified=h.fold_data(b,d,a,tr,te);assert common[it].all() and common[ie].all() and verified
            g,order,zero,basis,deriv,F=c.pca_contract(h,b,d,a,tr,te,f,xt,xe)
            gt,ge=d.groups[it],d.groups[ie];ug=np.unique(ge);inds=np.array([idx[v] for v in ug]);seen[inds]+=1
            yt,ye=h.centroids(Y[it],gt),h.centroids(Y[ie],ge);np.testing.assert_allclose(ye,YY[inds])
            T,E,ymu,ysd,v,meta=property_transform(yt,ye,gas,pairs);mu=T.mean(0);sd=T.std(0)
            if np.any(sd<=EPS):raise ValueError('Constant decomposed or ratio training target; choose a scientifically justified gas subset')
            y=(T-mu)/sd;base[inds]=(E-mu)**2;props.append({'seed':seed,'fold':fold+1,**meta})
            S=h.standard(f['s']);C=h.standard((X[it],X[ie]));ct=h.centroids(C[0],gt);ct=h.standard((ct,ct))[0]
            ix=np.flatnonzero(h.eligible(X[it],len(p.SMARTS),a)&(ct.std(0)>EPS));assert len(ix)>0
            pp={'S':S,'F':F,'C':(C[0][:,ix],C[1][:,ix])}
            rng=np.random.default_rng(seed+1009*(fold+1));perm=[rng.permutation(len(T)) for _ in range(a.random_controls)]
            halves=[np.array_split(rng.permutation(len(T)),2) for _ in range(a.stability_repeats)]
            for m,(x0,z0) in pp.items():
                x0,z0=h.centroids(x0,gt),h.centroids(z0,ge);sc=np.where(x0.std(0)>EPS,x0.std(0),1.)
                x,z=(x0-x0.mean(0))/sc,(z0-x0.mean(0))/sc
                model=fit(x,y,a.alpha);W=model.coef_;pred=model.predict(z)*sd+mu;L=loss[m]
                L['full'][inds]=(pred-E)**2
                # Same fixed alpha linear fits commute with output decomposition.
                rec=ymu+pred[:,ci,None]*v*ysd+pred[:,rs]
                np.testing.assert_allclose(rec,pred[:,raw],atol=1e-8,rtol=1e-7)
                for j,(aa,bb) in enumerate(pairs):np.testing.assert_allclose(pred[:,2*k+1+j],pred[:,gas.index(aa)]-pred[:,gas.index(bb)],atol=1e-8,rtol=1e-7)
                L['shuffle'][inds]=np.mean([(fit(x,y[ii],a.alpha).predict(z)*sd+mu-E)**2 for ii in perm],axis=0)
                common_dir=u.norm(W[ci]);out=u.direction_pred(x,z,y,common_dir,a.alpha)*sd+mu;L['common1'][inds]=(out-E)**2
                # Euclidean projection in standardized feature coordinates; NOT residualization of feature-score covariances.
                xper=x-(x@common_dir)[:,None]*common_dir;zper=z-(z@common_dir)[:,None]*common_dir
                np.testing.assert_allclose(xper@common_dir,0,atol=1e-9)
                L['orthogonal'][inds]=(fit(xper,y,a.alpha).predict(zper)*sd+mu-E)**2
                L['random1'][inds]=np.mean([(u.direction_pred(x,z,y,rng.normal(size=x.shape[1]),a.alpha)*sd+mu-E)**2 for _ in perm],axis=0)
                for j,aa in enumerate(a.robust_alphas):L['alphas'][j,inds,:]=(fit(x,y,aa).predict(z)*sd+mu-E)**2
                for j in range(k):
                    out=u.direction_pred(x,z,y[:,rs],W[k+1+j],a.alpha)*sd[rs]+mu[rs];L['cross_res'][j,inds,:]=(out-E[:,rs])**2
                # Compare tasks only within the same fold-local basis; fixed target scales.
                half=[]
                for l,r in halves:
                    mat=u.cosmat(fit(x[l],y[l],a.alpha).coef_,fit(x[r],y[r],a.alpha).coef_);half.append((mat+mat.T)/2)
                cos=u.cosmat(W);hh=h.avg(half);response=np.full((Tn,len(names)),np.nan)
                for j in ix:response[:,j]=W@u.slope(ct[:,j],x)
                rr={'seed':seed,'direction_cosine':cos,'absolute_cosine':np.abs(cos),'half_cosine':hh,'chemical_response':response,'norm':np.linalg.norm(W,axis=1),'alpha_cosine':np.stack([np.diag(u.cosmat(W,fit(x,y,aa).coef_)) for aa in a.robust_alphas])}
                if m=='C':
                    w=np.full_like(response,np.nan);w[:,ix]=W;rr['rdkit_coef']=w
                records[m].append(rr)
                if m=='F':
                    beta=(W/sc)@deriv.T;rawx=h.centroids(xt[:,order],gt)
                    np.testing.assert_allclose((rawx-rawx.mean(0))@beta.T,model.predict(x)-model.predict(x).mean(0),atol=1e-6,rtol=1e-5)
                    cur=np.stack([c.normcurve(w,c.weights(g)) for w in beta]);spec.append((seed,g,cur))
            logs.append({'seed':seed,'fold':fold+1,'train_groups':len(yt),'test_groups':len(ye),'eligible_rdkit':len(ix),'pca_verified':bool(verified),'pc1_fraction':meta['pc1_fraction']})
            print(f'[{STAGE}] {seed} fold {fold+1}/{a.folds} | groups {len(yt)}/{len(ye)} | PC1 {meta["pc1_fraction"]:.2%}',flush=True)
        assert np.all(seen==1) and np.isfinite(base).all()
        for m in MODS:
            for key,val in loss[m].items():assert np.isfinite(val).all(),(m,key)
        hashes[str(seed)]=H.hexdigest();allbase.append(base);allloss.append(loss)
    base=np.stack(allbase);draws=np.random.default_rng(71234).multinomial(G,np.full(G,1/G),size=a.bootstrap).astype(float)
    out={};losses={m:np.stack([ll[m]['full'] for ll in allloss]) for m in MODS}
    for m in MODS:
        ll={key:np.stack([q[m][key] for q in allloss]) for key in allloss[0][m]}
        ss={key:score(h,ll[key],base) for key in ('full','shuffle','common1','orthogonal','random1')}
        ss['alphas']=score(h,ll['alphas'],base[:,None,:,:]);cross=ll['cross_res'];br=base[:,:,rs]
        gaps=u.bootstrap_gap(h,cross,br,a,draws)
        ds={key:foldmean(h,records[m],key,a.seeds) for key in ('direction_cosine','absolute_cosine','half_cosine','chemical_response','norm','alpha_cosine')+ (('rdkit_coef',) if m=='C' else ())}
        out[m]={'scores':ss,'residual_cross_skill':score(h,cross,br[:,None,:,:]),'residual_cross_gap':gaps,'direction_summary':ds,'paired_gains':{f'full_minus_{key}':gain(h,ll['full'],ll[key],base,draws) for key in ('shuffle','common1','orthogonal','random1')}}
    lo=max(q[1][0] for q in spec);hi=min(q[1][-1] for q in spec);assert hi>lo
    grid=np.linspace(lo,hi,min(a.curve_points,400));sp=[];ab=[]
    for s in a.seeds:
        vals=np.array([[np.interp(grid,g,w) for w in curves] for seed,g,curves in spec if seed==s]);sp.append(h.avg(vals));ab.append(h.avg(np.abs(vals)))
    prop={key:foldmean(h,props,key,a.seeds) for key in ('pc1_fraction','explained_variance_ratio','pc1_loading','raw_sd_log10','residual_sd_log10','residual_fraction_per_gas','test_residual_fraction','pc1_score_sd')}
    return {'status':'ok','task_names':labels,'task_slices':{'raw':[0,k],'common':ci,'residual':[k+1,2*k+1],'ratios':[2*k+1,Tn]},'ratio_pairs':pairs,'property_correlation':corr,'descriptive_property_pca_variance_ratio':evals,'fold_property_pca':prop,'representations':out,'between_representation_gains':{f'{m1}_minus_{m2}':gain(h,losses[m1],losses[m2],base,draws) for m1,m2 in (('S','F'),('S','C'),('F','C'))},'spectral_sensitivity':{'grid_cm-1':grid,'signed_RMS_mean':h.avg(sp),'absolute_RMS_mean':h.avg(ab)},'fold_log':logs,'checks':{'partition_hashes':hashes,'PCA_verified_folds':len(logs),'total_folds':len(logs),'structure_overlap':0,'complete_group_oof':True,'target_reconstruction':True,'linear_prediction_reconstruction':True,'FTIR_chain_rule_verified':True}}

def reference_check(r,a,root,cov,source,labels):
    if a.self_test or r['status']!='ok':return {'status':'not applicable'}
    stem='4_latent_7a_multi_gas_task_specific_latent_sensitivity'+('' if a.gases==['CO2','H2','He','O2','N2','CH4'] else '_'+ '-'.join(a.gases).lower())+'.json'
    path=next((p for p in (root/'4_latent_7a_outputs'/stem,root/stem) if p.exists()),None)
    if path is None:return {'status':'7a reference not found (raw tasks independently computed)'}
    prev=json.loads(path.read_text(encoding='utf-8'));cfg=prev.get('config',{})
    if any(cfg.get(k)!=getattr(a,k) for k in ('seeds','folds','alpha','poly_dim','ftir_dim','min_positive','attachment_mode','gases')):return {'status':'reference configuration differs','path':str(path)}
    if prev.get('coverage',{}).get('common_item_ids')!=list(map(int,cov['common_item_ids'])):raise ValueError('7a common cohort differs')
    for key in ('audit_sha256','checkpoint_sha256'):
        if prev.get('source',{}).get(key)!=source.get(key):raise ValueError(f'7a {key} differs')
    if prev.get('label_source',{}).get('sha256')!=labels.get('sha256'):raise ValueError('7a target source hash differs')
    if prev['checks']['partition_hashes']!=r['checks']['partition_hashes']:raise ValueError('7a partition hashes differ')
    diff={m:float(np.max(np.abs(np.asarray(prev['representations'][m]['scores']['full']['mean'])-r['representations'][m]['scores']['full']['mean'][:len(a.gases)]))) for m in MODS}
    if max(diff.values())>1e-7:raise ValueError(f'7a baseline reproduction failed: {diff}')
    return {'status':'matched','path':str(path),'max_abs_raw_skill_difference':diff}

def plot(r,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8})
    fig,axes=plt.subplots(4,4,figsize=(23,19),layout='constrained');ax=axes.ravel();gas=a.gases;k=len(gas);cov=r['coverage'];xx=np.arange(k)
    ax[0].bar(xx,cov['per_gas_groups'],color=COL[0]);ax[0].axhline(cov['common_groups'],ls='--',color='#B75C61');ax[0].set_xticks(xx,gas);ax[0].set_title('Complete cohort | union groups');ax[0].set_ylabel('Groups')
    if r['status']!='ok':
        for t in ax[1:]:t.axis('off')
        ax[1].text(.02,.8,r['reason'],transform=ax[1].transAxes,wrap=True);fig.savefig(path,dpi=a.dpi);plt.close(fig);return
    R=r['representations'];P=r['fold_property_pca'];res=slice(k+1,2*k+1);rr=slice(2*k+1,None);labs=r['task_names'];ci=k
    def heat(t,M,xlab,ylab,title,limit=1,annot=True,cmap='RdBu_r'):
        im=t.imshow(M,aspect='auto',cmap=cmap,vmin=-limit,vmax=limit);t.set_xticks(range(len(xlab)),xlab,rotation=90 if len(xlab)>10 else 0,fontsize=7);t.set_yticks(range(len(ylab)),ylab,fontsize=8);t.set_title(title)
        if annot:
            for i,j in np.ndindex(M.shape):
                if np.isfinite(M[i,j]):t.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(M[i,j])>.7*limit else 'black')
        fig.colorbar(im,ax=t,shrink=.72)
    def bars(t,slice_,labels,title):
        pos=np.arange(len(labels));width=.24
        for i,m in enumerate(MODS):
            q=R[m]['scores']['full'];t.bar(pos+(i-1)*width,q['mean'][slice_],width,color=COL[i],yerr=q['seed_sd'][slice_],capsize=2,label=LABEL[m]);t.scatter(pos+(i-1)*width,R[m]['scores']['shuffle']['mean'][slice_],marker='x',s=15,c='k')
        t.set_xticks(pos,labels,rotation=25 if len(labels)>5 else 0);t.axhline(0,color='.5',lw=.6);t.set_ylabel('OOF skill vs train mean');t.set_title(title);t.legend()
    ev=P['explained_variance_ratio'];ax[1].bar(xx+1,ev['mean']*100,yerr=ev['seed_sd']*100,color='#8D73AD',capsize=2);ax[1].set_xticks(xx+1);ax[1].set_ylabel('Train variance (%)');ax[1].set_title(f"Property PCA | PC1 {ev['mean'][0]:.2%}")
    ax[2].bar(xx,P['pc1_loading']['mean'],yerr=P['pc1_loading']['seed_sd'],color='#8D73AD',capsize=2);ax[2].set_xticks(xx,gas);ax[2].set_title('Common PC1 loadings | train only')
    ax[3].bar(xx,100*P['residual_fraction_per_gas']['mean'],yerr=100*P['residual_fraction_per_gas']['seed_sd'],color='#BE8844',capsize=2);ax[3].set_ylabel('Remaining variance (%)');ax[3].set_xticks(xx,gas);ax[3].set_title('Gas residual variance after PC1')
    bars(ax[4],slice(0,k),gas,'Raw gas prediction | x shuffled');bars(ax[5],slice(ci,ci+1),['Common PC1'],'Common score prediction | x shuffled');bars(ax[6],res,gas,'Gas-specific residual prediction | x shuffled')
    if len(labs[rr]):bars(ax[7],rr,labs[rr],'Log permeability ratios | x shuffled')
    else:ax[7].axis('off');ax[7].text(.1,.5,'No predeclared ratio pairs available')
    for i,m in enumerate(MODS):heat(ax[8+i],R[m]['direction_summary']['direction_cosine']['mean'][res,res],gas,gas,f'{LABEL[m]} | residual direction cosine')
    # compare individual directions and functional common-direction baselines, not the tautological native rank-1 fit
    metrics=np.array([[np.nanmean(R[m]['direction_summary']['absolute_cosine']['mean'][:k,:k][~np.eye(k,dtype=bool)]),np.nanmean(R[m]['direction_summary']['absolute_cosine']['mean'][res,res][~np.eye(k,dtype=bool)]),np.nanmean(np.diag(R[m]['direction_summary']['half_cosine']['mean'])[res]),np.nanmean(R[m]['direction_summary']['half_cosine']['mean'][res,res][~np.eye(k,dtype=bool)])] for m in MODS]);pos=np.arange(4);width=.25
    for i,m in enumerate(MODS):ax[11].bar(pos+(i-1)*width,metrics[i],width,label=LABEL[m],color=COL[i]);
    ax[11].set_xticks(pos,['Raw |cos|','Residual |cos|','Residual same gas\nsplit-half','Residual other gas\nsplit-half']);ax[11].axhline(0,color='.5');ax[11].set_ylim(-1,1);ax[11].legend();ax[11].set_title('Direction difference vs reproducibility');ax[11].set_ylabel('Cosine (absolute / signed as labeled)')
    for i,m in enumerate(MODS):
        keys=['full','common1','orthogonal','random1'];q=np.array([R[m]['scores'][key]['mean'][res] for key in keys]);limit=max(.2,np.nanmax(np.abs(q)));heat(ax[12+i],q,gas,['Full','Common rank-1','Orthogonal complement','Random rank-1'],f'{LABEL[m]} | residual skill controls',limit)
    sp=r['spectral_sensitivity'];z=sp['signed_RMS_mean'][np.r_[ci,np.arange(k+1,2*k+1)]];lim=max(.1,np.nanmax(np.abs(z)));grid=sp['grid_cm-1'];im=ax[15].imshow(z,aspect='auto',extent=[grid[0],grid[-1],k+.5,-.5],cmap='RdBu_r',vmin=-lim,vmax=lim);ax[15].invert_xaxis();ax[15].set_yticks(range(k+1),['Common']+gas);ax[15].set_xlabel('Wavenumber (cm⁻¹)');ax[15].set_title('FTIR | common / residual sensitivity (RMS norm)');fig.colorbar(im,ax=ax[15],shrink=.72)
    for i,t in enumerate(ax):t.text(-.10,1.05,chr(97+i),transform=t.transAxes,fontweight='bold',fontsize=13,va='top')
    fig.suptitle(f'4_latent_7a_2 | Common vs gas-specific property information | {cov["common_groups"]} trusted groups | {len(a.seeds)} seeds × {a.folds} folds\nTrain-only property PCA; independent Ridge α={a.alpha:g}; log ratios are database contrasts (conditions unverified)',fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def compact(x):
    # Rounded aggregate floats and compact encoding, no per-fold spectrum or OOF arrays.
    if isinstance(x,dict):return {str(k):compact(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return compact(x.tolist())
    if isinstance(x,(list,tuple)):return [compact(v) for v in x]
    if isinstance(x,(np.bool_,bool)):return bool(x)
    if isinstance(x,(np.integer,int)):return int(x)
    if isinstance(x,(np.floating,float)):return round(float(x),6) if np.isfinite(x) else None
    return x

def main():
    here=Path(__file__).resolve().parent;u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a72');a=u.parse();root=Path(a.root).resolve() if a.root else here
    h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','up6a72');c=load(root/'4_latent_6c_cross_modal_spectral_grounding.py','up6c72')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap);pairs=[(x,y) for x,y in PAIR_CANDIDATES if x in a.gases and y in a.gases]
    if a.self_test:a.seeds=[40,42];a.folds=3;a.poly_dim=10;a.ftir_dim=10;a.min_positive=3;a.random_controls=4;a.stability_repeats=4;a.bootstrap=100;a.dpi=100;a.threads=2
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            b,p,d,X=h.synthetic(a);rng=np.random.default_rng(723);q=X[:,4:];common=q[:,0]+q[:,1];directions=np.array([[1.,0,0,0],[0,0,1,0],[0,0,1,.1],[0,1,0,0],[0,1,0,.1],[0,0,0,1.]])
            Y=np.column_stack([common*2+q@directions[list(u.GAS_COL).index(g)]*.5+rng.normal(size=len(X))*.25 for g in a.gases]);Y[::19,-1]=np.nan;source={'synthetic':True};labels={'synthetic':True}
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b72');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a72');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,labels=u.read_labels(d,source,a)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all();common,cov=u.coverage(d,Y,a.gases);print(f'[{STAGE}] complete trusted items/groups: {cov["common_items"]}/{cov["common_groups"]}',flush=True)
        if cov['common_groups']<max(a.min_common_groups,3*a.folds):r={'status':'audit_only','reason':'Insufficient complete groups; no automatic imputation or gas dropping.'}
        else:r=run(a,u,h,c,b,p,d,X,Y,common,pairs)
        check=reference_check(r,a,root,cov,source,labels)
    r.update(stage=STAGE,revision='v1.0',gases=a.gases,coverage=cov,config={k:getattr(a,k) for k in ('seeds','folds','alpha','robust_alphas','poly_dim','ftir_dim','min_positive','random_controls','bootstrap','stability_repeats','device','self_test')},source={k:source[k] for k in ('source','audit_sha256','checkpoint','checkpoint_sha256','synthetic') if k in source},label_source=labels,descriptor_names=list(p.NAMES),reference_7a=check,protocol={
      'cohort':'Same 7a complete trusted A+B items, union group split, equal-weight group centroids. Group targets are means of log10 permeability (log geometric mean).',
      'targets':'Train-group z-score gas labels; train-only PCA PC1 positive sum loading sign; common score q=Z v; residual in log10 units = (Z-q v^T)*train gas SD. Test targets use frozen transform on true test labels for scoring ONLY. q is fold-specific, not a universal measured property. Residual targets have linear dependency and are not independent gas mechanisms.',
      'ratios':'Predeclared log10 P_A-log10 P_B, from group means. Database permeability-ratio contrasts only; measurement condition/material state comparability unverified. Not a claim of measured mixed-gas selectivity.',
      'models':'Fixed Ridge alpha=10, standardized train-group features and each target, raw gas baseline matched to 7a when present. Robust alpha alternatives fixed, not selected on test. Linear fits with same alpha must reconstruct raw gas predictions from common+residual, and ratios equal differences in raw predictions (verified); decomposition alone cannot improve these models.',
      'controls':'Joint row shuffle of all targets retains inter-task covariance; common1 is rank-1 direction learned from PC1, target-specific scalar readout; orthogonal projects out common coefficient direction in train-standardized feature coordinates before fitting full residual model (not a statistical independence guarantee); random1 is averaged random rank-1 matched control. Residual cross transfer uses residual source ridge direction and target readout; native rank-1 is not evidence of dimensionality.',
      'scoring':'OOF skill=1-SSE/SSE against fold train target mean, per seed pooled over groups. Residual skill denominators are much smaller than raw; do not compare as absolute errors. Residual targets are fold-dependent, same folds and targets across modalities. Paired group bootstrap conditional on fixed OOF, not retraining; seeds reused; exploratory multiple comparisons not corrected.',
      'direction':'Compare within same fold standardized axes. Split-half fits use shared outer-train feature/target basis and outer-train property definition; conditional stability and not independent replication. Chemical response is marginal linear association with standardized RDKit concept, not causal. RDKit ineligible columns null. FTIR coefficients use validated chain-rule Jacobian, RMS normalization for visualization; not spectral intensity or mechanism. Raw and residual direction cosines not independent; residuals have algebraic constraints. No claim of pretraining-specific benefit.',
      'compact_json':'Six-decimal aggregate summaries; no raw OOF, per-fold full direction vectors or spectral curves; 400 point mean spectral curves, aggregate matrices and minimal fold audit. Per-seed summaries retained for key metrics; JSON not sufficient to recompute all bootstrap CIs.'})
    # retain per-seed only for scores and PCA; remove redundant per-seed large direction matrices
    for M in r.get('representations',{}).values():
        for ds in M['direction_summary'].values():ds.pop('per_seed',None)
        M['residual_cross_skill'].pop('per_seed',None)
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_7a_2_self_test_outputs' if a.self_test else '4_latent_7a_2_outputs');out.mkdir(parents=True,exist_ok=True)
    stem=STAGE+('' if a.gases==list(u.GAS_COL) else '_'+ '-'.join(a.gases).lower());png=out/(stem+'.png');js=out/(stem+'.json');plot(r,a,png);js.write_text(json.dumps(compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {png}\n{js} | {js.stat().st_size/1024:.1f} KiB | 7a reference {check["status"]}',flush=True)

if __name__=='__main__':main()
