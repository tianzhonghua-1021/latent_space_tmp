#!/usr/bin/env python
"""7a | Gas-specific task sensitivity on fixed polymer/FTIR/RDKit representations.
Single-task linear audit, not joint multi-task training. One PNG + JSON.
Reuse 4b D4 CO2 cohort and corrected structure audit; restrict to common trusted
A+B complete-case items for ALL requested gases, train and test; union groups.
All trainable preprocessing, direction fitting and target prediction are outer-train-only.
Dependencies: existing 4b, 5a, 6a, 6c and their upstream files. --self-test: mock.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util

STAGE='4_latent_7a_task_specific_latent_sensitivity'
GAS_COL={'CO2':'CO2','H2':'H2','He':'He (Barrer)','O2':'O2','N2':'N2','CH4':'CH4'}
MODS=('S','F','C'); LABEL={'S':'Polymer','F':'PCA-FTIR','C':'RDKit'}
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']
EPS=1e-10

def load(p,n):
    if not p.is_file(): raise FileNotFoundError(f'Required upstream: {p}')
    spec=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(spec); sys.modules[n]=m; spec.loader.exec_module(m); return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2',help='Upstream annotation cohort; not a single-gas prediction filter')
    p.add_argument('--gases',nargs='+',choices=list(GAS_COL),default=list(GAS_COL))
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]); p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    for k,v in {'folds':5,'threads':4,'batch-size':64,'poly-dim':32,'ftir-dim':24,'min-positive':5,'min-common-groups':30,'random-controls':20,'stability-repeats':10,'bootstrap':2000,'dpi':600,'curve-points':800}.items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--alpha',type=float,default=10.);p.add_argument('--robust-alphas',nargs='+',type=float,default=[1.,100.]);p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.skip_historical=True;a.skip_krr=True;a.mapping_alpha=10.;a.regressor='ridge';a.inner_folds=4;a.iterations=400
    # Compatibility defaults forwarded to historical input loaders only.
    a.strengths=[0.,.1,.25,.5,.75,1.];a.alphas=[.1,1,10];a.gammas=[.25,1,4];a.fg_weights=[.1,.25,.5];a.beta=.75;a.cca_dim=4;a.cca_reg=.25;a.control_alpha=10.;a.betas=[.25,.5,.75];a.f_weights=[.1,.25,.5];a.dims=[4,8,12]
    if len(set(a.gases))!=len(a.gases) or len(a.gases)<2 or len(set(a.seeds))!=len(a.seeds) or a.folds<2 or min(a.alpha,*a.robust_alphas)<=0 or min(a.threads,a.batch_size,a.poly_dim,a.ftir_dim,a.min_positive,a.min_common_groups,a.random_controls,a.stability_repeats,a.bootstrap,a.dpi,a.curve_points)<1:p.error('Invalid parameters; use >=2 distinct gases')
    return a

def read_labels(d,source,a):
    # Source is already checksum-verified by 4b -> 2c upstream loader.
    path=Path(source['source'])/'data/bath1709/Dataset.csv';df=pd.read_csv(path)
    if 'Item' not in df:raise ValueError(f'Missing Item in {path}')
    df['Item']=pd.to_numeric(df.Item,errors='raise');assert df.Item.notna().all() and np.all(df.Item==df.Item.astype(int));df['Item']=df.Item.astype(int)
    if df.Item.duplicated().any():raise ValueError('Duplicate Item labels; do not silently aggregate raw metadata')
    ids=np.asarray(d.ids,int);df=df.set_index('Item');missing=set(ids)-set(df.index)
    if missing:raise ValueError(f'Audited Items absent from Dataset.csv: {sorted(missing)}')
    raw=[];status={}
    for gas in a.gases:
        col=GAS_COL[gas]
        if col not in df:raise ValueError(f'Missing exact gas column {col!r}; available columns: {list(df.columns)}')
        v=pd.to_numeric(df.loc[ids,col],errors='coerce').to_numpy(float);ok=np.isfinite(v)&(v>0)
        z=np.full(len(v),np.nan);z[ok]=np.log10(v[ok]);raw.append(z);status[gas]={'source_column':col,'invalid_or_nonpositive_items':ids[~ok].tolist()}
    if 'CO2' in a.gases:np.testing.assert_allclose(raw[a.gases.index('CO2')],d.y,rtol=1e-9,atol=1e-9)
    return np.column_stack(raw),{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'columns':status,'CO2_audit_agreement':('checked' if 'CO2' in a.gases else 'not requested')}

def coverage(d,Y,gases):
    trusted=np.asarray(d.trusted,bool);valid=np.isfinite(Y)&trusted[:,None];common=valid.all(1);gg=np.asarray(d.groups)
    n=len(gases);pair=np.array([[len(np.unique(gg[valid[:,i]&valid[:,j]])) for j in range(n)] for i in range(n)])
    return common,{'matched_items':len(Y),'matched_groups':len(np.unique(gg)),'trusted_items':int(trusted.sum()),'trusted_groups':len(np.unique(gg[trusted])),'per_gas_items':valid.sum(0),'per_gas_groups':np.diag(pair),'pairwise_group_counts':pair,'common_items':int(common.sum()),'common_groups':len(np.unique(gg[common])),'common_item_ids':np.asarray(d.ids)[common],'excluded_trusted_item_ids':np.asarray(d.ids)[trusted&~common]}

def norm(v):
    v=np.asarray(v,float);s=np.linalg.norm(v);return v/s if s>EPS else np.zeros_like(v)

def cosmat(W,V=None):
    W=np.asarray(W);V=W if V is None else np.asarray(V);den=np.linalg.norm(W,axis=1)[:,None]*np.linalg.norm(V,axis=1)[None,:];return np.divide(W@V.T,den,out=np.full(den.shape,np.nan),where=den>EPS)

def fit(x,y,a):return Ridge(alpha=a).fit(x,y)

def slope(x,y):
    x=x-x.mean();y=y-y.mean(0);return x@y/(x@x) if x@x>EPS else np.full(y.shape[1],np.nan)

def direction_pred(x,z,y,v,alpha):
    if np.linalg.norm(v)<=EPS:return np.broadcast_to(y.mean(0),(len(z),y.shape[1]))
    v=norm(v);u=x@v;t=z@v;sd=u.std()
    if sd<=EPS:return np.broadcast_to(y.mean(0),(len(z),y.shape[1]))
    # Equalize projected feature scale so rank-1 readouts receive the same shrinkage.
    return fit(((u-u.mean())/sd)[:,None],y,alpha).predict(((t-u.mean())/sd)[:,None])

def skill(loss,base):return np.divide(base-loss,base,out=np.full(np.broadcast_shapes(np.shape(loss),np.shape(base)),np.nan),where=base>EPS)

def summarize(h,folds,key,a):
    vals=[h.avg([q[key] for q in folds if q['seed']==s]) for s in a.seeds];return {'mean':h.avg(vals),'per_seed':vals,'seed_sd':np.nanstd(vals,axis=0,ddof=1) if len(vals)>1 else np.zeros_like(vals[0])}

def score_summary(h,loss,base):
    # loss shape seed, optional axes, group, target. Equal weight per union group.
    vals=skill(loss.sum(axis=-2),base.sum(axis=-2));return {'mean':h.avg(vals),'per_seed':vals,'seed_sd':np.std(vals,axis=0,ddof=1) if len(vals)>1 else np.zeros_like(vals[0])}

def bootstrap_gap(h,loss,base,a,draws):
    # loss shape seed, source, group, target. Gap = native minus cross-task skill.
    K=loss.shape[1];native=np.stack([loss[:,i,:,i] for i in range(K)],axis=-1);diff=loss-native[:,None,:,:]
    est=h.avg(skill(loss.sum(-2),base.sum(-2)[:,None,:]),axis=0);gap=np.diag(est)[None,:]-est
    ratios=[]
    for i in range(len(loss)):
        den=draws@base[i];num=np.einsum('bg,sgt->bst',draws,diff[i]);ratios.append(np.divide(num,den[:,None,:],out=np.full_like(num,np.nan),where=den[:,None,:]>EPS))
    v=h.avg(ratios);return {'native_minus_cross':gap,'bootstrap95_lo':np.nanquantile(v,.025,axis=0),'bootstrap95_hi':np.nanquantile(v,.975,axis=0)}

def run(h,c,b,p,d,X,Y,a,common):
    names=list(p.NAMES);K=Y.shape[1];groups=np.unique(d.groups[common]);G=len(groups);idx={v:i for i,v in enumerate(groups)}
    # Only complete A+B rows enter train AND test PCA. All gases see identical cohort.
    row=np.flatnonzero(np.isin(d.items,d.ids[common]));folds={m:[] for m in MODS};foldlog=[];hashes={};spectral=[];losses=[];oofs=[]
    # Descriptive property structure, not a fitted feature or evaluation target transformation.
    YY=h.centroids(Y[common],d.groups[common]);corr=np.corrcoef(YY,rowvar=False)
    for seed in a.seeds:
        H=hashlib.sha256();base=np.full((G,K),np.nan);seen=np.zeros(G,int);preds={m:np.full((G,K),np.nan) for m in MODS};loss={m:{'full':np.full((G,K),np.nan),'shuffle':np.full((G,K),np.nan),'random1':np.full((G,K),np.nan),'cross':np.full((K,G,K),np.nan),'shuffled_source':np.full((K,G,K),np.nan),'alpha':np.full((len(a.robust_alphas),G,K),np.nan)} for m in MODS}
        for fold,(tri,tei) in enumerate(b.splits(d.rg[row],seed,a.folds)):
            tr,te=row[tri],row[tei];assert not set(d.rg[tr])&set(d.rg[te]);H.update(np.asarray(te,dtype='<i8').tobytes())
            f,it,ie,xt,xe,verified=h.fold_data(b,d,a,tr,te);assert common[it].all() and common[ie].all()
            g,order,zero,basis,deriv,F=c.pca_contract(h,b,d,a,tr,te,f,xt,xe)
            gt,ge=d.groups[it],d.groups[ie];ug=np.unique(ge);inds=np.array([idx[v] for v in ug]);seen[inds]+=1
            yt,ye=h.centroids(Y[it],gt),h.centroids(Y[ie],ge);np.testing.assert_allclose(ye,YY[inds]);mu=yt.mean(0);sd=yt.std(0)
            if np.any(sd<=EPS):raise ValueError('Constant training target; cannot compare standardized sensitivities')
            y=(yt-mu)/sd;base[inds]=(ye-mu)**2
            # Standardize GROUP centroids to unit train SD, retaining exact F Jacobian.
            S=h.standard(f['s']);C=h.standard((X[it],X[ie]));Cfull=h.centroids(C[0],gt)
            eligible=h.eligible(X[it],len(p.SMARTS),a)&(Cfull.std(0)>EPS);ix=np.flatnonzero(eligible)
            if not len(ix):raise ValueError('No eligible RDKit coordinates')
            pairs={'S':S,'F':F,'C':(C[0][:,ix],C[1][:,ix])}
            rng=np.random.default_rng(seed+1009*(fold+1));n=len(yt)
            perm=[rng.permutation(n) for _ in range(a.random_controls)]
            splits=[np.array_split(rng.permutation(n),2) for _ in range(a.stability_repeats)]
            fold_record={'seed':seed,'fold':fold+1,'train_groups':len(yt),'test_groups':len(ye),'train_items':len(it),'test_items':len(ie),'test_group_ids':ug,'pca_basis_verified':verified,'eligible_descriptors':[names[i] for i in ix],'train_target_sd':sd}
            for m,(x0,z0) in pairs.items():
                x0,z0=h.centroids(x0,gt),h.centroids(z0,ge);sc=x0.std(0);sc=np.where(sc>EPS,sc,1.)
                x,z=(x0-x0.mean(0))/sc,(z0-x0.mean(0))/sc
                model=fit(x,y,a.alpha);W=model.coef_;pr=model.predict(z)*sd+mu;preds[m][inds]=pr;loss[m]['full'][inds]=(pr-ye)**2
                # Joint label permutation preserves between-gas correlation and all cohort details.
                ws=[fit(x,y[ii],a.alpha) for ii in perm];loss[m]['shuffle'][inds]=np.mean([(q.predict(z)*sd+mu-ye)**2 for q in ws],axis=0)
                # 1D source direction fit on outer-train, target readout trained only on outer-train.
                # Same rank/readout regularization and train-score normalization for diagonal, off-diagonal and controls.
                for src in range(K):
                    out=direction_pred(x,z,y,W[src],a.alpha)*sd+mu;loss[m]['cross'][src,inds,:]=(out-ye)**2
                    loss[m]['shuffled_source'][src,inds,:]=np.mean([(direction_pred(x,z,y,q.coef_[src],a.alpha)*sd+mu-ye)**2 for q in ws],axis=0)
                loss[m]['random1'][inds]=np.mean([(direction_pred(x,z,y,rng.normal(size=x.shape[1]),a.alpha)*sd+mu-ye)**2 for _ in perm],axis=0)
                # Training split-half same-task reproducibility vs different-task direction similarity;
                # nested model fits on disjoint halves in outer-train basis. No test labels.
                rep=[]
                for l,r in splits:
                    w1=fit(x[l],y[l],a.alpha).coef_;w2=fit(x[r],y[r],a.alpha).coef_;mat=cosmat(w1,w2);rep.append((mat+mat.T)/2)
                half=h.avg(rep);cm=cosmat(W);rob=[]
                for ai,alpha in enumerate(a.robust_alphas):
                    q=fit(x,y,alpha);pp=q.predict(z)*sd+mu;loss[m]['alpha'][ai,inds,:]=(pp-ye)**2;rob.append(np.diag(cosmat(W,q.coef_)))
                # Chemical concept association response: per train-group SD of C, y in train SD.
                # Marginal direction, not a causal perturbation; identical chemical labels in S,F,C.
                ct=h.centroids(C[0],gt);ct=h.standard((ct,ct))[0];resp=np.full((K,len(names)),np.nan)
                for j in ix:resp[:,j]=W@slope(ct[:,j],x)
                sens=W**2;en=np.divide(sens,sens.sum(1,keepdims=True),out=np.zeros_like(sens),where=sens.sum(1,keepdims=True)>EPS)
                rec={'seed':seed,'fold':fold+1,'signed_cosine':cm,'absolute_cosine':np.abs(cm),'half_cosine':half,'half_same_minus_diff':np.diag(half)[:,None]-half,'alpha_direction_cosine':np.array(rob),'chemical_response':resp,'sensitivity_energy':en,'coefficient_norm':np.linalg.norm(W,axis=1),'coef':W,'coordinate_std':sc}
                if m in ('S','F'):
                    dim=a.poly_dim if m=='S' else a.ftir_dim;rec['pc_rank_energy']=np.pad(en,((0,0),(0,dim-en.shape[1])),constant_values=np.nan)
                if m=='C':
                    wfull=np.full((K,len(names)),np.nan);wfull[:,ix]=W;rec['rdkit_weights']=wfull
                if m=='F':
                    # d y_std / d processed spectrum. h.standard then group normalization.
                    beta=(W/sc)@deriv.T
                    # Numerical chain rule check on real train coordinates (intercept cancels).
                    # Group centroid raw spectra are same group centroids used by the model.
                    raw=h.centroids(xt[:,order],gt);np.testing.assert_allclose((raw-raw.mean(0))@beta.T,model.predict(x)-model.predict(x).mean(0),atol=1e-6,rtol=1e-5)
                    w=c.weights(g);normed=np.stack([c.normcurve(v,w) for v in beta]);spectral.append({'seed':seed,'fold':fold+1,'grid':g,'curves':normed,'raw_derivative':beta})
                folds[m].append(rec)
            foldlog.append(fold_record);print(f'seed {seed} fold {fold+1}/{a.folds} | train/test groups {len(yt)}/{len(ye)} | RDKit eligible {len(ix)}',flush=True)
        assert np.all(seen==1) and np.isfinite(base).all()
        for m in MODS:
            assert np.isfinite(preds[m]).all()
            for k,v in loss[m].items():assert np.isfinite(v).all(),(m,k)
        hashes[str(seed)]=H.hexdigest();losses.append((base,loss));oofs.append({'seed':seed,'predicted_log10':preds})
    base=np.array([r[0] for r in losses]);rng=np.random.default_rng(71234);draws=rng.multinomial(G,np.full(G,1/G),size=a.bootstrap).astype(float);out={}
    for m in MODS:
        ll={k:np.stack([r[1][m][k] for r in losses]) for k in losses[0][1][m]};scores={k:score_summary(h,v,base[:,None,:,:] if v.ndim==4 else base) for k,v in ll.items()}
        cross=ll['cross'];native=np.stack([cross[:,i,:,i] for i in range(K)],axis=-1);scores['native1']=score_summary(h,native,base)
        shuffled=ll['shuffled_source'];shnative=np.stack([shuffled[:,i,:,i] for i in range(K)],axis=-1);scores['shuffled_native1']=score_summary(h,shnative,base)
        # Conditional fixed-OOF paired group bootstrap; same group resamples for all seeds.
        gains={}
        for label,u,v in [('full_minus_shuffle',ll['full'],ll['shuffle']),('native1_minus_random1',native,ll['random1']),('native1_minus_shuffled_native1',native,shnative),('native1_minus_full',native,ll['full'])]:
            den=np.einsum('bg,sgt->sbt',draws,base);num=np.einsum('bg,sgt->sbt',draws,v-u);vals=h.avg(np.divide(num,den,out=np.full_like(num,np.nan),where=den>EPS));gains[label]={'mean':h.avg(skill(u.sum(1),base.sum(1))-skill(v.sum(1),base.sum(1))),'bootstrap95_lo':np.nanquantile(vals,.025,axis=0),'bootstrap95_hi':np.nanquantile(vals,.975,axis=0)}
        summary={k:summarize(h,folds[m],k,a) for k in ['signed_cosine','absolute_cosine','half_cosine','half_same_minus_diff','alpha_direction_cosine','chemical_response','coefficient_norm']+(['rdkit_weights'] if m=='C' else ['pc_rank_energy'])}
        out[m]={'scores':scores,'direction_summary':summary,'cross_task_gap':bootstrap_gap(h,cross,base,a,draws),'paired_gains':gains,'fold_directions':folds[m]}
    # Plot/report wave coordinates in common train-grid intersection; only for visualization.
    lo=max(q['grid'][0] for q in spectral);hi=min(q['grid'][-1] for q in spectral);assert hi>lo;grid=np.linspace(lo,hi,a.curve_points)
    sp=[];ab=[]
    for seed in a.seeds:
        v=[np.array([np.interp(grid,q['grid'],u) for u in q['curves']]) for q in spectral if q['seed']==seed];sp.append(h.avg(v));ab.append(h.avg(np.abs(v)))
    return {'status':'ok','property_correlation':corr,'group_ids':groups,'group_targets_log10':YY,'representations':out,'FTIR_spectral_sensitivity':{'grid_cm-1':grid,'signed_mean':h.avg(sp),'signed_per_seed':sp,'absolute_envelope':h.avg(ab),'folds':spectral},'oof':oofs,'fold_log':foldlog,'checks':{'partition_hashes':hashes,'structure_overlap':0,'complete_group_oof':True,'PCA_verified_folds':sum(q['pca_basis_verified'] for q in foldlog),'total_folds':len(foldlog)}}


def plot(r,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(4,4,figsize=(23,19),layout='constrained');ax=axs.ravel();gases=a.gases;K=len(gases);cov=r['coverage'];xx=np.arange(K)
    ax[0].bar(xx,cov['per_gas_groups'],color=COL[0]);ax[0].axhline(cov['common_groups'],ls='--',color=COL[4],label=f"Common = {cov['common_groups']}");ax[0].set_xticks(xx,gases);ax[0].set_ylabel('Trusted union groups');ax[0].legend()
    if r['status']!='ok':
        for t in ax[1:]:t.axis('off')
        ax[1].text(0,.8,r['reason'],wrap=True,transform=ax[1].transAxes);fig.suptitle('7a | Insufficient common cohort — audit only');fig.savefig(path,dpi=a.dpi);plt.close(fig);return
    def mat(axis,V,title,vmin,vmax,cmap='RdBu_r',labs=None):
        im=axis.imshow(V,vmin=vmin,vmax=vmax,cmap=cmap,aspect='auto');axis.set_xticks(xx,gases);axis.set_yticks(xx,gases if labs is None else labs)
        if K<=8:
            for i in range(K):
                for j in range(K):
                    if np.isfinite(V[i,j]):axis.text(j,i,f'{V[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(V[i,j])>.75*max(abs(vmin),abs(vmax)) else 'black')
        axis.set_title(title);fig.colorbar(im,ax=axis,shrink=.7)
    mat(ax[1],r['property_correlation'],'Common-cohort property correlation',-1,1)
    R=r['representations'];wid=.23
    for i,m in enumerate(MODS):
        q=R[m]['scores']['full'];ax[2].bar(xx+(i-1)*wid,q['mean'],width=wid,color=COL[i],label=LABEL[m],yerr=q['seed_sd'],capsize=2);ax[2].scatter(xx+(i-1)*wid,R[m]['scores']['shuffle']['mean'],marker='x',color='black',s=13)
    ax[2].set_xticks(xx,gases);ax[2].axhline(0,color='.5',lw=.7);ax[2].set_ylabel('OOF skill vs train mean');ax[2].legend();ax[2].set_title('Full prediction | x = shuffled labels')
    for i,m in enumerate(MODS):mat(ax[3+i],R[m]['direction_summary']['signed_cosine']['mean'],LABEL[m]+' | signed direction cosine',-1,1)
    lim=max(.05,max(np.nanmax(np.abs(R[m]['cross_task_gap']['native_minus_cross'])) for m in MODS))
    for i,m in enumerate(MODS):
        q=R[m]['cross_task_gap']['native_minus_cross'];mat(ax[6+i],q,LABEL[m]+' | native minus source-task skill',-lim,lim);ax[6+i].set_xlabel('Target gas');ax[6+i].set_ylabel('Source direction gas')
    C=r['FTIR_spectral_sensitivity'];im=ax[9].imshow(C['signed_mean'],aspect='auto',extent=[C['grid_cm-1'][0],C['grid_cm-1'][-1],K-.5,-.5],cmap='RdBu_r',vmin=-np.nanmax(np.abs(C['signed_mean'])),vmax=np.nanmax(np.abs(C['signed_mean'])));ax[9].invert_xaxis();ax[9].set_yticks(xx,gases);ax[9].set_xlabel('Wavenumber (cm⁻¹)');ax[9].set_title('FTIR property sensitivity | signed RMS norm');fig.colorbar(im,ax=ax[9],shrink=.7)
    W=R['C']['direction_summary']['rdkit_weights']['mean'];names=r['descriptor_names'];lim=max(.01,np.nanmax(np.abs(W)));im=ax[10].imshow(W,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);ax[10].set_xticks(np.arange(len(names)),names,rotation=90,fontsize=6);ax[10].set_yticks(xx,gases);ax[10].set_title('RDKit standardized property coefficients');fig.colorbar(im,ax=ax[10],shrink=.7)
    for i,m in enumerate(MODS):
        H=R[m]['direction_summary']['half_cosine']['mean'];diag=np.diag(H);off=(np.nansum(H,axis=1)-diag)/np.maximum(1,np.isfinite(H).sum(1)-1);ax[11].scatter(xx+(i-1)*wid,diag,color=COL[i],label=LABEL[m]);ax[11].scatter(xx+(i-1)*wid,off,marker='x',color=COL[i]);
        for j in range(K):ax[11].plot([xx[j]+(i-1)*wid]*2,[diag[j],off[j]],color=COL[i],alpha=.45)
    ax[11].set_xticks(xx,gases);ax[11].axhline(0,color='.6',lw=.7);ax[11].set_ylim(-1.05,1.05);ax[11].set_ylabel('Split-half signed cosine');ax[11].set_title('Direction stability | circle same gas, x other gases');ax[11].legend()
    for i,m in enumerate(('S','F')):
        v=R[m]['direction_summary']['pc_rank_energy']['mean'];axis=ax[12+i];im=axis.imshow(v,aspect='auto',cmap='YlOrRd',vmin=0,vmax=max(.01,np.nanmax(v)));axis.set_yticks(xx,gases);axis.set_xticks(np.arange(0,v.shape[1],max(1,v.shape[1]//8)),np.arange(1,v.shape[1]+1,max(1,v.shape[1]//8)));axis.set_xlabel('Fold-local PCA rank (not aligned axes)');axis.set_title(LABEL[m]+' | relative squared sensitivity');fig.colorbar(im,ax=axis,shrink=.7)
    lim=max(.01,max(np.nanmax(np.abs(R[m]['direction_summary']['chemical_response']['mean'])) for m in ('S','F')))
    for i,m in enumerate(('S','F')):
        v=R[m]['direction_summary']['chemical_response']['mean'];axis=ax[14+i];im=axis.imshow(v,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);axis.set_xticks(np.arange(len(names)),names,rotation=90,fontsize=6);axis.set_yticks(xx,gases);axis.set_title(LABEL[m]+' | marginal chemical-direction response');fig.colorbar(im,ax=axis,shrink=.7)
    ax[0].set_title('Common cohort audit');
    for i,t in enumerate(ax):t.text(-.09,1.07,chr(97+i),transform=t.transAxes,fontweight='bold',fontsize=14,va='top')
    fig.suptitle(f'4_latent_7a | Task-specific latent sensitivity | {cov["common_groups"]} complete trusted groups | {len(a.seeds)} seeds × {a.folds} folds\nFixed Ridge alpha={a.alpha:g}; independent single-gas tasks; no shared-space alignment',fontweight='bold',fontsize=16);fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)


def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','up6a7a');c=load(root/'4_latent_6c_cross_modal_spectral_grounding.py','up6c7a')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:a.seeds=[40,42];a.folds=3;a.poly_dim=10;a.ftir_dim=10;a.min_positive=3;a.random_controls=4;a.stability_repeats=4;a.bootstrap=100;a.dpi=100;a.threads=2
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            b,p,d,X=h.synthetic(a);rng=np.random.default_rng(723);q=X[:,4:];common=q[:,0]+q[:,1];directions=np.array([[1.,0,0,0],[0,0,1,0],[0,0,1,.1],[0,1,0,0],[0,1,0,.1],[0,0,0,1.]])
            Y=np.column_stack([common*.6+q@directions[list(GAS_COL).index(g)]+rng.normal(size=len(X))*.25 for g in a.gases]);Y[::19,-1]=np.nan;source={'synthetic':True};labels={'synthetic':True}
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b7a');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a7a');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,labels=read_labels(d,source,a)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all();common,cov=coverage(d,Y,a.gases);print(f'[{STAGE}] coverage: {cov["common_items"]} common items / {cov["common_groups"]} independent groups; {dict(zip(a.gases,cov["per_gas_groups"]))}',flush=True)
        if cov['common_groups']<max(a.min_common_groups,3*a.folds):r={'status':'audit_only','reason':f'Only {cov["common_groups"]} complete groups; minimum {max(a.min_common_groups,3*a.folds)}. No automatic gas dropping or imputation; choose a predeclared smaller gas set with --gases if scientifically justified.'}
        else:r=run(h,c,b,p,d,X,Y,a,common)
    r.update(stage=STAGE,revision='v1.0',gases=a.gases,config=vars(a),source=source,label_source=labels,coverage=cov,descriptor_names=list(p.NAMES),protocol={
      'cohort':'4b D4 CO2 annotation cohort subset; all requested gases positive finite in original Dataset.csv, trusted A+B only for both train/test. No imputation. Group split uses union structure IDs. Fold-local PCA on common items only. Equal-weight group centroid inputs and mean log10 targets; group means are synthetic aggregates of any multiple matched items, not new experimental measurements. Overall scope conditional on CO2-audited cohort and complete cases.',
      'model':'Independent single-target Ridge (multioutput implementation is algebraically independent), fixed alpha shared across gases and representations; group train coordinate and target z-scaling; alternatives 1/100 fixed sensitivity checks, not selected. R2-like OOF skill against fold train group mean, pooled per seed. No joint neural multitask training or alignment. Fixed alpha is diagnostic, not a tuned performance ceiling.',
      'directions':'Signed cosine on train-standardized axes within same outer fold, no cross-fold PCA axis averaging. Split-half fits use disjoint halves of train groups in same outer-train coordinate basis and target scaling, compare same vs other gas; descriptive stability, not independent replication. Direction coefficient is a model sensitivity covector. Magnitude depends on scaling/regularization, and direction comparison does not imply causal transport mechanism.',
      'cross_task':'Each source gas Ridge coefficient normalized to unit length defines rank-1 projection. Standardize each projected score using outer-train mean/SD, then fit independent target Ridge readout from projected outer training features; test using same groups. Native-minus-cross skill (positive means native better), full skill and random matched rank/source-label shuffled controls. All source and target task fits use training labels only. No test target used as feature.',
      'controls':'Shared joint permutation of gas label rows preserves inter-gas covariance; shuffled full fit and shuffled-source direction (target readout still fit with real outer-training target). Random rank-1 direction controls averaged at loss level; no best-replicate selection. Bootstrap common group counts across seeds on fixed OOF losses, conditional interval, not retraining or multiple-testing-adjusted inference.',
      'chemistry':'RDKit eligible columns chosen on train items and train group variance only. Marginal concept-associated direction through standardized S/F/C (slope) dotted with gas coefficient, result in SD target per SD concept. Not conditionally isolated or causal. RDKit direct coefficient uses standardized groups; unavailable descriptors are recorded as null, not zero. Sensitivity energies in fold-local coordinates only. PC rank energy plots aggregate variance-order indices, not common aligned PCA axes; they are descriptive, not fixed latent feature identities.',
      'FTIR':'6c validated train-only PCA derivative, plus group-scale derivative correction, checked numerically against predictions. Signed sensitivity per processed spectral coordinate, fold RMS normalized for plot; not predicted spectra nor peak intensities. Mean signed curve may cancel; absolute envelope and raw derivatives in JSON. No supervised axis selected using test labels.',
      'limits':'No inference about pretraining-specific advantage without random encoder/Morgan controls. Gas condition comparability not independently established; no diffusion/solubility mechanism or causal claim. Distinct task direction estimates may reflect label noise, correlated labels or weak predictions. Do not interpret direction differences as strong evidence without held-out skill, stability and functional cross-task gaps. No selectivity targets by default.'})
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_7a_self_test_outputs' if a.self_test else '4_latent_7a_outputs');out.mkdir(parents=True,exist_ok=True);stem='4_latent_7a_multi_gas_task_specific_latent_sensitivity'+('' if a.gases==list(GAS_COL) else '_'+ '-'.join(a.gases).lower());png=out/(stem+'.png');js=out/(stem+'.json');plot(r,a,png);js.write_text(json.dumps(h.clean(r),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(f'[done] {png}\n{js}',flush=True)

if __name__=='__main__':main()
