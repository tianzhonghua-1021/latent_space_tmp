#!/usr/bin/env python
"""10d: seven operational shared/private spaces, model comparison, FTIR mapping.
No quadrant screening or property-supervised decomposition. Fold-train only.
Requires previous 7a, 9a, 10a, 10b, 10c and data-loader scripts.
One PNG and compact JSON (<10,000,000 bytes). Use --self-test for synthetic smoke test.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.linalg import svd
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
STAGE='4_latent_10d_model_comparison_spectral_mapping'
V='CSF'; MODELS=('Ridge','KRR','SVR','RF','CatBoost'); SPACES=('P_C','P_S','P_F','H_CS','H_CF','H_SF','H_CSF'); EPS=1e-10
ANCHORS=('carbonyl','ester','amide','aliphatic_CH2','aromatic_atom_frac','ring_atom_frac','hbd_per_heavy','frac_O')
COL=['#BE8844','#406D9B','#228577','#8D73AD','#A04B52','#64748b','#343d50']

def load(p,n):
    import importlib.util
    if not p.is_file():raise FileNotFoundError(f'Required upstream: {p}')
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m

def folds(n,k,seed):return list(KFold(k,shuffle=True,random_state=int(seed)%2**32).split(np.arange(n)))
def combo(*xs):return np.column_stack(xs)/np.sqrt(len(xs))
def span(w):
    u,s,_=svd(w,full_matrices=True);r=int(np.sum(s>max(EPS,s[0]*1e-9))) if len(s) else 0
    return u[:,:r],u[:,r:]
def linear(x,z,y,alpha):
    mu=x.mean(0);ym=y.mean(0);xx=x-mu
    W=np.linalg.solve(xx.T@xx+alpha*np.eye(x.shape[1]),xx.T@(y-ym));return (z-mu)@W+ym,W

def total_skill(y,p,b):
    d=np.sum((y-b)**2);return float(1-np.sum((y-p)**2)/d) if d>EPS else np.nan

def axis_skill(y,p,mu):
    d=np.sum((y-mu)**2,0);return 1-np.divide(np.sum((y-p)**2,0),d,out=np.full_like(d,np.nan),where=d>EPS)

def norm_energy(x):
    x=np.maximum(np.asarray(x,float),0);s=x.sum();return x/s if s>EPS else np.zeros_like(x)

def probe_energy(M):
    E=M*M;den=E.sum(0);return np.mean(E[:,den>EPS]/den[den>EPS],axis=1) if np.any(den>EPS) else np.zeros(M.shape[0])

def build(up,A,b,c,S,F,C,t,e,a,diag=False):
    B,m,_,_=b.parents(up,A,S,F,C,t,e,a);n=len(t);X={k:np.vstack(B[k]) for k in V};r=a.primary_rank
    if min(v.shape[1] for v in X.values())<=3*r:raise ValueError('Need >3*rank dimensions in each view for seven-space decomposition; reduce --primary-rank.')
    W,H,_=c.shared_gcca(X,n,r,a.cca_reg10);parts={};bases={};local={};rem={};q3={};pq={};errors=[]
    # A triple span, then pair spans inside its complement. Pair spans can overlap;
    # private is orthogonal to union of all three local shared loading spans.
    for k in V:
        q3[k],rem[k]=span(W[k]);assert q3[k].shape[1]==r
    U={k:X[k]@rem[k] for k in V};local['H_CSF']=H
    bases['H_CSF']={}
    for k in V:
        _,sd=c.fit_scale(X[k]@W[k],n);bases['H_CSF'][k]=W[k]/sd
    parts['H_CSF']=np.mean(list(H.values()),axis=0)
    for pair in ('CS','CF','SF'):
        ww,ll,ss,_=c.pair_shared(A,U,n,pair,r,a.cca_reg10);key='H_'+pair;local[key]=ll;parts[key]=np.mean(list(ll.values()),axis=0);bases[key]={k:rem[k]@ww[k]/ss[k] for k in pair}
        for k in pair:pq.setdefault(k,[]).append(rem[k]@ww[k])
    overlap={}
    for k in V:
        q,p=span(np.column_stack([q3[k],*pq[k]]));key='P_'+k;parts[key]=X[k]@p;local[key]={k:parts[key]};bases[key]={k:p}
        errors.append(float(np.max(abs(X[k]-X[k]@q@q.T-X[k]@p@p.T))));errors.append(float(np.max(abs(q.T@p))))
        v,w=[span(z)[0] for z in pq[k]];overlap[k]=float(np.linalg.norm(v.T@w,'fro')**2/r)
    assert max(errors)<1e-8
    # Property models use the same geometry within each space; no reweighting by model.
    P={k:(x[:n],x[n:]) for k,x in parts.items()};P.update({k:B[k] for k in ('C','S','F','C+S','S+F')});P['C+S+F']=A.combo(B['C'],B['S+F']);P['C+F']=A.combo(B['C'],B['F'])
    for k in V:
        others=[j for j in V if j!=k];base=A.combo(*(B[j] for j in others));P['base_'+k]=base;P['base_'+k+'+P_'+k]=A.cat(base,P['P_'+k])
    # Original pair shared baselines (not triple-removed), bridge to 10c.
    for pair in ('CS','CF','SF'):
        _,ll,_,_=c.pair_shared(A,X,n,pair,r,a.cca_reg10);xx=np.mean(list(ll.values()),axis=0);P['raw_H_'+pair]=(xx[:n],xx[n:])
    D={'max_reconstruction_error':max(errors),'pair_overlap':overlap}
    if not diag:return P,D
    D.update(X=X,m=m,local=local,bases=bases,parts=parts)
    return P,D

def model_grid(A,p,y,kind,a,seed):
    x,z=p
    if kind in ('Ridge','KRR'):return A.predict(p,y,kind)
    if kind=='SVR':configs=[(1.,.1,.25),(10.,.1,1.),(10.,.2,.25),(30.,.1,1.)]
    elif kind=='RF':configs=[(3,2),(None,2),(None,5)]
    else:configs=[(4,180,.05),(6,180,.05),(4,350,.04)]
    out=[]
    for h in configs:
        if kind=='SVR':model=SVR(C=h[0],epsilon=h[1],gamma=h[2],kernel='rbf')
        elif kind=='RF':model=RandomForestRegressor(n_estimators=a.rf_trees,max_depth=h[0],min_samples_leaf=h[1],max_features=1.,random_state=seed,n_jobs=1)
        else:model=CatBoostRegressor(depth=h[0],iterations=max(3,int(h[1]*a.cat_iterations_scale)),learning_rate=h[2],loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=1,random_seed=seed)
        model.fit(x,y);out.append(model.predict(z))
    return np.column_stack(out),configs

def diag_fold(c,A,D,y,t,e,names,a):
    X=D['X'];n=len(t);m=D['m'];fm,mask=c.raw_F_map(m);p=m['F_preprocess'];inv=np.zeros((X['F'].shape[1],fm.shape[0]));inv[:,mask]=p['components']*np.asarray(p['scale'])*m['F_parent_scale'][:,None]
    # derivative / inverse identity (valid subspace)
    assert np.max(abs(inv@fm-np.eye(len(inv))))<1e-8
    transfer={};learn={};assoc={};curves={};named={};spectral_skill={};property_maps={};space_maps={};axis_distribution={};alpha=a.map_alpha
    for source in V:
        for target in V:
            if source==target:continue
            x,z=X[source][:n],X[source][n:];Y=X[target];pred,w=linear(x,z,Y[:n],alpha);k=source+'->'+target
            transfer[k]={'Ridge':total_skill(Y[n:],pred,Y[:n].mean(0)),'KRR':total_skill(Y[n:],c.smap(x,z,Y[:n],'KRR',alpha,a.map_gamma),Y[:n].mean(0))}
            if target=='F':
                yy=(Y[n:]-Y[:n].mean(0))@inv;pp=(pred-Y[:n].mean(0))@inv;rr=yy-pp
                curves[source+'_pred']=norm_energy(np.mean(pp**2,0));curves[source+'_res']=norm_energy(np.mean(rr**2,0));spectral_skill[source]=axis_skill(yy,pp,np.zeros(yy.shape[1]))
                # direct forward response for each unit source score; not a derivative of reverse probe
                curves[source+'_forward']=probe_energy((w@inv).T)
            if source=='F':curves[target+'_reverse']=probe_energy(fm@w)
    for key in SPACES:
        ll=D['local'][key];scores={};third={};laxis=[]
        for k,Y in ll.items():
            others=[j for j in ll if j!=k] if len(ll)>1 else [j for j in V if j!=k]
            xx=combo(*(X[j] for j in others));pred,_=linear(xx[:n],xx[n:],Y[:n],alpha);scores[k]={'Ridge':total_skill(Y[n:],pred,Y[:n].mean(0)),'KRR':total_skill(Y[n:],c.smap(xx[:n],xx[n:],Y[:n],'KRR',alpha,a.map_gamma),Y[:n].mean(0))}
            pk=c.smap(xx[:n],xx[n:],Y[:n],'KRR',alpha,a.map_gamma);laxis.append(axis_skill(Y[n:],pk,Y[:n].mean(0)))
            if len(ll)==2:
                j=next(j for j in V if j not in ll);p0,_=linear(X[j][:n],X[j][n:],Y[:n],alpha);third[k]=total_skill(Y[n:],p0,Y[:n].mean(0))
        learn[key]={'members':scores,'third_Ridge':third,'Ridge':float(np.mean([x['Ridge'] for x in scores.values()])),'KRR':float(np.mean([x['KRR'] for x in scores.values()]))}
        z=D['parts'][key];uy=[]
        for j in range(z.shape[1]):
            pp=c.smap(z[:n,j:j+1],z[n:,j:j+1],y[t],'KRR',a.property_alpha,a.map_gamma);uy.append(total_skill(y[e],pp,y[t].mean()))
        axis_distribution[key]=np.column_stack((np.nanmean(np.vstack(laxis),axis=0),uy))
        if len(ll)>1:
            cc=[A.corr(ll[k][n:],ll[j][n:]) for i,k in enumerate(ll) for j in list(ll)[i+1:]];assoc[key]=float(np.nanmean(cc))
        if 'F' in ll:
            # shared consensus is mean of local scores: FTIR partial derivative at fixed C,S.
            z=D['parts'][key];_,w=linear(z[:n],z[n:],y[t],a.property_alpha);raw=fm@D['bases'][key]['F']@w/len(ll);property_maps[key]=norm_energy(raw**2);space_maps[key]=probe_energy(fm@D['bases'][key]['F'])
    _,w=linear(X['F'][:n],X['F'][n:],y[t],a.property_alpha);property_maps['F']=norm_energy((fm@w)**2)
    z=combo(X['C'],X['S'],X['F']);_,w=linear(z[:n],z[n:],y[t],a.property_alpha);property_maps['C+S+F']=norm_energy((fm@w[-X['F'].shape[1]:]/np.sqrt(3))**2)
    # 5b_2 and 6c: named RDKit concept → predicted F; S concept slope → S→F;
    # and F→C backward decoder. Compare separately in the same wavenumber grid.
    valid=np.array(names)[m['C_valid']].tolist();_,wc=linear(X['F'][:n],X['F'][n:],X['C'][:n],alpha);_,wf=linear(X['C'][:n],X['C'][n:],X['F'][:n],alpha);_,ws=linear(X['S'][:n],X['S'][n:],X['F'][:n],alpha)
    for name in ANCHORS:
        if name not in valid:continue
        j=valid.index(name);q=X['C'][:n,j];v=X['C'][n:,j];q0=q-q.mean();v0=v-v.mean()
        if np.sum(q0*q0)<EPS or np.sum(v0*v0)<EPS:continue
        d=q0@(X['S'][:n]-X['S'][:n].mean(0))/np.sum(q0*q0);resp=d@ws@inv;obs=v0@(X['F'][n:]-X['F'][n:].mean(0))@inv/np.sum(v0*v0)
        pp,_=linear(X['F'][:n],X['F'][n:],q,alpha);named[name]={'F_to_C':norm_energy((fm@wc[:,j])**2),'C_to_F':norm_energy((wf[j]@inv)**2),'S_to_F':norm_energy(resp**2),'observed':norm_energy(obs**2),'probe_skill':total_skill(v,pp,q.mean()),'S_response_norm':float(np.linalg.norm(resp))}
    return dict(transfer=transfer,learn=learn,assoc=assoc,curves=curves,spectral_skill=spectral_skill,named=named,property_maps=property_maps,space_maps=space_maps,axis_distribution=axis_distribution,valid_mask=np.isin(np.arange(fm.shape[0]),mask))

def aggregate_dict(ds):
    keys=sorted(set().union(*(d.keys() for d in ds)));out={}
    for k in keys:
        v=[d[k] for d in ds if k in d]
        if isinstance(v[0],dict):out[k]=aggregate_dict(v)
        else:
            with np.errstate(invalid='ignore'):out[k]=np.nanmean(np.asarray(v,float),axis=0)
    return out

def run(up,A,b,c,S,F,C,y,groups,outer,names,a):
    ns=len(outer);n=len(y);pred={m:{} for m in MODELS};base=np.full((ns,n),np.nan);dims={};sels={m:{} for m in MODELS};diags=[];errs=[];overlaps=[]
    # Duplicate base models removed: base_C=S+F, base_S=C+F, base_F=C+S.
    alias={'base_C':'S+F','base_S':'C+F','base_F':'C+S'}
    for si,(seed,parts) in enumerate(outer.items()):
        cover=np.zeros(n,int)
        for fi,(t,e) in enumerate(parts):
            cover[e]+=1;sb=int(seed)+137*(fi+1);P,D=build(up,A,b,c,S,F,C,t,e,a,True)
            # Use exact base geometry for each conditional comparison, including C+S.
            # aliases identical by construction (S+F, C+F, C+S).
            for k,v in alias.items():
                for x,z in zip(P[k],P[v]):np.testing.assert_allclose(x,z,atol=1e-10)
                del P[k]
            base[si,e]=(y[e]-y[t].mean())**2;loss={m:{} for m in MODELS}
            for j,(it,iv) in enumerate(folds(len(t),a.audit_inner_folds,sb)):
                tt,ee=t[it],t[iv];Q,_=build(up,A,b,c,S,F,C,tt,ee,a,False)
                for k in P:
                    for model in MODELS:
                        p,_=model_grid(A,Q[k],y[tt],model,a,sb+j);v=np.sum((p-y[ee,None])**2,0);loss[model][k]=loss[model].get(k,0)+v
            for k,z in P.items():
                dims.setdefault(k,[]).append(z[0].shape[1])
                for model in MODELS:
                    p,h=model_grid(A,z,y[t],model,a,sb);ix=int(np.argmin(loss[model][k]));pred[model].setdefault(k,np.full((ns,n),np.nan))[si,e]=p[:,ix];sels[model].setdefault(k,Counter())[str(h[ix])]+=1
            diags.append(diag_fold(c,A,D,y,t,e,names,a));errs.append(D['max_reconstruction_error']);overlaps.append(D['pair_overlap']);print(f'[10d] seed={seed} fold={fi+1}/{len(parts)}',flush=True)
        assert np.all(cover==1)
    draws=np.random.default_rng(77123).multinomial(n,np.full(n,1/n),size=a.bootstrap).astype(float);res={};gains={};model_gain={}
    for model,pp in pred.items():
        res[model]={};gains[model]={}
        for k,p in pp.items():
            assert np.isfinite(p).all();r=A.metrics(y,p,base);r.update(dim_mean=float(np.mean(dims[k])),selected_hyperparameters=dict(sels[model][k]));
            if k not in ('C','S','F','H_CSF','P_F','base_F+P_F'):r.pop('OOF_prediction',None)
            res[model][k]=r
        for k in V:
            x='base_'+k+'+P_'+k;z=alias['base_'+k];gains[model][k]=A.gain((pp[x]-y)**2,(pp[z]-y)**2,base,draws)
    for k in SPACES:
        model_gain[k]={m:A.gain((pred[m][k]-y)**2,(pred['CatBoost'][k]-y)**2,base,draws) for m in MODELS if m!='CatBoost'}
    axes={k:np.concatenate([v['axis_distribution'][k] for v in diags],axis=0) for k in SPACES};d=aggregate_dict([{k:v for k,v in z.items() if k!='axis_distribution'} for z in diags]);d['axis_distribution']=axes;d['named_support']={k:sum(k in x['named'] for x in diags) for k in ANCHORS};return dict(property=res,conditional_gains=gains,model_vs_catboost=model_gain,diagnostics=d,dimensions={k:{'mean':float(np.mean(v)),'min':min(v),'max':max(v)} for k,v in dims.items()},pair_overlap=aggregate_dict(overlaps),checks={'max_reconstruction_error':max(errs),'group_isolation':True,'inner_preprocess_refit':True,'complete_oof':True})

def plot(r,a,path):
    d=r['diagnostics'];pr=r['property'];g=np.asarray(r['spectral_grid']);fig,ax=plt.subplots(3,4,figsize=(25,15),constrained_layout=True);ax=ax.ravel();names=list(SPACES);x=np.arange(len(names));
    ax[0].barh(names,[r['dimensions'][k]['mean'] for k in names],color=COL);ax[0].invert_yaxis();ax[0].set_xlabel('Mean dimensions')
    keys=['C','S','F','C+S+F',*names];
    for i,met in enumerate(('R2','MAE'),1):
        Z=np.array([[pr[m][k][met] for m in MODELS] for k in keys]);im=ax[i].imshow(Z,aspect='auto',cmap='RdBu_r' if met=='R2' else 'viridis_r');ax[i].set_xticks(range(len(MODELS)),MODELS,rotation=35,ha='right');ax[i].set_yticks(range(len(keys)),keys)
        for ii,jj in np.ndindex(Z.shape):ax[i].text(jj,ii,f'{Z[ii,jj]:.2f}',ha='center',va='center',fontsize=9,color='black' if met=='R2' else 'white')
        fig.colorbar(im,ax=ax[i],shrink=.7)
    zz=np.array([[d['transfer'].get(s+'->'+t,{}).get(m,np.nan) for m in ('Ridge','KRR') for t in V] for s in V]);im=ax[3].imshow(zz,aspect='auto',cmap='RdBu_r',vmin=-.5,vmax=1);ax[3].set_xticks(range(6),[f'{t}\n{m}' for m in ('Ridge','KRR') for t in V]);ax[3].set_yticks(range(3),list(V));
    for i,j in np.ndindex(zz.shape):
        if np.isfinite(zz[i,j]):ax[3].text(j,i,f'{zz[i,j]:.2f}',ha='center',va='center',fontsize=10)
    fig.colorbar(im,ax=ax[3],shrink=.7)
    for i,m in enumerate(('Ridge','KRR')):ax[4].barh(x+(i-.5)*.33,[d['learn'][k][m] for k in names],height=.31,label=m,color=COL[i+1]);
    ax[4].set_yticks(x,names);ax[4].invert_yaxis();ax[4].legend();ax[4].set_xlabel('Held-out cross-view skill')
    for i,k in enumerate(names):
        z=np.asarray(d['axis_distribution'][k]);ax[5].scatter(np.clip(z[:,0],-1,1),np.clip(z[:,1],-1,1),color=COL[i],s=11,alpha=.35,label=k)
    ax[5].axhline(0,color='.7');ax[5].axvline(0,color='.7');ax[5].set_xlabel('Axis learnability | KRR (clipped)');ax[5].set_ylabel('Axis property skill | KRR (clipped)');ax[5].legend(fontsize=7,ncol=2)
    for i,k in enumerate(V):
        for j,m in enumerate(MODELS):
            q=r['conditional_gains'][m][k];yt=i+(j-2)*.12;ax[6].errorbar(q['mean'],yt,xerr=[[max(0,q['mean']-q['lo95'])],[max(0,q['hi95']-q['mean'])]],fmt='o',ms=4,label=m if i==0 else None)
    ax[6].set_yticks(range(3),['+ P_C','+ P_S','+ P_F']);ax[6].axvline(0,color='.5');ax[6].legend(fontsize=8);ax[6].set_xlabel('Paired skill gain vs other two views')
    for k,ls in [('C_pred','-'),('C_res','--'),('S_pred','-'),('S_res','--')]:ax[7].plot(g,d['curves'][k],ls,label=k,color=COL[0 if k[0]=='C' else 1]);ax[7].legend(fontsize=9)
    for k in ('C','S'):ax[8].plot(g,d['curves'][k+'_forward'],label=k+' → F response',color=COL[0 if k=='C' else 1]);ax[8].plot(g,d['curves'][k+'_reverse'],'--',label='F → '+k+' sensitivity',color=COL[0 if k=='C' else 1]);
    ax[8].legend(fontsize=9)
    anchors=[k for k in ANCHORS[:4] if k in d['named']];paths=('F_to_C','C_to_F','S_to_F','observed');rows=[d['named'][k][p] for k in anchors for p in paths];labs=[k+' | '+p for k in anchors for p in paths];
    if rows:
        im=ax[9].imshow(np.asarray(rows),aspect='auto',extent=[g[0],g[-1],len(rows)-.5,-.5],cmap='magma');ax[9].set_yticks(range(len(rows)),labs,fontsize=7);fig.colorbar(im,ax=ax[9],shrink=.7)
    labs=[];rows=[]
    for k in ('H_CF','H_SF','H_CSF','P_F'):
        labs.extend([k+' | loading',k+' | CO2']);rows.extend([d['space_maps'][k],d['property_maps'][k]])
    for k in ('F','C+S+F'):
        labs.append(k+' | CO2');rows.append(d['property_maps'][k])
    im=ax[10].imshow(np.asarray(rows),aspect='auto',extent=[g[0],g[-1],len(rows)-.5,-.5],cmap='magma');ax[10].set_yticks(range(len(rows)),labs,fontsize=9);fig.colorbar(im,ax=ax[10],shrink=.7,label='Normalized squared energy')
    for i in (7,8,9,10):ax[i].set_xlim(g[-1],g[0]);ax[i].set_xlabel('Wavenumber (cm$^{-1}$)')
    for i in (7,8):ax[i].set_ylabel('Normalized squared energy')
    for i in (7,8,9,10):
        for lo,hi in ((1600,1800),(2800,3000)):
            if i in (7,8):ax[i].axvspan(lo,hi,color='.5',alpha=.08,zorder=0)
            else:ax[i].axvline(lo,color='white',alpha=.22,lw=.6);ax[i].axvline(hi,color='white',alpha=.22,lw=.6)
    ax[11].axis('off');ax[11].text(0,1,'\n'.join([f'Groups: {len(r["group_ids"])} | 10a: {r["reference_10a"]["status"]}',f'CV: {len(a.seeds)} × {a.folds}; inner {a.audit_inner_folds}',f'Rank: {a.primary_rank} per shared pair / triple','Triple removed before pair CCA; pair spans may overlap.','Private = complement of union of shared spans.', 'Cross-view skill: held-out, fixed Ridge/KRR maps.', 'Shared: average local scores; transfer excludes self.', 'Property models nested; no direction screening.', 'CatBoost/RF are axis-sensitive; limits of comparison.', 'Spectral maps: linear responses / sensitivities, not peaks.', 'All curves normalized separately; not recovery rates.', 'No causal or exclusive information claims.','Fixed-OOF bootstrap; no multiple-test correction.',f'Reconstruction error {r["checks"]["max_reconstruction_error"]:.1e}']),va='top',fontsize=10,linespacing=1.5)
    titles=['Seven spaces | dimensions','Property R2 | model comparison','Property MAE | model comparison','Cross-view transfer | source rows','Learnability of seven spaces','Learnability vs property utility','Private increment | five readouts','C/S → FTIR | recovered / residual','Bidirectional spectral mapping','Named chemical anchors | four paths','FTIR space loadings vs CO2 sensitivity','Protocol / scope']
    for i,(z,title) in enumerate(zip(ax,titles)):z.set_title(chr(97+i)+'  '+title,loc='left',fontweight='bold',fontsize=12)
    fig.suptitle('4_latent_10d | Model comparison and spectral mapping',fontweight='bold',fontsize=18);fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--primary-rank',type=int,default=4);p.add_argument('--cca-reg10',type=float,default=.25);p.add_argument('--audit-inner-folds',type=int,default=3);p.add_argument('--map-alpha',type=float,default=.1);p.add_argument('--map-gamma',type=float,default=1.);p.add_argument('--property-alpha',type=float,default=1.);p.add_argument('--rf-trees',type=int,default=150);p.add_argument('--cat-iterations-scale',type=float,default=1.0);p.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');p.add_argument('--grid-step',type=float,default=5.);p.add_argument('--reference-10a');p.add_argument('--allow-unmatched-reference',action='store_true');p.add_argument('--upstream-dir');extra,rest=p.parse_known_args()
    if '--self-test' in rest:
        pa=argparse.ArgumentParser(parents=[p]);pa.add_argument('--self-test',action='store_true');pa.add_argument('--root');pa.add_argument('--output-dir');pa.add_argument('--seeds',nargs='+',type=int,default=[40]);pa.add_argument('--folds',type=int,default=3);pa.add_argument('--threads',type=int,default=2);pa.add_argument('--bootstrap',type=int,default=100);pa.add_argument('--dpi',type=int,default=110);pa.add_argument('--poly-dim',type=int,default=32);pa.add_argument('--ftir-dim',type=int,default=24);pa.add_argument('--target',default='CO2');pa.add_argument('--device',default='cpu');a=pa.parse_args()
    else:
        ud=Path(extra.upstream_dir).resolve() if extra.upstream_dir else here;sys.argv=[sys.argv[0],*rest];u=load(ud/'4_latent_7a_task_specific_latent_sensitivity.py','up7a10d');a=u.parse();vars(a).update(vars(extra))
    assert a.primary_rank>0 and min(a.cca_reg10,a.map_alpha,a.map_gamma,a.property_alpha,a.cat_iterations_scale)>0 and a.audit_inner_folds>=2 and a.rf_trees>0 and 1<=a.grid_step<=10 and a.target=='CO2'
    root=Path(a.root).resolve() if a.root else here;ud=Path(a.upstream_dir).resolve() if a.upstream_dir else root;up=load(ud/'4_latent_9a_shared_private_descriptor_extraction.py','up9a10d');A=load(ud/'4_latent_10a_full_private_property_utility_audit.py','up10a10d');b10=load(ud/'4_latent_10b_property_relevant_private_direction_extraction.py','up10b10d');c10=load(ud/'4_latent_10c_trimodal_learnability_property_attribution.py','up10c10d');out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_10d_self_test_outputs' if a.self_test else '4_latent_10d_outputs');out.mkdir(parents=True,exist_ok=True);hashes={};ref={'status':'synthetic' if a.self_test else 'missing'};prev=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(19);n=111;h,cf,cs,sf,pc,ps,pf=[rng.normal(size=(n,4)) for _ in range(7)]
            def view(*v,dim=20):return np.column_stack(v)@rng.normal(size=(sum(x.shape[1] for x in v),dim))+.15*rng.normal(size=(n,dim))
            C=view(h,cf,cs,pc,dim=35);S=view(h,cs,sf,ps,dim=48);F=view(h,cf,sf,pf,dim=601);y=.6*h[:,0]+1.1*pf[:,0]+.8*pc[:,0]*pf[:,1]+.15*rng.normal(size=n);groups=np.arange(n);ids=groups.copy();cov={'common_groups':n,'common_items':n,'common_item_ids':ids.tolist()};outer={s:folds(n,a.folds,s) for s in a.seeds};source={'synthetic':True};grid=np.linspace(600,3600,F.shape[1]);names=list(ANCHORS)+[f'C{i}' for i in range(C.shape[1]-len(ANCHORS))]
        else:
            d8=load(ud/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d10d');b=load(ud/'4_latent_4b_paper_benchmark_reassessment.py','up4b10d');pr=load(ud/'4_latent_5a_chemical_latent_probing.py','up5a10d');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=pr.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc;ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rr=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rr];items=d.items[rr];raw=[d.raw[i] for i in rr];names=list(pr.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.linspace(600,3600,int(round(3000/a.grid_step))+1);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);F=d8.group_items(M if a.spectral_view=='raw' else N,items,rg,groups)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rr],seed,a.folds):
                    H.update(np.asarray(rr[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=Path(a.reference_10a).resolve() if a.reference_10a else root/'4_latent_10a_outputs'/'4_latent_10a_full_private_property_utility_audit.json';rp=rp if rp.is_file() or a.reference_10a else root/rp.name;ref['path']=str(rp)
            if rp.is_file():
                rawref=rp.read_bytes();prev=json.loads(rawref);checks={'partition_hashes':prev.get('partition_hashes')==hashes,'items':prev.get('coverage',{}).get('common_item_ids')==ids.tolist(),'groups':prev.get('group_ids')==groups.tolist(),'concept_names':prev.get('concept_names')==names,'label_hash':prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256'),'spectral_grid':np.array_equal(prev.get('spectral_grid'),grid),'target_values':len(prev.get('CO2_log10_reference',[]))==len(y) and np.allclose(prev.get('CO2_log10_reference',[]),np.asarray(y).reshape(-1),atol=1e-12)}
                checks.update({k:bool(source.get(k)) and prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')});checks.update({k:prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim','primary_rank','cca_reg10','audit_inner_folds','seeds','folds','gases')});ref.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=hashlib.sha256(rawref).hexdigest())
            if ref['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'10a reference not matched: {ref}. Use --allow-unmatched-reference only for exploratory runs.')
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted groups')
        y=np.asarray(y,float).reshape(-1);assert len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all() and np.var(y)>EPS
        r=run(up,A,b10,c10,S,F,C,y,groups,outer,names,a)
        if ref['status']=='matched':
            ref['baseline_comparison']={m:{k:{'old_R2':prev['property'][m][k]['R2'],'new_R2':r['property'][m][k]['R2']} for k in ('C','S','F','C+S','S+F','C+F','C+S+F')} for m in ('Ridge','KRR')}
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,group_ids=groups,CO2_log10_reference=y,partition_hashes=hashes,reference_10a=ref,concept_names=names,spectral_grid=grid,protocol={
            'seven_spaces':'Train-only regularized MAXVAR GCCA rank r; pairwise rCCA in complement of triple local spans, each rank r. Pair spans may overlap; private orthogonal to union of all local shared spans. Not exclusive information regions or PID. Consensus average of scaled local scores. Raw pair shared controls in JSON.',
            'validation':'Same trusted structure groups and outer splits as 10a; preprocessing and decomposition repeated within each inner fold. No property labels in decomposition. Readout models selected by inner SSE. Shared and private dimensions differ. Tree models depend on coordinate orientation. Modest hyperparameter grids; not exhaustive.',
            'learnability':'Fixed Ridge/KRR translator parameters, held-out total SSE normalized by training-mean baseline SSE. Local shared targets predicted from other member views only; private predicted from both other full views. Third view prediction recorded for pairs. Mean local skills not unique information or entropy. Per-axis scatter uses fixed KRR maps and held-out single-axis property skill; axes are fold-local, plotted descriptively without selection or global identity.',
            'spectral_mapping':'Fold-local PCA/scaling. Forward C/S->F uses Ridge translator and inverse displacement; reverse F->C/S uses Ridge coefficient chain rule. Named anchors: direct C coordinate forward derivative, S chemical slope times independent translator, F->C decoder sensitivity, heldout observed chemical slope. Each squared curve normalized separately then averaged; no causal or vibrational assignment. Space loading energy is the equally weighted mean of squared, unit-normalized raw-coordinate local coefficients; property sensitivity maps only for Ridge with fixed alpha, not CatBoost importance or nonlinear model sensitivity. FTIR shared contribution differentiates consensus with other view scores fixed.',
            'metrics':'Mean per-seed OOF R2, MAE, RMSE; paired fixed OOF group bootstrap unadjusted CI. Conditional base geometry unchanged; extra private coordinates concatenated without rescaling base. Model_vs_catboost positive means other estimator better. No external validation.',
            'data_limits':'Nominal polymer matched experimental spectra and gas permeability; not necessarily same sample. C and S are two representations of same structure source. Low transfer skill does not prove private independence.'})
        js=out/(STAGE+'.json');png=out/(STAGE+'.png');payload=json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
        if len(payload)>=10_000_000:raise RuntimeError('JSON exceeds 10 MB hard cap; no oversized file written.')
        tmp=js.with_suffix('.json.tmp');tmp.write_bytes(payload);tmp.replace(js);plot(r,a,png);print(f'[saved] {js} ({len(payload)/1e6:.3f} MB) | {png}',flush=True)
if __name__=='__main__':main()
