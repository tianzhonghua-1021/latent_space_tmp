#!/usr/bin/env python
"""10a | Full private-space property utility audit. One PNG + JSON.
Reuses 9c cohort, upstream loaders and frozen representations. Full rCCA
orthogonal complements; nested Ridge and RBF KRR. No test rank selection.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, svd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_10a_full_private_property_utility_audit'
EPS=1e-10
EST=('Ridge','KRR'); RA=(.1,1.,10.,100.); KA=(.01,.1,1.,10.); GA=(.25,1.,4.)
COL=['#406D9B','#228577','#BE8844','#8D73AD','#9AA0A6']

def load(p,n):
    if not p.is_file():raise FileNotFoundError(f'Required upstream: {p}')
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m

def cat(*bs):return tuple(np.column_stack([b[i] for b in bs]) for i in (0,1))
def combo(*bs):return tuple(x/np.sqrt(len(bs)) for x in cat(*bs))
def scale(v):
    x,z=v;mu=x.mean(0);sd=np.where(x.std(0)>EPS,x.std(0),1.)*np.sqrt(x.shape[1]);return (x-mu)/sd,(z-mu)/sd

def native(v):
    x,z=v;mu=x.mean(0);sd=max(EPS,np.sqrt(np.mean(np.sum((x-mu)**2,1))));return (x-mu)/sd,(z-mu)/sd

def whiten(x,reg):
    d,u=eigh(x.T@x/(len(x)-1)+reg*np.eye(x.shape[1]));return (u/np.sqrt(np.maximum(d,EPS)))@u.T

def cca(s,f,reg,perm=None):
    x,z=s[0]-s[0].mean(0),f[0]-f[0].mean(0);sx=np.where(x.std(0)>EPS,x.std(0),1.);sz=np.where(z.std(0)>EPS,z.std(0),1.);x=x/sx;z=z/sz
    A,B=whiten(x,reg),whiten(z,reg);u,d,v=svd(A@(x.T@(z if perm is None else z[perm])/(len(x)-1))@B,full_matrices=False)
    return (A@u)/sx[:,None],(B@v.T)/sz[:,None],d

def split(pair,basis,k):
    q,r=np.linalg.qr(basis[:,:k],mode='complete');assert np.min(abs(np.diag(r[:k])))>EPS
    h,p=q[:,:k],q[:,k:];hh=tuple(x@h for x in pair);pp=tuple(x@p for x in pair)
    err=max(np.max(abs(x-u@h.T-v@p.T)) for x,u,v in zip(pair,hh,pp));ort=np.max(abs(q.T@q-np.eye(len(q))))
    de=max(np.max(abs(cdist(pair[i],pair[0],'sqeuclidean')-cdist(hh[i],hh[0],'sqeuclidean')-cdist(pp[i],pp[0],'sqeuclidean'))) for i in (0,1));assert max(err,ort,de)<1e-8
    return hh,pp,h,p,float(max(err,ort,de))

def pc(v,k):
    p=PCA(n_components=k,svd_solver='full').fit(v[0]);return tuple(p.transform(x) for x in v)
def basis(v):return svd(v[0]-v[0].mean(0),full_matrices=False)[2].T
def corr(x,y):
    x=x-x.mean(0);y=y-y.mean(0);den=np.linalg.norm(x,axis=0)*np.linalg.norm(y,axis=0);return np.divide((x*y).sum(0),den,out=np.full(x.shape[1],np.nan),where=den>EPS)
def energy(h,x):return np.sum(h[0]**2)/max(EPS,np.sum(x[0]**2))
def rk(r):return f'r{r}/'

def build(up,bb,g,S,F,C,t,e,idx,a,seed,diag=False):
    assert not set(t)&set(e)
    s,se,sp=up.pca_fit(S[t],S[e],a.poly_dim);f,fe,fp=up.pca_fit(F[t],F[e],a.ftir_dim);st,ft=scale((s,se)),scale((f,fe));ct=C[t];v=np.isfinite(ct).all(0)&(ct.std(0)>EPS);assert v.any()
    cc=scale((ct[:,v],np.where(np.isfinite(C[e][:,v]),C[e][:,v],ct[:,v].mean(0))))
    D={'C':cc,'S':st,'F':ft,'S+F':combo(st,ft),'C+S':combo(cc,st),'C+F':combo(cc,ft),'C+S+F':combo(cc,combo(st,ft))}
    def cond(f):return cat(D['C+S'],tuple(x/np.sqrt(2) for x in f)) # preserve base coordinates
    D['Cond/fullF']=cond(ft)
    raw,_,_=g.extract(s,f,se,fe,ct,idx,bb.eligible(C,t,a.min_concept_support),a);z={k:scale(raw[k]) for k in ('H','PS','PF','RS','RF')}
    D.update({'Guided12':combo(z['H'],z['PS'],z['PF']),'Guided20':combo(z['H'],z['PS'],z['PF'],z['RS'],z['RF']),'Guided_private8':combo(z['PS'],z['PF']),'Guided_H4':z['H'],'Guided_PS4':z['PS'],'Guided_PF4':z['PF'],'Guided_residual8':combo(z['RS'],z['RF'])})
    j=cat((s,se),(f,fe));D['PCA12']=scale(pc(j,12));D['PCA20']=scale(pc(j,20))
    for m in ('rCCA','JIVE'):
        tr,te,*_=up.decompose(s,f,se,fe,4,4,m);D[m+'12']=combo(*[scale((tr[k],te[k])) for k in ('H','PS','PF')])
    for k in ('Guided12','Guided20','Guided_private8','PCA12','PCA20','rCCA12','JIVE12'):D['C+'+k]=combo(cc,D[k])
    rng=np.random.default_rng(seed);log={};maps={}
    for geo,ss,ff,ranks in [('',st,ft,a.shared_ranks),('nativeS/',native((s,se)),ft,[a.primary_rank])]:
        if geo:D[geo+'S']=ss;D[geo+'S+F']=combo(ss,ff)
        U,V,val=cca(ss,ff,a.cca_reg10);pu,pv=basis((s,se)),basis((f,fe));su,sv,_=cca(ss,ff,a.cca_reg10,rng.permutation(len(t)))
        rand=[(rng.normal(size=(ss[0].shape[1],max(ranks))),rng.normal(size=(ff[0].shape[1],max(ranks)))) for _ in range(a.random_subspaces)]
        for k in ranks:
            if k>=min(ss[0].shape[1],ff[0].shape[1],len(t)-1):raise ValueError('Shared rank exceeds fold support')
            p=geo+rk(k);hs,ps,qs,rs,es=split(ss,U,k);hf,pf,qf,rf,ef=split(ff,V,k)
            local={'HS':hs,'HF':hf,'PS':ps,'PF':pf,'H':combo(hs,hf),'P':combo(ps,pf),'H+PS':combo(ss,hf),'H+PF':combo(hs,ff),'Reconstructed':combo(cat(hs,ps),cat(hf,pf))}
            D.update({p+n:v for n,v in local.items()})
            if not geo:
                D[p+'C+P']=combo(cc,local['P']);D[p+'C+H']=combo(cc,local['H']);D[p+'Cond/PF']=cond(pf);D[p+'Cond/HF']=cond(hf)
                if min(ps[0].shape[1],pf[0].shape[1])>=4:
                    p8,q8=pc(ps,4),pc(pf,4);D[p+'P8']=combo(p8,q8);D[p+'P8_rescaled']=combo(scale(p8),scale(q8))
            for name,bu,bv in [('PCA',pu,pv),('ShuffledCCA',su,sv)]+[(f'Random{i+1}',u,v) for i,(u,v) in enumerate(rand)]:
                h1,p1,*_=split(ss,bu,k);h2,p2,*_=split(ff,bv,k);D[p+name+'/H']=combo(h1,h2);D[p+name+'/P']=combo(p1,p2)
                if not geo and k==a.primary_rank:D[p+name+'/PS']=p1;D[p+name+'/PF']=p2;D[p+name+'/Cond/PF']=cond(p2)
            if diag:
                uu,vv,_=cca(ps,pf,a.cca_reg10);kr=min(k,uu.shape[1],vv.shape[1]);log[p]={'dims':[hs[0].shape[1],hf[0].shape[1],ps[0].shape[1],pf[0].shape[1]],'shared_energy':[energy(hs,ss),energy(hf,ff)],'canonical_r':corr(ss[1]@U[:,:k],ff[1]@V[:,:k]),'shuffle_r':corr(ss[1]@su[:,:k],ff[1]@sv[:,:k]),'residual_r':corr(ps[1]@uu[:,:kr],pf[1]@vv[:,:kr]),'shared_CKA':up.cka(hs[1],hf[1]),'private_CKA':up.cka(ps[1],pf[1]),'max_error':max(es,ef)}
                if not geo and k==a.primary_rank:maps={'S_preprocess':sp,'F_preprocess':fp,'S_parent_mean':s.mean(0),'F_parent_mean':f.mean(0),'S_parent_scale':np.where(s.std(0)>EPS,s.std(0),1.)*np.sqrt(s.shape[1]),'F_parent_scale':np.where(f.std(0)>EPS,f.std(0),1.)*np.sqrt(f.shape[1]),'S_shared_basis':qs,'F_shared_basis':qf,'S_private_basis':rs,'F_private_basis':rf,'canonical_singular_values':val,'C_valid':v,'test_indices':e}
    return D,log,maps

def predict(v,y,kind):
    x,z=v;mu=y.mean();yy=y-mu
    if kind=='Ridge':
        m=x.mean(0);u,d,vt=svd(x-m,full_matrices=False);w=(u.T@yy)[:,None]*d[:,None]/(d[:,None]**2+np.asarray(RA));return (z-m)@vt.T@w+mu,[(a,None) for a in RA]
    D=cdist(x,x,'sqeuclidean');E=cdist(z,x,'sqeuclidean');out=[];keys=[]
    for ga in GA:
        K=np.exp(-ga*D);L=np.exp(-ga*E);m=K.mean(0);gm=m.mean();K=K-K.mean(1)[:,None]-m[None,:]+gm;L=L-L.mean(1)[:,None]-m[None,:]+gm
        d,u=eigh((K+K.T)/2);w=(u.T@yy)[:,None]/(np.maximum(d,0)[:,None]+np.asarray(KA));out.append(L@u@w+mu);keys.extend((al,ga) for al in KA)
    return np.column_stack(out),keys

def metrics(y,p,b):
    e=(p-y)**2;r=1-e.sum(1)/max(EPS,np.sum((y-y.mean())**2));m=abs(p-y).mean(1);sk=1-e.sum(1)/np.maximum(EPS,b.sum(1));return {'R2':r.mean(),'MAE':m.mean(),'RMSE':np.sqrt(e.mean(1)).mean(),'skill':sk.mean(),'per_seed_R2':r,'per_seed_MAE':m,'per_seed_skill':sk,'OOF_prediction':p}
def gain(err,ref,base,draw):
    d=ref-err;v=d.sum(1)/np.maximum(EPS,base.sum(1));den=base@draw.T;boot=np.divide(d@draw.T,den,out=np.full_like(den,np.nan),where=den>EPS);z=np.nanmean(boot,0);return {'mean':v.mean(),'lo95':np.nanquantile(z,.025),'hi95':np.nanquantile(z,.975),'per_seed':v,'positive_seeds':int((v>0).sum())}

def run(up,bb,g,S,F,C,y,groups,outer,names,a):
    idx={k:np.array([names.index(x) for x in v]) for k,v in g.ANCHORS.items()};n=len(y);ns=len(outer);base=np.full((ns,n),np.nan);pred={k:{} for k in EST};selected={k:{} for k in EST};logs=[];maps=[];errors=[];p=rk(a.primary_rank)
    for si,(seed,folds) in enumerate(outer.items()):
        coverage=np.zeros(n,int)
        for fi,(t,e) in enumerate(folds):
            coverage[e]+=1;sb=seed+137*(fi+1);D,di,mp=build(up,bb,g,S,F,C,t,e,idx,a,sb,True);base[si,e]=(y[e]-y[t].mean())**2;loss={k:{} for k in EST};ins=[]
            for ii,(it,iv) in enumerate(KFold(a.audit_inner_folds,shuffle=True,random_state=sb).split(t)):
                tt,ee=t[it],t[iv];assert not set(tt)&(set(ee)|set(e)) and not set(ee)&set(e);ins.append({'train':groups[tt],'validation':groups[ee]});M,_,_=build(up,bb,g,S,F,C,tt,ee,idx,a,sb+10007*(ii+1));assert set(M)==set(D),'Fold feature support changed; adjust dimensions'
                for kind in EST:
                    for k,v in M.items():
                        pp,_=predict(v,y[tt],kind);ll=np.sum((pp-y[ee,None])**2,0);loss[kind][k]=loss[kind].get(k,np.zeros(len(ll)))+ll
            for kind in EST:
                cache={}
                def put(k,pp,tag):
                    if k not in pred[kind]:pred[kind][k]=np.full((ns,n),np.nan)
                    pred[kind][k][si,e]=pp;selected[kind].setdefault(k,Counter())[tag]+=1
                for k,v in D.items():
                    i=int(np.argmin(loss[kind][k]));pp,hyp=predict(v,y[t],kind);al,ga=hyp[i];cache[k]=(pp[:,i],f'alpha={al:g}'+('' if ga is None else f',gamma={ga:g}'));put(k,*cache[k])
                for name,ks in {'NestedRank/P':[rk(r)+'P' for r in a.shared_ranks],'NestedRank/H':[rk(r)+'H' for r in a.shared_ranks],'ConditionalGate':['C+S',*[rk(r)+'Cond/PF' for r in a.shared_ranks]]}.items():
                    k=min(ks,key=lambda k:np.min(loss[kind][k]));put(name,cache[k][0],k+';'+cache[k][1])
                for geo in ('','nativeS/'):
                    q,_=predict(D[geo+'S+F'],y[t],kind);w,_=predict(D[geo+p+'Reconstructed'],y[t],kind);er=float(np.max(abs(q-w)));assert er<1e-7,(kind,er);errors.append(er)
            logs.append({'seed':seed,'fold':fi+1,'train_groups':groups[t],'test_groups':groups[e],'inner':ins,'diagnostics':di});maps.append({'seed':seed,'fold':fi+1,**mp});print(f'{seed} | fold {fi+1}/{len(folds)} | {len(D)} representations x 2 estimators',flush=True)
        assert np.all(coverage==1)
    assert np.isfinite(base).all() and all(np.isfinite(v).all() for q in pred.values() for v in q.values())
    draw=np.random.default_rng(809).multinomial(n,np.full(n,1/n),size=a.bootstrap).astype(float);prop={};gg={};rc={}
    for kind in EST:
        prop[kind]={k:metrics(y,v,base) for k,v in pred[kind].items()};err={k:(v-y)**2 for k,v in pred[kind].items()};pairs=[];gg[kind]={};rc[kind]={}
        for rank in a.shared_ranks:
            q=rk(rank);pairs.extend([(q+'P',q+'H'),(q+'PS',q+'HS'),(q+'PF',q+'HF'),(q+'H+PS',q+'H'),(q+'H+PF',q+'H'),(q+'P',q+'PCA/P'),(q+'P',q+'ShuffledCCA/P'),(q+'Cond/PF','C+S'),(q+'Cond/HF','C+S'),(q+'C+P','C'),(q+'C+H','C'),(q+'P','S+F')]);
            if q+'P8' in err:pairs.append((q+'P',q+'P8'))
            for geo in ('','nativeS/') if rank==a.primary_rank else ('',):
                pref=geo+q
                for suffix in ('H','P')+(('PS','PF','Cond/PF') if not geo and rank==a.primary_rank else ()):
                    keys=[pref+f'Random{i+1}/'+suffix for i in range(a.random_subspaces)];re=np.mean([err[k] for k in keys],0);actual=pref+suffix;rr=np.mean([prop[kind][k]['per_seed_R2'] for k in keys],0);rc[kind][pref+'RandomMean/'+suffix]={'R2':rr.mean(),'per_seed_R2':rr,'replicate_R2':[prop[kind][k]['R2'] for k in keys],'MAE':np.mean([prop[kind][k]['MAE'] for k in keys])};gg[kind][actual+' minus '+pref+'RandomMean/'+suffix]=gain(err[actual],re,base,draw)
        pairs.extend([('Cond/fullF','C+S'),('ConditionalGate','C+S'),('NestedRank/P','NestedRank/H'),(p+'Cond/PF','Cond/fullF'),(p+'Cond/PF',p+'PCA/Cond/PF'),(p+'Cond/PF',p+'ShuffledCCA/Cond/PF'),(p+'P','Guided_private8'),(p+'P','Guided12'),('Guided12','PCA12'),('Guided12','rCCA12'),('C+Guided12','C'),('C+Guided20','C'),('nativeS/'+p+'P','nativeS/'+p+'H')]);
        if p+'P8_rescaled' in err:pairs.append((p+'P8_rescaled','Guided_private8'))
        gg[kind].update({u+' minus '+v:gain(err[u],err[v],base,draw) for u,v in pairs})
    return {'property':prop,'paired_skill_gain':gg,'random_controls':rc,'selected_hyperparameters':{k:{n:dict(v) for n,v in q.items()} for k,q in selected.items()},'folds':logs,'fold_projection_maps':maps,'group_ids':groups,'CO2_log10_reference':y,'checks':{'all_OOF_finite':True,'group_isolation':True,'nested_train_only':True,'parent_geometry_reconstructed':True,'max_full_prediction_error':max(errors),'max_projection_error':max(d['max_error'] for f in logs for d in f['diagnostics'].values())}}

def plot(r,a,path):
    fig,axs=plt.subplots(3,4,figsize=(21,14),layout='constrained');ax=axs.ravel();P=r['property'];G=r['paired_skill_gain'];p=rk(a.primary_rank);rr=a.shared_ranks
    def title(i,t):ax[i].set_title(f'{chr(97+i)}  {t}',loc='left',fontweight='bold',fontsize=11)
    def bars(i,keys,labels,t):
        title(i,t);xx=np.arange(len(keys))
        for j,m in enumerate(EST):ax[i].barh(xx+(j-.5)*.35,[P[m][k]['R2'] for k in keys],.35,label=m,color=COL[j])
        ax[i].set_yticks(xx,labels,fontsize=8);ax[i].invert_yaxis();ax[i].axvline(0,color='.5',lw=.7);ax[i].legend(fontsize=7);ax[i].set_xlabel('Grouped OOF R²')
    title(0,'Full shared / private dimensionality');dd=np.array([f['diagnostics'][p]['dims'] for f in r['folds']]);d=dd[0];ax[0].barh(['Structure','FTIR'],d[:2],color=COL[2],label='Shared');ax[0].barh(['Structure','FTIR'],d[2:],left=d[:2],color=COL[0],label='Private complement');ax[0].set_xlabel('Dimension');ax[0].legend(fontsize=8)
    title(1,'Held-out cross-modal association');keys=['canonical_r','shuffle_r','residual_r'];vals=[np.nanmean([np.nanmean(f['diagnostics'][p][k]) for f in r['folds']]) for k in keys];ax[1].bar(['Shared','Shuffle','Residual'],vals,color=[COL[2],COL[4],COL[0]]);ax[1].set_ylabel('Held-out mean canonical r');ax[1].axhline(0,color='.5',lw=.7)
    bars(2,[p+'HS',p+'PS',p+'HF',p+'PF',p+'H',p+'P','S+F'],['S shared','S private','F shared','F private','Both shared','Both private','Full S+F'],'Full complement prediction')
    bars(3,[p+'H',p+'H+PS',p+'H+PF','S+F'],['Shared','+ Private S','+ Private F','Full S+F'],'Private contribution beyond shared')
    for i,kind in [(4,'Ridge'),(5,'KRR')]:
        title(i,kind+' | rank sensitivity')
        for j,k in enumerate(['H','P','PCA/P','ShuffledCCA/P']):ax[i].plot(rr,[P[kind][rk(x)+k]['R2'] for x in rr],'-o',label=k,color=COL[j],ms=4)
        ax[i].plot(rr,[r['random_controls'][kind][rk(x)+'RandomMean/P']['R2'] for x in rr],'--o',color=COL[4],label='Random P mean',ms=3);ax[i].axhline(P[kind]['S+F']['R2'],color='.4',ls=':',label='Full');ax[i].axhline(0,color='.6',lw=.6);ax[i].set_xlabel('Shared rank per view');ax[i].set_ylabel('OOF R²');ax[i].legend(fontsize=7,ncol=2)
    bars(6,['C',p+'C+H',p+'C+P','C+S','Cond/fullF',p+'Cond/HF',p+'Cond/PF',p+'PCA/Cond/PF','ConditionalGate'],['RDKit','RDKit + shared','RDKit + private','RDKit + S','C+S + full F','C+S + shared F','C+S + private F','C+S + PCA residual F','Nested gate'],'Conditional private utility')
    ck=[p+'P','Guided_private8','Guided12','Guided20','PCA12','rCCA12','JIVE12'];cl=['Full private','Guided private 8','Guided12','Guided20','PCA12','rCCA12','JIVE12']
    if p+'P8' in P['Ridge']:ck[1:1]=[p+'P8',p+'P8_rescaled'];cl[1:1]=['Private PCA8','Private PCA8 rescaled']
    bars(7,ck,cl,'Semantic compression vs full private')
    bars(8,['S+F',p+'H',p+'P','nativeS/S+F','nativeS/'+p+'H','nativeS/'+p+'P'],['Main full','Main shared','Main private','Native-S full','Native-S shared','Native-S private'],'Geometry sensitivity')
    title(9,'Paired Δskill | fixed rank');keys=[(p+'P',p+'H','P − H'),(p+'H+PS',p+'H','H+PS − H'),(p+'H+PF',p+'H','H+PF − H'),(p+'P',p+'PCA/P','P − PCA P'),(p+'P',p+'RandomMean/P','P − random P'),(p+'Cond/PF','C+S','C+S+PF − C+S'),('ConditionalGate','C+S','Gate − C+S')];xx=np.arange(len(keys))
    for j,m in enumerate(EST):
        for h,(u,v,_) in enumerate(keys):
            q=G[m][u+' minus '+v];pos=h+(j-.5)*.28;ax[9].plot([q['lo95'],q['hi95']],[pos,pos],color=COL[j],lw=1.5);ax[9].plot(q['mean'],pos,'o',color=COL[j],ms=4,label=m if h==0 else None)
    ax[9].set_yticks(xx,[x[2] for x in keys],fontsize=8);ax[9].invert_yaxis();ax[9].axvline(0,color='.4',lw=.7);ax[9].legend(fontsize=7);ax[9].set_xlabel('Δskill, fixed OOF group bootstrap')
    title(10,'OOF prediction | fixed rank');y=np.asarray(r['CO2_log10_reference']);v=np.asarray(P['KRR'][p+'P']['OOF_prediction']);w=np.asarray(P['KRR'][p+'H']['OOF_prediction']);ax[10].scatter(y,w.mean(0),s=17,alpha=.6,color=COL[2],label='Shared');ax[10].scatter(y,v.mean(0),s=17,alpha=.6,color=COL[0],label='Private');lo=min(y.min(),v.min(),w.min());hi=max(y.max(),v.max(),w.max());ax[10].plot([lo,hi],[lo,hi],':',color='.4');ax[10].set(xlabel='Observed log10 CO2',ylabel='Mean OOF prediction across seeds');ax[10].legend(fontsize=8)
    title(11,'Checks and limitations');ax[11].axis('off');c=r['checks'];ax[11].text(.02,.97,'\n'.join([f"Groups: {r['coverage']['common_groups']} | 9c: {r['reference_9c']['status']}",f"Outer {len(a.seeds)} x {a.folds}; inner {a.audit_inner_folds}",f"Ranks {rr}; primary {a.primary_rank}; rCCA reg {a.cca_reg10:g}",f"Random spans: {a.random_subspaces}; bootstrap: {a.bootstrap}",f"Projection error: {c['max_projection_error']:.2e}",f"Full prediction error: {c['max_full_prediction_error']:.2e}",f"9c baseline reproduced: {c.get('9c_prediction_reproduced','not checked')}",'Private = full linear orthogonal complement','Inherited scales; no component renormalization','Different rank = different dimension','Random/PCA controls dimension matched','CIs descriptive; repeated seeds not independent','Not independence / causality / new chemistry']),va='top',fontsize=9,linespacing=1.45)
    fig.suptitle('4_latent_10a | Full private-space property utility audit'+(' | SYNTHETIC' if a.self_test else ''),fontsize=18,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--shared-ranks',nargs='+',type=int,default=[2,4,6,8]);p.add_argument('--primary-rank',type=int,default=4);p.add_argument('--cca-reg10',type=float,default=.25);p.add_argument('--random-subspaces',type=int,default=3);p.add_argument('--audit-inner-folds',type=int,default=3);p.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');p.add_argument('--grid-step',type=float,default=5.);p.add_argument('--min-concept-support',type=int,default=5);p.add_argument('--anchor-alpha',type=float,default=1.);p.add_argument('--agreement',type=float,default=1.);p.add_argument('--residual-rank',type=int,default=4);p.add_argument('--reference-9c');p.add_argument('--allow-unmatched-reference',action='store_true');extra,rest=p.parse_known_args()
    if '--self-test' in rest:
        pa=argparse.ArgumentParser(parents=[p]);pa.add_argument('--self-test',action='store_true');pa.add_argument('--root');pa.add_argument('--output-dir');pa.add_argument('--seeds',nargs='+',type=int,default=[40,42]);pa.add_argument('--folds',type=int,default=3);pa.add_argument('--threads',type=int,default=2);pa.add_argument('--bootstrap',type=int,default=100);pa.add_argument('--dpi',type=int,default=100);pa.add_argument('--poly-dim',type=int,default=12);pa.add_argument('--ftir-dim',type=int,default=12);pa.add_argument('--target',default='CO2');pa.add_argument('--device',default='cpu');a=pa.parse_args();a.audit_inner_folds=2
    else:
        # Reuse the original 7a CLI / loader defaults, including exact six gases.
        sys.argv=[sys.argv[0],*rest];u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a10a');a=u.parse();vars(a).update(vars(extra))
    a.shared_ranks=sorted(set(a.shared_ranks));assert a.primary_rank in a.shared_ranks and min(a.shared_ranks)>0 and a.cca_reg10>0 and a.random_subspaces>=1 and a.audit_inner_folds>=2 and a.residual_rank==4 and a.anchor_alpha>0 and a.agreement>=0 and 1<=a.grid_step<=10 and a.target=='CO2'
    root=Path(a.root).resolve() if a.root else here;up=load(root/'4_latent_9a_shared_private_descriptor_extraction.py','up9a10a');bb=load(root/'4_latent_9b_chemical_descriptor_attribution_rank_audit.py','up9b10a');g=load(root/'4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.py','up9c10a');out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_10a_self_test_outputs' if a.self_test else '4_latent_10a_outputs');out.mkdir(parents=True,exist_ok=True);hashes={};prev=None;ref={'status':'synthetic' if a.self_test else 'missing'};grid=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(324);n=72;h,ps,pf=[rng.normal(size=(n,4)) for _ in range(3)];S=np.column_stack((h,ps))@rng.normal(size=(8,16))+.08*rng.normal(size=(n,16));F=np.column_stack((h,pf))@rng.normal(size=(8,20))+.08*rng.normal(size=(n,20));names=list(dict.fromkeys(sum((list(v) for v in g.ANCHORS.values()),[])))+['unseen_mix','rare_singleton'];C=np.column_stack([h[:,0],h[:,1],h[:,2],h[:,3],ps[:,0],ps[:,1],ps[:,2],ps[:,3],pf[:,0],pf[:,1],h[:,1]+ps[:,2]+pf[:,2],np.eye(n)[:,0]]);y=.2*h[:,0]+ps[:,0]+pf[:,0]+.2*rng.normal(size=n);groups=np.arange(n);ids=groups.copy();cov={'common_groups':n,'common_items':n,'common_item_ids':ids.tolist()};outer={s:list(KFold(a.folds,shuffle=True,random_state=s).split(groups)) for s in a.seeds};source={'synthetic':True};grid=np.linspace(600,3600,F.shape[1])
        else:
            d8=load(root/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d10a');b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b10a');pr=load(root/'4_latent_5a_chemical_latent_probing.py','up5a10a');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=pr.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc;ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rows=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rows];items=d.items[rows];raw=[d.raw[i] for i in rows];names=list(pr.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.linspace(600,3600,int(round(3000/a.grid_step))+1);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);F=d8.group_items(M if a.spectral_view=='raw' else N,items,rg,groups)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rows],seed,a.folds):
                    H.update(np.asarray(rows[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=Path(a.reference_9c).resolve() if a.reference_9c else root/'4_latent_9c_outputs/4_latent_9c_chemistry_guided_shared_private_descriptor_extraction.json';rp=rp if rp.is_file() or a.reference_9c else root/rp.name;ref['path']=str(rp)
            if rp.is_file():
                prev=json.loads(rp.read_text(encoding='utf-8'));checks={'partition_hashes':prev.get('partition_hashes')==hashes,'items':prev.get('coverage',{}).get('common_item_ids')==ids.tolist(),'groups':prev.get('group_ids')==groups.tolist(),'concept_names':prev.get('concept_names')==names,'label_hash':prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256')}
                checks.update({k:bool(source.get(k)) and prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')});checks.update({k:prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim','min_concept_support','anchor_alpha','agreement','residual_rank','audit_inner_folds','seeds','folds','gases')});ref.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=hashlib.sha256(rp.read_bytes()).hexdigest())
            if ref['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'9c reference not matched: {ref}. Use --allow-unmatched-reference only for exploratory run.')
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted common groups')
        y=np.asarray(y,float).reshape(-1);C=np.asarray(C,float);assert len(names)==C.shape[1] and len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all() and np.var(y)>EPS
        for folds in outer.values():
            for t,e in folds:
                nt=len(t)-int(np.ceil(len(t)/a.audit_inner_folds));assert nt>20 and min(a.poly_dim,a.ftir_dim,nt-1)>max(a.shared_ranks) and min(a.poly_dim,a.ftir_dim)>=8
        r=run(up,bb,g,S,F,C,y,groups,outer,names,a)
        if ref['status']=='matched':
            mapping={'C':'C','S':'S','F':'F','S+F':'S+F','PCA12':'PCA12','JIVE12':'JIVE12','Guided12':'Guided12','Guided20':'Guided+R','Guided_H4':'H','Guided_PS4':'PS','Guided_PF4':'PF','Guided_residual8':'Residual','C+Guided12':'C+Guided12'};diff={}
            for new,old in mapping.items():
                op=np.asarray(prev['property'][old]['OOF_prediction']);np0=np.asarray(r['property']['Ridge'][new]['OOF_prediction']);diff[new]={'old_R2':prev['property'][old]['R2'],'new_R2':r['property']['Ridge'][new]['R2'],'max_abs_prediction_delta':float(np.max(abs(op-np0)))}
            ref['baseline_comparison']=diff;ref['reproduced']=all(v['max_abs_prediction_delta']<1e-6 for v in diff.values());r['checks']['9c_prediction_reproduced']=ref['reproduced']
            if not ref['reproduced']:print('WARNING: 9c readouts differ; see baseline_comparison.',flush=True)
        if a.self_test:
            from sklearn.linear_model import Ridge
            from sklearn.kernel_ridge import KernelRidge
            t,e=next(iter(outer.values()))[0];ix={k:np.array([names.index(x) for x in v]) for k,v in g.ANCHORS.items()};D,_,_=build(up,bb,g,S,F,C,t,e,ix,a,42);x,z=D['S+F'];pp,_=predict((x,z),y[t],'Ridge');np.testing.assert_allclose(pp[:,0],Ridge(alpha=RA[0]).fit(x,y[t]).predict(z),atol=1e-8)
            K=np.exp(-GA[0]*cdist(x,x,'sqeuclidean'));L=np.exp(-GA[0]*cdist(z,x,'sqeuclidean'));m=K.mean(0);gm=m.mean();K=K-K.mean(1)[:,None]-m+gm;L=L-L.mean(1)[:,None]-m+gm;pp,_=predict((x,z),y[t],'KRR');np.testing.assert_allclose(pp[:,0],KernelRidge(alpha=KA[0],kernel='precomputed').fit(K,y[t]-y[t].mean()).predict(L)+y[t].mean(),atol=1e-8);r['checks']['synthetic_sklearn_equivalence']=True
            # Compare the exact historical implementations on identical synthetic inputs.
            old=g.build(up,bb,S,F,C,t,e,ix,a);rename={'C':'C','S':'S','F':'F','S+F':'S+F','Guided12':'Guided12','Guided20':'Guided+R','PCA12':'PCA12','PCA20':'PCA20','JIVE12':'JIVE12','C+Guided12':'C+Guided12'}
            for new,original in rename.items():
                for x,z in zip(D[new],old[original]):np.testing.assert_allclose(x,z,atol=1e-8)
            r['checks']['synthetic_9c_feature_equivalence']=True
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,partition_hashes=hashes,reference_9c=ref,concept_names=names,spectral_grid=grid,protocol={'cohort':'Exact 9c A+B common six-gas structure groups, equal item then group weight; primary CO2 only. Reference mismatch stops by default. Synthetic is not Bath evidence.','preprocess':'9a train-only imputation and PCA; main parent is 9c per-PC standardization and equal nominal block energy. nativeS preserves approximate structure PCA variance geometry while F remains standardized. Not exact historical 5b_2 preprocessing or KRR grid.','decomposition':'rCCA on standardized train parent coordinates, reg .25 by default; map functionals back into parent coordinates then complete QR. All complement dimensions retained, no separate normalization. Parent geometry and full predictions verified. Shared concatenates BOTH modality projections, not 9c consensus. Private is operational linear complement, not independence.','controls':'PCA directions ordered by PRE-standardization variance (diagonal scaling preserves PC coordinate axes), shuffled-pair rCCA and random orthonormal removed spans at same rank per view; separately nested tune each replicate then average losses. Rank sweep exploratory except primary fixed rank; NestedRank selects in inner CV only. Full vs shared dimensions differ. Native-S sensitivity uses same cohort, not exact 5b_2 replication.','conditional':'C+S baseline uses block-balanced C/S. Add F or projected F with fixed parent F scale (append F/sqrt2; preserve C+S coordinates). Cond/fullF differs from C+S+F 9c nested scaling. ConditionalGate includes no F plus all private ranks, selects inner loss. Increment tests predictive utility, not unique information.','compression':'Guided descriptors recomputed from exact 9c extract each inner/outer train fold. JIVE12/rCCA12 from 9a; PCA12/20 use same 9c parent prep; P8 retains private parent scale; P8_rescaled separately standardized equal-dimensional comparison. Full vs compressed not dimension matched.','metrics':'Ridge .1/1/10/100; centered RBF KRR alpha .01/.1/1/10, gamma .25/1/4; nested tuning on pooled validation SSE. OOF metrics per seed then equal seed averaging. Paired gain = SSE difference / fold train-mean SSE, not delta R2. Bootstrap resamples groups jointly across fixed OOF predictions (not refit); exploratory unadjusted CIs. Random mean is loss average, not ensemble.','maps':'Outer fold-local train PCA/scaling/bases exported for 10b; never reuse outer map within inner CV. No fitted property-supervised directions in 10a.','limits':'No causal, independent, PID, or external validation claims. Rank/config based on prior same-cohort experiments; uncertainty does not account for historical selection. FTIR and gas labels nominal polymer matched, not necessarily same sample. No prediction gain does not show absence of information.'})
        js=out/(STAGE+'.json');png=out/(STAGE+'.png');tmp=js.with_suffix('.json.tmp');tmp.write_text(json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');tmp.replace(js);print(f'[saved results] {js}',flush=True);plot(r,a,png);print(f'[done] {png}',flush=True)
if __name__=='__main__':main()
