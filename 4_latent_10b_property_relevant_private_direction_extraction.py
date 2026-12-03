#!/usr/bin/env python
"""10b: property-relevant directions in alignment-unexplained polymer/FTIR space.
One PNG and one JSON. No test-label supervised transforms. Requires 10a, 9a,
7a and their data loaders. Fixed primary rCCA rank 4 (10a protocol).
--self-test runs mock data only. Python >=3.10, numpy/scipy/sklearn/matplotlib.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, svd, block_diag
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_10b_property_relevant_private_direction_extraction'
EPS=1e-10
COL=['#406D9B','#228577','#BE8844','#8D73AD','#9AA0A6','#B75C61']
MODES=('direct','resC','resCS')
EST=('Ridge','KRR')

def load(p,n):
    if not p.is_file(): raise FileNotFoundError(f'Required upstream: {p}')
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);return m

def folds(t,n,seed):
    return [(t[i],t[j]) for i,j in KFold(n,shuffle=True,random_state=int(seed)%2**32).split(t)]

def parents(up,A,S,F,C,t,e,a):
    assert not set(t)&set(e)
    s,se,sm=up.pca_fit(S[t],S[e],a.poly_dim);f,fe,fm=up.pca_fit(F[t],F[e],a.ftir_dim)
    st=A.scale((s,se));ft=A.scale((f,fe));x=C[t];v=np.isfinite(x).all(0)&(x.std(0)>EPS)
    if not v.any():raise ValueError('No usable explicit chemistry coordinates')
    cc=A.scale((x[:,v],np.where(np.isfinite(C[e][:,v]),C[e][:,v],x[:,v].mean(0))))
    B={'C':cc,'C+S':A.combo(cc,st),'S':st,'F':ft,'S+F':A.combo(st,ft)}
    maps={'S_preprocess':sm,'F_preprocess':fm,'S_parent_scale':np.where(s.std(0)>EPS,s.std(0),1.)*np.sqrt(s.shape[1]),'F_parent_scale':np.where(f.std(0)>EPS,f.std(0),1.)*np.sqrt(f.shape[1]),'S_parent_mean':s.mean(0),'F_parent_mean':f.mean(0),'C_valid':v}
    return B,maps,(s,se),(f,fe)

def views(up,A,S,F,C,t,e,a,seed):
    B,m,raws,rawf=parents(up,A,S,F,C,t,e,a);s,f=B['S'],B['F'];r=a.primary_rank
    U,V,val=A.cca(s,f,a.cca_reg10);hs,ps,qs,rs,es=A.split(s,U,r);hf,pf,qf,rf,ef=A.split(f,V,r)
    D={'PF':pf,'PS':ps,'P':A.combo(ps,pf),'H':A.combo(hs,hf),'F':f,'HF':hf}
    # PCA-complement and random-complement are parent-coordinate orthogonal.
    _,pcaF,_,rp,_=A.split(f,A.basis(rawf),r);D['PCA_F']=pcaF
    rng=np.random.default_rng(seed+30211);random_bases={}
    for i in range(a.random_subspaces):
        _,z,_,qr,_=A.split(f,rng.normal(size=(f[0].shape[1],r)),r);D[f'Random_F{i+1}']=z;random_bases[f'Random_F{i+1}']=qr
    m.update(S_shared_basis=qs,F_shared_basis=qf,S_private_basis=rs,F_private_basis=rf,F_PCA_complement_basis=rp,canonical_singular_values=val,random_F_bases=random_bases,max_reconstruction_error=max(es,ef))
    return B,D,m

def baseline_grid(up,A,S,F,C,y,t,e,a):
    B,*_=parents(up,A,S,F,C,t,e,a)
    return {k:{est:A.predict(B[k],y[t],est)[0] for est in EST} for k in ('C','C+S')}

def baselines(up,A,S,F,C,y,t,e,a,seed,need_res=True):
    """Tune baseline on train-only CV. For each OOF residual, tune on its
    subtraining data only, including refitting PCA. Never use validation labels
    to choose the baseline which generates that validation residual."""
    ff=folds(t,a.audit_inner_folds,seed);loss={};res={k:np.full(len(t),np.nan) for k in ('C','C+S')};pos={v:i for i,v in enumerate(t)};records=[]
    for j,(u,v) in enumerate(ff):
        pp=baseline_grid(up,A,S,F,C,y,u,v,a)
        for k in pp:
            for est,arr in pp[k].items():
                tag=(k,est);ll=((arr-y[v,None])**2).sum(0);loss[tag]=loss.get(tag,0)+ll
        if need_res:
            L={k:0 for k in res}
            for uu,vv in folds(u,a.audit_inner_folds,seed+7709*(j+1)):
                zz=baseline_grid(up,A,S,F,C,y,uu,vv,a)
                for k in res:L[k]=L[k]+((zz[k]['KRR']-y[vv,None])**2).sum(0)
            sel={k:int(np.argmin(L[k])) for k in res}
            for k in res:res[k][[pos[i] for i in v]]=y[v]-pp[k]['KRR'][:,sel[k]]
            records.append({'validation_indices':v,'train_indices':u,'KRR_grid_index':sel})
    pp=baseline_grid(up,A,S,F,C,y,t,e,a);out={};tags={}
    for k in pp:
        for est,arr in pp[k].items():
            idx=int(np.argmin(loss[k,est]));out[k,est]=arr[:,idx];tags[k,est]=idx
    if need_res:assert all(np.isfinite(v).all() for v in res.values())
    return out,res,tags,records

def native_metric(m,view):
    # Pull back pre-standardization native PCA variance geometry into the
    # fixed 10a parent subspace; keep scores/prediction in original parent units.
    ds=np.asarray(m['S_parent_scale'])**2;df=np.asarray(m['F_parent_scale'])**2
    def M(q,d):return q.T@(d[:,None]*q)
    if view=='PS':return M(m['S_private_basis'],ds)
    if view=='PF':return M(m['F_private_basis'],df)
    if view=='P':return block_diag(M(m['S_private_basis'],ds),M(m['F_private_basis'],df))
    if view=='H':return block_diag(M(m['S_shared_basis'],ds),M(m['F_shared_basis'],df))
    if view=='F':return np.diag(df)
    if view=='HF':return M(m['F_shared_basis'],df)
    if view=='PCA_F':return M(m['F_PCA_complement_basis'],df)
    if view.startswith('Random_F'):return M(m['random_F_bases'][view],df)
    raise KeyError(view)

def krr_teacher(x,y,alpha,gamma):
    """Same centered RBF kernel as 10a. Return analytic local gradient."""
    K=np.exp(-gamma*cdist(x,x,'sqeuclidean'));m=K.mean(0);gm=m.mean();Kc=K-K.mean(1)[:,None]-m[None,:]+gm
    d,u=eigh((Kc+Kc.T)/2);dual=u@((u.T@(y-y.mean()))/(np.maximum(d,0)+alpha));coef=dual-dual.mean()
    def pred(z):
        L=np.exp(-gamma*cdist(z,x,'sqeuclidean'));return (L-L.mean(1)[:,None]-m[None,:]+gm)@dual+y.mean()
    def grad(z):
        L=np.exp(-gamma*cdist(z,x,'sqeuclidean'))*coef[None,:]
        return -2*gamma*(L.sum(1)[:,None]*z-L@x)
    return pred,grad,dual

def orth(w,k):
    q,r=np.linalg.qr(w[:,:k],mode='reduced');return q if q.shape[1]==k and np.min(abs(np.diag(r)))>EPS else None

def extract(x,y,ds,a,seed,extended=True,metric=None):
    """Return bases, never label-dependent scaling on test. Directions are
    orthonormal in parent geometry. PLS score span, not raw PLS axes."""
    n,p=x.shape;k=max(ds);xc=x-x.mean(0);yc=y-y.mean();rng=np.random.default_rng(seed)
    if k>min(p,n-1):raise ValueError(f'Insufficient rank support {n,p,k}')
    b={};diag={};metric=np.eye(p) if metric is None else np.asarray(metric,float);vals,vec=eigh((metric+metric.T)/2);vals=np.maximum(vals,EPS*max(EPS,float(vals.max())));vals=vals/max(EPS,vals.mean());L=(vec*np.sqrt(vals))@vec.T
    # Fit PCA and PLS in the pulled-back native geometry, then map loadings
    # into the fixed parent coordinate system and orthonormalize their span.
    # The orthogonal basis retains 10a distance geometry at readout.
    xn=xc@L;_,d,v=svd(xn,full_matrices=False);b['PCA']=np.linalg.qr(L@v[:k].T,mode='reduced')[0];diag['PCA_native_variance']=d*d;diag['native_metric_eigenvalues']=vals
    _,dd,_=svd(xc,full_matrices=False);diag['parent_variance_ratio']=float(dd[0]**2/max(EPS,dd[-1]**2))
    for j in range(a.direction_random):b[f'Random{j+1}']=np.linalg.qr(rng.normal(size=(p,k)))[0]
    # Ridge 1D, sign oriented by training covariance; no arbitrary padding.
    w=np.linalg.solve(xc.T@xc+a.teacher_ridge_alpha*np.eye(p),xc.T@yc);nw=np.linalg.norm(w)
    if nw>EPS:b['Ridge']=w[:,None]/nw
    else:raise ValueError('Degenerate linear direction (constant target or no signal)')
    def pl(y0):
        # PLS1 score space is a Krylov span of X.T X and X.T y.
        # Reorthogonalized Arnoldi avoids unstable NIPALS at full rank.
        A=xn.T@xn;v=xn.T@(y0-y0.mean());V=[];scale=max(np.linalg.norm(A,2),EPS);vn=np.linalg.norm(v)
        if vn<=EPS:raise ValueError('PLS target has no covariance support')
        v=v/vn
        for j in range(k):
            if V:
                Q=np.column_stack(V);v=v-Q@(Q.T@v);v=v-Q@(Q.T@v)
            norm=np.linalg.norm(v)
            if norm<1e-12:break
            q=v/norm;V.append(q);v=A@q/scale
        learned=len(V)
        # Map the learned native-coordinate score span back to parent units.
        V=list(np.linalg.qr(L@np.column_stack(V),mode='reduced')[0].T)
        # Only if the supervised span is exhausted, complete from TRAIN PCA.
        # Record effective supervised rank; do not claim further PLS information.
        for z0 in np.column_stack((b['PCA'],np.eye(p))).T:
            if len(V)>=k:break
            q=z0.copy();Q=np.column_stack(V);q-=Q@(Q.T@q);q-=Q@(Q.T@q);norm=np.linalg.norm(q)
            if norm>1e-10:V.append(q/norm)
        assert len(V)==k
        return np.column_stack(V),learned
    b['PLS'],diag['PLS_supervised_rank']=pl(y)
    def active(y0):
        _,g,_=krr_teacher(x,y0,a.teacher_krr_alpha,a.teacher_gamma);gr=g(x);G=gr.T@gr/len(x);ev,vec=eigh((G+G.T)/2);return vec[:,::-1][:,:k],np.maximum(ev[::-1],0),gr
    b['Active'],ev,gr=active(y);diag['active_eigenvalues']=ev;diag['gradient_RMS']=np.sqrt(np.mean(gr**2,0));diag['active_energy']=np.cumsum(ev)/max(EPS,ev.sum())
    # Shuffled teacher controls preserve features and target marginal, fitted train only.
    if extended:
        for j in range(a.direction_random):
            yp=y[rng.permutation(n)];b[f'ShuffleActive{j+1}'],_,_=active(yp);b[f'ShufflePLS{j+1}'],diag[f'ShufflePLS{j+1}_supervised_rank']=pl(yp)
    return b,diag

def raw_map(m,view,W):
    """Fold-local derivative of descriptor scores wrt original input coordinates.
    Median-imputed missing coordinates are not observed derivatives. Map retained
    coordinates with a support mask. P combines two scaled blocks."""
    result={}
    for name in ('S','F'):
        if view not in (('PS','P','H') if name=='S' else ('PF','P','H','F','HF','PCA_F')):continue
        pp=m[name+'_preprocess'];mask=np.asarray(pp['finite_mask'],bool);keep=np.asarray(pp['variable_mask'],bool);ix=np.flatnonzero(mask)[keep];comp=np.asarray(pp['components']);sc=np.asarray(pp['scale']);parent=np.asarray(m[name+'_parent_scale']);B=(comp/(sc if sc.ndim==0 else sc[:,None]))/parent[:,None]
        if view=='P':
            ns=m['S_private_basis'].shape[1];Q=m[name+'_private_basis'];ww=W[:ns] if name=='S' else W[ns:];wb=Q@ww/np.sqrt(2)
        elif view=='H':
            ns=m['S_shared_basis'].shape[1];Q=m[name+'_shared_basis'];ww=W[:ns] if name=='S' else W[ns:];wb=Q@ww/np.sqrt(2)
        elif view=='F':wb=W
        elif view=='HF':wb=m['F_shared_basis']@W
        elif view=='PCA_F':wb=m['F_PCA_complement_basis']@W
        else:wb=m[name+'_private_basis']@W
        raw=np.zeros((len(mask),W.shape[1]));raw[ix]=B.T@wb;support=np.zeros(len(mask),bool);support[ix]=True;result[name]={'coefficients':raw,'supported_coordinates':support}
    return result

def build(up,A,S,F,C,y,t,e,a,seed,save=False):
    B,D,m=views(up,A,S,F,C,t,e,a,seed);base,res,tags,cf=baselines(up,A,S,F,C,y,t,e,a,seed)
    features={};offset={};details={};ds=a.direction_dims;ks={};
    def put(key,pair,mode):
        features[key]=pair;offset[key]=mode
    for k in ('C','C+S','S','F','S+F'):put('direct/'+k+'/Full',B[k],'direct')
    # Exact 10a joint input controls (not residual additive models).
    for v in ('PF','HF','F','PCA_F'):
        put('jointCS/'+v+'/Full',A.cat(B['C+S'],tuple(x/np.sqrt(2) for x in D[v])),'direct')
    # Primary PF; other views characterize specificity. Random-complement teacher
    # benchmark covers Active and full readout at fixed matched dimension.
    for mode in MODES:
        yy=y[t] if mode=='direct' else res['C' if mode=='resC' else 'C+S'];offsetmode=mode
        vv=['PF','PS','P','H','F','PCA_F'] if mode=='direct' else ['PF','PS','P','F','PCA_F']
        vv += [k for k in D if k.startswith('Random_F')]
        for vi,v in enumerate(vv):
            pair=D[v];x,z=pair;key=f'{mode}/{v}/';put(key+'Full',pair,offsetmode)
            # Full tests for all, all methods/ranks for PF, comparison methods on other views.
            extensive=v=='PF';dims=ds if extensive or v in ('PS','P','F','PCA_F','H') else [a.primary_dim]
            bases,di=extract(x,yy,dims,a,seed+1379*(vi+1),extended=extensive,metric=native_metric(m,v))
            if save and v=='PF':details[mode]={'target_train_mean':float(yy.mean()),'target_train_sd':float(yy.std()),'target_train_values':yy,'diagnostics':di,'directions':{},'baseline_crossfit':cf if mode!='direct' else []}
            for method,W in bases.items():
                if v.startswith('Random_F') and method not in ('Active','PCA'):continue
                if not extensive and method not in ('Ridge','PLS','Active','PCA'):continue
                for k in ([1] if method=='Ridge' else dims):
                    if method=='Ridge' and v.startswith('Random_F'):continue
                    w=W[:,:k];assert np.max(abs(w.T@w-np.eye(k)))<1e-8
                    q=(x@w,z@w);put(key+f'{method}{k}',q,offsetmode)
                    # Joint conditional predictor for main PF direction: tests utility
                    # with C+S jointly, besides residual-additive models.
                    if mode=='resCS' and v=='PF' and method in ('Ridge','PLS','Active','PCA'):
                        put('jointCS/PF/'+f'{method}{k}',A.cat(B['C+S'],tuple(vv0/np.sqrt(2) for vv0 in q)),'direct')
                if save and v=='PF' and method in ('Ridge','PLS','Active','PCA'):
                    details[mode]['directions'][method]={'parent_private_basis':W,'raw_coordinate_map':raw_map(m,v,W),'train_scores':x@W,'test_scores':z@W,'PLS_supervised_rank':di.get('PLS_supervised_rank') if method=='PLS' else None}
            if save and not v.startswith('Random_F') and v!='PF' and mode=='direct':
                ks[v]={method:{'parent_private_basis':W,'raw_coordinate_map':raw_map(m,v,W),'train_scores':x@W,'test_scores':z@W,'PLS_supervised_rank':di.get('PLS_supervised_rank') if method=='PLS' else None} for method,W in bases.items() if method in ('Ridge','PLS','Active','PCA') and v in ('PS','P','H','F','PCA_F')}
    if save:m.update(main_PF=details,other_direct_maps=ks,baseline_grid_indices={k+'/'+est:v for (k,est),v in tags.items()})
    return features,offset,base,res,m

def readout(A,pair,mode,base,res,y,t,est):
    if mode=='direct':return A.predict(pair,y[t],est)
    k='C' if mode=='resC' else 'C+S';p,h=A.predict(pair,res[k],est);return p+base[k,'KRR'][:,None],h

def sub_overlap(x,y):
    # coefficient spans, not axis-by-axis identity; both on same supported raw coordinates
    q1,r1=np.linalg.qr(x,mode='reduced');q2,r2=np.linalg.qr(y,mode='reduced');k=min(q1.shape[1],q2.shape[1]);
    if k==0 or np.min(abs(np.diag(r1)))<EPS or np.min(abs(np.diag(r2)))<EPS:return np.nan
    return float(np.sum((q1.T@q2)**2)/k)

def stability(up,A,S,F,C,y,t,e,a,seed,m,features):
    out=[];rng=np.random.default_rng(seed+5551);k=a.primary_dim
    for j in range(a.direction_refits):
        tt=np.sort(rng.choice(t,size=int(np.floor(.8*len(t))),replace=False));B,D,mm=views(up,A,S,F,C,tt,e,a,seed+1009*(j+1));_,res,_,_=baselines(up,A,S,F,C,y,tt,e,a,seed+1009*(j+1))
        for mode in MODES:
            yy=y[tt] if mode=='direct' else res['C' if mode=='resC' else 'C+S'];b,_=extract(D['PF'][0],yy,a.direction_dims,a,seed+127*j,extended=False,metric=native_metric(mm,'PF'))
            for meth in ('Active','PLS','PCA','Ridge'):
                d=1 if meth=='Ridge' else k;W=b[meth][:,:d];old=m['main_PF'][mode]['directions'][meth]['raw_coordinate_map']['F'];new=raw_map(mm,'PF',W)['F'];common=np.asarray(old['supported_coordinates'])&np.asarray(new['supported_coordinates']);aa=np.asarray(old['coefficients'])[common,:d];bb=np.asarray(new['coefficients'])[common,:];key=f'{mode}/PF/{meth}{d}';out.append({'mode':mode,'method':meth,'refit':j,'dim':d,'score_CKA':up.cka(features[key][1],D['PF'][1]@W),'coefficient_span_overlap':sub_overlap(aa,bb),'train_indices':tt})
    return out

def run(up,A,S,F,C,y,groups,outer,a):
    ns=len(outer);n=len(y);base=np.full((ns,n),np.nan);pred={est:{} for est in EST};sel={est:{} for est in EST};maps=[];st=[];logs=[]
    for si,(seed,ff) in enumerate(outer.items()):
        count=np.zeros(n,int)
        for fi,(t,e) in enumerate(ff):
            sb=seed+137*(fi+1);count[e]+=1;D,off,B,R,M=build(up,A,S,F,C,y,t,e,a,sb,True);base[si,e]=(y[e]-y[t].mean())**2;loss={est:{} for est in EST};bloss={k:0. for k in ('C','C+S')}
            # Train-only refit of whole supervised pipeline at each inner fold.
            for j,(tt,ee) in enumerate(folds(t,a.audit_inner_folds,sb)):
                assert not set(tt)&(set(ee)|set(e)) and not set(ee)&set(e)
                DD,oo,BB,RR,_=build(up,A,S,F,C,y,tt,ee,a,sb+10007*(j+1));assert set(D)==set(DD)
                for k in bloss:bloss[k]+=float(np.sum((BB[k,'KRR']-y[ee])**2))
                for est in EST:
                    for key,pair in DD.items():
                        pp,_=readout(A,pair,oo[key],BB,RR,y,tt,est);ll=np.sum((pp-y[ee,None])**2,0);loss[est][key]=loss[est].get(key,0)+ll
            for est in EST:
                def put(key,p,tag):
                    if key not in pred[est]:pred[est][key]=np.full((ns,n),np.nan)
                    pred[est][key][si,e]=p;sel[est].setdefault(key,Counter())[tag]+=1
                cache={}
                for key,pair in D.items():
                    pp,hy=readout(A,pair,off[key],B,R,y,t,est);ix=int(np.argmin(loss[est][key]));tag=str(hy[ix]);cache[key]=(pp[:,ix],tag);put(key,*cache[key])
                # Fixed KRR base for additive correction, exact baseline tuning for both readouts.
                for k in ('C','C+S'):put('baseline/'+k,B[k,est],str(M['baseline_grid_indices'][k+'/'+est]));put('fixedKRR/'+k,B[k,'KRR'],str(M['baseline_grid_indices'][k+'/KRR']))
                for mode in MODES:
                    prefix=mode+'/PF/';valid=[k for k in D if k.startswith(prefix) and k[len(prefix):].startswith(('Ridge','PLS','Active'))];best=min(valid,key=lambda k:np.min(loss[est][k]));put(prefix+'Nested',cache[best][0],best+' '+cache[best][1])
                    if mode!='direct':
                        k='C' if mode=='resC' else 'C+S';use=np.min(loss[est][best])<bloss[k];put(prefix+'NestedGate',cache[best][0] if use else B[k,'KRR'],(best+' '+cache[best][1]) if use else 'no correction')
            st.extend({'seed':seed,'fold':fi,**z} for z in stability(up,A,S,F,C,y,t,e,a,sb,M,D));maps.append({'seed':seed,'fold':fi,'train_indices':t,'test_indices':e,**M});logs.append({'seed':seed,'fold':fi,'train_groups':groups[t],'test_groups':groups[e]});print(f'[{STAGE}] seed={seed} fold={fi+1}/{len(ff)} n_models={len(D)}',flush=True)
        assert np.all(count==1)
    assert np.isfinite(base).all() and all(np.isfinite(p).all() for x in pred.values() for p in x.values())
    prop={est:{k:A.metrics(y,p,base) for k,p in x.items()} for est,x in pred.items()};rng=np.random.default_rng(7722);draw=rng.multinomial(n,np.ones(n)/n,size=a.bootstrap);gains={};controls={}
    for est,x in pred.items():
        err={k:(p-y)**2 for k,p in x.items()};gg={};ctrl={}
        def gain(name,k,ref):
            if k in err and (isinstance(ref,np.ndarray) or ref in err):gg[name]=A.gain(err[k],ref if isinstance(ref,np.ndarray) else err[ref],base,draw)
        for mode in MODES:
            p=mode+'/PF/';ref='fixedKRR/'+('C' if mode=='resC' else 'C+S');
            for dim in a.direction_dims:
                for meth in ('Active','PLS'):
                    k=p+f'{meth}{dim}';gain(k+' - PCA',k,p+f'PCA{dim}');gain(k+' - Full',k,p+'Full');
                    for c in ('Random','Shuffle'+meth):
                        names=[p+f'{c}{i+1}{dim}' for i in range(a.direction_random)]; # key names ambiguous if multiple digits; default <=3
                        if all(z in err for z in names):
                            ave=np.mean([err[z] for z in names],0);gain(k+' - '+c,k,ave);ctrl[f'{p}{c}/{dim}']={'mean_R2':float(np.mean([prop[est][z]['R2'] for z in names])),'replicates':names,'loss_average_not_ensemble':True}
                    if mode!='direct':gain(k+' - baseline',k,ref)
                if mode!='direct':gain(p+f'PCA{dim} - baseline',p+f'PCA{dim}',ref)
            if mode!='direct':
                for v in ('Full','Ridge1','Nested','NestedGate'):gain(p+v+' - baseline',p+v,ref)
            for k in ('Active','PLS'):
                dim=a.primary_dim;main=p+f'{k}{dim}';gain(main+' - fullF matched direction',main,mode+f'/F/{k}{dim}');gain(main+' - PCA_F matched direction',main,mode+f'/PCA_F/{k}{dim}')
                names=[mode+f'/Random_F{i+1}/{k}{dim}' for i in range(a.random_subspaces)];
                if all(z in err for z in names):gain(main+' - random complement direction',main,np.mean([err[z] for z in names],0))
        for v in ('Full',*[f'{meth}{d}' for meth in ('Active','PLS','PCA') for d in a.direction_dims],'Ridge1'):
            k='jointCS/PF/'+v;gain(k+' - baseline',k,'baseline/C+S')
        gains[est]=gg;controls[est]=ctrl
    return {'property':prop,'paired_skill_gain':gains,'random_controls':controls,'selected_hyperparameters':sel,'fold_maps':maps,'stability':st,'folds':logs,'group_ids':groups,'CO2_log10_reference':y,'checks':{'finite_OOF':True,'group_isolation':True,'nested_supervised_extraction':True,'crossfit_residual_baselines':True,'max_projection_error':max(m['max_reconstruction_error'] for m in maps)}}

def plot(r,a,path):
    P=r['property'];G=r['paired_skill_gain'];ds=a.direction_dims;k=a.primary_dim;fig,axs=plt.subplots(3,4,figsize=(21,14),constrained_layout=True);ax=axs.ravel()
    def title(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold',fontsize=11);ax[i].spines[['right','top']].set_visible(False)
    def bars(i,keys,labels,s):
        title(i,s);j=np.arange(len(keys));
        for n,est in enumerate(EST):ax[i].barh(j+(.5-n)*.34,[P[est][v]['R2'] for v in keys],.33,label=est,color=COL[n])
        ax[i].set_yticks(j,labels,fontsize=8);ax[i].invert_yaxis();ax[i].axvline(0,c='.5',lw=.6);ax[i].set_xlabel('Grouped OOF R²');ax[i].legend(fontsize=7)
    bars(0,['direct/'+v+'/Full' for v in ('S','F','S+F','H','PS','PF','P')],['Structure','FTIR','S+F','Shared','Private-S','Private-F','Both private'],'Full-space utility')
    title(1,'Active gradient energy | PF');
    for i,mode in enumerate(MODES):
        q=np.asarray([m['main_PF'][mode]['diagnostics']['active_energy'] for m in r['fold_maps']]);ax[1].plot(np.arange(1,q.shape[1]+1),q.mean(0),label=mode,c=COL[i]);ax[1].fill_between(np.arange(1,q.shape[1]+1),np.quantile(q,.1,axis=0),np.quantile(q,.9,axis=0),color=COL[i],alpha=.1)
    ax[1].set(xlabel='Active dimensions',ylabel='Cumulative gradient energy',ylim=(0,1.03));ax[1].legend(fontsize=8)
    def curves(i,mode,est):
        title(i,f'{mode} | PF compression | {est}');p=mode+'/PF/';
        for j,meth in enumerate(('PCA','PLS','Active')):ax[i].plot(ds,[P[est][p+f'{meth}{d}']['R2'] for d in ds],'-o',label=('PCA-native' if meth=='PCA' else 'PLS-native' if meth=='PLS' else meth),c=COL[j])
        ax[i].scatter([1],[P[est][p+'Ridge1']['R2']],c=COL[3],marker='D',label='Ridge direction');ax[i].axhline(P[est][p+'Full']['R2'],c='.35',ls='--',label='full PF');
        if mode!='direct':ax[i].axhline(P[est]['fixedKRR/'+('C' if mode=='resC' else 'C+S')]['R2'],c='.55',ls=':',label='KRR baseline')
        ax[i].set(xticks=ds,xlabel='Descriptor dimension',ylabel='Grouped OOF R²');ax[i].legend(fontsize=7,ncol=2)
    curves(2,'direct','Ridge');curves(3,'direct','KRR');curves(4,'resC','KRR');curves(5,'resCS','KRR')
    keys=['fixedKRR/C+S','jointCS/PF/Full','resCS/PF/Full','resCS/PF/Ridge1',f'resCS/PF/PLS{k}',f'resCS/PF/Active{k}',f'jointCS/PF/Active{k}','resCS/PF/NestedGate'];bars(6,keys,['C+S base','Joint full PF','Additive full PF','Additive Ridge1',f'Additive PLS{k}',f'Additive Active{k}',f'Joint Active{k}','Nested gate'],'Conditional property readout')
    title(7,f'Matched direction controls | KRR {k}D');labels=['PF','F','PCA_F']+[f'Random_F{i+1}' for i in range(a.random_subspaces)];x=np.arange(len(labels));
    for i,mode in enumerate(('direct','resCS')):ax[7].bar(x+(i-.5)*.36,[P['KRR'][mode+'/'+v+f'/Active{k}']['R2'] for v in labels],.35,color=COL[i],label=mode)
    ax[7].set_xticks(x,labels,rotation=35,ha='right');ax[7].set_ylabel('OOF R²');ax[7].legend(fontsize=8)
    title(8,f'Paired skill gains | KRR PF {k}D');keys=[]
    for mode in MODES:
        p=f'{mode}/PF/Active{k}';keys.extend([p+' - PCA',p+' - Random',p+' - ShuffleActive']);
        if mode!='direct':keys.append(p+' - baseline')
    keys=[x for x in keys if x in G['KRR']]
    for j,name in enumerate(keys):v=G['KRR'][name];ax[8].plot([v['lo95'],v['hi95']],[j,j],c=COL[1]);ax[8].plot(v['mean'],j,'o',c=COL[1],ms=4)
    ax[8].set_yticks(range(len(keys)),[v.replace('/PF/',' ').replace(f'Active{k}','A') for v in keys],fontsize=7);ax[8].invert_yaxis();ax[8].axvline(0,c='.5',lw=.7);ax[8].set_xlabel('Δskill (fixed OOF group bootstrap)')
    title(9,'Refit stability | PF');meths=('Ridge','PCA','PLS','Active');xx=np.arange(len(meths));
    for j,mode in enumerate(MODES):
        v=[np.nanmean([s['score_CKA'] for s in r['stability'] if s['mode']==mode and s['method']==m]) if r['stability'] else np.nan for m in meths];ax[9].bar(xx+(j-1)*.24,v,.23,label=mode,color=COL[j])
    ax[9].set(xticks=xx,xticklabels=meths,ylim=(0,1.03),ylabel='Held-out score CKA');ax[9].legend(fontsize=7)
    title(10,'Conditional OOF | KRR');y=np.array(r['CO2_log10_reference']);q=P['KRR'];
    for j,key in enumerate(('fixedKRR/C+S',f'resCS/PF/Active{k}')):ax[10].scatter(y,np.asarray(q[key]['OOF_prediction']).mean(0),s=15,alpha=.6,c=COL[j],label=('base','Active additive')[j]);
    lo,hi=y.min(),y.max();ax[10].plot([lo,hi],[lo,hi],':',c='.5');ax[10].set(xlabel='Observed log10 CO2',ylabel='Mean OOF prediction');ax[10].legend(fontsize=7)
    title(11,'Protocol / limitations');ax[11].axis('off');ref=r['reference_10a'];ax[11].text(0,.97,'\n'.join([f"Groups: {len(y)} | 10a: {ref['status']}",f'CV {len(a.seeds)} × {a.folds}; inner {a.audit_inner_folds}',f'Shared rank {a.primary_rank}; dims {ds}',f'Teacher KRR α={a.teacher_krr_alpha:g}, γ={a.teacher_gamma:g}',f'Ridge teacher α={a.teacher_ridge_alpha:g}',f'Random directions/teachers: {a.direction_random}',f'Refit deletions: {a.direction_refits}; bootstrap {a.bootstrap}',f"10a baseline reproduced: {ref.get('reproduced','n/a')}",'Residual targets: cross-fitted KRR C or C+S','PCA/PLS: native-variance direction extraction','No test-label supervised transforms','Additive vs joint readout distinguished','RBF gradients are model sensitivity, not chemistry','Unadjusted fixed-OOF intervals; not external validation']),va='top',fontsize=9,linespacing=1.5)
    fig.suptitle('4_latent_10b | Property-relevant private direction extraction'+(' | SYNTHETIC' if a.self_test else ''),fontsize=17,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(add_help=False);p.add_argument('--primary-rank',type=int,default=4);p.add_argument('--cca-reg10',type=float,default=.25);p.add_argument('--audit-inner-folds',type=int,default=3);p.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');p.add_argument('--grid-step',type=float,default=5.);p.add_argument('--reference-10a');p.add_argument('--allow-unmatched-reference',action='store_true');p.add_argument('--direction-dims',nargs='+',type=int,default=[1,2,4,8]);p.add_argument('--primary-dim',type=int,default=4);p.add_argument('--direction-random',type=int,default=3);p.add_argument('--random-subspaces',type=int,default=3);p.add_argument('--direction-refits',type=int,default=2);p.add_argument('--teacher-ridge-alpha',type=float,default=1.);p.add_argument('--teacher-krr-alpha',type=float,default=.1);p.add_argument('--teacher-gamma',type=float,default=1.);p.add_argument('--upstream-dir');extra,rest=p.parse_known_args()
    if '--self-test' in rest:
        pa=argparse.ArgumentParser(parents=[p]);pa.add_argument('--self-test',action='store_true');pa.add_argument('--root');pa.add_argument('--output-dir');pa.add_argument('--seeds',nargs='+',type=int,default=[40,42]);pa.add_argument('--folds',type=int,default=3);pa.add_argument('--threads',type=int,default=2);pa.add_argument('--bootstrap',type=int,default=100);pa.add_argument('--dpi',type=int,default=100);pa.add_argument('--poly-dim',type=int,default=12);pa.add_argument('--ftir-dim',type=int,default=12);pa.add_argument('--target',default='CO2');pa.add_argument('--device',default='cpu');a=pa.parse_args();a.audit_inner_folds=2;a.direction_random=min(a.direction_random,2);a.random_subspaces=min(a.random_subspaces,2);a.direction_refits=min(a.direction_refits,1)
    else:
        ud=Path(extra.upstream_dir).resolve() if extra.upstream_dir else here;sys.argv=[sys.argv[0],*rest];u=load(ud/'4_latent_7a_task_specific_latent_sensitivity.py','up7a10b');a=u.parse();vars(a).update(vars(extra))
    a.direction_dims=sorted(set(a.direction_dims));assert a.primary_dim in a.direction_dims and 1 in a.direction_dims and min(a.direction_dims)>0 and a.primary_rank>0 and a.cca_reg10>0 and a.audit_inner_folds>=2 and min(a.direction_random,a.random_subspaces)>=1 and max(a.direction_random,a.random_subspaces)<=9 and a.direction_refits>=1 and min(a.teacher_ridge_alpha,a.teacher_krr_alpha,a.teacher_gamma)>0 and 1<=a.grid_step<=10 and a.target=='CO2'
    root=Path(a.root).resolve() if a.root else here;ud=Path(a.upstream_dir).resolve() if a.upstream_dir else root;up=load(ud/'4_latent_9a_shared_private_descriptor_extraction.py','up9a10b');A=load(ud/'4_latent_10a_full_private_property_utility_audit.py','up10a10b');out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_10b_self_test_outputs' if a.self_test else '4_latent_10b_outputs');out.mkdir(parents=True,exist_ok=True);hashes={};ref={'status':'synthetic' if a.self_test else 'missing'};prev=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(12);n=90;h,ps,pf=[rng.normal(size=(n,4)) for _ in range(3)];S=np.column_stack((h,ps))@rng.normal(size=(8,16))+.15*rng.normal(size=(n,16));F=np.column_stack((h,pf))@rng.normal(size=(8,20))+.15*rng.normal(size=(n,20));C=np.column_stack((h,ps[:,:2]));y=.5*h[:,0]+1.2*pf[:,0]*pf[:,1]+.8*pf[:,2]+.2*rng.normal(size=n);groups=np.arange(n);ids=groups.copy();cov={'common_groups':n,'common_items':n,'common_item_ids':ids.tolist()};outer={s:folds(groups,a.folds,s) for s in a.seeds};source={'synthetic':True};grid=np.linspace(600,3600,F.shape[1]);names=[f'C{i}' for i in range(C.shape[1])]
        else:
            d8=load(ud/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d10b');b=load(ud/'4_latent_4b_paper_benchmark_reassessment.py','up4b10b');pr=load(ud/'4_latent_5a_chemical_latent_probing.py','up5a10b');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=pr.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc;ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rows=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rows];items=d.items[rows];raw=[d.raw[i] for i in rows];names=list(pr.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.linspace(600,3600,int(round(3000/a.grid_step))+1);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);F=d8.group_items(M if a.spectral_view=='raw' else N,items,rg,groups)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rows],seed,a.folds):
                    H.update(np.asarray(rows[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=Path(a.reference_10a).resolve() if a.reference_10a else root/'4_latent_10a_outputs'/('4_latent_10a_full_private_property_utility_audit.json');rp=rp if rp.is_file() or a.reference_10a else root/rp.name;ref['path']=str(rp)
            if rp.is_file():
                rawref=rp.read_bytes();prev=json.loads(rawref);checks={'partition_hashes':prev.get('partition_hashes')==hashes,'items':prev.get('coverage',{}).get('common_item_ids')==ids.tolist(),'groups':prev.get('group_ids')==groups.tolist(),'concept_names':prev.get('concept_names')==names,'label_hash':prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256'),'spectral_grid':np.array_equal(prev.get('spectral_grid'),grid),'target_values':len(prev.get('CO2_log10_reference',[]))==len(y) and np.allclose(prev.get('CO2_log10_reference',[]),np.asarray(y).reshape(-1),atol=1e-12)}
                checks.update({k:bool(source.get(k)) and prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')});checks.update({k:prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim','primary_rank','cca_reg10','audit_inner_folds','seeds','folds','gases')});ref.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=hashlib.sha256(rawref).hexdigest())
            if ref['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'10a reference not matched: {ref}. Use --allow-unmatched-reference only for exploratory runs.')
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted groups')
        y=np.asarray(y,float).reshape(-1);assert len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all() and np.var(y)>EPS
        assert max(a.direction_dims)<=min(a.poly_dim-a.primary_rank,a.ftir_dim-a.primary_rank,2*a.primary_rank),'Direction dimension exceeds a tested view; reduce --direction-dims'
        r=run(up,A,S,F,C,y,groups,outer,a)
        if ref['status']=='matched':
            k=f'r{a.primary_rank}/';mapping={'baseline/C':'C','baseline/C+S':'C+S','direct/S/Full':'S','direct/F/Full':'F','direct/S+F/Full':'S+F','direct/PF/Full':k+'PF','direct/PS/Full':k+'PS','direct/P/Full':k+'P','direct/H/Full':k+'H','jointCS/PF/Full':k+'Cond/PF','jointCS/HF/Full':k+'Cond/HF','jointCS/F/Full':'Cond/fullF','jointCS/PCA_F/Full':k+'PCA/Cond/PF'};dif={}
            for est in EST:
                for new,old in mapping.items():
                    o=prev['property'][est][old];n=r['property'][est][new];dif[est+'/'+new]={'old_R2':o['R2'],'new_R2':n['R2'],'max_abs_prediction_delta':float(np.max(abs(np.asarray(o['OOF_prediction'])-n['OOF_prediction'])))}
            ref['baseline_comparison']=dif;ref['reproduced']=all(v['max_abs_prediction_delta']<1e-6 for v in dif.values());r['checks']['10a_baseline_reproduced']=ref['reproduced'];
            if not ref['reproduced']:print('WARNING: 10a baseline mismatch; inspect JSON before interpreting gains.',flush=True)
        if a.self_test:
            t,e=next(iter(outer.values()))[0];B,D,m=views(up,A,S,F,C,t,e,a,42);x,z=D['PF'];pred,grad,_=krr_teacher(x,y[t],a.teacher_krr_alpha,a.teacher_gamma);zz=z[:3];h=1e-5;fd=np.column_stack([(pred(zz+np.eye(x.shape[1])[i]*h)-pred(zz-np.eye(x.shape[1])[i]*h))/(2*h) for i in range(x.shape[1])]);np.testing.assert_allclose(grad(zz),fd,atol=1e-7,rtol=1e-5)
            pp,hyp=A.predict((x,z),y[t],'KRR');ix=hyp.index((a.teacher_krr_alpha,a.teacher_gamma)) if (a.teacher_krr_alpha,a.teacher_gamma) in hyp else None
            if ix is not None:np.testing.assert_allclose(pred(z),pp[:,ix],atol=1e-8)
            q,_=extract(x,y[t],a.direction_dims,a,42,metric=native_metric(m,'PF'));w=q['Active'][:,:a.primary_dim];v=raw_map(m,'PF',w)['F']['coefficients'];ff=F.copy();ff[e,3]+=1e-4;_,D2,_=views(up,A,S,ff,C,t,e,a,42);np.testing.assert_allclose((D2['PF'][1]-z)@w, np.tile(v[3]*1e-4,(len(e),1)),atol=1e-9)
            # Test labels may be changed, but neither directions, baseline predictions nor residuals may change.
            D0,o0,B0,R0,_=build(up,A,S,F,C,y,t,e,a,42);yy=y.copy();yy[e]+=1000;D1,o1,B1,R1,_=build(up,A,S,F,C,yy,t,e,a,42)
            for k in D0:
                for x0,x1 in zip(D0[k],D1[k]):np.testing.assert_allclose(x0,x1,atol=1e-9)
            for k in B0:np.testing.assert_allclose(B0[k],B1[k],atol=1e-9)
            for k in R0:np.testing.assert_allclose(R0[k],R1[k],atol=1e-9)
            r['checks'].update(synthetic_gradient_finite_difference=True,synthetic_raw_map_derivative=True,synthetic_test_label_invariance=True,synthetic_gradient_max_error=float(np.max(abs(grad(zz)-fd))))
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,partition_hashes=hashes,reference_10a=ref,concept_names=names,spectral_grid=grid,protocol={'cohort':'Same 10a trusted common six-gas groups, one CO2 log target. Exact 10a PCA/parent geometry and primary rCCA rank. No nativeS sweep in 10b. Reference checked before run, baselines compared after.','extraction':'Full complements, no independent normalization. Fixed teacher Ridge alpha and centered RBF KRR alpha/gamma; not tuned on outer test. PLS1 native-coordinate Krylov spans via reorthogonalized Arnoldi before rank exhaustion; if exhausted, train PCA/orthogonal completion with effective supervised rank recorded (PF diagnostics). Active = eigenvectors of train-point gradient second moment; supervised linear projection of nonlinear teacher. Scores inherit parent scale; no additional whitening. PCA/PLS are fit in the pulled-back pre-standardization PCA variance metric within each fixed parent subspace, then mapped back and orthonormalized; this avoids isotropic parent PCA/PLS degeneracy. Random orthonormal directions, shuffled labels for both PLS and Active. PCA_F and random removed spans assess specificity. Random seeds distinct from 10a controls.','conditional':'KRR baseline C or C+S, nested hyperparameters chosen on train only. Each training residual uses subfold baseline with its own subtraining-only parameter selection/refitted features. Prediction adds residual correction to separately tuned full-training baseline. Both Ridge and KRR residual readouts share same KRR baseline. JointCS uses C+S concatenated with selected PF scores / sqrt(2), fitted on original y; not additive. Conditional increments compare against exact respective baseline. Residual target is model-specific; not independent physical signal.','evaluation':'Outer 5x5, inner3 by default, all extraction and baseline crossfitting rebuilt in inner partitions. Readout grids exactly 10a. Nested PF method/dim selected only on inner SSE; NestedGate can retain the KRR baseline without residual correction; fixed dim4 exploratory primary comparison. OOF R2/MAE per seed; paired skill = baseline-normalized SSE difference, group bootstrap resamples fixed OOF groups jointly across seeds, unadjusted. Random loss average not ensemble. All extracted dimensions separately reported; do not select winners by outer score.','stability':'Delete 20% outer train groups, refit whole extraction, compare held-out score CKA and raw-coordinate coefficient span overlap on common supported coordinates. No axis sign/identity claim. Outer test labels not used for stability.','maps':'Outer train-local coefficients map scores to original processed spectrum and structure embedding. Stored direction basis, eigenvalues and raw linear derivative matrices for 10c/d; not spectrum generation, causal effect or actual vibrational assignment. Coefficients not necessarily comparable between directions; Active eigenvectors sign arbitrary.','limits':'Potential nonlinear accessibility, not proof of unique information. Teacher gradient can be unstable or model-dependent. Performance is dataset/estimator-specific. Gas and spectra nominally matched, not same membrane. No external validation, no multiple-comparison correction. No discovery claim based on selected rank or directions alone.'})
        js=out/(STAGE+'.json');png=out/(STAGE+'.png');tmp=js.with_suffix('.json.tmp');tmp.write_text(json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');tmp.replace(js);print(f'[saved] {js}',flush=True);plot(r,a,png);print(f'[done] {png}',flush=True)
if __name__=='__main__':main()
