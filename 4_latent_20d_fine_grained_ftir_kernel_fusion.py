#!/usr/bin/env python3
"""Restarted Stage 20d: native-grid detailed FTIR kernels on frozen 19h Model B.
Run in project root beside 19i/19h/19a/19b/19g. Only 20a raw-native-v2
features are used as new inputs. --self-test is synthetic, --check-inputs
checks saved JSON without fitting. Nested selection includes weight zero.
"""
import os, sys, argparse, json, hashlib, importlib.util, tempfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STEM='4_latent_20d_fine_grained_ftir_kernel_fusion'
ALPHA=30.; CW=.10; PRIMARY='local_strict'; FIXED=.05
WEIGHTS=(.005,.01,.025,.05,.10)
ARMS=('local_strict','als_strict','local_moderate','local_relaxed','als_moderate','als_relaxed')
WINDOWS=('860-920','1120-1200','1740-1800','2200-2280','2800-3000','3200-3400')
FEATURES=('area','signed_area','centroid','rms_width','skewness','quantile_width_10_90','effective_width','spectral_entropy','peak_count','peak_position','peak_height','prominence','fwhm_isolated','fwhm_apparent','asymmetry')
FAMILIES={'Intensity':('area','signed_area','peak_height','prominence'), 'Position':('centroid','peak_position'), 'Width':('rms_width','quantile_width_10_90','effective_width','fwhm_isolated','fwhm_apparent'), 'Shape':('spectral_entropy','skewness','asymmetry','peak_count'), 'Band width':('rms_width','quantile_width_10_90','effective_width'), 'FWHM':('fwhm_isolated','fwhm_apparent'), 'Effective width':('effective_width',)}
STATIC=list(FAMILIES)+['Heterogeneity','All mean','All']+list(WINDOWS)+['Carbonyl focus','Carbonyl shape']
DYNAMIC=['High recovery','Low recovery','High similarity','Low similarity']
GROUPS=STATIC+DYNAMIC
MODES=('Additive','Interaction'); KINDS=('Linear','RBF')

def locate(name,explicit=None):
    p=Path(explicit) if explicit else ROOT/name
    if p.is_file():return p.resolve()
    if not explicit:
        hits=list(p.parent.glob(p.stem+'(*)'+p.suffix))
        if len(hits)==1:return hits[0].resolve()
    raise FileNotFoundError(f'Expected {p}; supply explicit reference path')
def load_module(p):
    s=importlib.util.spec_from_file_location('stage20d_ref19i',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def imports():
    global np, solve, cdist, spearmanr, KFold, GroupKFold, plt, tqdm, threadpool_limits
    import numpy as np
    from scipy.linalg import solve
    from scipy.spatial.distance import cdist
    from scipy.stats import spearmanr
    from sklearn.model_selection import KFold, GroupKFold
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from threadpoolctl import threadpool_limits

def parse():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--reference-19i');p.add_argument('--threads',type=int,default=4);p.add_argument('--self-test',action='store_true');p.add_argument('--check-inputs',action='store_true');z,_=p.parse_known_args()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(z.threads)
    h=load_module(locate('4_latent_19i_chain_recoverable_residual_audit.py',z.reference_19i));p=h.parser();p.description=__doc__;p.add_argument('--reference-19i');p.add_argument('--reference-20a-json');p.add_argument('--check-inputs',action='store_true');p.add_argument('--min-coverage',type=float,default=.4);p.add_argument('--min-sd-coverage',type=float,default=.25);p.add_argument('--rank-size',type=int,default=15);a=p.parse_args()
    if a.bundle or a.skip_reference_check or a.allow_generated_splits or a.allow_other_cohort or 'canonical' in a.protocols or a.preprocess!='raw':p.error('Frozen Model B requires exact native cohort and historical verification')
    if min(a.threads,a.bootstrap,a.rank_size)<1 or a.inner_folds<2 or not 0<a.min_coverage<=1 or not 0<a.min_sd_coverage<=1:p.error('Invalid parameter')
    a.dpi=600;return a,h

def features(j,ids):
    if j['revision']!='raw-native-v2' or tuple(j['window_order'])!=WINDOWS or tuple(j['feature_order'])!=FEATURES:raise ValueError('Expected native-grid 20a raw-native-v2 schema')
    old=list(map(str,j['cohort']['item_ids']));ids=list(map(str,ids));n=len(ids)
    if len(set(old))!=len(old) or set(old)!=set(ids):raise ValueError('Item mismatch')
    if j['cohort']['n_primary_spectra']!=854 or j['source']['read_errors'] or j['source']['missing_primary_items']:raise ValueError('Incomplete source audit')
    order=[old.index(i) for i in ids];counts=np.asarray(j['cohort']['n_spectra_per_item'],int)[order]
    if counts.sum()!=854 or np.any(counts<1):raise ValueError('Bad spectrum counts')
    out={}
    for arm in ARMS:
        v=j['arms'][arm];mu=np.asarray(v['item_mean'],float)[order];sd=np.asarray(v['item_sd'],float)[order];c=np.asarray(v['valid_count'],int)[order]
        if mu.shape!=(n,6,15) or sd.shape!=mu.shape or c.shape!=mu.shape:raise ValueError('Unexpected shape '+arm)
        if not np.array_equal(np.isfinite(mu),c>0) or np.any(c>counts[:,None,None]) or np.any(c<0) or np.any(np.isfinite(sd)&(c<j['parameters']['min_repeat'])):raise ValueError('Bad target counts '+arm)
        out[arm]=np.c_[mu.reshape(n,90),sd.reshape(n,90)]
    return out,counts

def add(*p):return tuple(sum(q[i] for q in p) for i in (0,1))
def scale(p,w):return p[0]*w,p[1]*w
def trace(p):return float(np.trace(p[0]))
def center(p):
    K,Q=p;m=K.mean(0);g=K.mean();return K-m[None,:]-m[:,None]+g,Q-Q.mean(1,keepdims=True)-m[None,:]+g

def gram(x,z):return center((x@x.T,z@x.T))
def rbf(x,z):
    D=cdist(x,x,'sqeuclidean');E=cdist(z,x,'sqeuclidean');v=D[np.triu_indices(len(x),1)];v=v[v>1e-12]
    if not len(v):return (np.zeros_like(D),np.zeros_like(E))
    g=1/np.median(v);return center((np.exp(-g*D),np.exp(-g*E)))
def match(p,t):return scale(p,t/trace(p) if trace(p)>1e-10 and t>0 else 0.)
def product(p,q):return center((p[0]*q[0],p[1]*q[1]))
def predict(p,y,alpha=ALPHA):
    K,Q=p;return y.mean(0)+Q@solve((K+K.T)*.5+alpha*np.eye(len(y)),y-y.mean(0),assume_a='pos',check_finite=False)
def prep(X,tr,te,threshold):
    x=X[tr].copy();z=X[te].copy();ok=np.isfinite(x).mean(0)>=threshold;x=x[:,ok];z=z[:,ok]
    M=(~np.isfinite(x)).astype(float);N=(~np.isfinite(z)).astype(float)
    if x.shape[1]:
        med=np.nanmedian(x,axis=0);x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med);mu=x.mean(0);sd=x.std(0);keep=sd>1e-10;x=np.clip((x[:,keep]-mu[keep])/sd[keep],-50,50);z=np.clip((z[:,keep]-mu[keep])/sd[keep],-50,50)
    else:keep=np.zeros(0,bool)
    return x,z,M,N,np.flatnonzero(ok),keep

def indices(g):
    if g=='All':return np.arange(180)
    if g=='Heterogeneity':return np.arange(90,180)
    if g=='All mean':return np.arange(90)
    if g in WINDOWS:return np.arange(WINDOWS.index(g)*15,(WINDOWS.index(g)+1)*15)
    if g=='Carbonyl focus':return np.array([30+FEATURES.index(f) for f in ('peak_height','prominence','centroid','skewness')])
    if g=='Carbonyl shape':return np.array([30+FEATURES.index(f) for f in FAMILIES['Position']+FAMILIES['Width']+FAMILIES['Shape']])
    return np.array([w*15+FEATURES.index(f) for w in range(6) for f in FAMILIES[g]])
def label(i):return ('sd/' if i>=90 else 'mean/')+WINDOWS[(i%90)//15]+'/'+FEATURES[i%15]

def inner(tr,seed,groups,nfold):
    if groups is None:sp=KFold(nfold,shuffle=True,random_state=seed).split(tr)
    else:
        nfold=min(nfold,len(np.unique(groups[tr])))
        if nfold<2:raise ValueError('Too few training structure clusters for inner CV')
        sp=GroupKFold(nfold).split(tr,groups=groups[tr])
    return [(tr[x],tr[z]) for x,z in sp]

def ranked(D,C,tr,groups,seed,a):
    """Rank optical targets only inside current training partition. No CO2 labels.
    Recovery = inner OOF RBF skill (alpha .1, mean diagonal 1); similarity = |rho|.
    Same eligible descriptor pool for high and low; not 20b/20c OOF lookup.
    """
    cand=[];rec=[];sim=[];folds=inner(tr,seed,groups,a.inner_folds)
    for k in range(90):
        y=D[:,k];ids=tr[np.isfinite(y[tr])]
        if len(ids)<max(15,int(np.ceil(a.min_coverage*len(tr)))) or np.var(y[ids])<=1e-16:continue
        x,_,_,_,_,_=prep(C,ids,ids,.01);dist=cdist(x,x)[np.triu_indices(len(ids),1)];delta=np.abs(y[ids,None]-y[None,ids])[np.triu_indices(len(ids),1)]
        if np.ptp(dist)<=1e-12 or np.ptp(delta)<=1e-12:continue
        rho=float(spearmanr(dist,delta).statistic);err=[];actual=[]
        for i,v in folds:
            i=i[np.isfinite(y[i])];v=v[np.isfinite(y[v])]
            if len(i)<8 or not len(v):continue
            x,z,_,_,_,_=prep(C,i,v,.01);K=match(rbf(x,z),len(i));pred=predict(K,y[i],.1);err.extend((pred-y[v])**2);actual.extend(y[v])
        if len(actual)!=len(ids) or np.var(actual)<=1e-16:continue
        r=1-np.mean(err)/np.var(actual)
        if np.isfinite(r) and np.isfinite(rho):cand.append(k);rec.append(r);sim.append(abs(rho))
    c=np.asarray(cand,int);n=min(a.rank_size,len(c)//2)
    if n<1:return {g:np.array([],int) for g in DYNAMIC}
    r=np.argsort(rec,kind='stable');s=np.argsort(sim,kind='stable')
    return dict(zip(DYNAMIC,[c[r[-n:]],c[r[:n]],c[s[-n:]],c[s[:n]]]))

def block(D,ix,tr,te,F,C,R,kind,mode,a):
    x,z,M,N,keep,numeric=prep(D[:,ix],tr,te,np.where(ix>=90,a.min_sd_coverage,a.min_coverage));L=gram(x,z);N0=L if kind=='Linear' else match(rbf(x,z),trace(L));M0=gram(M,N)
    if mode=='Interaction':N0=product(C,N0);M0=product(C,M0);R=product(C,R)
    total=trace(N0)+trace(M0);s=trace(F)/total if total>1e-10 else 0.;N0=scale(N0,s);M0=scale(M0,s)
    return add(N0,M0),M0,add(match(R,trace(N0)),M0),[label(i) for i in ix[keep]], [label(i) for i in ix[keep][numeric]]

def key(g,kind,mode,w,arm=PRIMARY):return f'{arm}|{g}|{kind}|{mode}|{w:g}'
def configs():return [(g,k,m,w) for g in GROUPS for k in KINDS for m in MODES for w in WEIGHTS]
def base(d,tr,te,h):
    if 'synthetic' in d:return d['synthetic'](tr,te)
    native,m,b,g=h.NATIVE;pairs,_,_,_,_=native.build(m,b,g,d['native_blocks'],d['wavenumbers'],tr,te);F=pairs['FTIR B'];B=pairs['Model B'];C=scale(add(B,scale(F,-1)),1/CW);x,z=h.ftir_features(d['ftir'][tr],d['ftir'][te],d['wavenumbers']);return F,B,C,rbf(x,z)

def all_fold(d,D,counts,tr,te,a,h,groups,seed,outer=False,chosen=None):
    F,B,C,R=base(d,tr,te,h);y=d['y'][tr];P={'Full':predict(B,y),'FTIR':predict(F,y)};blocks={};meta={}
    ranks=ranked(D[PRIMARY],d['chain'][:,d['full_mask']],tr,groups,seed,a)
    for arm in ([*ARMS] if outer else [PRIMARY]):
        gs=GROUPS if arm==PRIMARY else ['All','Heterogeneity','Effective width','FWHM','Carbonyl focus']
        for g in gs:
            ix=ranks[g] if g in DYNAMIC else indices(g)
            for k in KINDS:
                for mode in MODES:
                    K,M,Q,sel,num=block(D[arm],ix,tr,te,F,C,R,k,mode,a);blocks[arm,g,k,mode]=(K,M,Q,sel,num)
                    ws=WEIGHTS if arm==PRIMARY else (FIXED,)
                    for w in ws:
                        name=key(g,k,mode,w,arm);P[name]=predict(add(B,scale(K,w)),y)
                        if outer and w==FIXED and arm==PRIMARY:
                            P[name+'|mask']=predict(add(B,scale(M,w)),y);P[name+'|capacity']=predict(add(B,scale(Q,w)),y)
                    if outer and arm==PRIMARY:meta[f'{g}|{k}|{mode}']={'selected':sel,'numeric':num}
    if outer:
        q=np.log1p(counts.astype(float))[:,None];count=match(gram(q[tr],q[te]),trace(F));P['Full+count']=predict(add(B,scale(count,FIXED)),y)
        K=blocks[PRIMARY,'All mean','RBF','Additive'][0];P['Detailed only']=predict(K,y)
        if chosen=='Full':
            for s in ('Nested','Nested mask','Nested capacity','Nested count'):P[s]=P['Full'].copy()
            meta['nested_choice']={'key':'Full','selected':[],'numeric':[]}
        else:
            arm,g,k,mode,w=chosen.split('|');w=float(w);K,M,Q,sel,num=blocks[arm,g,k,mode];P['Nested']=P[chosen];P['Nested mask']=predict(add(B,scale(M,w)),y);P['Nested capacity']=predict(add(B,scale(Q,w)),y);P['Nested count']=predict(add(B,scale(count,w)),y);meta['nested_choice']={'key':chosen,'selected':sel,'numeric':num}
        # Save only selected column names and counts for fixed arms to bound JSON size.
        meta={k:({'n_selected':len(v['selected']),'n_numeric':len(v['numeric'])} if k!='nested_choice' else v) for k,v in meta.items()}
        meta['ranked_features']={g:[label(i) for i in ix] for g,ix in ranks.items()}
    return P,meta

def audit(d,D,counts,a,h):
    y=d['y'];n=len(y);out={};rng=np.random.default_rng(20261201);boot=rng.integers(0,n,(a.bootstrap,n));den=np.var(y[boot],axis=1);ok=den>1e-14
    for protocol in a.protocols:
        sets=d['native_sets'][protocol];O={};foldmeta=[];groups=d.get('cluster_labels') if protocol=='cluster' else None
        for si,(seed,splits) in enumerate(tqdm(sets,desc=protocol,unit='seed')):
            visited=np.zeros(n,int)
            for fi,(tr,te) in enumerate(tqdm(splits,desc=f'{protocol} {seed}',leave=False)):
                tr=np.asarray(tr,int);te=np.asarray(te,int);assert not np.intersect1d(tr,te).size and len(tr)+len(te)==n;visited[te]+=1
                # Inner objective: pooled squared error; candidates include unchanged Model B.
                loss={};nval=0
                for ii,(u,v) in enumerate(inner(tr,int(seed)+fi*1009,groups,a.inner_folds)):
                    pp,_=all_fold(d,D,counts,u,v,a,h,groups,int(seed)+fi*1009+ii*37)
                    for k,p in pp.items():
                        if k!='FTIR':loss[k]=loss.get(k,0.)+float(np.sum((p-y[v])**2))
                    nval+=len(v)
                assert nval==len(tr)
                chosen=min(loss,key=lambda k:(loss[k],k!='Full',k));
                if loss[chosen]>=loss['Full']-1e-12:chosen='Full'
                pp,meta=all_fold(d,D,counts,tr,te,a,h,groups,int(seed)+fi*1009,True,chosen)
                for k,p in pp.items():O.setdefault(k,np.full((len(sets),n),np.nan))[si,te]=p
                meta.update(seed=int(seed),fold=fi,inner_mse_selected=loss[chosen]/nval,inner_mse_base=loss['Full']/nval);foldmeta.append(meta)
            assert np.all(visited==1)
        if not all(np.isfinite(v).all() for v in O.values()):raise ValueError('Incomplete OOF')
        def metric(v):
            e=v-y;rs=1-np.mean(e**2,axis=1)/np.var(y);return {'r2':float(rs.mean()),'seed_r2':rs.tolist(),'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(abs(e)))}
        def ci(p,q):
            diff=np.mean((p-y)**2-(q-y)**2,axis=0);z=diff[boot[ok]].mean(1)/den[ok];return {'delta_r2':float(diff.mean()/np.var(y)),'ci95':np.quantile(z,[.025,.975]).tolist(),'positive_seeds':int((np.mean((p-y)**2-(q-y)**2,axis=1)>0).sum())}
        metrics={k:metric(v) for k,v in O.items()};deltas={}
        for k,v in O.items():
            if k.endswith(('|mask','|capacity')):continue
            if k in ('Full','FTIR'):continue
            z={'vs_base':ci(O['Full'],v)}
            if k=='Nested':z.update(vs_mask=ci(O['Nested mask'],v),vs_capacity=ci(O['Nested capacity'],v),vs_count=ci(O['Nested count'],v))
            if k+'|mask' in O:z.update(vs_mask=ci(O[k+'|mask'],v),vs_capacity=ci(O[k+'|capacity'],v))
            deltas[k]=z
        keep=['FTIR','Full','Nested','Nested mask','Nested capacity','Nested count','Full+count','Detailed only']
        keep += [key(g,'RBF',m,FIXED) for g in GROUPS for m in MODES]
        out[protocol]={'metrics':metrics,'deltas':deltas,'oof':{k:O[k].tolist() for k in keep},'fold_qc':foldmeta}
        print(f'{protocol}: frozen={metrics["Full"]["r2"]:.4f}, nested={metrics["Nested"]["r2"]:.4f}',flush=True)
    return out

def draw(out,path,dpi):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
    fig,axs=plt.subplots(2,3,figsize=(16,9),layout='constrained');ax=axs.ravel();ps=list(out);p='fresh' if 'fresh' in out else ps[0];colors=['#467d9b','#2c887f','#c47c56','#9d8bab']
    def met(s,k):return out[s]['metrics'][k]['r2']
    def gain(s,k):return met(s,k)-met(s,'Full')
    def bars(aa,labels,series,title,ylabel='ΔR² vs Model B'):
        t=np.arange(len(labels));bw=.8/len(series)
        for i,(name,v) in enumerate(series):aa.bar(t+(i-(len(series)-1)/2)*bw,v,bw,color=colors[i%len(colors)],label=name)
        aa.set_xticks(t,labels,rotation=25,ha='right');aa.set(title=title,ylabel=ylabel);aa.axhline(0,color='.5',lw=.7);aa.grid(axis='y',alpha=.18);aa.legend(fontsize=8)
    bars(ax[0],ps,[(name,[met(s,k) for s in ps]) for name,k in [('FTIR','FTIR'),('Model B','Full'),('Nested selected','Nested')]],'a | Frozen baseline vs nested fusion','Mean OOF R²')
    families=STATIC[:10]
    bars(ax[1],families,[(k,[gain(p,key(g,k,'Additive',FIXED)) for g in families]) for k in KINDS],f'b | Feature blocks ({p}, additive)')
    bars(ax[2],WINDOWS,[(m,[gain(p,key(g,'RBF',m,FIXED)) for g in WINDOWS]) for m in MODES],f'c | Spectral windows ({p}, RBF)')
    gs=DYNAMIC+['Carbonyl focus','Carbonyl shape'];bars(ax[3],gs,[(m,[gain(p,key(g,'RBF',m,FIXED)) for g in gs]) for m in MODES],f'd | Training-only feature selection ({p})')
    aa=ax[4];labs=['Nested vs B','vs mask','vs capacity','vs count'];x=np.arange(len(labs));bw=.22
    for i,s in enumerate(ps):
        r=out[s]['deltas']['Nested'];v=[r[k]['delta_r2'] for k in ['vs_base','vs_mask','vs_capacity','vs_count']];ci=np.array([r[k]['ci95'] for k in ['vs_base','vs_mask','vs_capacity','vs_count']]);aa.errorbar(v,x+(i-(len(ps)-1)/2)*bw,xerr=np.maximum(0,np.array([np.array(v)-ci[:,0],ci[:,1]-np.array(v)])),fmt='o',capsize=2,color=colors[i],label=s)
    aa.set(yticks=x,yticklabels=labs,title='e | Nested fusion and controls',xlabel='ΔR² (nominal 95% CI)');aa.axvline(0,ls='--',color='.5');aa.invert_yaxis();aa.legend(fontsize=8);aa.grid(axis='x',alpha=.18)
    aa=ax[5]
    for i,s in enumerate(ps):
        for m,ls in [('Additive','-'),('Interaction','--')]:aa.plot(WEIGHTS,[gain(s,key('All','RBF',m,w)) for w in WEIGHTS],ls+'o',color=colors[i],label=f'{s} {m[:3]}',ms=3)
    aa.axhline(0,ls='--',color='.5');aa.set(xscale='log',xlabel='Fixed detailed kernel weight',ylabel='ΔR² vs Model B',title='f | Weight sensitivity (All RBF)');aa.legend(fontsize=7,ncol=2);aa.grid(alpha=.18)
    fig.suptitle('4_latent_20d | Native-grid detailed FTIR kernel fusion\nCO₂ · frozen Model B · fixed audits + nested selection · additive / interaction',fontsize=16,fontweight='bold');fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)

def selftest(a):
    rng=np.random.default_rng(22);n=36;F=rng.normal(size=(n,18));C=rng.normal(size=(n,12));y=F[:,0]+.3*C[:,0]+.3*C[:,1]**2+.05*rng.normal(size=n)
    D0=rng.normal(size=(n,180));D0[:,0]=C[:,0];D0[:,2]=C[:,1]**2;D0[::4,::5]=np.nan;D0[:,100]=np.nan;D={k:D0.copy() for k in ARMS}
    def syn(tr,te):
        f=gram(F[tr],F[te]);c=match(rbf(C[tr],C[te]),trace(f));return f,add(f,scale(c,CW)),c,rbf(F[tr],F[te])
    d={'y':y,'chain':C,'full_mask':np.ones(C.shape[1],bool),'synthetic':syn,'native_sets':{'fresh':[(40,list(KFold(3,shuffle=True,random_state=40).split(y)))]}}
    a.protocols=['fresh'];a.inner_folds=2;a.bootstrap=50;a.rank_size=4
    tr=np.arange(24);te=np.arange(24,n);f,b,c,r=syn(tr,te);K,Q=b;ev,U=np.linalg.eigh(K);A=(U/(np.maximum(ev,0)+ALPHA))@U.T;A-=A.mean(1)[:,None];assert np.allclose(predict(b,y[tr]),(Q@A+1/len(tr))@y[tr],atol=1e-10)
    k,m,q,_,_=block(D0,indices('All'),tr,te,f,c,r,'RBF','Interaction',a);assert np.linalg.eigvalsh(k[0]).min()>-1e-7 and np.isclose(trace(k),trace(f)) and np.isclose(trace(q),trace(k))
    o=audit(d,D,np.ones(n,int),a,None);json.dumps(o,allow_nan=False)
    with tempfile.TemporaryDirectory() as tmp:draw(o,Path(tmp)/'test.png',600)
    print('SELF-TEST PASSED: frozen solver, interaction PSD, nested OOF, missing values, JSON and 600 dpi plot.')

def main():
    a,h=parse();imports();h.args=a;t=time.time()
    with threadpool_limits(limits=a.threads):
        if a.self_test:return selftest(a)
        path=locate('4_latent_20a_outputs/4_latent_20a_raw_ftir_feature_extraction_audit.json',a.reference_20a_json);j=read(path)
        ref=locate('4_latent_19h_outputs/4_latent_19h_overfitting_audit_and_ftir_landscape.json',a.reference_19h_json);a.reference_19h_json=str(ref);r=read(ref)
        if j['source']['reference_sha256']!=sha(ref):raise ValueError('20a / 19h reference mismatch')
        if j['source']['graphs_sha256']!=r['source']['graphs_sha256']:raise ValueError('20a / 19h graphs mismatch')
        D,counts=features(j,r['cohort']['Item']);print('Native features:',{k:v.shape for k,v in D.items()},'spectra:',counts.sum(),flush=True)
        if a.check_inputs:print('INPUT CHECK PASSED (JSON schema and references only)');return
        d,_=h.load_native();assert d['item_ids'].tolist()==r['cohort']['Item'];d['cluster_labels']=np.asarray(r['structure_cluster_labels']);
        if len(d['cluster_labels'])!=len(d['y']):raise ValueError('Invalid cluster labels')
        # Check frozen OOF first, before running the larger search.
        frozen={}
        for p in a.protocols:
            sets=d['native_sets'][p];oo={k:np.full((len(sets),len(d['y'])),np.nan) for k in ('FTIR','Full')}
            for si,(seed,folds) in enumerate(sets):
                for tr,te in folds:
                    F,B,_,_=base(d,tr,te,h);oo['FTIR'][si,te]=predict(F,d['y'][tr]);oo['Full'][si,te]=predict(B,d['y'][tr])
            frozen[p]={'oof':oo}
        parity=h.verify_native(d,frozen);print('Frozen baseline verified:',parity,flush=True)
        out=audit(d,D,counts,a,h);h.verify_native(d,out)
    for v in out.values():v['oof']={k:np.round(q,8).tolist() for k,q in v['oof'].items()}
    report={'experiment':STEM,'revision':'native-v2-fusion','parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'fixed_model':{'alpha':ALPHA,'chain_weight':CW,'native_ftir_window_weights':{'1120-1200':8,'3200-3400':4}},'fixed_weights':WEIGHTS,'fixed_audit_weight':FIXED,'feature_order':FEATURES,'windows':WINDOWS,'reference_hashes':{'20a':sha(path),'19h':sha(ref)},'parity':parity,'cohort':{'item_ids':d['item_ids'].tolist(),'actual_log10':d['y'].tolist(),'spectrum_counts':counts.tolist()},'protocols':out,'elapsed_seconds':time.time()-t,'caveats':['20a raw-native-v2 mean and SD only; SD requires three valid spectra. Existing Model B retains original weighted 714-grid kernel exactly.','Each numeric kernel and missingness component is centered, numeric RBF trace matched to numeric linear trace, and combined trace matched to frozen FTIR trace. Interaction uses centered Hadamard product with the complete scaled Chain kernel (including original mask). Centered product is PSD; not literal positive similarity gating.','Mask and capacity controls retain selected numeric and mask scales; capacity control uses weighted FTIR RBF, with same Chain product for interaction. Trace matching does not guarantee equal effective degrees of freedom.','All feature preprocessing and ranking fitted within each current training partition. High/low recovery uses inner OOF Chain-only RBF skill; similarity uses absolute Spearman distance correlation. No full-cohort 20b/20c rankings used.','Historical/fresh inner splits are Item-level KFold because native data are already Item-aggregated. Cluster inner splits use saved unlabeled structure clusters. All frozen outer splits unchanged.','Nested candidate set is Strict Local only, all blocks, both kernels and modes and five positive weights plus unchanged Model B. ALS and relaxed/moderate sensitivity are fixed audits on five predeclared blocks at weight .05; not selected by outer results.','Only selected and primary fixed RBF OOF arrays saved; all fixed candidates and controls retain metrics. Fixed OOF paired Item bootstrap is nominal and not a retraining interval or multiplicity-adjusted. No independent external validation.']}
    dest=Path(a.out_dir or ROOT/'4_latent_20d_outputs');dest.mkdir(parents=True,exist_ok=True);png=dest/(STEM+'.png');js=dest/(STEM+'.json');payload=json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();draw(out,png,a.dpi)
    if len(payload)+png.stat().st_size>10_000_000:png.unlink();raise RuntimeError('Combined output exceeds 10 MB; no partial output')
    js.write_bytes(payload);print(f'PNG: {png}\nJSON: {js}\nCombined bytes: {len(payload)+png.stat().st_size}',flush=True)

if __name__=='__main__':main()
