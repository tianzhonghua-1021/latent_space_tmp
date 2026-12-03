#!/usr/bin/env python
"""4_latent_5: local geometry audit, no new alignment or encoder training.
Run alongside 4_latent_4b_paper_benchmark_reassessment.py (and its dependencies).
Uses its D4 matched data loader, exact structure-grouped outer splits, item-grain
preprocessing and nested KRR. One compact JSON and one multi-panel PNG.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_5_local_geometry_alignment_audit'
MODELS=['Structure','FTIR','Concat','Mixed']
KM=['KRR_S','KRR_F','KRR_concat','KRR_mixed']
COL=['#406D9B','#228577','#BE8844','#8D73AD']
EPS=1e-12


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','input-dir','checkpoint','audit-json','output-dir']:p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026])
    p.add_argument('--ks',type=int,nargs='+',default=[1,3,5,10,20])
    p.add_argument('--fractions',type=float,nargs='+',default=[.2,.4,.6,.8,1.])
    p.add_argument('--alphas',type=float,nargs='+',default=[.1,1,10])
    p.add_argument('--gammas',type=float,nargs='+',default=[.25,1,4])
    p.add_argument('--betas',type=float,nargs='+',default=[.25,.5,.75])
    p.add_argument('--audit-beta',type=float,default=.75)
    p.add_argument('--cliff-k',type=int,default=5)
    p.add_argument('--cliff-gap',type=float,default=1.,help='Absolute log10 permeability difference; 1 = tenfold')
    for k,v in {'folds':5,'inner-folds':4,'threads':4,'poly-dim':32,'ftir-dim':24,'batch-size':64,'dpi':600,'learning-repeats':2,'permutations':50,'max-cases':12}.items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--skip-learning',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.skip_historical=True;a.skip_krr=False;a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge';a.iterations=400
    if min(a.folds,a.inner_folds)<2 or min(a.threads,a.poly_dim,a.ftir_dim,a.batch_size,a.dpi,a.learning_repeats,a.permutations,a.cliff_k)<1 or a.max_cases<0:p.error('Invalid counts')
    for key in ['seeds','ks','fractions','alphas','gammas','betas']:
        v=getattr(a,key)
        if not np.isfinite(v).all() or len(v)!=len(set(v)):p.error('Invalid or duplicate '+key)
    if min(a.ks)<1 or min(a.alphas+a.gammas)<=0 or not all(0<b<1 for b in a.betas+[a.audit_beta]) or not all(0<f<=1 for f in a.fractions) or 1. not in a.fractions or not np.isfinite(a.cliff_gap) or a.cliff_gap<=0:p.error('Invalid metric or fraction')
    a.ks=sorted(a.ks);a.fractions=sorted(a.fractions)
    return a


def load(p):
    if not p.is_file():raise FileNotFoundError(f'Missing previous stage: {p}')
    spec=importlib.util.spec_from_file_location('latent4b_for5',p);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod


def rho(x,y):
    x=np.asarray(x);y=np.asarray(y)
    if len(x)<3 or np.ptp(x)<EPS or np.ptp(y)<EPS:return None
    return float(spearmanr(x,y).statistic)


def center(x):return x-x.mean(0)[None,:]-x.mean(1)[:,None]+x.mean()


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.sum(a*b)/den,-1,1)) if den>EPS else None


def agreement(d,e):
    # Input is squared Euclidean distance, normalized on training pairs.
    ix=np.triu_indices(len(d),1)
    c=cosine(center(np.sqrt(np.maximum(d,0))),center(np.sqrt(np.maximum(e,0))))
    return {'spearman':rho(d[ix],e[ix]),'distance_correlation':None if c is None else float(np.sqrt(max(c,0))),
            'rbf_CKA':cosine(center(np.exp(-d)),center(np.exp(-e)))}


def stat(v):
    q=np.array([float(x) for x in v if x is not None and np.isfinite(x)])
    return {'mean':float(q.mean()) if len(q) else None,'sd':float(q.std(ddof=1)) if len(q)>1 else (0. if len(q) else None),'n_valid':len(q),'per_seed':[None if x is None or not np.isfinite(x) else round(float(x),8) for x in v]}


def avg(v):
    q=[float(x) for x in v if x is not None and np.isfinite(x)];return float(np.mean(q)) if q else None


def score(y,p):
    return {'R2':float(r2_score(y,p)) if len(y)>1 and np.ptp(y)>EPS else None,'MAE':float(np.mean(abs(y-p))),'RMSE':float(np.sqrt(np.mean((y-p)**2)))}


def block(b,x,z,tau):
    x,z=b.scale(x,z,tau);d,e=b.distance(x,z)
    raw=cdist(x,x,'sqeuclidean');v=raw[np.triu_indices(len(raw),1)];v=v[v>EPS];norm=float(np.median(v)) if len(v) else 1.
    return d,e,cdist(z,z,'sqeuclidean')/norm


def geometries(b,f,a):
    s=block(b,*f['s'],0);v=block(b,*f['v'],1)
    x,z=b.scale(*f['s'],1);q,w=b.scale(*f['v'],1)
    c=block(b,np.c_[x,q],np.c_[z,w],0)
    m=tuple(a.audit_beta*x+(1-a.audit_beta)*y for x,y in zip(s,v))
    return dict(zip(MODELS,[s,v,c,m]))


def rows(d,ids):return np.flatnonzero(np.isin(d.items,ids))


def fit_fold(b,d,a,tr,te,seed,fold,return_features=False):
    # tr,te are spectrum-row indices, but each fit uses exactly one centroid per Item.
    assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te])
    f=d.features(tr,te,a,'item');inner=[]
    nk=min(a.inner_folds,len(np.unique(d.rg[tr])))
    if nk<2:raise ValueError('Too few training groups for nested CV')
    for t,v in b.splits(d.rg[tr],seed+1009*(fold+1),nk):
        tt,vv=tr[t],tr[v];assert not set(d.rg[tt])&set(d.rg[vv]) and not set(d.rg[vv])&set(d.rg[te]);fi=d.features(tt,vv,a,'item');inner.append((fi,b.geom(fi,a)))
    selected=b.tune(a,inner);D=b.geom(f,a)
    p={m:b.kp(D[key],f['yt'],gamma,alpha) for m,(key,gamma,alpha) in zip(MODELS,[selected[k] for k in KM])}
    # Verify exact distance equivalence against stage 4b baseline definitions.
    G=geometries(b,f,a) if return_features else None
    if G is not None:
        for m,k in zip(MODELS[:3],KM[:3]):
            for x,y in zip(G[m][:2],D[k]):np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)
    return f,p,selected,G,D


def percentile_ad(D,train_groups):
    tr,te=D[:2];x=tr.copy();x[train_groups[:,None]==train_groups[None,:]]=np.inf
    nn=x.min(1);assert np.isfinite(nn).all();q=te.min(1)
    # Percentile relative to leave-structure-group-out train nearest distances.
    rank=((nn[None,:]<q[:,None]).sum(1)+.5*(nn[None,:]==q[:,None]).sum(1))/len(nn)
    return rank,q


def audit_fold(d,a,f,G,rng):
    yy=f['yt'];yt=f['ye'];ti=f['ti'];vi=f['vi'];trusted=np.isin(vi,d.ids[d.trusted]);n=len(yy)
    test=np.flatnonzero(trusted);gaps=np.abs(yt[:,None]-yy[None,:]);prop=np.abs(yt[test,None]-yt[None,test])**2
    ag={};loc=defaultdict(list);cliffs=defaultdict(list);cases=[]
    # Global agreement only within held-out A+B Items in this fold. Different
    # fold coordinates are never concatenated. Null shuffles test identity.
    Ds=G['Structure'][2][np.ix_(test,test)];Df=G['FTIR'][2][np.ix_(test,test)]
    if len(test)>=4:
        for k,v in agreement(Ds,Df).items():ag['S_F/'+k]=v
        null=defaultdict(list)
        for _ in range(a.permutations):
            perm=rng.permutation(len(test))
            for k,v in agreement(Ds,Df[np.ix_(perm,perm)]).items():null[k].append(v)
        for k,v in null.items():ag['shuffled/'+k]=avg(v)
        for m in MODELS:
            D=G[m][2][np.ix_(test,test)]
            for k,v in agreement(D,prop).items():ag[m+'_Y/'+k]=v
    for i in test:
        order={m:np.argsort(G[m][1][i],kind='stable') for m in MODELS}
        for k in a.ks:
            if k>n:continue # never silently relabel k
            s=set(order['Structure'][:k]);v=set(order['FTIR'][:k]);common=s&v
            loc[f'overlap/{k}'].append(len(common)/k);loc[f'chance/{k}'].append(k/n)
            loc[f'jaccard/{k}'].append(len(common)/len(s|v))
            for m in MODELS:
                ix=order[m][:k];loc[f'gap/{m}/{k}'].append(float(gaps[i,ix].mean()))
                loc[f'cliff_rate/{m}/{k}'].append(float((gaps[i,ix]>=a.cliff_gap).mean()))
            loc[f'gap/random/{k}'].append(float(gaps[i].mean()))
            # Edge-weighted gap, collected as sums/counts per query-seed.
            for name,ss in [('shared',common),('S_only',s-v),('F_only',v-s)]:
                for j in sorted(ss):loc[f'edge_gap/{name}/{k}'].append(float(gaps[i,j]))
        k=a.cliff_k
        if k>n:continue
        for m,other in [('Structure','FTIR'),('FTIR','Structure')]:
            j=int(order[m][0]);gap=float(gaps[i,j]);iscliff=gap>=a.cliff_gap
            rank=int(np.flatnonzero(order[other]==j)[0])+1
            alt=int(order[other][0]);mg=int(order['Mixed'][0]);othergap=float(gaps[i,alt]);mixedgap=float(gaps[i,mg])
            cliffs[m+'/nearest_cliff'].append(float(iscliff))
            if iscliff:
                cliffs[m+'/other_rejects'].append(float(rank>k));cliffs[m+'/other_resolves'].append(float(othergap<a.cliff_gap));cliffs[m+'/mixed_resolves'].append(float(mixedgap<a.cliff_gap));cliffs[m+'/other_gap_reduction'].append(gap-othergap)
                cases.append({'query':int(vi[i]),'neighbour':int(ti[j]),'source_metric':m,'gap_log10':round(gap,5),'other_rank':rank,'other_neighbour':int(ti[alt]),'other_gap':round(othergap,5),'mixed_neighbour':int(ti[mg]),'mixed_gap':round(mixedgap,5),'query_y':round(float(yt[i]),5),'neighbour_y':round(float(yy[j]),5)})
    return ag,loc,cliffs,cases


def run(b,d,a):
    audits=[];local=[];cliff=[];ad=[];performance=[];curves=[];checks=[];cases=[];parameters=defaultdict(Counter)
    for seed in a.seeds:
        aa=defaultdict(list);ll=defaultdict(list);cc=defaultdict(list);domain=defaultdict(list);pred={m:np.full(len(d.ids),np.nan) for m in MODELS};hh=hashlib.sha256();lc={f:{m:np.full((a.learning_repeats,len(d.ids)),np.nan) for m in MODELS} for f in a.fractions};sizes=defaultdict(list)
        for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
            hh.update(np.asarray(te,dtype='<i8').tobytes());f,p,sel,G,D=fit_fold(b,d,a,tr,te,seed,fold,True);pos=np.searchsorted(d.ids,f['vi']);tpos=np.searchsorted(d.ids,f['ti']);trust=d.trusted[pos]
            assert np.array_equal(d.ids[pos],f['vi']) and np.array_equal(d.ids[tpos],f['ti'])
            for m in MODELS:
                assert not np.isfinite(pred[m][pos]).any();pred[m][pos]=p[m]
            for m,k in zip(MODELS,KM):parameters[m][str(sel[k])]+=1
            ag,lo,cl,ca=audit_fold(d,a,f,G,np.random.default_rng(seed+7919*(fold+1)))
            for k,v in ag.items():aa[k].append(v)
            for k,v in lo.items():ll[k].extend(v)
            for k,v in cl.items():cc[k].extend(v)
            cases.extend(dict(c,seed=seed,fold=fold+1) for c in ca)
            for m,k in zip(MODELS,KM):
                # Mixed AD uses actual inner-selected beta, not fixed audit beta.
                dk=D[sel[k][0]];pct,nearest=percentile_ad(dk,d.groups[tpos]);err=np.abs(f['ye']-p[m]);nngap=np.abs(f['ye']-f['yt'][np.argmin(dk[1],axis=1)])
                domain[m].extend(zip(pct[trust],nearest[trust],err[trust],nngap[trust]))
            if not a.skip_learning:
                u=np.unique(d.rg[tr]);minimum=max(4,a.inner_folds+1)
                if len(u)<minimum:raise ValueError('Too few groups for learning curve')
                for rep in range(a.learning_repeats):
                    order=np.random.default_rng(seed+100003*(fold+1)+rep*1237).permutation(u)
                    for frac in a.fractions:
                        n=max(minimum,int(np.ceil(frac*len(u))));sub=tr[np.isin(d.rg[tr],order[:n])];sizes[frac].append((len(np.unique(d.rg[sub])),len(np.unique(d.items[sub]))))
                        if n==len(u):pp=p
                        else:_,pp,_,_,_=fit_fold(b,d,a,sub,te,seed,fold)
                        for m in MODELS:lc[frac][m][rep,pos]=pp[m]
            print(f'seed {seed}: fold {fold+1}/{a.folds}',flush=True)
        for m in MODELS:assert np.isfinite(pred[m]).all()
        performance.append({m:score(d.y[d.trusted],p[d.trusted]) for m,p in pred.items()})
        audits.append({k:avg(v) for k,v in aa.items()});local.append({k:avg(v) for k,v in ll.items()});cliff.append({k:avg(v) for k,v in cc.items()})
        # Explicit denominators for conditional edge/cliff summaries.
        cliff[-1].update({k+'/n':len(v) for k,v in cc.items() if k.endswith(('nearest_cliff','other_resolves'))});local[-1].update({k+'/n':len(v) for k,v in ll.items() if k.startswith('edge_gap/')})
        out={}
        for m,v in domain.items():
            v=np.asarray(v);pct,dist,err,gap=v.T;out[m]={'rho_percentile_error':rho(pct,err),'rho_distance_error':rho(dist,err),'rho_nn_gap_error':rho(gap,err)}
            for j,(l,h) in enumerate(zip([0,.25,.5,.75],[.25,.5,.75,1.])):
                ix=(pct>=l)&((pct<h) if j<3 else (pct<=h));out[m][f'bin{j}_MAE']=avg(err[ix]);out[m][f'bin{j}_n']=int(ix.sum())
        ad.append({m+'/'+k:v for m,vs in out.items() for k,v in vs.items()})
        if not a.skip_learning:
            c={}
            for frac in a.fractions:
                n=np.array(sizes[frac]);c[f'{frac:g}/groups']=float(n[:,0].mean());c[f'{frac:g}/items']=float(n[:,1].mean())
                for m in MODELS:
                    arr=lc[frac][m];assert np.isfinite(arr).all()
                    if frac==1:np.testing.assert_allclose(arr,np.broadcast_to(pred[m],arr.shape))
                    for k in ['R2','MAE','RMSE']:c[f'{frac:g}/{m}/{k}']=avg([score(d.y[d.trusted],v[d.trusted])[k] for v in arr])
            curves.append(c)
        checks.append({'seed':seed,'partition_hash':hh.hexdigest(),'overlap_groups':0,'overlap_items':0,'full_fraction_equals_baseline':not a.skip_learning})
    def summ(v):return {k:stat([x.get(k) for x in v]) for k in sorted(set().union(*(x.keys() for x in v)))} if v else {}
    M={m:{k:stat([p[m][k] for p in performance]) for k in ['R2','MAE','RMSE']} for m in MODELS}
    delta={f'Mixed_minus_{m}':stat([p['Mixed']['R2']-p[m]['R2'] for p in performance]) for m in MODELS[:-1]}
    # Cases selected for reproducible description, not a new model-selection rule.
    uniq={}
    for c in sorted(cases,key=lambda x:(-x['gap_log10'],x['query'],x['neighbour'],x['seed'],x['fold'])):uniq.setdefault((c['query'],c['neighbour'],c['source_metric']),c)
    chosen=[]
    for m in ['Structure','FTIR']:
        pool=[c for c in uniq.values() if c['source_metric']==m]
        chosen+=pool[:a.max_cases]
    return {'metrics':M,'paired_delta_R2':delta,'global_agreement':summ(audits),'local_geometry':summ(local),'property_cliffs':summ(cliff),'applicability_domain':summ(ad),'learning_curve':summ(curves),'representative_cliff_cases':chosen,'selected_parameters':{k:dict(v) for k,v in parameters.items()},'checks':checks}


def plot(r,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':14,'axes.labelsize':12,'axes.linewidth':1.4,'xtick.major.width':1.4,'ytick.major.width':1.4,'legend.fontsize':9,'lines.linewidth':2.2,'lines.markersize':5.5})
    fig,axes=plt.subplots(3,3,figsize=(18,12),constrained_layout=True);ax=axes.ravel()
    A,L,C,V,Q=r['global_agreement'],r['local_geometry'],r['property_cliffs'],r['applicability_domain'],r['learning_curve']
    def val(table,key,field='mean'):
        v=table.get(key,{}).get(field);return np.nan if v is None else v
    def lines(b,x,table,keys,label,color,ls='-'):
        y=np.array([val(table,k) for k in keys]);sd=np.array([val(table,k,'sd') for k in keys]);b.plot(x,y,'o',linestyle=ls,color=color,label=label);b.fill_between(x,y-sd,y+sd,color=color,alpha=.12)
    def bar(b,labels,tab,keys,colors):
        y=[val(tab,k) for k in keys];sd=[val(tab,k,'sd') for k in keys];b.bar(range(len(keys)),y,yerr=np.nan_to_num(sd,nan=0),capsize=3,color=colors);b.set_xticks(range(len(keys)),labels,rotation=24,ha='right');b.axhline(0,color='.5',lw=.8)
    ms=['spearman','distance_correlation','rbf_CKA'];x=np.arange(3)
    for j,(key,label) in enumerate([('S_F','Paired'),('shuffled','Shuffled identity')]):
        ax[0].bar(x+(j-.5)*.35,[val(A,key+'/'+m) for m in ms],.33,yerr=np.nan_to_num([val(A,key+'/'+m,'sd') for m in ms],nan=0),capsize=3,color=COL[j],label=label)
    ax[0].set_xticks(x,['Spearman','dCor','RBF CKA']);ax[0].legend();ax[0].set_ylabel('Held-out agreement')
    lines(ax[1],a.ks,L,[f'overlap/{k}' for k in a.ks],'S–F overlap',COL[0]);lines(ax[1],a.ks,L,[f'chance/{k}' for k in a.ks],'Chance k/n','#777777','--');lines(ax[1],a.ks,L,[f'jaccard/{k}' for k in a.ks],'Jaccard',COL[1],':');ax[1].set_xlabel('k training neighbours');ax[1].set_ylabel('Fraction');ax[1].legend()
    for m,c in zip(MODELS,COL):lines(ax[2],a.ks,L,[f'gap/{m}/{k}' for k in a.ks],m,c)
    lines(ax[2],a.ks,L,[f'gap/random/{k}' for k in a.ks],'Random expectation','#777777','--');ax[2].set_xlabel('k training neighbours');ax[2].set_ylabel('Mean |Δlog₁₀ P|');ax[2].legend(ncol=2)
    bar(ax[3],MODELS,A,[m+'_Y/spearman' for m in MODELS],COL);ax[3].set_ylabel('Distance vs property-gap Spearman')
    for name,c in zip(['shared','S_only','F_only'],[COL[3],COL[0],COL[1]]):lines(ax[4],a.ks,L,[f'edge_gap/{name}/{k}' for k in a.ks],name.replace('_',' '),c)
    ax[4].set_xlabel('k training neighbours');ax[4].set_ylabel('Mean |Δlog₁₀ P| per edge');ax[4].legend()
    clkeys=['nearest_cliff','other_rejects','other_resolves','mixed_resolves'];x=np.arange(4)
    for j,m in enumerate(MODELS[:2]):ax[5].bar(x+(j-.5)*.35,[val(C,m+'/'+k) for k in clkeys],.33,yerr=np.nan_to_num([val(C,m+'/'+k,'sd') for k in clkeys],nan=0),capsize=3,color=COL[j],label=m)
    ax[5].set_xticks(x,['Cliff rate','Other rejects','Other resolves','Mixed resolves'],rotation=22,ha='right');ax[5].set_ylabel('Fraction');ax[5].legend();ax[5].text(.02,.98,'Last 3: conditional on nearest cliff',transform=ax[5].transAxes,va='top',fontsize=9)
    for m,c in zip(MODELS,COL):lines(ax[6],np.arange(4),V,[f'{m}/bin{j}_MAE' for j in range(4)],m,c)
    ax[6].set_xticks(range(4),['0–25%','25–50%','50–75%','75–100%']);ax[6].set_xlabel('Train-relative nearest-distance percentile');ax[6].set_ylabel('Held-out MAE');ax[6].legend(ncol=2)
    for j,metric in enumerate(['rho_percentile_error','rho_nn_gap_error']):
        x=np.arange(4)+(j-.5)*.35;ax[7].bar(x,[val(V,m+'/'+metric) for m in MODELS],.33,yerr=np.nan_to_num([val(V,m+'/'+metric,'sd') for m in MODELS],nan=0),capsize=3,color=COL[j],label=['Distance percentile','Nearest label gap'][j])
    ax[7].set_xticks(range(4),MODELS,rotation=20,ha='right');ax[7].axhline(0,color='.5',lw=.8);ax[7].set_ylabel('Spearman with absolute error');ax[7].legend()
    if Q:
        x=[val(Q,f'{f:g}/items') for f in a.fractions]
        for m,c in zip(MODELS,COL):lines(ax[8],x,Q,[f'{f:g}/{m}/R2' for f in a.fractions],m,c)
        ax[8].set_xlabel('Mean number of training Items');ax[8].set_ylabel('Item OOF R²');ax[8].legend(ncol=2)
    else:ax[8].text(.5,.5,'Learning curve skipped',ha='center',transform=ax[8].transAxes)
    titles=['Global cross-modal geometry','Local neighbour agreement','Property smoothness','Property geometry agreement','Shared vs exclusive neighbours','Nearest-neighbour property cliffs','Applicability domain','Error–geometry association','Grouped learning curves']
    for i,b in enumerate(ax):b.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='medium');b.spines[['top','right']].set_visible(False);b.grid(axis='y',alpha=.16);b.set_axisbelow(True)
    fig.suptitle(f'4_latent_5 | CO2 | Local geometry & alignment audit\nD4 matched | A+B test | fixed audit β={a.audit_beta:g}; nested KRR | mean ± SD across seeds',fontsize=18,fontweight='bold')
    fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)


def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_5_self_test_outputs' if a.self_test else '4_latent_5_outputs')
    b=load(root/'4_latent_4b_paper_benchmark_reassessment.py')
    if a.self_test:
        a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.poly_dim=5;a.ftir_dim=5;a.threads=2;a.dpi=110;a.learning_repeats=1;a.permutations=5;a.alphas=[.1,1];a.gammas=[.5,1];a.betas=[.25,.75];a.ks=[1,3,5,10];a.fractions=[.2,.6,1.]
    with threadpool_limits(limits=a.threads):
        if a.self_test:d,_=b.synthetic(a);source={'synthetic':True}
        else:d,_,source=b.read(a,root)
        r=run(b,d,a)
    r.update(stage=STAGE,target='log10(CO2 permeability / Barrer)',config=vars(a),source=source,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'structure_groups':len(np.unique(d.groups)),'AB_test_items':int(d.trusted.sum())},protocol={
        'split':'Same row-index structure-grouped splits as 4b, item-centroid training, D4 matched structure-enabled population; A+B only for scoring, all allowed training items.',
        'geometry':'No learned alignment. S tau=0, F tau=1, Concat both tau=1 with direct concatenation; Mixed uses fixed audit-beta in geometry diagnostics, inner-selected beta in prediction and AD. Squared Euclidean distances divided by positive training median. All PCA and scaling train-fold-local.',
        'global':'Spearman over unique held-out test pairs, biased empirical distance correlation on Euclidean distances, centered RBF kernel alignment gamma=1; fold means within each seed. Permutation null shuffles F test identities within each fold; descriptive null, not a p-value or independent test.',
        'local':'Held-out A+B query to training Item neighbours only; overlap=intersection/k, random expected overlap=k/n_train; Jaccard=intersection/union. Random property gap is expectation over all training neighbours. Shared/exclusive gap is edge-weighted, counts reported. Ties broken by fixed Item order.',
        'cliff':'Absolute log10 gap >= cliff-gap for nearest neighbour. Other rejects means original neighbour not in other modality top cliff-k; resolves means alternative nearest gap below threshold (retrospective, not a deployable rule). Last three rates conditional on cliffs; repeated query appearances not independent.',
        'AD':'Test nearest-distance percentile relative to leave-own-union-group-out nearest distances among training Items; percentile bins use fixed thresholds. Error correlations and label-gap diagnostics use held-out labels only after predictions; no test filtering. Mixed uses nested selected metric.',
        'learning':'Nested whole-group subsets of the SAME outer training groups, all outer test items fixed; min inner-folds+1 or 4 groups, ceil requested fraction. Independent nested tuning for each replicate/size. Seed statistics average replicate OOF scores, not ensemble predictions. 100% predictions exactly equal baseline. Actual mean groups/items recorded.',
        'limitations':'Descriptive geometry/label associations, not causal or proof of synergy. Pairwise distances and repeated seeds are dependent; no significance inferred. No data ceiling claim. D4 candidates not independently chemically verified. Compact output omits full predictions/matrices; top cliff cases only.'})
    # Optional historical cross-check; never uses prior scores to select a model.
    ref=root/'4_latent_4b_outputs/4_latent_4b_co2_paper_benchmark_reassessment.json'
    r['reference_4b_check']={'status':'not_available_or_self_test'}
    if not a.self_test and ref.is_file():
        old=json.loads(ref.read_text(encoding='utf-8-sig'));oldseeds=old['config']['seeds']
        hashes={s:v['partition_hash'] for s,v in zip(oldseeds,old['checks']['structure_group/item'])}
        match={str(v['seed']):hashes[v['seed']]==v['partition_hash'] for v in r['checks'] if v['seed'] in hashes}
        r['reference_4b_check']={'status':'matched' if match and all(match.values()) else ('different_partition' if match else 'no_common_seeds'),'seed_hash_matches':match,'reference_path':str(ref)}
        if match and not all(match.values()):print('[warning] Stage 4b partition hash mismatch; compare within this run, not directly across stages.',flush=True)
    out.mkdir(parents=True,exist_ok=True);stem=f'4_latent_5_{a.target.lower()}_local_geometry_alignment_audit';j=out/(stem+'.json');p=out/(stem+'.png')
    plot(r,a,p);j.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)\n{p}',flush=True)

if __name__=='__main__':main()
