#!/usr/bin/env python3
"""17e: matched recovery benchmark. Requires existing 16a, 17b, 17c scripts.
No conformer optimization. All 129 Items retained; nested selection only.
Numerical stability revision: fold-local descriptor filtering and scaling guard.
Original 16a/17b/17c scripts and baseline preprocessing are unchanged.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
NAME='4_latent_17e_recovered_chain_benchmark'
BASE='Historical FTIR ensemble'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
STABILITY_VERSION='17e-scale-fix-v1'
# These fixed tolerances apply ONLY to the added geometry/topology blocks.
# Fit every statistic on training rows (inner or outer) independently.
SCALE_RTOL=1e-8
Z_LIMIT=50.0

def stable_feature_block(ref,A,B,audit=None):
    A=np.asarray(A,dtype=np.float64);B=np.asarray(B,dtype=np.float64)
    observed=np.isfinite(A).any(axis=0)
    if not observed.any():
        if audit is not None:
            audit.append(dict(input_columns=int(A.shape[1]),all_missing=int(A.shape[1]),near_constant=0,retained=0,train_z_guard=0,test_z_guard=0,max_abs_test_z_before_guard=0.0))
        return (np.empty((len(A),0)),np.empty((len(B),0)),np.empty((len(A),0)),np.empty((len(B),0)))
    A=A[:,observed];B=B[:,observed]
    # Keep the original missingness indicators, including for dropped numeric columns.
    ma=(~np.isfinite(A)).astype(float);mb=(~np.isfinite(B)).astype(float)
    med=np.nanmedian(np.where(np.isfinite(A),A,np.nan),axis=0)
    A=np.where(np.isfinite(A),A,med);B=np.where(np.isfinite(B),B,med)
    mu=A.mean(axis=0);sd=A.std(axis=0)
    # Explicitly reject roundoff-level variation (e.g. beta1 SD ~1e-18).
    floor=SCALE_RTOL*np.maximum(1.0,np.max(np.abs(A),axis=0))
    keep=np.isfinite(sd)&(sd>floor)
    U=(A[:,keep]-mu[keep])/sd[keep];V=(B[:,keep]-mu[keep])/sd[keep]
    if not np.isfinite(U).all() or not np.isfinite(V).all():
        raise FloatingPointError('Non-finite standardized descriptor; inspect input cache')
    if audit is not None:
        audit.append(dict(input_columns=int(len(observed)),all_missing=int((~observed).sum()),near_constant=int((~keep).sum()),retained=int(keep.sum()),dropped_numeric_indices=np.flatnonzero(observed)[~keep].tolist(),train_z_guard=int((np.abs(U)>Z_LIMIT).sum()),test_z_guard=int((np.abs(V)>Z_LIMIT).sum()),max_abs_test_z_before_guard=float(np.max(np.abs(V))) if V.size else 0.0))
    # A secondary, symmetric feature guard prevents extreme extrapolation.
    # Not target clipping: never modify a predicted or measured permeability.
    return np.clip(U,-Z_LIMIT,Z_LIMIT),np.clip(V,-Z_LIMIT,Z_LIMIT),ma,mb

def check_predictions(q,y,ids,context):
    # Fail loudly if any remaining model is numerically pathological, before
    # selection, metric computation or plotting. No samples or seeds discarded.
    limit=100.0*max(1.0,float(np.max(np.abs(y))))
    for name,p in q.items():
        p=np.asarray(p,float);bad=(~np.isfinite(p))|(np.abs(p)>limit)
        if bad.any():
            i=int(np.flatnonzero(bad)[0]);raise FloatingPointError(f'{context}: {name}, Item {ids[i]}, prediction={p[i]}, numerical safety limit={limit}; no prediction clipped')

def module(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def default(root,stage,stem):return root/f'4_latent_{stage}_outputs'/f'4_latent_{stage}_{stem}.json'
def extract(b,c,j,a):
    ids=np.array(j['cohort']['Item'],str);G,C,counts=b.descriptors(j,ids,a);T,CT,_=c.extract(b,j,ids,a)
    T={k:v for k,v in T.items() if not k.endswith('-relaxed')}
    D={**{'G-'+k:v for k,v in G.items()},**{'T-'+k:v for k,v in T.items()}}
    D['GT-Multi']=np.c_[G['Multi'],T['Multi']]
    return ids,D,C,{k:CT[k] for k in T},counts

def validate(ref,d,a,j,ob,oc,pb):
    for o in (ob,oc):
        if o['target']!=a.target or o['cohort']['Item']!=d['ids'].tolist() or not np.allclose(o['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('Prior cohort/labels mismatch')
        for k in ('manifest_sha256','Dataset_sha256','graphs_sha256'):
            if o['source'][k]!=d['source'][k]:raise ValueError('Prior source mismatch: '+k)
        for k in ('seeds','outer_folds','inner_folds','ftir_dim','polymer_dim','iterations','depth','learning_rate','l2','ridge_alpha','preprocess','encoder_mode','lengths','min_conformers','models'):
            if o['parameters'][k]!=getattr(a,k):raise ValueError('Use historical parameters: '+k)
        if o['reference_17a']['sha256']!=j['reference_17a']['sha256']:raise ValueError('Different original 17a cache')
    if oc['reference_17b']['sha256']!=ref.hashfile(pb):raise ValueError('17c referenced different 17b')
    if j['cohort']['Item']!=d['ids'].tolist() or j['source']['dataset_sha256']!=d['source']['Dataset_sha256'] or j['source']['n_spectra_reference']!=len(d['X']):raise ValueError('17d source mismatch')
    return [{(r['seed'],r['fold']):r for r in o['outer_folds']} for o in (ob,oc)]

def run(b,ref,d,D,a,old=None):
    ids,y=d['ids'],d['y'];P={};records=[];audit=[]
    # Replace only this process's imported 17b descriptor scaler. No edits to 17b.
    def evaluate(tr,te,seed,context,with_history=False):
        entries=[]
        b.feature_block=lambda ref_,A,B:stable_feature_block(ref_,A,B,entries)
        q=b.evaluate(ref,d,D,a,tr,te,seed,with_history)
        # 17b.evaluate iterates views then descriptor blocks in insertion order.
        views=list(dict.fromkeys(k.split('/')[0] for k in q if '+' not in k and '/' in k))
        expected=[(v,tag) for v in views for tag in D]
        if len(entries)!=len(expected):raise RuntimeError('Descriptor audit order mismatch')
        for (v,tag),entry in zip(expected,entries):audit.append(dict(context=context,view=v,descriptor=tag,**entry))
        check_predictions(q,y[tr],ids[te],context)
        return q
    mf={(int(r['seed']),int(r['fold'])):r['test_items'] for r in d['manifest']['outer_folds']} if d['manifest'] else None
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(len(y),int)
        for f,(tr,te) in enumerate(ref.folds(d,seed,a.outer_folds)):
            print(f'[17e] seed {seed} | fold {f+1}/{a.outer_folds}',flush=True);seen[te]+=1;assert not np.intersect1d(tr,te).size
            if mf is not None and sorted(map(str,mf[(seed,f)]))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            if old:
                for rr in old:
                    for k,ix in [('train_items',tr),('test_items',te)]:
                        if set(rr[(seed,f)][k])!=set(ids[ix]):raise ValueError('Prior fold mismatch')
            ins=seed*101+17*f+71;loss={}
            for k,(it,iv) in enumerate(ref.folds(d,ins,a.inner_folds,tr)):
                q=evaluate(it,iv,ins+1093*k,f'{seed}/{f}/inner{k}')
                for name,v in q.items():
                    if not name.endswith('/mask-only'):loss[name]=loss.get(name,0.)+float(np.sum((y[iv]-v)**2))
            direct=min((k for k in loss if '+' not in k),key=loss.get)
            chosen={t:min((k for k in loss if '+'+t+'-' in k),key=loss.get) for t in ('G','T','GT')}
            q=evaluate(tr,te,seed+1001*f,f'{seed}/{f}/outer',True);h=q[BASE];q['Nested/direct']=q[direct];q['Hist+direct']=.5*(h+q[direct]);fixed={}
            for t,k in chosen.items():
                q['Nested/'+t]=q[k];q['Hist+'+t]=.5*(h+q[k]);q['Hist+matched-'+t]=.5*(h+q[k.split('+')[0]]);q['Hist+mask-'+t]=.5*(h+q[k+'/mask-only'])
            q['Hist+G+T']=.5*(q['Hist+G']+q['Hist+T']) # same weights as 17c
            if old:
                for t,rr,field in [('G',old[0],'selected_geometry'),('T',old[1],'selected_topology')]:
                    base,tag=rr[(seed,f)][field].split('+');k=base+'+'+t+'-'+tag;fixed[t]=k;q['Hist+fixed-'+t]=.5*(h+q[k])
                q['Hist+fixed-G+T']=.5*(q['Hist+fixed-G']+q['Hist+fixed-T'])
            for k,v in q.items():P.setdefault(k,np.full((len(a.seeds),len(y)),np.nan))[si,te]=v
            records.append(dict(seed=seed,fold=f,train_items=ids[tr].tolist(),test_items=ids[te].tolist(),selected_direct=direct,selected=chosen,fixed=fixed,inner_SSE=loss))
        assert np.all(seen==1) and all(np.isfinite(v[si]).all() for v in P.values())
        print('[17e]',seed,{k:round(ref.metrics(y,P[k][si])['R2'],4) for k in (BASE,'Hist+G','Hist+T','Hist+GT','Hist+G+T')},flush=True)
    return P,records,audit

def attach(P,ob,oc):
    for name,o,k in [('17b',ob,'Historical+geometry'),('17c',oc,'Historical+geometry+topology'),('17c/topology',oc,'Historical+topology')]:
        v=np.asarray(o['OOF_predictions'][BASE],float)
        if v.shape!=P[BASE].shape or np.max(np.abs(v-P[BASE]))>2e-5:raise ValueError('Historical OOF mismatch; use original environment')
        P[name]=np.asarray(o['OOF_predictions'][k],float)

def summarize(b,ref,y,P,a):
    def r(p):return float(np.mean([ref.metrics(y,v)['R2'] for v in p]))
    S={};comp={}
    for k,p in P.items():
        S[k]={'mean_R2':r(p),'per_seed':[ref.metrics(y,v) for v in p]}
        if k.startswith('Hist+') or k in (BASE,'17b','17c','17c/topology'):
            for old in (BASE,'17b','17c'):
                if old in P:S[k]['vs_'+old]={'delta_R2':r(p)-r(P[old]),'CI95':b.boot(y,P[old],p,a.bootstrap)}
    pairs=[('Hist+'+t,'Hist+'+m+'-'+t) for t in ('G','T','GT') for m in ('matched','mask')]+[('Hist+fixed-G','17b'),('Hist+fixed-T','17c/topology'),('Hist+fixed-G+T','17c')]
    for k,o in pairs:
        if k in P and o in P:comp[k+' vs '+o]={'delta_R2':r(P[k])-r(P[o]),'CI95':b.boot(y,P[o],P[k],a.bootstrap)}
    return S,comp

def plot(b,d,C,prev,P,S,a,path):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9});fig,ax=plt.subplots(3,3,figsize=(10.5,10.5),layout='constrained');ax=ax.ravel();y=d['y'];tags=['N1','N3','N5'];x=np.arange(3);r=lambda k:S[k]['mean_R2']
    for aa,field,title in [(ax[0],'Items','a | Recovered coverage'),(ax[1],'at_least_three','b | Ensemble coverage (>=3)')]:
        if prev:aa.bar(x-.18,[prev[t][field] for t in tags],.36,color=COL[0],label='17a')
        aa.bar(x+.18,[C[t][field] for t in tags],.36,color=COL[1],label='17d');aa.axhline(len(y),ls='--',color='gray');aa.set(xticks=x,xticklabels=tags,ylabel='Items',title=title);aa.legend(frameon=False,fontsize=7)
    ks=[k for k in [BASE,'17b','17c','Hist+direct','Hist+G','Hist+T','Hist+GT','Hist+G+T'] if k in P];labels={BASE:'Hist.','Hist+direct':'H+D','Hist+G':'H+G','Hist+T':'H+T','Hist+GT':'H+GT','Hist+G+T':'H+G+T'}
    ax[2].bar(range(len(ks)),[r(k) for k in ks],color=[COL[4] if k in (BASE,'17b','17c') else COL[1] for k in ks]);ax[2].axhline(.5,ls='--',color='gray');ax[2].set(xticks=range(len(ks)),xticklabels=[labels.get(k,k) for k in ks],ylabel='Mean seed OOF R²',title='c | Nested prediction');ax[2].tick_params(axis='x',rotation=45,labelsize=7)
    for i,t in enumerate(('G','T')):
        v=[max(r(k) for k in S if k.endswith('+'+t+'-'+tag)) for tag in tags+['Multi']];ax[3].bar(np.arange(4)+(i-.5)*.36,v,.36,color=COL[i],label=t)
    ax[3].set(xticks=np.arange(4),xticklabels=tags+['Multi'],ylabel='Mean seed OOF R²',title='d | Length comparison (post hoc)');ax[3].legend(frameon=False,fontsize=7)
    base='17b' if '17b' in P else BASE;ks=['Hist+G','Hist+T','Hist+GT','Hist+G+T']+(['Hist+fixed-G'] if 'Hist+fixed-G' in P else [])
    for i,k in enumerate(ks):
        ci=b.boot(y,P[base],P[k],a.bootstrap);delta=r(k)-r(base)
        if ci:ax[4].plot(ci,[i,i],color=COL[1]);ax[4].scatter(delta,i,color=COL[1],s=16)
    ax[4].axvline(0,ls='--',color='gray');ax[4].set(yticks=range(len(ks)),yticklabels=[labels.get(k,k) for k in ks],xlabel='ΔR² vs reference',title='e | Paired polymer bootstrap');ax[4].tick_params(axis='y',labelsize=7)
    for k,color in [(base,COL[4]),('Hist+G',COL[1])]:ax[5].scatter(y,P[k].mean(0),s=10,alpha=.65,color=color,label=k)
    lo=min(y.min(),P['Hist+G'].min());hi=max(y.max(),P['Hist+G'].max());ax[5].plot([lo,hi],[lo,hi],ls='--',color='gray');ax[5].set(xlabel='Measured log10 P',ylabel='Mean OOF prediction',title='f | Geometry predictions');ax[5].legend(frameon=False,fontsize=7)
    gain=np.sort(np.mean((y-P[base])**2-(y-P['Hist+G'])**2,axis=0));ax[6].bar(np.arange(len(y)),gain,width=1,color=np.where(gain>=0,COL[1],COL[2]));ax[6].set(xlabel='Items sorted by gain',ylabel='Δ squared error',title='g | Recovery gain')
    low=y<a.low_threshold
    for i,k in enumerate([base,'Hist+G','Hist+G+T']):ax[7].bar(np.arange(2)+(i-1)*.23,[np.mean((P[k][:,m]-y[m])**2) if m.any() else np.nan for m in (low,~low)],.23,color=[COL[4],COL[1],COL[2]][i],label=k)
    ax[7].set(xticks=[0,1],xticklabels=['Low P','Other'],ylabel='Mean OOF MSE',title='h | Low-permeability robustness');ax[7].legend(frameon=False,fontsize=7)
    if 'Hist+fixed-G' in P:orig=['17b','17c/topology','17c'];new=['Hist+fixed-G','Hist+fixed-T','Hist+fixed-G+T'];labs=['G','T','G+T'];leg=['17a','17d']
    else:orig=['Hist+matched-G','Hist+matched-T','Hist+matched-GT'];new=['Hist+G','Hist+T','Hist+GT'];labs=['G','T','GT'];leg=['Matched','Augmented']
    ax[8].bar(x-.18,[r(k) for k in orig],.36,color=COL[0],label=leg[0]);ax[8].bar(x+.18,[r(k) for k in new],.36,color=COL[1],label=leg[1]);ax[8].set(xticks=x,xticklabels=labs,ylabel='Mean seed OOF R²',title='i | Fixed configuration control');ax[8].legend(frameon=False,fontsize=7)
    for aa in ax:aa.set_box_aspect(1);aa.grid(axis='y',alpha=.13);aa.set_axisbelow(True)
    fig.suptitle(f'4_latent_17e | Recovered-chain benchmark — CO2\n{len(y)} polymer Items · repeated nested grouped validation',fontsize=14,fontweight='bold');fig.savefig(path,dpi=600);plt.close(fig)

def main():
    root=Path(__file__).resolve().parent;b=module(root/'4_latent_17b_chain_geometry_flexibility.py','stage17e_b');c=module(root/'4_latent_17c_multiscale_topology.py','stage17e_c')
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--reference-17d');p.add_argument('--reference-17b');p.add_argument('--reference-17c');p.add_argument('--extract-only',action='store_true');extra,rest=p.parse_known_args();sys.argv=[sys.argv[0]]+rest;a=b.parse()
    if a.encoder_mode!='off' or a.embedding_npz or a.polymer_embeddings or a.lengths!=[1,3,5] or a.min_conformers!=1:raise ValueError('Use matched 17b/c defaults: encoder off, N1/3/5, min-conformers 1')
    ref=module(Path(a.reference_16a or root/'4_latent_16a_pairwise_difference_regression.py'),'stage17e_ref')
    jp=Path(extra.reference_17d or default(root,'17d','conformer_recovery'));j=read(jp)
    if j['target']!=a.target or j['experiment']!='4_latent_17d_conformer_recovery':raise ValueError('Wrong 17d cache')
    with threadpool_limits(limits=a.threads):ids,D,C,T,counts=extract(b,c,j,a)
    print('[17e] coverage',{k:v['Items'] for k,v in C.items()},flush=True)
    if extra.extract_only:return
    pb=Path(extra.reference_17b or default(root,'17b','chain_geometry_flexibility'));pc=Path(extra.reference_17c or default(root,'17c','multiscale_topology'))
    with threadpool_limits(limits=a.threads):
        d=ref.load(a,root);old=None;ob=oc=None
        if a.self_test:
            n=len(d['ids']);D={k:v[:n].copy() for k,v in D.items()};counts={k:v[:n] for k,v in counts.items()};C={k:{'Items':int(np.isfinite(D['G-'+k]).any(1).sum()),'at_least_three':int((counts[k]>=3).sum()) if k in counts else 0} for k in C};T={k:{'Items':int(np.isfinite(D['T-'+k]).any(1).sum())} for k in T}
        else:ob,oc=read(pb),read(pc);old=validate(ref,d,a,j,ob,oc,pb)
        P,R,audit=run(b,ref,d,D,a,old)
        print('[17e] stability', {'blocks':len(audit),'near_constant_columns_total':sum(r['near_constant'] for r in audit),'train_guard_total':sum(r['train_z_guard'] for r in audit),'test_guard_total':sum(r['test_z_guard'] for r in audit)},flush=True)
        if old:attach(P,ob,oc)
        S,comp=summarize(b,ref,d['y'],P,a)
    out=Path(a.out_dir or root/('17e_synthetic_outputs' if a.self_test else '4_latent_17e_outputs'));out.mkdir(parents=True,exist_ok=True)
    report=dict(experiment=NAME,stability_revision=STABILITY_VERSION,numerical_audit={'relative_std_floor':SCALE_RTOL,'standardized_feature_limit':Z_LIMIT,'scope':'added geometry/topology numeric descriptors only','blocks':audit},target=a.target,parameters={**vars(a),**vars(extra)},source=d['source'],reference_17d={'path':str(jp),'sha256':ref.hashfile(jp)},references={k:{'path':str(v),'sha256':ref.hashfile(v)} for k,v in [('17b',pb),('17c',pc)]} if old else {},cohort={'Item':d['ids'],'actual_log10':d['y'],'n_polymers':len(d['ids']),'n_spectra':len(d['X'])},coverage_geometry=C,coverage_topology=T,converged_counts=counts,descriptor_names={'G':b.NAMES,'T':c.NAMES},descriptor_values=D,summary=S,paired_comparisons=comp,outer_folds=R,OOF_predictions=P,caveats=['Full cohort; fold-local median fill, near-constant numeric descriptor filtering, and standardized feature guard +/-50; original missing flags retained; direct fallback for queries with no descriptor. SD requires >=3 conformers. No prediction clipping or sample removal.','G/T use original 17b/c definitions; GT concatenates both Multi blocks.','Fixed per-fold configurations and blend weights reduce model-selection effects; revised chain scaling means comparisons with saved 17b/c include both cache and preprocessing changes. New nested models selected only on inner folds.','Old predictions verified by source hashes, folds, parameters and historical OOF. Identical SMILES may appear in different Item folds.','Isolated oligomer proxy, not real film morphology; missing stereochemistry and source SMILES errors persist. Bootstrap does not include retraining uncertainty.'])
    raw=json.dumps(b.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();png=out/f'{NAME}.png';plot(b,d,C,ob['coverage'] if old else None,P,S,a,png)
    if len(raw)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined output exceeds 10 MB')
    (out/f'{NAME}.json').write_bytes(raw);print('[17e] results',{k:round(v['mean_R2'],4) for k,v in S.items() if k==BASE or k.startswith('Hist+') or k in ('17b','17c')},flush=True);print('[17e] outputs',out,flush=True)
if __name__=='__main__':main()
