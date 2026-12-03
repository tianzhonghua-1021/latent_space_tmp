#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""17c: heavy-atom Vietoris-Rips topology from 17a cache. Uses 17b/16a helpers.
Strict: converged conformers only. Relaxed: finite nonconverged conformers
only when no converged conformer exists. All 129 Items retained.
"""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
NAME='4_latent_17c_multiscale_topology'
BASE='Historical FTIR ensemble'; OLD='17b/Historical+geometry'
RADII=(2.,2.5,3.,3.5,4.)
METRICS=('edge_density','triangles_per_atom','beta0_per_atom','beta1_per_atom','nonlocal_contact_fraction','interrepeat_contact_fraction','interrepeat_triangle_fraction')
NAMES=[f'r{r:.1f}A_{m}_{s}' for r in RADII for m in METRICS for s in ('mean','sd')]
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
def module(p,name):
    sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m

def topology(x,gd,rep,r):
    # VR 2-skeleton; exact H0/H1 over GF(2), not graph cycle rank alone.
    n=len(x);A=cdist(x,x)<=r;np.fill_diagonal(A,False);i,j=np.triu_indices(n,1);e=A[i,j];adj=[set(np.flatnonzero(row)) for row in A];parent=list(range(n))
    def find(v):
        while parent[v]!=v:parent[v]=parent[parent[v]];v=parent[v]
        return v
    ei={}
    for k,(u,v) in enumerate(zip(i[e],j[e])):
        u,v=int(u),int(v);ei[u,v]=k;parent[find(u)]=find(v)
    b0=len({find(v) for v in range(n)});piv={};tri=0;cross=0
    for u,v in ei:
        for w in adj[u]&adj[v]:
            if w<=v:continue
            tri+=1;cross+=int(not(rep[u]==rep[v]==rep[w]));bits=(1<<ei[u,v])^(1<<ei[u,w])^(1<<ei[v,w])
            while bits:
                k=bits.bit_length()-1
                if k in piv:bits^=piv[k]
                else:piv[k]=bits;break
    b1=len(ei)-n+b0-len(piv);assert b1>=0
    nl=gd[i,j]>=3;ir=(rep[i]!=rep[j])&(gd[i,j]>1)
    return [e.mean() if len(e) else 0.,tri/n,b0/n,b1/n,e[nl].mean() if nl.any() else np.nan,e[ir].mean() if ir.any() else np.nan,(cross/tri if tri else 0.) if len(set(rep))>1 else np.nan]

def one(b,r,relaxed,min_conf):
    if not r.get('finite',0) or 'coordinates' not in r:return None,0,False
    c=r['conformers'];ix=[i for i,v in enumerate(c) if v['converged'] and np.isfinite(v['energy_kcal_mol'])];fallback=False
    if not ix and relaxed:ix=[i for i,v in enumerate(c) if np.isfinite(v['energy_kcal_mol'])];fallback=bool(ix)
    if len(ix)<min_conf:return None,0,False
    x=b.decode(r);z=np.array(r['atoms']['atomic_number']);h=np.flatnonzero(z>1)
    if not len(h):return None,0,False
    rep=np.asarray(r['atoms']['repeat_index'])[h];g=np.zeros((len(z),len(z)),dtype=np.int8)
    for bond in r['bonds']:u,v=bond[:2];g[u,v]=g[v,u]=1
    gd=shortest_path(g,directed=False,unweighted=True)[np.ix_(h,h)]
    values=np.array([np.concatenate([topology(x[t,h],gd,rep,rad) for rad in RADII]) for t in ix]);f=[]
    for col in values.T:
        col=col[np.isfinite(col)];f.extend([col.mean() if len(col) else np.nan,col.std(ddof=1) if len(col)>=3 else np.nan])
    return np.array(f),len(ix),fallback

def extract(b,j,ids,a):
    lookup={str(p['Item']):p['structure_id'] for p in j['polymers']};assert set(lookup)==set(ids) and len(lookup)==len(j['polymers'])
    D={};C={};counts={};strict=[];relax=[];flags={}
    for n in a.lengths:
        tag=f'N{n}';cache={};extra={}
        for sid,s in j['structures'].items():
            r=s['lengths'][str(n)];v=one(b,r,False,a.min_conformers);cache[sid]=v;extra[sid]=v if r.get('converged',0)>0 else one(b,r,True,a.min_conformers)
        for t,src in [(tag,cache),(tag+'-relaxed',extra)]:
            rows=[src[lookup[g]] if lookup[g] else (None,0,False) for g in ids];M=np.stack([v if v is not None else np.full(len(NAMES),np.nan) for v,_,_ in rows]);D[t]=M
            cnt=np.array([k for _,k,_ in rows]);fb=np.array([f for _,_,f in rows]);counts[t]=cnt;flags[t]=fb;ok=np.isfinite(M).any(1)
            C[t]={'Items':int(ok.sum()),'unique_structures':len({lookup[g] for g in ids[ok]}),'at_least_three':int((cnt>=3).sum()),'nonconverged_fallback_Items':int(fb.sum()),'used_items':ids[ok].tolist()}
        strict.append(tag);relax.append(tag+'-relaxed');print('[17c]',tag,C[tag]['Items'],C[tag+'-relaxed']['Items'],flush=True)
    for t,ks in [('Multi',strict),('Multi-relaxed',relax)]:
        D[t]=np.concatenate([D[k] for k in ks],axis=1);ok=np.isfinite(D[t]).any(1);C[t]={'Items':int(ok.sum()),'complete_all_lengths':int(np.logical_and.reduce([np.isfinite(D[k]).any(1) for k in ks]).sum()),'nonconverged_fallback_Items':int(np.logical_or.reduce([flags[k] for k in ks]).sum()),'used_items':ids[ok].tolist()}
    return {k:D[k] for k in strict+['Multi','Multi-relaxed']},C,counts

def run(b,ref,d,D,a):
    ids,y=d['ids'],d['y'];P={};records=[];mf={(int(r['seed']),int(r['fold'])):r['test_items'] for r in d['manifest']['outer_folds']} if d['manifest'] else None
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(len(y),int)
        for f,(tr,te) in enumerate(ref.folds(d,seed,a.outer_folds)):
            print(f'[17c] seed {seed} fold {f+1}/{a.outer_folds}',flush=True);assert not np.intersect1d(tr,te).size;seen[te]+=1
            if mf is not None and sorted(map(str,mf.get((seed,f),[])))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            loss={};inner_seed=seed*101+17*f+71
            for k,(it,iv) in enumerate(ref.folds(d,inner_seed,a.inner_folds,tr)):
                q=b.evaluate(ref,d,D,a,it,iv,inner_seed+1093*k)
                for name,v in q.items():
                    if not name.endswith('/mask-only'):loss[name]=loss.get(name,0.)+np.sum((y[iv]-v)**2)
            direct=min((k for k in loss if '+' not in k),key=loss.get);strict=min((k for k in loss if '+' in k and not k.endswith('-relaxed')),key=loss.get);relaxed=min((k for k in loss if k.endswith('+Multi-relaxed')),key=loss.get)
            q=b.evaluate(ref,d,D,a,tr,te,seed+1001*f,True)
            q.update({'Nested/direct':q[direct],'Nested/topology':q[strict],'Nested/matched-direct':q[strict.split('+')[0]],'Nested/mask-only':q[strict+'/mask-only'],'Nested/relaxed':q[relaxed],'Nested/relaxed-mask-only':q[relaxed+'/mask-only'],'Nested/relaxed-matched-direct':q[relaxed.split('+')[0]],'Historical+topology':.5*q[BASE]+.5*q[strict],'Historical+relaxed':.5*q[BASE]+.5*q[relaxed]})
            for key,v in q.items():P.setdefault(key,np.full((len(a.seeds),len(y)),np.nan))[si,te]=v
            records.append({'seed':seed,'fold':f,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'selected_direct':direct,'selected_topology':strict,'selected_relaxed':relaxed,'inner_SSE':loss,'metrics':{k:ref.metrics(y[te],v) for k,v in q.items()}})
        assert np.all(seen==1) and all(np.isfinite(v[si]).all() for v in P.values())
    return P,records

def prior(ref,d,a,P,R,path):
    old=json.loads(path.read_text(encoding='utf-8-sig'))
    if old['target']!=a.target or old['cohort']['Item']!=d['ids'].tolist() or not np.allclose(old['cohort']['actual_log10'],d['y'],atol=1e-7):raise ValueError('17b cohort/label mismatch')
    if old['source']['manifest_sha256']!=d['source']['manifest_sha256']:raise ValueError('17b manifest mismatch')
    folds={(r['seed'],r['fold']):r for r in old['outer_folds']}
    for r in R:
        prev=folds[r['seed'],r['fold']]
        for k in ('train_items','test_items'):
            if set(prev[k])!=set(r[k]):raise ValueError('17b fold mismatch')
    order=[old['parameters']['seeds'].index(s) for s in a.seeds];q=old['OOF_predictions'];hist=np.asarray(q[BASE],float)[order];delta=np.max(np.abs(hist-P[BASE]))
    if delta>2e-5:raise ValueError(f'17b historical predictions mismatch {delta}; use same parameters/environment')
    P[OLD]=np.asarray(q['Historical+geometry'],float)[order];P['17b/Nested-geometry']=np.asarray(q['Nested/geometry'],float)[order]
    P['Historical+geometry+topology']=.5*P[OLD]+.5*P['Historical+topology']
    return {'path':str(path),'sha256':ref.hashfile(path),'max_abs_historical_prediction_difference':float(delta)}

def summary(b,ref,d,P,a):
    y=d['y'];S={};hist=P[BASE]
    def r2(p):return float(np.mean([ref.metrics(y,v)['R2'] for v in p]))
    for k,p in P.items():
        out={'mean_R2':r2(p),'per_seed':[ref.metrics(y,v) for v in p],'delta_R2_vs_historical':r2(p)-r2(hist),'CI95_vs_historical':b.boot(y,hist,p,a.bootstrap)}
        if OLD in P:out.update(delta_R2_vs_17b=r2(p)-r2(P[OLD]),CI95_vs_17b=b.boot(y,P[OLD],p,a.bootstrap))
        match=k.split('+')[0] if '+' in k and k.split('+')[0] in P else None
        if k=='Nested/topology':match='Nested/matched-direct'
        if k=='Nested/relaxed':match='Nested/relaxed-matched-direct'
        if match:out['matched_direct']={'reference':match,'delta_R2':r2(p)-r2(P[match]),'CI95':b.boot(y,P[match],p,a.bootstrap)}
        S[k]=out
    return S

def plot(d,D,C,P,S,path):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9});fig,ax=plt.subplots(3,3,figsize=(10.5,10.5),layout='constrained');ax=ax.ravel();y=d['y'];tags=[k for k in D if k.startswith('N')];x=np.arange(len(tags));r=lambda k:S[k]['mean_R2'];hist=r(BASE)
    for aa,field,title in [(ax[0],'Items','a | Descriptor coverage'),(ax[1],'at_least_three','b | Ensemble coverage (>=3)')]:
        aa.bar(x-.18,[C[t][field] for t in tags],.36,color=COL[1],label='Converged');aa.bar(x+.18,[C[t+'-relaxed'][field] for t in tags],.36,color=COL[2],label='Finite fallback');aa.axhline(len(y),ls='--',color='gray');aa.set(xticks=x,xticklabels=tags,ylabel='Polymer Items',title=title);aa.legend(fontsize=7,frameon=False)
    keys=[BASE,'Nested/direct','Nested/topology','Nested/relaxed','Historical+topology','Historical+relaxed'];labels=['Hist.','Direct','Topo','Relaxed','Hist.+T','Hist.+R']
    if OLD in S:keys+=[OLD,'Historical+geometry+topology'];labels+=['17b','Hist.+G+T']
    ax[2].bar(range(len(keys)),[r(k) for k in keys],color=[COL[i%5] for i in range(len(keys))]);ax[2].set(xticks=range(len(keys)),xticklabels=labels,ylabel='Mean seed OOF R²',title='c | Nested prediction');ax[2].tick_params(axis='x',rotation=45,labelsize=7)
    tags=list(D);x=np.arange(len(tags));best=[max([k for k in S if k.endswith('+'+t) and k.split('+')[0] in S],key=r) for t in tags]
    ax[3].bar(x-.18,[r(k.split('+')[0]) for k in best],.36,color=COL[0],label='Matched direct');ax[3].bar(x+.18,[r(k) for k in best],.36,color=COL[1],label='Best topology');ax[3].axhline(hist,ls='--',color='gray');ax[3].set(xticks=x,xticklabels=tags,ylabel='Mean seed OOF R²',title='d | Length comparison (post hoc)');ax[3].tick_params(axis='x',rotation=30,labelsize=7);ax[3].legend(fontsize=7,frameon=False)
    comp=OLD if OLD in P else BASE;ks=['Historical+topology','Historical+relaxed']+(['Historical+geometry+topology'] if OLD in P else []);ls=['Hist.+Topo','Hist.+Relaxed','Hist.+Geo+Topo'][:len(ks)]
    for i,k in enumerate(ks):
        v=S[k];delta=v['delta_R2_vs_17b' if comp==OLD else 'delta_R2_vs_historical'];ci=v['CI95_vs_17b' if comp==OLD else 'CI95_vs_historical'];ax[4].plot(ci,[i,i],color=COL[1]);ax[4].scatter(delta,i,color=COL[1],s=18)
    ax[4].axvline(0,ls='--',color='gray');ax[4].set(yticks=range(len(ks)),yticklabels=ls,xlabel='ΔR² vs '+('17b' if comp==OLD else 'historical'),title='e | Paired polymer bootstrap')
    for k,c,label in [(comp,COL[4],'17b' if comp==OLD else 'Historical'),('Historical+topology',COL[1],'Hist.+Topo')]:ax[5].scatter(y,P[k].mean(0),s=10,alpha=.65,color=c,label=label)
    lo=min(y.min(),P['Historical+topology'].min());hi=max(y.max(),P['Historical+topology'].max());ax[5].plot([lo,hi],[lo,hi],ls='--',color='gray');ax[5].set(xlabel='Measured log10 P',ylabel='Mean OOF prediction',title='f | Unseen-Item predictions');ax[5].legend(fontsize=7,frameon=False)
    gain=np.sort(np.mean((y-P[comp])**2-(y-P['Historical+topology'])**2,axis=0));ax[6].bar(np.arange(len(gain)),gain,color=np.where(gain>=0,COL[1],COL[2]),width=1);ax[6].set(xlabel='Polymers sorted by gain',ylabel='Δ squared error',title='g | Per-polymer gain')
    low=y<d.get('low_threshold',-2.);ks=[comp,'Historical+topology','Historical+relaxed']
    for i,k in enumerate(ks):ax[7].bar(np.arange(2)+(i-1)*.23,[np.mean((P[k][:,m]-y[m])**2) if m.any() else 0 for m in [low,~low]],.23,color=[COL[4],COL[1],COL[2]][i],label=['Reference','Hist.+Topo','Hist.+Relaxed'][i])
    ax[7].set(xticks=[0,1],xticklabels=['Low P','Other'],ylabel='Mean OOF MSE',title='h | Low-permeability robustness');ax[7].legend(fontsize=7,frameon=False)
    ax[8].bar(x-.18,[r(k) for k in best],.36,color=COL[1],label='Topology');ax[8].bar(x+.18,[r(k+'/mask-only') for k in best],.36,color=COL[3],label='Missingness only');ax[8].axhline(hist,ls='--',color='gray');ax[8].set(xticks=x,xticklabels=tags,ylabel='Mean seed OOF R²',title='i | Missingness control');ax[8].tick_params(axis='x',rotation=30,labelsize=7);ax[8].legend(fontsize=7,frameon=False)
    for aa in ax:aa.set_box_aspect(1);aa.grid(axis='y',alpha=.13);aa.set_axisbelow(True)
    fig.suptitle(f'4_latent_17c | Multiscale topology — CO2\n{len(y)} polymer Items · repeated nested grouped validation',fontsize=14,fontweight='bold');fig.savefig(path,dpi=600);plt.close(fig)

def main():
    root=Path(__file__).resolve().parent;b=module(root/'4_latent_17b_chain_geometry_flexibility.py','stage17c_17b')
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--reference-17b');p.add_argument('--extract-only',action='store_true');extra,remaining=p.parse_known_args();sys.argv=[sys.argv[0]]+remaining;a=b.parse()
    if a.encoder_mode!='off' or a.embedding_npz or a.polymer_embeddings:raise ValueError('Use encoder-mode off for matched 17b benchmark')
    ref=module(Path(a.reference_16a or root/'4_latent_16a_pairwise_difference_regression.py'),'stage17c_16a')
    jp=Path(a.reference_17a or root/'4_latent_17a_outputs'/f'{b.STEM}.json');j=json.loads(jp.read_text(encoding='utf-8-sig'));ids=np.array(j['cohort']['Item']);assert j['target']==a.target
    with threadpool_limits(limits=a.threads):D,C,counts=extract(b,j,ids,a)
    if extra.extract_only:return
    with threadpool_limits(limits=a.threads):
        d=ref.load(a,root);d['low_threshold']=a.low_threshold
        if a.self_test:
            # Test model machinery on synthetic labels, not scientific performance.
            ix=np.arange(len(d['ids']));D={k:v[ix].copy() for k,v in D.items()};counts={k:v[ix].copy() for k,v in counts.items()}
            for t in C:
                if t in counts:C[t]['Items']=int((counts[t]>0).sum());C[t]['at_least_three']=int((counts[t]>=3).sum())
        else:
            if not np.array_equal(ids,d['ids']) or j['source']['dataset_sha256']!=d['source']['Dataset_sha256'] or j['source']['n_spectra_reference']!=len(d['X']):raise ValueError('17a cohort/source mismatch')
        P,R=run(b,ref,d,D,a);check=None
        if not a.self_test:check=prior(ref,d,a,P,R,Path(extra.reference_17b or root/'4_latent_17b_outputs'/'4_latent_17b_chain_geometry_flexibility.json'))
        S=summary(b,ref,d,P,a)
    out=Path(a.out_dir or root/('17c_synthetic_outputs' if a.self_test else '4_latent_17c_outputs'));out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png'
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_17a':{'path':str(jp),'sha256':ref.hashfile(jp)},'reference_17b':check,'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_polymers':len(d['ids']),'n_spectra':len(d['X'])},'coverage':C,'descriptor_names_per_length':NAMES,'descriptor_values':D,'used_conformer_counts':counts,'summary':S,'outer_folds':R,'OOF_predictions':P,'caveats':['All primary scores use all Items; fold-local median fill + missing flags; missing topology queries revert to matched direct model.','Strict uses converged only. Relaxed uses finite nonconverged only when zero converged; quality not assured, separate sensitivity arm. SD requires >=3 conformers.','Heavy-atom VR 2-skeleton, exact beta0 and beta1 over GF(2); not a replication of Mol-TDL network. No real film packing/free volume.','Identical SMILES can occur in different Item folds; comparison preserves historical folds, not strict chemical scaffold holdout.','17b comparison uses stored OOF predictions after fold/source verification; fixed blend is exploratory and does not tune on test labels. Post-hoc best length is descriptive.','Bootstrap resamples Items with paired repeated-seed predictions, does not include retraining uncertainty.']}
    raw=json.dumps(b.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();plot(d,D,C,P,S,png)
    if len(raw)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined output exceeds 10 MB')
    (out/f'{NAME}.json').write_bytes(raw);print('[17c]',{k:round(v['mean_R2'],4) for k,v in S.items() if k in (BASE,OLD,'Nested/topology','Nested/relaxed','Historical+topology','Historical+relaxed','Historical+geometry+topology')},flush=True);print('[17c] outputs',out,flush=True)
if __name__=='__main__':main()
