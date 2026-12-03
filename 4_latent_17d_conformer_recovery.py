#!/usr/bin/env python3
"""17d: repair 17a cached conformers; no label fitting; compatible with 17b.
Keep original 17a script next to this script. Never modify the original cache.
"""
from __future__ import annotations
import argparse, collections, copy, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='4_latent_17d_conformer_recovery'
OLD='4_latent_17a_oligomer_conformer_generation'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--reference-17a');p.add_argument('--out-dir')
    p.add_argument('--lengths',nargs='+',type=int,default=[1,3,5])
    p.add_argument('--n-conformers',type=int,default=10)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--max-iters',type=int,default=2000)
    p.add_argument('--retry-rounds',type=int,default=2);p.add_argument('--embed-attempts',type=int,default=100)
    p.add_argument('--embed-timeout',type=int,default=20);p.add_argument('--max-atoms',type=int,default=600)
    p.add_argument('--seed',type=int,default=40);p.add_argument('--coord-step',type=float,default=.01)
    p.add_argument('--limit-structures',type=int,default=0,help='Diagnostic only; requires separate out-dir')
    a=p.parse_args();a.lengths=sorted(set(a.lengths))
    if min(a.lengths+[a.n_conformers,a.threads,a.max_iters,a.embed_attempts,a.embed_timeout,a.max_atoms])<1 or a.retry_rounds<0 or a.limit_structures<0 or not 0<a.coord_step<=.05:p.error('Invalid arguments')
    if a.limit_structures and not a.out_dir:p.error('Diagnostic requires --out-dir')
    return a

def load_stage(root):
    p=root/(OLD+'.py');s=importlib.util.spec_from_file_location('stage17a',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def pairs(r,stage):
    cs=r.get('conformers',[])
    if len(cs)!=r['finite'] or sum(bool(c['converged']) for c in cs)!=r['converged']:raise ValueError('Inconsistent cached counts')
    if not cs:return []
    x=stage.decode_coordinates(r)
    if x.shape!=(len(cs),r['n_atoms'],3) or not np.isfinite(x).all():raise ValueError('Invalid cached coordinates')
    if len({c['id'] for c in cs})!=len(cs):raise ValueError('Duplicate conformer IDs')
    return list(zip(copy.deepcopy(cs),x))

def minimize(m,x,ff,props,a,idx,origin,info):
    m.RemoveAllConformers();conf=Chem.Conformer(m.GetNumAtoms());conf.Set3D(True)
    for i,pt in enumerate(x):conf.SetAtomPosition(i,tuple(float(v) for v in pt))
    cid=m.AddConformer(conf,assignId=True)
    try:
        f=AllChem.MMFFGetMoleculeForceField(m,props,confId=cid) if ff=='MMFF94' else AllChem.UFFGetMoleculeForceField(m,confId=cid)
        if f is None:return None
        f.Initialize();code=int(f.Minimize(maxIts=a.max_iters));e=float(f.CalcEnergy());x=np.array(m.GetConformer(cid).GetPositions(),float)
        if code<0 or not np.isfinite(e) or not np.isfinite(x).all():return None
        h=np.array(info['atoms']['atomic_number'])>1;x-=x[h].mean(0);rg=float(rdMolDescriptors.CalcRadiusOfGyration(m,confId=cid));u,v=info['endpoint_atom_indices'];d=float(np.linalg.norm(x[u]-x[v]))
        if not np.isfinite([rg,d]).all():return None
        return {'id':idx,'optimization_code':code,'converged':code==0,'energy_kcal_mol':round(e,6),'Rg_A':round(rg,6),'end_to_end_A':round(d,6),'recovery_origin':origin},x
    except Exception:return None

def embed(m,a,key,n,k,num,random):
    z=Chem.Mol(m);z.RemoveAllConformers();p=AllChem.ETKDGv3();p.randomSeed=int.from_bytes(hashlib.sha256(f'17d|{a.seed}|{key}|{n}|{k}'.encode()).digest()[:4],'little')%2147483646+1;p.numThreads=a.threads;p.maxIterations=a.embed_attempts;p.pruneRmsThresh=-1.;p.enforceChirality=True;p.useRandomCoords=random
    if hasattr(p,'timeout'):p.timeout=a.embed_timeout
    AllChem.EmbedMultipleConfs(z,numConfs=num,params=p)
    # Some RDKit timeout paths return IDs not present in the molecule.
    # Read actual conformers rather than trusting the returned IDs.
    return [np.array(c.GetPositions(),float) for c in z.GetConformers()]

def empty(n,a):return {'N':n,'status':'not_run','requested':a.n_conformers,'embedded':0,'finite':0,'converged':0,'conformers':[],'force_field':None}

def repair(key,n,old,a,stage):
    t=time.monotonic();orig=pairs(old,stage) if old else [];good=[(c,x) for c,x in orig if c['converged']];bad=[(c,x) for c,x in orig if not c['converged']];target=max(a.n_conformers,len(good));stat={'original_converged':len(good),'original_finite':len(orig),'preserved':len(good),'resume_attempts':0,'resume_recovered':0,'retry_requested':0,'retry_embedded':0,'retry_recovered':0,'errors':[]}
    if len(good)>=target:
        r=copy.deepcopy(old);r['recovery']={**stat,'elapsed_seconds':0.,'status':'already_complete'};return r
    try:
        m,info=stage.construct(key,n)
        # Refuse coordinate reuse if reconstructed atom/bond order differs.
        if old and 'atoms' in old and any(old.get(k)!=v for k,v in info.items()):raise ValueError('Atom/bond metadata differs from 17a')
        if m.GetNumAtoms()>a.max_atoms:raise ValueError('Atom limit')
        ff=old.get('force_field') if old else None
        if ff is None:ff='MMFF94' if AllChem.MMFFHasAllMoleculeParams(m) else 'UFF' if AllChem.UFFHasAllMoleculeParams(m) else None
        if ff not in ('MMFF94','UFF'):raise ValueError('Unsupported force field')
        if ff=='MMFF94' and not AllChem.MMFFHasAllMoleculeParams(m):raise ValueError('Original MMFF94 unsupported')
        if ff=='UFF' and not AllChem.UFFHasAllMoleculeParams(m):raise ValueError('Original UFF unsupported')
        props=AllChem.MMFFGetMoleculeProperties(m,mmffVariant='MMFF94') if ff=='MMFF94' else None
    except Exception as e:
        r=copy.deepcopy(old) if old else empty(n,a);r['recovery']={**stat,'status':'skipped','errors':[str(e)],'elapsed_seconds':round(time.monotonic()-t,4)};return r
    remain=[]
    for c,x in bad:
        if len(good)>=target:remain.append((c,x));continue
        stat['resume_attempts']+=1;v=minimize(m,x,ff,props,a,c['id'],'resume_17a',info)
        if v is not None and v[0]['converged']:good.append(v);stat['resume_recovered']+=1
        elif v is not None and v[0]['energy_kcal_mol']<=c['energy_kcal_mol']:remain.append(v)
        else:remain.append((c,x))
    nextid=max([c['id'] for c,x in orig],default=-1)+1
    modes=([False] if old is None else [])+[True]*a.retry_rounds
    for k,random in enumerate(modes):
        need=target-len(good)
        if need<=0:break
        stat['retry_requested']+=need
        try:xs=embed(m,a,key,n,k,need,random)
        except Exception as e:stat['errors'].append(str(e)[:200]);continue
        stat['retry_embedded']+=len(xs)
        for x in xs:
            v=minimize(m,x,ff,props,a,nextid,'etkdg_random' if random else 'etkdg_standard',info);nextid+=1
            if v is None:continue
            if v[0]['converged']:good.append(v);stat['retry_recovered']+=1
            else:remain.append(v)
    # Keep failed finite candidates only for diagnostic fallback; no deletion of converged coordinates.
    remain.sort(key=lambda v:v[0]['energy_kcal_mol']);selected=good+remain[:max(0,target-len(good))];cs=[];xs=[];emin=min((c['energy_kcal_mol'] for c,x in good),default=None)
    for c,x in selected:
        c=dict(c);c['relative_energy_kcal_mol']=round(c['energy_kcal_mol']-emin,6) if c['converged'] else None;cs.append(c);xs.append(x)
    step=float(old['coordinates']['step_A']) if old and 'coordinates' in old else a.coord_step
    r={'N':n,**info,'requested':target,'embedded':len(selected),'finite':len(selected),'converged':len(good),'force_field':ff,'conformers':cs,'status':'ok' if len(good)>=target else 'partial' if good else 'no_converged_conformers' if selected else 'embedding_failed','elapsed_seconds':round(time.monotonic()-t,4)}
    if xs:r['coordinates']=stage.encode_coordinates(xs,step)
    r['recovery']={**stat,'status':'repaired','elapsed_seconds':r['elapsed_seconds']}
    new={c['id']:(c,x) for c,x in pairs(r,stage)}
    for c,x in orig:
        if c['converged']:
            c2,x2=new[c['id']];assert c2['converged'] and c2['energy_kcal_mol']==c['energy_kcal_mol'] and np.array_equal(x,x2),'Original converged conformer modified'
    return r

def summary(st,n):
    rs=[(v['lengths'][str(n)],len(v['Items'])) for v in st.values()]
    return {'unique_structures':len(rs),'status_counts':dict(collections.Counter(r['status'] for r,w in rs)),'forcefield_counts':dict(collections.Counter(r.get('force_field') or 'none' for r,w in rs)),**{k:sum(r.get(k,0) for r,w in rs) for k in ['requested','embedded','finite','converged']},'Items_with_finite_geometry':sum(w for r,w in rs if r['finite']>0),'Items_with_converged_geometry':sum(w for r,w in rs if r['converged']>0),'Items_with_at_least_three':sum(w for r,w in rs if r['converged']>=3),'Items_with_all_requested':sum(w for r,w in rs if r['converged']>=r['requested']),'Items_with_unassigned_stereo':sum(w for r,w in rs if r.get('unassigned_potential_stereo',0)>0),**{k:sum(r.get('recovery',{}).get(k,0) for r,w in rs) for k in ['resume_recovered','retry_recovered','retry_embedded']}}

def plot(j,p):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9});fig,axs=plt.subplots(3,3,figsize=(11.2,11.2),layout='constrained');ax=axs.ravel();ns=j['parameters']['lengths'];x=np.arange(len(ns));before=j['before_summary'];after=j['summary'];st=j['structures'];total=j['cohort']['n_polymers'];valid=sum(v['structure_id'] is not None for v in j['polymers'])
    def series(s,k):return [s.get(str(n),{}).get(k,np.nan) for n in ns]
    def bars(q,k,title,ylabel,cap=None):
        q.bar(x-.19,series(before,k),.36,label='17a',color=COL[0]);q.bar(x+.19,series(after,k),.36,label='17d',color=COL[1]);q.set(title=title,ylabel=ylabel);q.legend(fontsize=7)
        if cap:q.axhline(cap,ls='--',color='#777777',lw=1);q.set_ylim(0,cap*1.08)
    bars(ax[0],'Items_with_converged_geometry','a | At least one converged','Polymer Items',total);bars(ax[1],'Items_with_at_least_three','b | Ensemble coverage (≥3)','Polymer Items',total);bars(ax[2],'converged','c | Converged conformers','Unique-structure conformers');bars(ax[3],'Items_with_all_requested','d | Full ensemble coverage','Polymer Items',total);bars(ax[4],'Items_with_finite_geometry','e | Finite geometry coverage','Polymer Items',total)
    u=series(after,'resume_recovered');v=series(after,'retry_recovered');ax[5].bar(x,u,color=COL[1],label='Resumed');ax[5].bar(x,v,bottom=u,color=COL[2],label='New ETKDG');ax[5].set(title='f | Recovered conformers',ylabel='Unique-structure conformers');ax[5].legend(fontsize=7)
    for i,n in enumerate(ns):
        vals=[v['lengths'][str(n)].get('recovery',{}).get('elapsed_seconds',0.) for v in st.values()];ax[6].boxplot(vals,positions=[i],widths=.55,showfliers=False,patch_artist=True,boxprops={'facecolor':COL[0],'alpha':.55})
    ax[6].set(title='g | Additional compute cost',ylabel='Seconds per structure');vals=np.asarray([[v['lengths'][str(n)]['converged'] for n in ns] for v in st.values()]);im=ax[7].imshow(vals[np.argsort(vals.sum(1))],aspect='auto',cmap='viridis',vmin=0,vmax=max(j['parameters']['n_conformers'],vals.max()));fig.colorbar(im,ax=ax[7],fraction=.05);ax[7].set(title='h | Conformers per repeat unit',ylabel='Unique repeat units (sorted)')
    n=max(ns);q=next((v['lengths'][str(n)] for v in st.values() if v['lengths'][str(n)].get('recovery',{}).get('resume_recovered',0)>0),None)
    if q is None:q=next((v['lengths'][str(n)] for v in st.values() if v['lengths'][str(n)]['converged']>0),None)
    if q:
        import base64,zlib
        d=q['coordinates'];coords=np.frombuffer(zlib.decompress(base64.b64decode(d['data'])),dtype='<i2').reshape(d['shape'])*d['step_A'];idx=next(i for i,c in enumerate(q['conformers']) if c['converged']);z=coords[idx];h=np.array(q['atoms']['atomic_number'])>1;z=z-z[h].mean(0);_,_,v=np.linalg.svd(z[h],full_matrices=True);xy=z@v[:2].T
        for i,k,*_ in q['bonds']:
            if h[i] and h[k]:ax[8].plot(xy[[i,k],0],xy[[i,k],1],c='#777777',lw=.7)
        ax[8].scatter(xy[h,0],xy[h,1],c=[COL[q['atoms']['repeat_index'][i]%len(COL)] for i in np.flatnonzero(h)],s=12);ax[8].set(title=f'i | Example N={n} chain',xlabel='Projection 1 (Å)',ylabel='Projection 2 (Å)')
    else:ax[8].axis('off')
    for q in ax[:8]:q.set_xticks(x,ns);q.set_xlabel('Repeat units N')
    for q in ax:q.set_box_aspect(1)
    fig.suptitle(f'4_latent_17d | Oligomer conformer recovery\n{total} polymer Items · {valid} valid Items · {len(st)} unique units'+(' · DIAGNOSTIC SUBSET' if j['parameters']['limit_structures'] else ''),fontsize=14,fontweight='bold');fig.savefig(p,dpi=600);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;stage=load_stage(root);p=Path(a.reference_17a).resolve() if a.reference_17a else root/'4_latent_17a_outputs'/(OLD+'.json');j=json.loads(p.read_text(encoding='utf-8-sig'))
    if j['experiment']!=OLD or j['target']!=a.target:raise ValueError('Expected original 17a CO2 cache')
    out=Path(a.out_dir).resolve() if a.out_dir else root/'4_latent_17d_outputs'
    if out==p.parent:raise ValueError('Use separate output directory from 17a')
    ids=j['cohort']['Item'];assert ids==[r['Item'] for r in j['polymers']] and len(ids)==len(set(ids))==j['cohort']['n_polymers'];st=j['structures'];assert sorted(i for v in st.values() for i in v['Items'])==sorted(r['Item'] for r in j['polymers'] if r['structure_id'] is not None)
    oldns=sorted(int(n) for n in j['summary']);ns=sorted(set(oldns+a.lengths));before={str(n):summary(st,n) for n in oldns};start=time.monotonic()
    for k,(sid,s) in enumerate(st.items(),1):
        for n in ns:
            old=s['lengths'].get(str(n));run=n in a.lengths and (not a.limit_structures or k<=a.limit_structures)
            r=repair(s['canonical_psmiles'],n,old,a,stage) if run else old if old is not None else empty(n,a);s['lengths'][str(n)]=r
            if run:print(f'[17d] {k}/{len(st)} Item {s["Items"][0]} N={n}: {r.get("recovery",{}).get("original_converged",0)} -> {r["converged"]}/{r["requested"]} ({r.get("recovery",{}).get("elapsed_seconds",0):.1f}s) {r.get("recovery",{}).get("errors",[])}',flush=True)
    a.lengths=ns;after={str(n):summary(st,n) for n in ns}
    for n in oldns:assert after[str(n)]['converged']>=before[str(n)]['converged'] and after[str(n)]['Items_with_converged_geometry']>=before[str(n)]['Items_with_converged_geometry']
    j.update(experiment=NAME,parameters=vars(a),before_summary=before,summary=after,reference_17a={'path':str(p),'sha256':stage.sha(p)},environment={'rdkit':rdBase.rdkitVersion,'numpy':np.__version__},elapsed_seconds=round(time.monotonic()-start,3));j['coverage_all_lengths']={str(k):sum(len(s['Items']) for s in st.values() if all(s['lengths'][str(n)]['converged']>=k for n in ns)) for k in (1,3)}
    j['caveats']+=['17d repairs valid repeat units only; missing/invalid Items not guessed. Original converged coordinates and energies retained. New structures are isolated force-field minima, not equilibrium samples or experimental chain states. Duplicate conformers possible.','No CO2 labels used. For repaired records embedded counts retained finite geometries; cumulative new embedding counts stored in recovery.']
    out.mkdir(parents=True,exist_ok=True);pp=out/(NAME+'.tmp.png');jj=out/(NAME+'.tmp.json')
    try:
        plot(j,pp);jj.write_text(json.dumps(j,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');size=pp.stat().st_size+jj.stat().st_size
        if size>=10_000_000:raise RuntimeError(f'Combined output {size/1e6:.2f} MB exceeds budget; use fewer lengths or fewer requested conformers. No silent dropping.')
        pp.replace(out/(NAME+'.png'));jj.replace(out/(NAME+'.json'))
    finally:
        for f in (pp,jj):
            if f.exists():f.unlink()
    print('[17d] Summary:',json.dumps(after,ensure_ascii=False));print('[17d] All lengths coverage:',j['coverage_all_lengths']);print(f'[17d] {out} | {size/1e6:.3f} MB')
if __name__=='__main__':main()
