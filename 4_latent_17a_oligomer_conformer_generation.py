#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""17a | Bath PSMILES -> H-capped oligomers -> ETKDGv3 -> MMFF94/UFF.
Exact 16c cohort; no property labels used. One 600 dpi PNG and one compact JSON
geometry cache. Atom order is stored explicitly; decode_coordinates(record)
returns Cartesian coordinates in angstrom. No source files modified.
"""
from __future__ import annotations
import argparse, base64, collections, hashlib, json, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='4_latent_17a_oligomer_conformer_generation'
COL=['#4779a9','#308e85','#8b79a9','#c57d57','#9a9fa5']

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--input-dir');p.add_argument('--reference-16c');p.add_argument('--out-dir')
    p.add_argument('--lengths',type=int,nargs='+',default=[1,3,5]);p.add_argument('--n-conformers',type=int,default=10)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,default=40)
    p.add_argument('--max-iters',type=int,default=300);p.add_argument('--embed-attempts',type=int,default=100)
    p.add_argument('--embed-timeout',type=int,default=20);p.add_argument('--max-atoms',type=int,default=600)
    p.add_argument('--coord-step',type=float,default=.01);p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if min(a.lengths+[a.n_conformers,a.threads,a.max_iters,a.embed_attempts,a.embed_timeout,a.max_atoms])<1 or len(set(a.lengths))!=len(a.lengths) or not 0<a.coord_step<=.05:p.error('Invalid configuration')
    a.lengths=sorted(a.lengths)
    if a.self_test:a.n_conformers=min(a.n_conformers,3);a.threads=min(a.threads,2)
    return a

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def item(v):
    s=str(v).strip()
    try:
        f=float(s)
        if np.isfinite(f) and f.is_integer():return str(int(f))
    except ValueError:pass
    return s

def source(a,root):
    if a.self_test:
        ss=['*CC*','*CC(c1ccccc1)*','*C(=O)O*','*c1ccc(*)cc1','*[C@H](C)C*','*C*','*CC*','CC','*CC','*C(*)*','*CC.*CC*','*C=C*','not_smiles']
        return [{'Item':str(i+1),'Polymer':f'Test {i+1}','SMILES':s} for i,s in enumerate(ss)],{'synthetic':True}
    roots=[Path(a.input_dir).expanduser().resolve()] if a.input_dir else [root/'2_spec_stage1_reproduction',root/'2_spec_stage0_preparation',root]
    paths=[p if p.is_file() else p/'data/bath1709/Dataset.csv' for p in roots]
    path=next((p for p in paths if p.is_file()),None)
    if path is None:raise FileNotFoundError('Bath Dataset.csv not found; pass --input-dir')
    ref=Path(a.reference_16c).resolve() if a.reference_16c else root/'4_latent_16c_outputs/4_latent_16c_local_retrieval_regression.json'
    if not ref.is_file():raise FileNotFoundError(f'16c cohort reference required: {ref}; pass --reference-16c')
    j=json.loads(ref.read_text(encoding='utf-8-sig'))
    if j.get('experiment')!='4_latent_16c_local_retrieval_regression' or j.get('target')!=a.target or j.get('source',{}).get('synthetic') is not False:raise ValueError('Reference must be real 16c CO2 JSON')
    ids=[item(v) for v in j['cohort']['Item']];digest=sha(path)
    if len(ids)!=len(set(ids)) or len(ids)!=j['cohort']['n_polymers']:raise ValueError('Invalid cohort IDs')
    if digest!=j['source'].get('Dataset_sha256'):raise ValueError('Dataset.csv SHA256 differs from 16c; do not silently change cohort')
    t=pd.read_csv(path,dtype={'Item':str});t['Item']=t.Item.map(item)
    if t.Item.duplicated().any():raise ValueError('Duplicate Item in source')
    t=t.set_index('Item');rows=[]
    for i in ids:
        r=t.loc[i];rows.append({'Item':i,'Polymer':str(r.Polymer) if pd.notna(r.Polymer) else '', 'SMILES':str(r.SMILES).strip() if pd.notna(r.SMILES) else ''})
    return rows,{'synthetic':False,'dataset':str(path),'dataset_sha256':digest,'reference_16c':str(ref),'reference_sha256':sha(ref),'n_spectra_reference':j['cohort']['n_spectra'],'cohort_order_verified':True}

def audit(s):
    if not s:return None,'missing_smiles'
    try:m=Chem.MolFromSmiles(s)
    except Exception:return None,'invalid_smiles'
    if m is None:return None,'invalid_smiles'
    if len(Chem.GetMolFrags(m))!=1:return None,'disconnected_structure'
    d=[x for x in m.GetAtoms() if x.GetAtomicNum()==0]
    if len(d)!=2:return None,f'attachment_count_{len(d)}'
    if any(x.GetDegree()!=1 for x in d):return None,'attachment_degree_not_one'
    if any(x.GetNeighbors()[0].GetAtomicNum()==0 for x in d):return None,'dummy_neighbor_is_dummy'
    if any(x.GetBonds()[0].GetBondType()!=Chem.BondType.SINGLE for x in d):return None,'non_single_attachment_bond'
    for x in m.GetAtoms():
        x.SetAtomMapNum(0)
        if x.GetAtomicNum()==0:x.SetIsotope(0)
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True),'valid_two_single_attachments'

def construct(key,n):
    m=Chem.MolFromSmiles(key);ds=sorted(x.GetIdx() for x in m.GetAtoms() if x.GetAtomicNum()==0);comb=None
    for i in range(n):
        x=Chem.Mol(m)
        for at in x.GetAtoms():at.SetIntProp('repeat_index',i);at.SetIntProp('unit_atom_index',at.GetIdx())
        for side,idx in enumerate(ds):
            at=x.GetAtomWithIdx(idx);nb=at.GetNeighbors()[0]
            if (i==0 and side==0) or (i==n-1 and side==1):
                nb.SetProp('terminal_'+('left' if side==0 else 'right'),'1')
                at.SetAtomicNum(1);at.SetNoImplicit(True);at.SetNumExplicitHs(0);at.SetAtomMapNum(0);at.SetIsotope(0);at.SetFormalCharge(0)
            else:at.SetAtomMapNum(i if side==0 else i+1)
        comb=x if comb is None else Chem.CombineMols(comb,x)
    z=Chem.molzip(comb) if n>1 else comb
    Chem.SanitizeMol(z);Chem.AssignStereochemistry(z,cleanIt=True,force=True)
    if len(Chem.GetMolFrags(z))!=1 or any(x.GetAtomicNum()==0 for x in z.GetAtoms()):raise ValueError('Invalid zip')
    z=Chem.AddHs(z)
    for at in z.GetAtoms():
        if not at.HasProp('repeat_index'):
            if at.GetAtomicNum()!=1 or at.GetDegree()!=1:raise ValueError('Missing repeat mapping')
            at.SetIntProp('repeat_index',at.GetNeighbors()[0].GetIntProp('repeat_index'));at.SetIntProp('unit_atom_index',-1)
    ends=[]
    for side in ['left','right']:
        ix=[x.GetIdx() for x in z.GetAtoms() if x.HasProp('terminal_'+side)]
        if len(ix)!=1:raise ValueError('Terminal mapping failed')
        ends.append(ix[0])
    junction=[]
    for b in z.GetBonds():
        u,v=b.GetBeginAtom(),b.GetEndAtom();d=abs(u.GetIntProp('repeat_index')-v.GetIntProp('repeat_index'))
        if d>1:raise ValueError('Nonadjacent repeat connection')
        if d==1:junction.append([u.GetIdx(),v.GetIdx()])
    if len(junction)!=n-1 or z.GetNumHeavyAtoms()!=n*m.GetNumHeavyAtoms():
        # RDKit GetNumHeavyAtoms counts dummy atoms inconsistently by release;
        # use explicit atomic-number test for the repeat unit.
        if len(junction)!=n-1 or z.GetNumHeavyAtoms()!=n*sum(x.GetAtomicNum()>1 for x in m.GetAtoms()):raise ValueError('Oligomer graph count mismatch')
    h=Chem.RemoveHs(z);Chem.AssignStereochemistry(h,cleanIt=True,force=True)
    unknown=sum(str(s.specified)=='Unspecified' for s in Chem.FindPotentialStereo(h))
    path=[ends[0]] if ends[0]==ends[1] else list(Chem.GetShortestPath(z,*ends))
    info={'oligomer_smiles':Chem.MolToSmiles(h,isomericSmiles=True),'n_atoms':z.GetNumAtoms(),'n_heavy_atoms':z.GetNumHeavyAtoms(),'unassigned_potential_stereo':int(unknown),'endpoint_atom_indices':ends,'junction_bonds':junction,'shortest_backbone_path':path,
          'atoms':{'atomic_number':[x.GetAtomicNum() for x in z.GetAtoms()],'formal_charge':[x.GetFormalCharge() for x in z.GetAtoms()],'isotope':[x.GetIsotope() for x in z.GetAtoms()],'repeat_index':[x.GetIntProp('repeat_index') for x in z.GetAtoms()],'unit_atom_index':[x.GetIntProp('unit_atom_index') for x in z.GetAtoms()],'chiral_tag':[str(x.GetChiralTag()) for x in z.GetAtoms()]},
          'bonds':[[b.GetBeginAtomIdx(),b.GetEndAtomIdx(),float(b.GetBondTypeAsDouble()),str(b.GetStereo()),list(b.GetStereoAtoms())] for b in z.GetBonds()]}
    return z,info

def encode_coordinates(coords,step):
    q=np.rint(np.asarray(coords)/step)
    if not np.isfinite(q).all() or np.max(np.abs(q))>32767:raise ValueError('Coordinate range exceeds int16; increase coord step')
    q=np.ascontiguousarray(q,dtype='<i2')
    return {'encoding':'base64+zlib+int16-le-C-order','shape':list(q.shape),'step_A':step,'data':base64.b64encode(zlib.compress(q.tobytes(),9)).decode('ascii')}

def decode_coordinates(record):
    d=record['coordinates'];return np.frombuffer(zlib.decompress(base64.b64decode(d['data'])),dtype='<i2').reshape(d['shape']).astype(float)*d['step_A']

def calculate(key,n,a):
    start=time.monotonic();r={'N':n,'status':'failed','requested':a.n_conformers,'embedded':0,'finite':0,'converged':0,'force_field':None,'conformers':[]}
    try:
        z,info=construct(key,n);r.update(info)
        if z.GetNumAtoms()>a.max_atoms:r['status']='atom_limit';return r
        if AllChem.MMFFHasAllMoleculeParams(z):ff='MMFF94'
        elif AllChem.UFFHasAllMoleculeParams(z):ff='UFF'
        else:r['status']='forcefield_unsupported';return r
        r['force_field']=ff;p=AllChem.ETKDGv3();p.randomSeed=int.from_bytes(hashlib.sha256(f'{a.seed}|{n}|{key}'.encode()).digest()[:4],'little')%2147483646+1;p.numThreads=a.threads;p.maxIterations=a.embed_attempts;p.pruneRmsThresh=-1.;p.enforceChirality=True
        if hasattr(p,'timeout'):p.timeout=a.embed_timeout
        r['embedding_seed']=p.randomSeed;conf=list(AllChem.EmbedMultipleConfs(z,numConfs=a.n_conformers,params=p));r['embedded']=len(conf)
        if not conf:r['status']='embedding_failed';return r
        if ff=='MMFF94':opt=AllChem.MMFFOptimizeMoleculeConfs(z,numThreads=a.threads,maxIters=a.max_iters,mmffVariant='MMFF94')
        else:opt=AllChem.UFFOptimizeMoleculeConfs(z,numThreads=a.threads,maxIters=a.max_iters)
        if len(opt)!=len(conf):raise RuntimeError('Optimization count mismatch')
        heavy=np.asarray(r['atoms']['atomic_number'])>1;coords=[];recs=[]
        for cid,(code,e) in zip(conf,opt):
            if code<0 or not np.isfinite(e):continue
            x=np.asarray(z.GetConformer(int(cid)).GetPositions(),float)
            if not np.isfinite(x).all():continue
            x-=x[heavy].mean(0);rg=float(rdMolDescriptors.CalcRadiusOfGyration(z,confId=int(cid)));d=float(np.linalg.norm(x[r['endpoint_atom_indices'][0]]-x[r['endpoint_atom_indices'][1]]))
            if not np.isfinite([rg,d]).all():continue
            coords.append(x);recs.append({'id':int(cid),'optimization_code':int(code),'converged':int(code)==0,'energy_kcal_mol':round(float(e),6),'Rg_A':round(rg,6),'end_to_end_A':round(d,6)})
        if not coords:r['status']='optimization_failed';return r
        converged=[c['energy_kcal_mol'] for c in recs if c['converged']];emin=min(converged) if converged else None
        for c in recs:c['relative_energy_kcal_mol']=round(c['energy_kcal_mol']-emin,6) if c['converged'] else None
        cache=encode_coordinates(coords,a.coord_step)
        if not np.allclose(decode_coordinates({'coordinates':cache}),coords,rtol=0,atol=a.coord_step/2+1e-9):raise AssertionError('Coordinate roundtrip failed')
        r.update(coordinates=cache,conformers=recs,finite=len(recs),converged=len(converged));r['status']='ok' if r['converged']==a.n_conformers else 'partial' if r['converged'] else 'no_converged_conformers'
    except Exception as e:r['status']='error';r['error']=f'{type(e).__name__}: {e}'[:500]
    finally:r['elapsed_seconds']=round(time.monotonic()-start,4)
    return r

def plot(report,path):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9})
    fig,axs=plt.subplots(3,3,figsize=(11.2,11.2),layout='constrained');ax=axs.ravel();ls=report['parameters']['lengths'];x=np.arange(len(ls));rec=report['structures'];rows=report['polymers'];cnt=collections.Counter(p['audit_status'] for p in rows)
    names=list(cnt);ax[0].barh(range(len(names)),list(cnt.values()),color=[COL[1] if k.startswith('valid') else COL[3] for k in names]);ax[0].set(yticks=range(len(names)),yticklabels=[k.replace('_',' ') for k in names],xlabel='Polymer Items',title='a | Repeat-unit audit');ax[0].invert_yaxis();ax[0].tick_params(axis='y',labelsize=7)
    by={n:[v['lengths'][str(n)] for v in rec.values()] for n in ls}
    for i,k in enumerate(['requested','embedded','finite','converged']):ax[1].bar(x+(i-1.5)*.19,[sum(q[k] for q in by[n]) for n in ls],.18,color=COL[i],label=k.title())
    ax[1].set(xticks=x,xticklabels=ls,xlabel='Repeat units N',ylabel='Unique-structure conformers',title='b | Conformer yield');ax[1].legend(fontsize=7)
    mm=np.array([sum(q['force_field']=='MMFF94' for q in by[n]) for n in ls]);uf=np.array([sum(q['force_field']=='UFF' for q in by[n]) for n in ls]);other=np.array([len(by[n]) for n in ls])-mm-uf
    for k,v,b,c in [('MMFF94',mm,0,COL[0]),('UFF',uf,mm,COL[1]),('Not assigned',other,mm+uf,COL[4])]:ax[2].bar(x,v,bottom=b,color=c,label=k)
    ax[2].set(xticks=x,xticklabels=ls,xlabel='Repeat units N',ylabel='Unique structures',title='c | Force-field coverage');ax[2].legend(fontsize=7)
    def boxes(axis,vals,title,ylabel):
        good=[(i,v) for i,v in enumerate(vals) if len(v)]
        if good:axis.boxplot([v for i,v in good],positions=[i for i,v in good],patch_artist=True,boxprops={'facecolor':COL[0],'alpha':.5},medianprops={'color':'#303030'},showfliers=False)
        axis.set(xticks=x,xticklabels=ls,xlabel='Repeat units N',ylabel=ylabel,title=title)
    boxes(ax[3],[[q['n_atoms'] for q in by[n] if 'n_atoms' in q] for n in ls],'d | Oligomer size','Explicit atoms')
    def prop(k):return [[float(np.mean([c[k] for c in q['conformers'] if c['converged']])) for q in by[n] if q['converged']] for n in ls]
    boxes(ax[4],prop('Rg_A'),'e | Chain size','Mean Rg (Å)');boxes(ax[5],prop('end_to_end_A'),'f | Chain extension','Mean end-to-end (Å)');boxes(ax[6],[[q['elapsed_seconds'] for q in by[n]] for n in ls],'g | Computational cost','Seconds per structure')
    ax[7].bar(x-.16,[sum(q['converged']>0 for q in by[n])/max(len(by[n]),1) for n in ls],.32,color=COL[1],label='At least one');ax[7].bar(x+.16,[sum(q['converged']==q['requested'] for q in by[n])/max(len(by[n]),1) for n in ls],.32,color=COL[0],label='All requested');ax[7].set(xticks=x,xticklabels=ls,ylim=(0,1.05),xlabel='Repeat units N',ylabel='Fraction of unique structures',title='h | Convergence coverage');ax[7].legend(fontsize=7)
    q=next((q for q in by[max(ls)] if q['converged'] and q['n_heavy_atoms']>=3),None)
    if q:
        i=min((i for i,c in enumerate(q['conformers']) if c['converged']),key=lambda i:q['conformers'][i]['energy_kcal_mol']);p=decode_coordinates(q)[i];h=np.array(q['atoms']['atomic_number'])>1;_,_,v=np.linalg.svd(p[h]-p[h].mean(0),full_matrices=False);xy=(p-p[h].mean(0))@v[:2].T;u=q['atoms']['repeat_index']
        for i,j,*_ in q['bonds']:
            if h[i] and h[j]:ax[8].plot(xy[[i,j],0],xy[[i,j],1],color='#777777',lw=.7)
        ax[8].scatter(xy[h,0],xy[h,1],c=[COL[u[i]%len(COL)] for i in np.flatnonzero(h)],s=13,zorder=3);ax[8].set(xlabel='Projection 1 (Å)',ylabel='Projection 2 (Å)',title='i | Example optimized chain')
    else:ax[8].set(title='i | No converged example');ax[8].axis('off')
    for q in ax:q.set_box_aspect(1)
    fig.suptitle(f'4_latent_17a | Oligomer conformer generation\n{len(rows)} polymer Items · {len(rec)} unique valid repeat units · '+('SYNTHETIC' if report['source']['synthetic'] else 'Bath CO2'),fontsize=14,fontweight='bold');fig.savefig(path,dpi=600);plt.close(fig)

def main():
    a=args();root=Path(__file__).resolve().parent;rows,src=source(a,root);structures={};polymers=[];start=time.monotonic()
    for row in rows:
        key,status=audit(row['SMILES']);sid=hashlib.sha256(key.encode()).hexdigest()[:24] if key else None;polymers.append({**row,'audit_status':status,'structure_id':sid})
        if sid:
            v=structures.setdefault(sid,{'canonical_psmiles':key,'Items':[],'lengths':{}})
            if v['canonical_psmiles']!=key:raise RuntimeError('Hash collision')
            v['Items'].append(row['Item'])
    print(f'[17a] {len(rows)} Items | {sum(p["structure_id"] is not None for p in polymers)} valid | {len(structures)} unique repeat units',flush=True)
    for i,v in enumerate(structures.values(),1):
        for n in a.lengths:
            q=calculate(v['canonical_psmiles'],n,a);v['lengths'][str(n)]=q
            print(f'[17a] {i}/{len(structures)} Item {v["Items"][0]} N={n} {q["force_field"] or "--"} {q["status"]} {q["converged"]}/{q["requested"]} converged ({q["elapsed_seconds"]:.1f}s)',flush=True)
    summary={}
    for n in a.lengths:
        rr=[v['lengths'][str(n)] for v in structures.values()];summary[str(n)]={'unique_structures':len(rr),'status_counts':dict(collections.Counter(q['status'] for q in rr)),'forcefield_counts':dict(collections.Counter(q['force_field'] or 'none' for q in rr)),**{k:sum(q[k] for q in rr) for k in ['requested','embedded','finite','converged']},'Items_with_converged_geometry':sum(len(v['Items']) for v in structures.values() if v['lengths'][str(n)]['converged']>0),'Items_with_unassigned_stereo':sum(len(v['Items']) for v in structures.values() if v['lengths'][str(n)].get('unassigned_potential_stereo',0)>0)}
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':src,'environment':{'rdkit':rdBase.rdkitVersion,'numpy':np.__version__},'cohort':{'n_polymers':len(rows),'n_unique_valid_repeat_units':len(structures),'Item':[p['Item'] for p in polymers]},'summary':summary,'polymers':polymers,'structures':structures,'duplicate_structure_groups':[v['Items'] for v in structures.values() if len(v['Items'])>1],'elapsed_seconds':round(time.monotonic()-start,3),'caveats':['Only connected units with exactly two degree-one single-bond attachment dummies expanded; no guessed connectivity for other cases.','Regular head-to-tail, hydrogen-capped, isolated oligomers. Copolymer sequences and tacticity not recovered. Unassigned stereo can vary among sampled geometries; not all variation is conformational flexibility.','ETKDG samples are not equilibrium MD ensembles. Relative forcefield energies only for converged geometries within same oligomer, not comparable across N or forcefields.','Nonconverged finite coordinates flagged; downstream default should use converged only.','No target fitting; actual film packing, free volume and crystallinity not measured.','Coordinates centered and quantized; error <= half step per axis. Atom indices refer to stored atom order, not canonical SMILES order. Shortest path may be nonunique in rings.','Duplicate canonical repeat units share geometry cache; actual polymers may differ.']}
    out=Path(a.out_dir).resolve() if a.out_dir else root/('17a_synthetic_outputs' if a.self_test else '4_latent_17a_outputs');out.mkdir(parents=True,exist_ok=True);pp=out/(NAME+'.tmp.png');jj=out/(NAME+'.tmp.json')
    try:
        plot(report,pp);jj.write_text(json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');size=pp.stat().st_size+jj.stat().st_size
        if size>=10_000_000:raise RuntimeError(f'Combined {size/1e6:.2f} MB exceeds budget; reduce --n-conformers or use --coord-step 0.02; no silent dropping')
        pp.replace(out/(NAME+'.png'));jj.replace(out/(NAME+'.json'))
    finally:
        for p in (pp,jj):
            if p.exists():p.unlink()
    print('[17a] Summary:',json.dumps(summary,ensure_ascii=False));print(f'[17a] Outputs: {out} | {size/1e6:.3f} MB',flush=True)
    if a.self_test:
        assert len(structures)>=5 and report['duplicate_structure_groups'] and any(q['converged'] for v in structures.values() for q in v['lengths'].values());print('[17a] SELF-TEST PASSED (synthetic only)')
if __name__=='__main__':main()
