#!/usr/bin/env python
"""4_latent_5a: chemically grounded latent probing on Bath CO2.
Uses the 4b loader and its union structure groups. No encoder training.
All learned transforms and KRR selection are nested group-fold local.
One compact JSON + one PNG; RDKit descriptors are deterministic structure views.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from collections import defaultdict, Counter
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.stats import spearmanr, rankdata
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_5a_chemical_latent_probing'
EPS=1e-12
# Overlapping chemical motifs are intentional; counts are not mutually exclusive.
SMARTS={
 'ether':'[OD2]([#6;!$([#6]=[O,S,N])])[#6;!$([#6]=[O,S,N])]',
 'ester':'[CX3](=[OX1])[OX2][#6]',
 'carboxylic_acid':'[CX3](=[OX1])[OX2H1]',
 'carbonate':'[OX2][CX3](=[OX1])[OX2]',
 'hydroxyl':'[OX2H1;!$([O][C,S,P]=O)]',
 'carbonyl':'[CX3]=[OX1]',
 'ketone':'[#6][CX3](=[OX1])[#6]',
 'amide':'[CX3](=[OX1])[NX3]',
 'imide':'[CX3](=[OX1])[NX3][CX3](=[OX1])',
 'urethane':'[OX2][CX3](=[OX1])[NX3]',
 'amine':'[NX3;!$([N][C,S,P]=[O,S,N]);!$([N][N,O])]',
 'nitrile':'[#6][CX2]#[NX1]',
 'thioether':'[SX2]([#6])[#6]',
 'sulfone':'[#6][SX4](=[OX1])(=[OX1])[#6]',
 'sulfoxide':'[#6][SX3](=[OX1])[#6]',
 'alkene':'[CX3]=[CX3]',
 'aliphatic_CH2':'[CX4H2]',
 'aliphatic_CH3':'[CX4H3]',
}
QUERIES={k:Chem.MolFromSmarts(s) for k,s in SMARTS.items()}
assert all(q is not None for q in QUERIES.values())
NAMES=list(SMARTS)+['frac_O','frac_N','frac_S','frac_F','frac_Cl','frac_Br_I','aromatic_atom_frac','ring_atom_frac','conjugated_bond_frac','branch_atom_frac','backbone_atom_frac','backbone_rotatable_frac','backbone_aromatic_frac','tpsa_per_heavy','mr_per_heavy','hba_per_heavy','hbd_per_heavy']
MODELS=['S','F','Concat','Mixed','FG','FG+S','FG+F','FG+Mixed']
PROBES=['S','F','S_shared','F_shared','S_private','F_private','Joint','Joint_PCA8']
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']

def parse():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ('root','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+key)
 p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
 p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--alphas',nargs='+',type=float,default=[.1,1,10]);p.add_argument('--gammas',nargs='+',type=float,default=[.25,1,4]);p.add_argument('--betas',nargs='+',type=float,default=[.25,.5,.75]);p.add_argument('--dims',nargs='+',type=int,default=[2,4,8,16,24,32]);p.add_argument('--fg-weights',nargs='+',type=float,default=[.1,.25,.5]);p.add_argument('--probe-alpha',type=float,default=10.)
 for key,val in {'folds':5,'inner-folds':4,'threads':4,'poly-dim':32,'ftir-dim':24,'batch-size':64,'dpi':600,'shared-dim':4,'min-positive':5,'heatmap-pcs':8}.items():p.add_argument('--'+key,type=int,default=val)
 p.add_argument('--self-test',action='store_true');p.add_argument('--descriptor-only',action='store_true',help='Audit real PSMILES without checkpoint/spectra; prints coverage only.')
 a=p.parse_args();a.skip_historical=True;a.skip_krr=False;a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge';a.iterations=400
 if min(a.folds,a.inner_folds)<2 or min(a.threads,a.poly_dim,a.ftir_dim,a.shared_dim,a.min_positive,a.heatmap_pcs,a.dpi)<1 or min(a.alphas+a.gammas+[a.probe_alpha])<=0 or min(a.dims)<1 or not all(0<x<1 for x in a.betas+a.fg_weights):p.error('Invalid arguments')
 for k in ('seeds','alphas','gammas','betas','dims','fg_weights'):
  q=getattr(a,k)
  if len(set(q))!=len(q) or not np.isfinite(q).all():p.error('Invalid or duplicate '+k)
 a.dims=sorted(a.dims);return a

def load(p):
 spec=importlib.util.spec_from_file_location('latent4b_for5a',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def oligomer(s,n=5):
 """Connect identical copies head-to-tail. Keep atom indices of central repeat.
 Only linear two-port PSMILES accepted; no invented bond order or composition.
 """
 m=Chem.MolFromSmiles(s)
 if m is None or len(Chem.GetMolFrags(m))!=1:raise ValueError('invalid/disconnected graph')
 ports=[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==0]
 if len(ports)!=2 or any(m.GetAtomWithIdx(i).GetDegree()!=1 for i in ports):raise ValueError('requires two terminal connection atoms')
 ports.sort(key=lambda i:(m.GetAtomWithIdx(i).GetAtomMapNum(),i))
 heads=[m.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in ports]
 types=[m.GetBondBetweenAtoms(i,j).GetBondType() for i,j in zip(ports,heads)]
 if types[0]!=types[1]:raise ValueError('mismatched attachment bond orders')
 core=Chem.RWMol(m)
 for i in sorted(ports,reverse=True):core.RemoveAtom(i)
 core=core.GetMol();Chem.SanitizeMol(core)
 h,t=[i-sum(p<i for p in ports) for i in heads];q=core.GetNumAtoms()
 if q==0:raise ValueError('empty repeat')
 combo=core
 for _ in range(n-1):combo=Chem.CombineMols(combo,core)
 rw=Chem.RWMol(combo)
 for j in range(n-1):rw.AddBond(j*q+t,(j+1)*q+h,types[0])
 ol=rw.GetMol();Chem.SanitizeMol(ol)
 mid=n//2;ix=list(range(mid*q,(mid+1)*q));path=list(Chem.GetShortestPath(core,h,t)) if h!=t else [h]
 return ol,q,mid,ix,path,h,t

def describe(s,n=5):
 ol,q,mid,ix,path,h,t=oligomer(s,n);atoms=[ol.GetAtomWithIdx(i) for i in ix];off=mid*q
 # Count one occurrence per repeat: assign each unique SMARTS match to its
 # lowest repeat index. Match patterns span at most adjacent repeat boundaries
 # in ordinary cases; compare 5/7/9 repeats below to catch truncation.
 counts=[sum(min(j//q for j in hit)==mid for hit in ol.GetSubstructMatches(query,maxMatches=100000))/q for query in QUERIES.values()]
 nums=np.array([a.GetAtomicNum() for a in atoms]);bonds=[b for b in ol.GetBonds() if min(b.GetBeginAtomIdx()//q,b.GetEndAtomIdx()//q)==mid]
 central_path=[off+i for i in path];bp={tuple(sorted((i,j))) for i,j in zip(central_path,central_path[1:])};bp.add(tuple(sorted((off+t,off+q+h))))
 rot={tuple(sorted(x)) for x in ol.GetSubstructMatches(Lipinski.RotatableBondSmarts)}
 # Atom-additive proxies on central repeat. RDKit's TPSA/MR are not bulk measures.
 tpsa=rdMolDescriptors._CalcTPSAContribs(ol);mr=rdMolDescriptors._CalcCrippenContribs(ol)
 # Lipinski HBA/HBD atom matches: count distinct central atoms.
 def accept(fn):return len({hit[0] for hit in fn(ol) if hit[0] in ix})/q
 vals=counts+[float(np.mean(nums==x)) for x in [8,7,16,9,17]]+[float(np.mean(np.isin(nums,[35,53]))),np.mean([a.GetIsAromatic() for a in atoms]),np.mean([a.IsInRing() for a in atoms]),sum(b.GetIsConjugated() for b in bonds)/max(1,len(bonds)),np.mean([a.GetDegree()>2 for a in atoms]),len(path)/q,len(bp&rot)/len(bp),np.mean([ol.GetAtomWithIdx(i).GetIsAromatic() for i in central_path]),sum(tpsa[i] for i in ix)/q,sum(mr[i][1] for i in ix)/q,accept(Lipinski._HAcceptors),accept(Lipinski._HDonors)]
 return np.array(vals,float)

def verified_describe(s):
 x=describe(s,5);z=describe(s,7)
 # For short repeat units, longer oligomers can be necessary for a SMARTS motif.
 if not np.allclose(x,z,atol=1e-9,rtol=1e-9):
  w=describe(s,9)
  if not np.allclose(z,w,atol=1e-9,rtol=1e-9):raise ValueError('descriptor not converged with repeat count')
  z=w
 if not np.isfinite(z).all():raise ValueError('nonfinite descriptor')
 return z

def chemistry_tests():
 def v(s,key):return verified_describe(s)[NAMES.index(key)]
 assert np.isclose(v('*NCCCCCC(=O)*','amide'),1/8)
 assert np.isclose(v('*OCC*','ether'),1/3)
 assert np.isclose(v('*CC*','ether'),0)
 # Equivalent doubled repeat should produce the same normalized motif counts.
 for a,b in [('*CC*','*CCCC*'),('*OCC*','*OCCOCC*'),('*NCCCCCC(=O)*','*NCCCCCC(=O)NCCCCCC(=O)*')]:
  np.testing.assert_allclose(verified_describe(a),verified_describe(b),atol=1e-8)
 return 'passed: boundary amide/ether; doubled-repeat invariance on three reference polymers'

def read_descriptors(ap,ids=None):
 j=json.loads(ap.read_text(encoding='utf-8-sig'));r={int(x['Item']):x for x in j['records'] if x['target_and_spectra_eligible'] and x['alignment_eligible']}
 ids=sorted(r) if ids is None else list(map(int,ids));arr=[];fail=[]
 for i in ids:
  x=r[i];s=x['selected_psmiles'] if x['grade']=='B' else x['original_psmiles']
  try:arr.append(verified_describe(s))
  except Exception as e:fail.append({'Item':i,'PSMILES':s,'error':str(e)});arr.append(np.full(len(NAMES),np.nan))
 if fail:raise ValueError('Descriptor failures; no silent sample deletion: '+json.dumps(fail,ensure_ascii=False))
 return np.array(arr),r

def stat(v):
 q=np.asarray(v,float);z=q[np.isfinite(q)];return {'mean':float(z.mean()) if len(z) else None,'sd':float(z.std(ddof=1)) if len(z)>1 else (0. if len(z) else None),'per_seed':[round(float(x),8) if np.isfinite(x) else None for x in q]}

def rho(x,y):
 if len(x)<3 or np.ptp(x)<EPS or np.ptp(y)<EPS:return np.nan
 return float(spearmanr(x,y).statistic)

def columns(x,z):
 mu=x.mean(0);sd=x.std(0);keep=sd>1e-10
 if not keep.any():return np.zeros((len(x),1)),np.zeros((len(z),1))
 return (x[:,keep]-mu[keep])/sd[keep],(z[:,keep]-mu[keep])/sd[keep]

def mix(*terms):return tuple(sum(w*d[j] for w,d in terms) for j in range(2))

def distances(b,f,x,z,a):
 s=b.distance(*b.scale(*f['s'],0));v=b.distance(*b.scale(*f['v'],1));c=b.geom(f,a)['KRR_concat'];fg=b.distance(*columns(x,z));out={};families={}
 def add(family,name,d):out[name]=d;families.setdefault(family,[]).append(name)
 for k,d in [('S',s),('F',v),('Concat',c),('FG',fg)]:add(k,k,d)
 for beta in a.betas:
  m=mix((beta,s),(1-beta,v));add('Mixed',f'Mixed/{beta:g}',m)
  for w in a.fg_weights:add('FG+Mixed',f'FG+Mixed/{w:g}/{beta:g}',mix((w,fg),(1-w,m)))
 for k,d in [('FG+S',s),('FG+F',v)]:
  for w in a.fg_weights:add(k,f'{k}/{w:g}',mix((w,fg),(1-w,d)))
 # PCA compression of fixed calibrated joint coordinates. Normalize each block
 # by its train median squared distance; use beta=.75 fixed before testing.
 p,q=joint_coordinates(b,f);pc=b.pca(p,min(max(a.dims),p.shape[1]));p,q=pc.transform(p),pc.transform(q)
 for k in a.dims:
  if k<=p.shape[1]:add(f'PCA{k}',f'PCA{k}',b.distance(p[:,:k],q[:,:k]))
 add('PCA_full_fixed','PCA_full_fixed',b.distance(*joint_coordinates(b,f)))
 return out,families

def joint_coordinates(b,f):
 def block(pair,tau):
  x,z=b.scale(*pair,tau);d=cdist(x,x,'sqeuclidean');p=d[np.triu_indices(len(x),1)];p=p[p>EPS];norm=np.sqrt(np.median(p)) if len(p) else 1.;return x/norm,z/norm
 s,t=block(f['s'],0);u,v=block(f['v'],1)
 return np.c_[np.sqrt(.75)*s,.5*u],np.c_[np.sqrt(.75)*t,.5*v]

def probe_views(b,f,a):
 s,t=b.scale(*f['s'],0);u,v=b.scale(*f['v'],1)
 U,_,Vt=np.linalg.svd(s.T@u/max(1,len(s)-1),full_matrices=True);V=Vt.T;k=min(a.shared_dim,s.shape[1]-1,u.shape[1]-1)
 if k<1:raise ValueError('shared/private requires at least two feature directions')
 p,q=joint_coordinates(b,f);pc=b.pca(p,min(8,p.shape[1]));return dict(zip(PROBES,[(s,t),(u,v),(s@U[:,:k],t@U[:,:k]),(u@V[:,:k],v@V[:,:k]),(s@U[:,k:],t@U[:,k:]),(u@V[:,k:],v@V[:,k:]),(p,q),(pc.transform(p),pc.transform(q))]))

def probes(b,f,x,z,a):
 out={};views=probe_views(b,f,a)
 # Same predeclared ridge regularization across all probes. Standardizing each
 # view is for decodability, not the KRR geometry; no test descriptors fit weights.
 for k,(p,q) in views.items():
  p,q=columns(p,q);out[k]=Ridge(alpha=a.probe_alpha).fit(p,x).predict(q)
 return out

def tune(b,a,inner):
 loss=defaultdict(float);fam=None
 for f,D,F in inner:
  if fam is None:fam={k:list(v) for k,v in F.items()}
  else:
   fam={k:[n for n in v if n in D] for k,v in fam.items() if k in F};fam={k:v for k,v in fam.items() if v}
  for n,d in D.items():
   for g in a.gammas:
    for al in a.alphas:
     p=b.kp(d,f['yt'],g,al);loss[n,g,al]+=float(np.sum((f['ye']-p)**2))
 return {k:min(((n,g,al) for n in v for g in a.gammas for al in a.alphas),key=lambda z:(round(loss[z],12),-z[2],str(z))) for k,v in fam.items()}

def idx(d,ids):return np.searchsorted(d.ids,ids)

def run(b,d,X,a):
 metric=[];dec=[];hm=[];smooth=[];selection=defaultdict(Counter);hashes={};coverage=[]
 for seed in a.seeds:
  pred={};decoded={k:np.full_like(X,np.nan) for k in PROBES};available=np.zeros_like(X,dtype=bool);heat={k:[] for k in ['S','F']};gaps=defaultdict(list);h=hashlib.sha256();actual=[]
  for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
   assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);h.update(np.asarray(te,dtype='<i8').tobytes())
   f=d.features(tr,te,a,'item');it,ie=idx(d,f['ti']),idx(d,f['vi']);x,z=X[it],X[ie];trusted=d.trusted[ie]
   D,F=distances(b,f,x,z,a);inner=[]
   for t,v in b.splits(d.rg[tr],seed+1009*(fold+1),a.inner_folds):
    tt,vv=tr[t],tr[v];assert not set(d.rg[tt])&set(d.rg[vv]) and not set(d.rg[vv])&set(d.rg[te]);fi=d.features(tt,vv,a,'item');Di,Fi=distances(b,fi,X[idx(d,fi['ti'])],X[idx(d,fi['vi'])],a);inner.append((fi,Di,Fi))
   selected=tune(b,a,inner)
   for k,(name,g,al) in selected.items():
    if name not in D:continue
    if k not in pred:pred[k]=np.full(len(d.ids),np.nan)
    pred[k][ie]=b.kp(D[name],f['yt'],g,al);selection[k][f'{name};g={g:g};a={al:g}']+=1
   # Descriptor decoding eligibility determined ONLY from training values.
   valid=(np.std(x,axis=0)>EPS)&((x>EPS).sum(0)>=a.min_positive)&((x<=EPS).sum(0)>=a.min_positive)
   # Continuous descriptors with no zeros are allowed if nonconstant.
   valid[len(SMARTS):]=(np.std(x[:,len(SMARTS):],axis=0)>EPS)&(np.count_nonzero(x[:,len(SMARTS):]>EPS,axis=0)>=a.min_positive)
   available[ie]=valid
   for k,p in probes(b,f,x,z,a).items():decoded[k][ie]=p
   for k,view in [('S','s'),('F','v')]:
    zz=f[view][1][trusted];xx=z[trusted];r=np.full((len(NAMES),a.heatmap_pcs),np.nan)
    for j in range(min(a.heatmap_pcs,zz.shape[1])):
     for l in range(len(NAMES)):
      if valid[l]:r[l,j]=abs(rho(zz[:,j],xx[:,l]))
    heat[k].append(r)
   for k in MODELS:
    # Geometry audit fixed independently of target-selected hyperparameters.
    name={'Mixed':'Mixed/0.75','FG+S':'FG+S/0.25','FG+F':'FG+F/0.25','FG+Mixed':'FG+Mixed/0.25/0.75'}.get(k,k)
    if name not in D:continue
    dist=D[name][1][trusted];delta=abs(f['ye'][trusted,None]-f['yt'][None,:]);ix=np.argsort(dist,axis=1,kind='stable')
    for kn in [1,3,5,10]:
     ids=ix[:,:min(kn,len(f['yt']))];gaps[f'{k}/{kn}']+=np.take_along_axis(delta,ids,axis=1).mean(1).tolist()
    gaps[f'{k}/cliff']+=(np.take_along_axis(delta,ix[:,:1],axis=1).ravel()>=1).tolist()
   actual.append({'S':f['s'][0].shape[1],'F':f['v'][0].shape[1]});print(f'seed {seed} fold {fold+1}/{a.folds}',flush=True)
  hashes[str(seed)]=h.hexdigest();coverage.append(actual)
  mm={}
  for k,p in pred.items():
   if np.isfinite(p[d.trusted]).all():mm[k]=b.score(d.y[d.trusted],p[d.trusted])
  metric.append(mm)
  dr={}
  for k,p in decoded.items():
   vals=[];ns=[]
   for j in range(X.shape[1]):
    mask=d.trusted&available[:,j]&np.isfinite(p[:,j]);ns.append(int(mask.sum()))
    # Require at least 5 nonzero held-out observations and variation.
    vals.append(b.score(X[mask,j],p[mask,j])['R2'] if mask.sum()>=10 and (X[mask,j]>EPS).sum()>=a.min_positive and np.ptp(X[mask,j])>EPS else np.nan)
   dr[k]={'R2':vals,'n':ns}
  dec.append(dr)
  with np.errstate(invalid='ignore',divide='ignore'):
   hm.append({k:np.nansum(v,axis=0)/np.where(np.isfinite(v).sum(0)>0,np.isfinite(v).sum(0),np.nan) for k,v in heat.items()})
  smooth.append({k:float(np.mean(v)) for k,v in gaps.items() if v})
 common=set.intersection(*(set(m) for m in metric));result={'metrics':{k:{m:stat([r[k][m] for r in metric]) for m in ['R2','MAE','RMSE']} for k in sorted(common)},'probes':{k:{name:{'R2':stat([r[k]['R2'][j] for r in dec]),'n_eval_per_seed':[r[k]['n'][j] for r in dec]} for j,name in enumerate(NAMES)} for k in PROBES},'pc_abs_spearman':{k:[[stat([r[k][i,j] for r in hm])['mean'] for j in range(a.heatmap_pcs)] for i in range(len(NAMES))] for k in ['S','F']},'smoothness':{k:stat([r.get(k,np.nan) for r in smooth]) for k in sorted(set().union(*(set(r) for r in smooth)))},'selected_parameters':{k:dict(v) for k,v in selection.items()},'checks':{'partition_hashes':hashes,'zero_group_overlap':True,'actual_fold_dims':coverage}}
 pairs=[('FG+S','S'),('FG+F','F'),('FG+Mixed','Mixed'),('Mixed','Concat'),('FG+Mixed','FG')];result['paired_delta_R2']={f'{u} minus {v}':stat([r[u]['R2']-r[v]['R2'] for r in metric]) for u,v in pairs if {u,v}<=common};return result

def plot(r,a,path):
 plt.rcParams.update({'font.size':12,'axes.titlesize':14,'axes.labelsize':12,'axes.linewidth':1.3,'xtick.major.width':1.3,'ytick.major.width':1.3,'legend.fontsize':9})
 fig,ax=plt.subplots(3,3,figsize=(21,16),constrained_layout=True);ax=ax.ravel();M=r['metrics'];P=r['probes'];G=r['smoothness'];cov=r['descriptor_coverage']
 def bar(b,labels,stats,yl,colors=None):
  v=[np.nan if s['mean'] is None else s['mean'] for s in stats];e=[0 if s['sd'] is None else s['sd'] for s in stats];b.bar(range(len(v)),v,yerr=e,capsize=3,color=colors or [COL[i%len(COL)] for i in range(len(v))]);b.set_xticks(range(len(v)),labels,rotation=30,ha='right');b.set_ylabel(yl);b.axhline(0,color='.5',lw=.8)
 # Fixed chemical panel list chosen a priori, not selected by test performance.
 show=['ether','ester','hydroxyl','carbonyl','amide','imide','amine','nitrile','sulfone','aliphatic_CH2','frac_F','frac_Cl','aromatic_atom_frac','conjugated_bond_frac','backbone_rotatable_frac','tpsa_per_heavy','mr_per_heavy']
 ax[0].barh(range(len(show)),[cov[n]['positive_fraction'] for n in show],color=COL[2]);ax[0].set_yticks(range(len(show)),show,fontsize=9);ax[0].invert_yaxis();ax[0].set_xlim(0,1);ax[0].set_xlabel('Fraction of matched Items > 0')
 for i,k in [(1,'S'),(2,'F')]:
  v=np.array(r['pc_abs_spearman'][k],float)[[NAMES.index(n) for n in show]];im=ax[i].imshow(np.ma.masked_invalid(v),aspect='auto',vmin=0,vmax=1,cmap='viridis');ax[i].set_yticks(range(len(show)),show,fontsize=9);ax[i].set_xticks(range(a.heatmap_pcs),[f'PC{j+1}' for j in range(a.heatmap_pcs)],rotation=40);fig.colorbar(im,ax=ax[i],shrink=.8,label='Mean |Spearman ρ|')
 # Plot only probes evaluable for all displayed views, retaining negative R2.
 pnames=[n for n in show if all(P[k][n]['R2']['mean'] is not None for k in PROBES)]
 if pnames:
  v=np.array([[P[k][n]['R2']['mean'] for n in pnames] for k in PROBES[:2]+['Joint','Joint_PCA8']]);im=ax[3].imshow(v,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1);ax[3].set_yticks(range(4),['Structure','FTIR','Joint','Joint PCA8']);ax[3].set_xticks(range(len(pnames)),pnames,rotation=65,ha='right',fontsize=9);fig.colorbar(im,ax=ax[3],shrink=.8,label='Held-out decoding R² (clipped color)')
  v=np.array([[P[k][n]['R2']['mean'] for n in pnames] for k in PROBES[2:6]]);im=ax[4].imshow(v,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1);ax[4].set_yticks(range(4),['S shared','F shared','S private','F private']);ax[4].set_xticks(range(len(pnames)),pnames,rotation=65,ha='right',fontsize=9);fig.colorbar(im,ax=ax[4],shrink=.8,label='Held-out decoding R² (clipped color)')
 else:
  for b in ax[3:5]:b.text(.5,.5,'No descriptors pass support criterion',transform=b.transAxes,ha='center')
 keys=['S','F','FG','Concat','Mixed'];bar(ax[5],keys,[M[k]['R2'] for k in keys],'Item OOF R²');keys=['Mixed','FG+S','FG+F','FG+Mixed'];bar(ax[6],keys,[M[k]['R2'] for k in keys],'Item OOF R²');ax[6].axhline(M['Mixed']['R2']['mean'],color='.3',ls='--',lw=1)
 for i,k in enumerate(['S','F','FG','Mixed','FG+Mixed']):
  if f'{k}/1' not in G:continue
  v=[G[f'{k}/{j}'] for j in [1,3,5,10]];ax[7].errorbar([1,3,5,10],[s['mean'] for s in v],yerr=[s['sd'] for s in v],marker='o',capsize=2,lw=1.8,color=COL[i],label=k)
 ax[7].set_xlabel('k training neighbours');ax[7].set_ylabel('Mean absolute log₁₀ property gap');ax[7].legend(ncol=2)
 dims=[k for k in a.dims if f'PCA{k}' in M];v=[M[f'PCA{k}']['R2'] for k in dims];ax[8].errorbar(dims,[s['mean'] for s in v],yerr=[s['sd'] for s in v],marker='o',capsize=3,color=COL[3],label='Joint PCA');ax[8].axhline(M['PCA_full_fixed']['R2']['mean'],ls='--',color=COL[0],label='Full joint, fixed β');ax[8].set_xlabel('Retained joint PCA dimensions');ax[8].set_ylabel('Item OOF R²');ax[8].legend()
 titles=['Chemical descriptor coverage','Structure PC chemical associations','FTIR PC chemical associations','Held-out chemical decoding','Shared/private chemical decoding','Representation benchmark','Explicit chemistry fusion','Chemical neighbourhood smoothness','Joint PCA compression sweep']
 for i,b in enumerate(ax):b.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='medium');b.spines[['top','right']].set_visible(False);b.set_axisbelow(True);b.grid(axis='y',alpha=.13) if i not in [1,2,3,4] else None
 fig.suptitle('4_latent_5a | CO2 | Chemical latent probing\nD4 matched | A+B test | nested grouped KRR | periodic functional groups',fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def self_data(b,a):
 d,_=b.synthetic(a);rng=np.random.default_rng(11);pool=['*CC*','*OCC*','*NCCCCCC(=O)*','*CC(C(=O)OC)*','*CC(c1ccccc1)*','*C(F)(F)*','*CC(C#N)*','*Oc1ccc(*)cc1','*CC(O)*'];X=np.array([verified_describe(pool[i%len(pool)]) for i in range(len(d.ids))]);return d,X

def ref_check(root,a,r):
 p=root/'4_latent_5_outputs/4_latent_5_co2_local_geometry_alignment_audit.json'
 if not p.exists():p=root/'4_latent_5_co2_local_geometry_alignment_audit.json'
 if not p.exists() or a.self_test:return {'status':'not checked'}
 j=json.loads(p.read_text());c=j.get('checks',{});h={str(v['seed']):v['partition_hash'] for v in c} if isinstance(c,list) else c.get('partition_hashes',{});own=r['checks']['partition_hashes']
 if not isinstance(h,dict) or not h:return {'status':'reference format not recognized'}
 matches={s:h.get(s)==v for s,v in own.items() if s in h};return {'status':('matched' if all(matches.values()) else 'MISMATCH') if matches else 'no shared seeds','matches':matches}

def main():
 a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
 if not ap.exists() and not a.audit_json and (root/ap.name).exists():ap=root/ap.name;a.audit_json=str(ap)
 test=chemistry_tests()
 if a.descriptor_only:
  X,_=read_descriptors(ap);print(test, '\nReal descriptor matrix:',X.shape);return
 b=load(root/'4_latent_4b_paper_benchmark_reassessment.py')
 if a.self_test:
  a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.threads=2;a.poly_dim=5;a.ftir_dim=5;a.shared_dim=2;a.min_positive=2;a.dims=[2,4,8];a.dpi=110;a.alphas=[.1,1];a.gammas=[.5,1];a.heatmap_pcs=5
 with threadpool_limits(limits=a.threads):
  if a.self_test:d,X=self_data(b,a);source={'synthetic':True}
  else:d,_,source=b.read(a,root);X,_=read_descriptors(ap,d.ids)
  r=run(b,d,X,a)
 r.update(stage=STAGE,target='log10(CO2 permeability / Barrer)',config=vars(a),source=source,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB_test_items':int(d.trusted.sum()),'descriptors':len(NAMES)},descriptor_coverage={n:{'positive_fraction':float((X[:,i]>EPS).mean()),'mean':float(X[:,i].mean()),'sd':float(X[:,i].std())} for i,n in enumerate(NAMES)},descriptor_smarts=SMARTS,descriptor_names=NAMES,rdkit_version=rdBase.rdkitVersion,chemistry_checks=test,protocol={
  'cohort':'Same D4 corrected PSMILES as frozen structure encoder: B overrides only, D excluded, C in training, A+B scored. No descriptor failures silently dropped.',
  'descriptor':'Linear periodic 5/7 (9 if needed) oligomer, two attachment points; normalized unique SMARTS matches assigned to lowest repeat index, divided by repeat heavy atoms. Atom-additive central-repeat TPSA/MR and HBA/HBD counts; backbone shortest path including outgoing bond, Lipinski rotatable SMARTS proxy. Motifs overlap. Not stereochemical, bulk, or mesoscale measurements.',
  'probe':'Ridge fixed alpha, fit fold-local standardized latent coordinates and training descriptor labels only. Per-descriptor held-out pooled R2; rare/constant training targets excluded per fold and mask shared across probes. Heatmaps absolute Spearman per held-out fold, mean across folds/seeds, PC rank not identical axis across folds; descriptive only. Shared/private defined by training cross-covariance SVD, not PID; dimensions differ so decoding performance not information fraction.',
  'prediction':'Nested group-local PCA/scale/descriptor variance mask and KRR hyperparameters. S,F,Concat,Mixed as 4b. FG block standardized and median-normalized, extra weight selected inside inner CV. No inference beyond predictive complementarity. Joint PCA sweep fixed beta=.75, outer curves descriptive; full fixed comparator same coordinate normalization.',
  'smoothness':'Fixed beta=.75 and descriptor weight=.25, nearest training Item property gaps evaluated on held-out A+B; test labels not used to choose geometry. Missing fixed weight from custom grid skips corresponding diagnostic.',
  'limits':'No physical meaning inferred from target or chemical decoding alone; descriptors share source PSMILES with structure. Shortest-path proxy can be ambiguous for cyclic backbones; name-derived structures provisional. Five repeat/seed results dependent; continued research on same dataset. No large arrays saved.'})
 r['reference_5_check']=ref_check(root,a,r);out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_5a_self_test_outputs' if a.self_test else '4_latent_5a_outputs');out.mkdir(parents=True,exist_ok=True);stem='4_latent_5a_co2_chemical_latent_probing';plot(r,a,out/(stem+'.png'));j=out/(stem+'.json');j.write_text(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)',flush=True)

if __name__=='__main__':main()
