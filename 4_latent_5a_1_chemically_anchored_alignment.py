#!/usr/bin/env python
"""4_latent_5a_1: conditional FTIR audit and chemically anchored alignment.
Run alongside 4_latent_5a_chemical_latent_probing.py and 4_latent_4b_*.py.
No encoder retraining. Same D4 cohort, row-group splits, Item-level scoring.
Only one compact JSON and one PNG. See protocol in JSON for caveats.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_5a_1_chemically_anchored_alignment'
STEM='4_latent_5a_1_co2_chemically_anchored_alignment'
ANCHORS=['aromatic_atom_frac','ring_atom_frac','conjugated_bond_frac','aliphatic_CH2']
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']
EPS=1e-12

def parse():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('root','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+k)
 p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
 for k,v in {'seeds':[40,42,123,2025,2026],'dims':[2,4,8,16,24,32]}.items():p.add_argument('--'+k,nargs='+',type=int,default=v)
 for k,v in {'alphas':[.1,1,10],'gammas':[.25,1,4],'fg-weights':[.1,.25,.5],'betas':[.25,.5,.75],'ftir-weights':[0,.1,.25,.5],'strengths':[0,.25,.5,1]}.items():p.add_argument('--'+k,nargs='+',type=float,default=v)
 for k,v in {'folds':5,'inner-folds':4,'mapping-folds':4,'poly-dim':32,'ftir-dim':24,'threads':4,'batch-size':64,'dpi':600,'min-positive':5}.items():p.add_argument('--'+k,type=int,default=v)
 for k,v in {'mapping-alpha':10.,'mapping-rbf-alpha':.1,'mapping-rbf-gamma':1.,'probe-alpha':10.,'anchor-alpha':10.,'anchor-damping':.05}.items():p.add_argument('--'+k,type=float,default=v)
 p.add_argument('--self-test',action='store_true');p.add_argument('--descriptor-only',action='store_true')
 a=p.parse_args();a.skip_historical=True;a.skip_krr=False;a.alpha=10.;a.regressor='ridge';a.iterations=400
 for k in ('seeds','dims','alphas','gammas','fg_weights','betas','ftir_weights','strengths'):
  q=getattr(a,k)
  if not np.isfinite(q).all() or len(set(q))!=len(q):p.error('Invalid or duplicate '+k)
 if min(a.folds,a.inner_folds,a.mapping_folds)<2 or min(a.poly_dim,a.ftir_dim,a.threads,a.dpi,a.min_positive,a.batch_size,*a.dims)<1:p.error('Invalid dimensions/folds')
 if min(a.alphas+a.gammas+[a.mapping_alpha,a.mapping_rbf_alpha,a.mapping_rbf_gamma,a.probe_alpha,a.anchor_alpha,a.anchor_damping])<=0:p.error('Regularization/bandwidth must be positive')
 if not all(0<x<1 for x in a.fg_weights+a.betas) or not all(0<=x<=1 for x in a.ftir_weights+a.strengths) or 0 not in a.ftir_weights or 0 not in a.strengths or not any(x>0 for x in a.ftir_weights) or not any(x>0 for x in a.strengths):p.error('Require zero and positive FTIR weights/strengths')
 a.dims=sorted(a.dims);a.strengths=sorted(a.strengths);return a

def load(path,name):
 import importlib.util
 if not path.is_file():raise FileNotFoundError(path)
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def groups_by_descriptor(p):
 # Five disjoint groups covering exactly the preceding 35 descriptors.
 fg=list(p.SMARTS);top=['aromatic_atom_frac','ring_atom_frac','conjugated_bond_frac','branch_atom_frac','backbone_aromatic_frac'];flex=['backbone_atom_frac','backbone_rotatable_frac'];elem=[n for n in p.NAMES if n.startswith('frac_')];proxy=['tpsa_per_heavy','mr_per_heavy','hba_per_heavy','hbd_per_heavy']
 g={'Motifs':fg,'Elements':elem,'Topology':top,'Backbone':flex,'Proxies':proxy}
 assert sorted(sum(g.values(),[]))==sorted(p.NAMES);return g

def mix(*terms):return tuple(sum(w*d[j] for w,d in terms) for j in range(2))

def coords(pair):
 x,z=pair;d=cdist(x,x,'sqeuclidean');v=d[np.triu_indices(len(d),1)];v=v[v>EPS];s=np.sqrt(np.median(v)) if len(v) else 1.;return x/s,z/s

def erank(x):
 v=np.linalg.svd(x-x.mean(0),compute_uv=False)**2;v=v[v>EPS]
 if not len(v):return 0.
 v=v/v.sum();return float(np.exp(-np.sum(v*np.log(v))))

def fit_map(b,p,S,F,X,se,xe,mode,a):
 # Fit input preprocessing on mapper training subset; F output is expressed
 # in the common parent-fold FTIR PCA frame for consistent residual coordinates.
 if mode=='ridge':
  return _linear(b,p,S,F,X,se,xe,a)
 s,t=b.scale(S,se,0);x,z=p.columns(X,xe);D=mix((.5,b.distance(s,t)),(.5,b.distance(x,z)));K=np.exp(-a.mapping_rbf_gamma*D[0]);K.flat[::len(K)+1]+=a.mapping_rbf_alpha
 return F.mean(0)+np.exp(-a.mapping_rbf_gamma*D[1])@cho_solve(cho_factor(K,lower=True,check_finite=False),F-F.mean(0),check_finite=False)

def _linear(b,p,S,F,X,se,xe,a):
 s,t=coords(b.scale(S,se,0));x,z=coords(p.columns(X,xe));return Ridge(alpha=a.mapping_alpha).fit(np.c_[s,x],F).predict(np.c_[t,z])

def crossfit(b,p,f,X,Z,groups,mode,a,seed):
 S,se=f['s'];F,fe=f['v'];pred=np.full_like(F,np.nan);k=min(a.mapping_folds,len(np.unique(groups)))
 if k<2:raise ValueError('Insufficient groups for mapping crossfit')
 seen=np.zeros(len(F),int)
 for tr,te in b.splits(groups,seed,k):
  assert not set(groups[tr])&set(groups[te]);pred[te]=fit_map(b,p,S[tr],F[tr],X[tr],S[te],X[te],mode,a);seen[te]+=1
 assert (seen==1).all() and np.isfinite(pred).all()
 test=fit_map(b,p,S,F,X,se,Z,mode,a);return (pred,test),(F-pred,fe-test)

def anchor_views(b,p,f,X,Z,a,seed,mask):
 # Anchors are fixed candidate descriptors from the exploratory Stage5a.
 # Both decoders see training anchor labels only. Alignment transforms F toward
 # S-decoded anchor scores, never toward held-out descriptor labels.
 S,se=b.scale(*f['s'],0);F,fe=b.scale(*f['v'],1);rng=np.random.default_rng(seed)
 base=X[:,[p.NAMES.index(n) for n in ANCHORS]];sd=base.std(0);keep=sd>1e-10
 H=(base[:,keep]-base[:,keep].mean(0))/sd[keep];k=H.shape[1]
 if k==0:raise ValueError('No variable candidate anchors in train fold')
 allx,_=p.columns(X,Z);Q=rng.normal(size=(allx.shape[1],k));Q=np.linalg.qr(Q,mode='reduced')[0];R=allx@Q;R=(R-R.mean(0))/np.maximum(R.std(0),1e-10)
 targets={'chemical':H,'random':R,'shuffled':H[rng.permutation(len(H))]}
 true_s=Ridge(alpha=a.anchor_alpha).fit(S,H);true_f=Ridge(alpha=a.anchor_alpha).fit(F,H)
 true_target=(true_s.predict(S),true_s.predict(se));truth=(Z[:,[p.NAMES.index(n) for n in ANCHORS]][:,keep]-base[:,keep].mean(0))/sd[keep]
 diag={'anchor_count':k,'S_decode_sse':float(np.sum((true_target[1][mask]-truth[mask])**2)),'F_decode_sse':float(np.sum((true_f.predict(fe)[mask]-truth[mask])**2)),'anchor_truth_sst':float(np.sum(truth[mask]**2))}
 out={}; private_max=0.
 for name,h in targets.items():
  ds=Ridge(alpha=a.anchor_alpha).fit(S,h);df=Ridge(alpha=a.anchor_alpha).fit(F,h)
  W=df.coef_.T;U,s,Vt=np.linalg.svd(W,full_matrices=False);valid=s>max(EPS,float(s.max())*1e-10);U=U[:,valid];s=s[valid];Vt=Vt[valid]
  # Damped inverse on decoder row-space; orthogonal complement is unchanged.
  inv=(Vt.T*(s/(s*s+a.anchor_damping**2)))@U.T
  proj=U@U.T
  for strength in a.strengths:
   tr_delta=strength*(ds.predict(S)-df.predict(F))@inv;te_delta=strength*(ds.predict(se)-df.predict(fe))@inv
   change=max(float(np.max(abs(tr_delta-tr_delta@proj))),float(np.max(abs(te_delta-te_delta@proj))));private_max=max(private_max,change)
   assert change<1e-7,'Private complement changed'
   pair=(F+tr_delta,fe+te_delta);out[name,strength]=pair
   if name=='chemical':
    key=f'{strength:g}';diag[f'mismatch/{key}']=float(np.mean((true_target[1][mask]-true_f.predict(pair[1])[mask])**2) if mask.any() else 0.);diag[f'rank/{key}']=erank(pair[0]);diag[f'change/{key}']=float(np.mean(te_delta**2));diag[f'decode_sse/{key}']=float(np.sum((true_f.predict(pair[1])[mask]-truth[mask])**2))
 return out,diag,private_max

def build(b,p,d,f,X,Z,a,seed,diagnose=False):
 S,se=f['s'];F,fe=f['v'];groups=d.groups[np.searchsorted(d.ids,f['ti'])];assert not set(groups)&set(d.groups[np.searchsorted(d.ids,f['vi'])])
 s=b.distance(*b.scale(S,se,0));v=b.distance(*b.scale(F,fe,1));fg=b.distance(*p.columns(X,Z));D={};families=defaultdict(list)
 def add(fam,key,dist):
  if key in D:assert all(np.allclose(x,y) for x,y in zip(D[key],dist))
  else:D[key]=dist
  if key not in families[fam]:families[fam].append(key)
 add('S','S',s);add('F','F',v);add('FG','FG',fg)
 for name,ns in groups_by_descriptor(p).items():
  cols=[p.NAMES.index(n) for n in ns];g=b.distance(*p.columns(X[:,cols],Z[:,cols]));add(name,name,g)
  for w in a.fg_weights:add('S+'+name,f'S+{name}/{w:g}',mix((1-w,s),(w,g)))
 B={w:mix((1-w,s),(w,fg)) for w in a.fg_weights}
 for w,base in B.items():add('FG+S',f'FG+S/{w:g}',base)
 # Exact historical 5a FG+Mixed search grid for comparability.
 for beta in a.betas:
  add('Mixed',f'Mixed/{beta:g}',mix((beta,s),(1-beta,v)))
  for w in a.fg_weights:add('FG+Mixed_5a',f'FG+Mixed/{w:g}/{beta:g}',mix((w,fg),((1-w)*beta,s),((1-w)*(1-beta),v)))
 rng=np.random.default_rng(seed+817);mapping={m:crossfit(b,p,f,X,Z,groups,m,a,seed+947) for m in ['ridge','rbf']}
 views={'Full':(F,fe),'Random':(rng.normal(size=F.shape),rng.normal(size=fe.shape)),
        # Test control sampled from train reference only, no held-out row mixing.
        'Shuffled':(F[rng.permutation(len(F))],F[rng.integers(len(F),size=len(fe))])}
 for m,(expl,res) in mapping.items():views['Explained_'+m]=expl;views['Residual_'+m]=res
 anchors,ad,private=anchor_views(b,p,f,X,Z,a,seed+113,d.trusted[np.searchsorted(d.ids,f['vi'])])
 def add_fusion(name,fd):
  for w,base in B.items():
   # Explicit nonzero family and optional family with exact baseline endpoint.
   for t in a.ftir_weights:
    if t==0:add(name+'_optional',f'FG+S/{w:g}',base)
    else:
     key=f'{name}/{w:g}/{t:g}';dist=mix((1-t,base),(t,fd));add(name,key,dist);add(name+'_optional',key,dist)
 for name,pair in views.items():
  fd=b.distance(*b.scale(*pair,1));add_fusion(name,fd)
  if name not in ('Random','Shuffled'):add(name+'_only',name+'_only',fd)
 for (name,l),pair in anchors.items():
  key=f'Anchor_{name}_{l:g}';fd=b.distance(*pair)
  if l==0:assert all(np.allclose(x,y,rtol=1e-10,atol=1e-10) for x,y in zip(fd,v)), 'Zero strength must equal full FTIR geometry'
  add_fusion(key,fd)
  for cand in families[key]:add('Anchor_'+name+'_tuned',cand,D[cand])
 # Compact representation comparison uses a fixed identical geometry before PCA.
 for name,pair in [('Full',views['Full']),('Residual',views['Residual_ridge'])]:
  a1,a2=coords(b.scale(S,se,0));b1,b2=coords(p.columns(X,Z));c1,c2=coords(b.scale(*pair,1));w=[.45,.30,.25]
  x=np.c_[np.sqrt(w[0])*a1,np.sqrt(w[1])*b1,np.sqrt(w[2])*c1];z=np.c_[np.sqrt(w[0])*a2,np.sqrt(w[1])*b2,np.sqrt(w[2])*c2]
  add('Compact_'+name+'_full','Compact_'+name+'_full',b.distance(x,z));pc=b.pca(x,min(max(a.dims),x.shape[1]));xx,zz=pc.transform(x),pc.transform(z)
  for k in a.dims:
   if k<=xx.shape[1]:add(f'Compact_{name}_{k}',f'Compact_{name}_{k}',b.distance(xx[:,:k],zz[:,:k]))
 if not diagnose:return D,families,None
 # Diagnostic maps, probes, and geometry; all targets used here only for scoring.
 diagnostic={'anchor':ad,'private_error':private,'views':views,'anchor_views':anchors,'mapping':mapping}
 return D,families,diagnostic

def tune(b,a,inner):
 loss=defaultdict(float);fam=None
 for f,D,F in inner:
  if fam is None:fam={k:list(v) for k,v in F.items()}
  else:fam={k:[n for n in v if n in D] for k,v in fam.items() if k in F};fam={k:v for k,v in fam.items() if v}
  for n,d in D.items():
   for g in a.gammas:
    for al in a.alphas:
     pred=b.kp(d,f['yt'],g,al);loss[n,g,al]+=float(np.sum((f['ye']-pred)**2))
 # Same tie-breaking as 5a. Prefer zero-FTIR if numerical tie.
 return {k:min(((n,g,al) for n in v for g in a.gammas for al in a.alphas),key=lambda z:(round(loss[z],12),-z[2],not z[0].startswith('FG+S/'),str(z))) for k,v in fam.items()}

def run(b,p,d,X,a):
 allmetrics=[];allmapping=[];allprobes=[];allgeom=[];allanchor=[];hashes={};sel=defaultdict(Counter);max_private=0.;coverage=[]
 probe_names=['Full','Explained_ridge','Residual_ridge','Explained_rbf','Residual_rbf'];modes=['ridge','rbf']
 for seed in a.seeds:
  preds={};decoded={k:np.full_like(X,np.nan) for k in probe_names};validmask=np.zeros_like(X,dtype=bool);maps=defaultdict(lambda:np.zeros(4));geo=defaultdict(list);anchor=defaultdict(list);h=hashlib.sha256();dims=[]
  for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
   assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);h.update(np.asarray(te,dtype='<i8').tobytes())
   def get(t,v):
    f=d.features(t,v,a,'item');it=np.searchsorted(d.ids,f['ti']);ie=np.searchsorted(d.ids,f['vi']);return f,it,ie
   f,it,ie=get(tr,te);x,z=X[it],X[ie];trusted=d.trusted[ie];base_seed=seed+1009*(fold+1)
   D,F,diag=build(b,p,d,f,x,z,a,base_seed,True);inner=[]
   for j,(t,v) in enumerate(b.splits(d.rg[tr],base_seed,a.inner_folds)):
    tt,vv=tr[t],tr[v];assert not set(d.rg[tt])&set(d.rg[vv]) and not set(d.rg[vv])&set(d.rg[te]);fi,ii,iv=get(tt,vv);Di,Fi,_=build(b,p,d,fi,X[ii],X[iv],a,base_seed+7919*(j+1));inner.append((fi,Di,Fi))
   selected=tune(b,a,inner)
   for k,(n,g,al) in selected.items():
    if n not in D:continue
    preds.setdefault(k,np.full(len(d.ids),np.nan))[ie]=b.kp(D[n],f['yt'],g,al);sel[k][f'{n};g={g:g};a={al:g}']+=1
   # Mapping Q2 normalized by fold-training mean reference, in PCA coords.
   Ft,Fe=f['v'];mask=trusted
   for mode,(ex,res) in diag['mapping'].items():
    scale=np.maximum(Ft.std(0),1e-10);diff=res[1][mask]/scale;ref=(Fe[mask]-Ft.mean(0))/scale
    maps[mode]+=np.array([np.sum(diff**2),np.sum(ref**2),np.sum((res[0]/scale)**2),res[0].size])
   valid=(x.std(0)>EPS)&((x>EPS).sum(0)>=a.min_positive)&((x<=EPS).sum(0)>=a.min_positive);valid[len(p.SMARTS):]=(x[:,len(p.SMARTS):].std(0)>EPS)&((x[:,len(p.SMARTS):]>EPS).sum(0)>=a.min_positive);validmask[ie]=valid
   for k in probe_names:
    t,v=p.columns(*diag['views'][k]);decoded[k][ie]=Ridge(alpha=a.probe_alpha).fit(t,x).predict(v)
   for k,v in diag['anchor'].items():anchor[k].append(v)
   max_private=max(max_private,diag['private_error'])
   # Fixed geometry audit independent of selected property hyperparameters.
   fixed=mix((.75,b.distance(*b.scale(*f['s'],0))),(.25,b.distance(*p.columns(x,z))))
   for name,dd in [('FG+S',fixed)]+[(f'Chemical/{l:g}',mix((.75,fixed),(.25,b.distance(*pair)))) for (name,l),pair in diag['anchor_views'].items() if name=='chemical']:
    ii=np.argsort(dd[1][mask],axis=1,kind='stable');gap=abs(f['ye'][mask,None]-f['yt'][None,:]);near=np.take_along_axis(gap,ii[:,:5],axis=1);geo[name+'/top1'].extend(near[:,0].tolist());geo[name+'/top5'].extend(near.mean(1).tolist());geo[name+'/cliff'].extend((near[:,0]>=1).tolist())
   dims.append([Ft.shape[1],f['s'][0].shape[1]]);print(f'seed {seed} fold {fold+1}/{a.folds} | {len(D)} candidates',flush=True)
  hashes[str(seed)]=h.hexdigest();coverage.append(dims)
  mm={k:b.score(d.y[d.trusted],v[d.trusted]) for k,v in preds.items() if np.isfinite(v[d.trusted]).all()};allmetrics.append(mm)
  allmapping.append({m:{'Q2':float(1-v[0]/max(v[1],EPS)),'crossfit_train_NMSE':float(v[2]/max(v[3],1))} for m,v in maps.items()})
  pr={}
  for k,v in decoded.items():
   pr[k]={}
   for j,name in enumerate(p.NAMES):
    mask=d.trusted&validmask[:,j]&np.isfinite(v[:,j]);pr[k][name]=b.score(X[mask,j],v[mask,j])['R2'] if mask.sum()>=10 and (X[mask,j]>EPS).sum()>=a.min_positive and np.ptp(X[mask,j])>EPS else np.nan
  allprobes.append(pr);allgeom.append({k:float(np.mean(v)) for k,v in geo.items() if v})
  aa={k:float(np.mean(v)) for k,v in anchor.items() if not k.endswith('_sse') and k!='anchor_truth_sst' and not k.startswith('decode_sse/')};sst=sum(anchor['anchor_truth_sst']);aa.update({'S_anchor_Q2':1-sum(anchor['S_decode_sse'])/max(sst,EPS),'F_anchor_Q2':1-sum(anchor['F_decode_sse'])/max(sst,EPS)})
  for l in a.strengths:aa[f'F_anchor_Q2/{l:g}']=1-sum(anchor[f'decode_sse/{l:g}'])/max(sst,EPS)
  allanchor.append(aa)
 common=set.intersection(*(set(m) for m in allmetrics));metrics={k:{m:p.stat([r[k][m] for r in allmetrics]) for m in ('R2','MAE','RMSE')} for k in sorted(common)}
 pairs={k+' minus FG+S':(k,'FG+S') for k in common if k not in ('FG+S',) and (k.startswith(('Full','Residual','Explained','Random','Shuffled','Anchor','FG+Mixed')) and not k.endswith('_only'))}
 pairs.update({'Residual_ridge minus Full':('Residual_ridge','Full'),'Residual_rbf minus Full':('Residual_rbf','Full'),'Anchor chemical minus random':('Anchor_chemical_tuned','Anchor_random_tuned'),'Anchor chemical minus shuffled':('Anchor_chemical_tuned','Anchor_shuffled_tuned')})
 delta={name:{m:p.stat([r[u][m]-r[v][m] for r in allmetrics]) for m in ('R2','MAE')} for name,(u,v) in pairs.items() if {u,v}<=common}
 return {'metrics':metrics,'paired_delta':delta,'mapping':{m:{k:p.stat([r[m][k] for r in allmapping]) for k in allmapping[0][m]} for m in modes},'chemical_probes':{k:{n:p.stat([r[k][n] for r in allprobes]) for n in p.NAMES} for k in probe_names},'anchor_diagnostics':{k:p.stat([r[k] for r in allanchor]) for k in allanchor[0]},'geometry':{k:p.stat([r[k] for r in allgeom]) for k in allgeom[0]},'selected_parameters':{k:dict(v) for k,v in sel.items() if k in common},'zero_FTIR_fraction':{k:sum(v for n,v in sel[k].items() if n.startswith('FG+S/'))/sum(sel[k].values()) for k in common if k.endswith('_optional')},'checks':{'partition_hashes':hashes,'zero_group_overlap':True,'crossfit_group_isolation':True,'zero_strength_full_geometry':True,'max_private_update_error':max_private,'actual_fold_dims_F_S':coverage}}

def plot(r,a,path):
 plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':12,'axes.linewidth':1.4,'xtick.major.width':1.3,'ytick.major.width':1.3,'legend.fontsize':9})
 fig,ax=plt.subplots(3,3,figsize=(20,15),constrained_layout=True);ax=ax.ravel();M=r['metrics'];A=r['anchor_diagnostics'];G=r['geometry'];P=r['chemical_probes'];D=r['paired_delta']
 def bar(b,keys,vals,yl):
  b.bar(range(len(keys)),[s['mean'] for s in vals],yerr=[s['sd'] for s in vals],color=[COL[i%len(COL)] for i in range(len(keys))],capsize=3);b.set_xticks(range(len(keys)),keys,rotation=30,ha='right');b.set_ylabel(yl);b.axhline(0,color='.4',lw=.8)
 def metric(b,keys,labels=None):bar(b,labels or keys,[M[k]['R2'] for k in keys],'Item OOF R²')
 gs=['Motifs','Elements','Topology','Backbone','Proxies'];xx=np.arange(len(gs));
 for i,prefix in enumerate(['','S+']):
  v=[M[prefix+k]['R2'] for k in gs];ax[0].bar(xx+(i-.5)*.35,[s['mean'] for s in v],.33,yerr=[s['sd'] for s in v],capsize=2,label='Group only' if not prefix else 'S + group',color=COL[i])
 ax[0].axhline(M['FG+S']['R2']['mean'],ls='--',color=COL[4],label='S + all FG');ax[0].set_xticks(xx,gs,rotation=30,ha='right');ax[0].set_ylabel('Item OOF R²');ax[0].legend()
 bar(ax[1],['Ridge','RBF'],[r['mapping'][m]['Q2'] for m in ['ridge','rbf']],'Held-out FTIR mapping Q²')
 show=['ether','ester','carbonyl','amide','aliphatic_CH2','aromatic_atom_frac','conjugated_bond_frac','backbone_rotatable_frac','tpsa_per_heavy','hbd_per_heavy'];show=[n for n in show if P['Full'][n]['mean'] is not None];pk=['Full','Explained_ridge','Residual_ridge','Explained_rbf','Residual_rbf']
 if show:
  im=ax[2].imshow(np.array([[P[k][n]['mean'] for n in show] for k in pk],float),aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r');ax[2].set_xticks(range(len(show)),show,rotation=65,ha='right',fontsize=9);ax[2].set_yticks(range(len(pk)),['Full','Expl. L','Resid. L','Expl. RBF','Resid. RBF']);fig.colorbar(im,ax=ax[2],shrink=.8,label='Decoding R² (clipped color)')
 else:ax[2].text(.5,.5,'No descriptors meet support criterion',ha='center',transform=ax[2].transAxes)
 metric(ax[3],['F','Explained_ridge_only','Residual_ridge_only','Explained_rbf_only','Residual_rbf_only'],['Full','Expl. L','Resid. L','Expl. RBF','Resid. RBF'])
 keys=['Full','Explained_ridge','Residual_ridge','Explained_rbf','Residual_rbf','Random','Shuffled'];bar(ax[4],['Full','Expl. L','Resid. L','Expl. RBF','Resid. RBF','Random','Shuffled'],[D[k+' minus FG+S']['R2'] for k in keys],'Paired ΔR² vs FG+S');ax[4].text(.02,.97,'Positive FTIR weights only',transform=ax[4].transAxes,va='top',fontsize=9)
 keys=['FG+S','FG+Mixed_5a','Full_optional','Residual_ridge_optional','Residual_rbf_optional','Anchor_chemical_tuned','Anchor_random_tuned','Anchor_shuffled_tuned'];metric(ax[5],keys,['FG+S','5a triple','Full opt.','Resid. L opt.','Resid. RBF opt.','Chemical','Random','Shuffled'])
 for i,name in enumerate(['chemical','random','shuffled']):
  vv=[M[f'Anchor_{name}_{l:g}']['R2'] for l in a.strengths];ax[6].errorbar(a.strengths,[s['mean'] for s in vv],yerr=[s['sd'] for s in vv],marker='o',capsize=2,label=name,color=COL[i]);
 ax[6].axhline(M['FG+S']['R2']['mean'],ls='--',color='.5',label='FG+S');ax[6].set_xlabel('Alignment strength');ax[6].set_ylabel('Item OOF R²');ax[6].legend()
 for i,kind in enumerate(['top1','top5']):
  vv=[G[f'Chemical/{l:g}/{kind}'] for l in a.strengths];ax[7].errorbar(a.strengths,[s['mean'] for s in vv],yerr=[s['sd'] for s in vv],marker='o',capsize=2,color=COL[i],label=kind)
 ax[7].set_xlabel('Chemical alignment strength');ax[7].set_ylabel('Mean absolute property gap');ax[7].legend(loc='upper left');t=ax[7].twinx();t.plot(a.strengths,[A[f'rank/{l:g}']['mean'] for l in a.strengths],marker='s',ls='--',color=COL[3],label='FTIR effective rank');t.set_ylabel('FTIR effective rank',color=COL[3]);t.legend(loc='lower right')
 for i,name in enumerate(['Full','Residual']):
  ds=[k for k in a.dims if f'Compact_{name}_{k}' in M];vv=[M[f'Compact_{name}_{k}']['R2'] for k in ds];ax[8].errorbar(ds,[s['mean'] for s in vv],yerr=[s['sd'] for s in vv],marker='o',capsize=2,color=COL[i],label=name);ax[8].axhline(M[f'Compact_{name}_full']['R2']['mean'],color=COL[i],ls='--',alpha=.65)
 ax[8].set_xlabel('Retained joint PCA dimensions');ax[8].set_ylabel('Item OOF R²');ax[8].legend()
 titles=['Explicit chemistry ablation','Conditional spectral reconstruction','Chemical decoding of residuals','Spectral component prediction','Conditional FTIR contribution','Optional FTIR and anchor controls','Chemical alignment strength','Local geometry and rank','Compact representation sweep']
 for i,b in enumerate(ax):b.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='medium');b.spines[['top','right']].set_visible(False);b.set_axisbelow(True);b.grid(axis='y',alpha=.13) if i!=2 else None
 fig.suptitle('4_latent_5a_1 | CO2 | Chemically anchored alignment\nD4 matched | A+B test | nested grouped KRR | cross-fitted FTIR residuals',fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def main():
 a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','latent4b_5a1');p=load(root/'4_latent_5a_chemical_latent_probing.py','latent5a_5a1');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
 if not ap.exists() and not a.audit_json and (root/ap.name).exists():ap=root/ap.name
 a.audit_json=str(ap);test=p.chemistry_tests()
 if a.descriptor_only:
  X,_=p.read_descriptors(ap);print(test,'\nDescriptor matrix',X.shape);return
 if a.self_test:
  a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.mapping_folds=3;a.threads=2;a.poly_dim=5;a.ftir_dim=5;a.min_positive=2;a.dims=[2,4,8];a.alphas=[.1,1];a.gammas=[.5,1];a.fg_weights=[.1,.25];a.ftir_weights=[0,.25,.5];a.strengths=[0,.5,1];a.dpi=110
 with threadpool_limits(limits=a.threads):
  if a.self_test:d,X=p.self_data(b,a);src={'synthetic':True}
  else:d,_,src=b.read(a,root);X,_=p.read_descriptors(ap,d.ids)
  assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all();r=run(b,p,d,X,a)
 r.update(stage=STAGE,target='log10(CO2 permeability / Barrer)',config=vars(a),source=src,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB_test_items':int(d.trusted.sum())},descriptor_groups=groups_by_descriptor(p),candidate_anchors=ANCHORS,chemistry_checks=test,protocol={
  'selection':'Same 4b/5a strict union-group row splits, item centroids, A+B scored, nested KRR MSE selection. D excluded, C may train. Exact 5a FG+S and FG+Mixed candidate grids. Optional model weight zero is exact FG+S candidate. Mandatory positive controls separately reported. All folds see same cohort; never select using outer labels.',
  'mapping':'Cross-fit structure+FG -> FTIR PCA scores within each parent train fold with group isolation. PCA frame fixed within parent (unsupervised parent train fit), input scaling refit within mapping subfolds. Outer/inner held-out mapped using full parent train. Fixed mapper hyperparameters; not selected on outer labels. Q2 uses fold-training standardized error and fold-training mean reference. Crossfit vs full-parent fit may cause distribution differences. Residual is model-dependent, not unique information/PID.',
  'anchors':'Four fixed candidate chemistry anchors inspired by exploratory 5a; remove zero variance training anchors only. Ridge decoders trained on parent train; F correction towards S-decoded scores via damped inverse in F decoder row-space; no held-out anchor labels used in transformation. Orthogonal private component unchanged in pre-distance coordinates. Controls use random projections of standardized FG or shuffled paired anchor targets in train. Not evidence of new information or causal chemistry. Anchor Q2 uses train-mean reference.',
  'controls':'Random iid same raw FTIR dimensions; shuffle training rows with independently sampled training-reference rows for test; both use same positive weights and KRR grid. No test-test permutation or target use. One random realization per fold; seed-dependent descriptive controls, not permutation p-values.',
  'geometry':'Anchor strength audit uses fixed .75*(.75 S+.25 FG)+.25 transformed F distance, separately shows FG+S smoothness in JSON. Prediction uses S+FG+F and nested weights. Effective rank on training F; private identity measured before later distance normalization. Top1/top5 labels only for evaluation.',
  'compact':'Fixed .45 S/.30 FG/.25 F calibrated coordinates; raw or ridge residual FTIR. PCA fit on parent training features; dimensions compared to same fixed full representation. Outer sweep exploratory, not a selected unbiased best dimension.',
  'limits':'Repeated folds/seeds dependent; same CO2 dataset used for exploratory anchor selection in preceding stage. No guarantee of physical/mesoscale semantics. No encoder optimization or nonlinear residual mapper tuning; no claims of information-theoretic synergy. Compact JSON omits sample arrays.'})
 ref=root/'4_latent_5a_outputs/4_latent_5a_co2_chemical_latent_probing.json'
 if not ref.exists():ref=root/ref.name
 if ref.exists() and not a.self_test:
  old=json.loads(ref.read_text());hh=old.get('checks',{}).get('partition_hashes',{});matches={s:hh[s]==v for s,v in r['checks']['partition_hashes'].items() if s in hh};r['reference_5a_check']={'matches':matches,'status':'matched' if matches and all(matches.values()) else ('MISMATCH' if matches else 'no shared seeds')}
  if matches and not all(matches.values()):print('WARNING: previous 5a split hash mismatch',flush=True)
  r['reference_5a_check']['FG+S_mean_R2_previous']=old.get('metrics',{}).get('FG+S',{}).get('R2',{}).get('mean')
 else:r['reference_5a_check']={'status':'not checked'}
 out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_5a_1_self_test_outputs' if a.self_test else '4_latent_5a_1_outputs');out.mkdir(parents=True,exist_ok=True);plot(r,a,out/(STEM+'.png'));j=out/(STEM+'.json');j.write_text(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)',flush=True)

if __name__=='__main__':main()
