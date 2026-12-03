#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_14b | Does Polymer recover FTIR variation beyond FUNCTIONAL GROUP COUNTS?

Scientific design
-----------------
1. Count-controlled prediction: model G (8 predefined FG counts, with presence),
   C=RDKit Morgan 2048->24D PCA, S=frozen Polymer->24D PCA, and combinations
   G, C, S, G+C, G+S, G+C+S, G+C64, G+C64+S. All feature scaling/PCA, alpha
   selection and FTIR scaling are inside polymer-held-out training folds.
   S|G,C = held-out spectral R2(G+C+S) - R2(G+C) is a MODEL-conditional gain;
   it is not information-theoretic uniqueness or proof of physical causation.
2. Exact FG-count matched pairs: for pairs with IDENTICAL counts of ALL eight
   groups AND in the SAME held-out outer fold, compare measured FTIR differences
   with predicted FTIR differences. R2_delta = 1 - SSE(Delta_F - Delta_Fhat)
   / SSE(Delta_F). This assesses variation AFTER specified FG counts are fixed.
   Count matching controls only listed motifs, NOT chain architecture, molecular
   weight, repeat-unit context, experimental provenance or all chemical groups.
3. Negative control: shuffle S among training polymers WITH THE SAME entire
   FG-count signature, keeping test S intact; no held-out FTIR used for matching.
   May be weak if most signature groups are singletons; shuffle coverage logged.
4. RDKit 64D sensitivity; seed-stability and polymer-group bootstrap CIs.
5. No CO2 labels used: target flag only selects the same Bath CO2 cohort.

Requirements (put in the polybench2026 root):
  4_latent_14a_shared_unique_ftir_recoverability_audit.py
  4_latent_13c_spectral_property_cliffs_audit.py
  4_latent_13d_identity_property_spectral_information_audit.py
  Optionally, 2_spec_3_polymer_rep_fusion.py + weight/1r_a_polymer_encoder.pt
  (or supply a verified --embedding-npz with Item and S arrays).

Usage:
  python 4_latent_14b_functional_group_count_control_audit.py --threads 4
  python 4_latent_14b_functional_group_count_control_audit.py --embedding-npz my_S.npz --threads 4
  python 4_latent_14b_functional_group_count_control_audit.py --self-test

CPU, tqdm, exactly one 3x3 PNG and one JSON (<10MB):
  4_latent_14b_outputs/4_latent_14b_functional_group_count_control_audit.png
  4_latent_14b_outputs/4_latent_14b_functional_group_count_control_audit.json
"""
from __future__ import annotations
import argparse, importlib.util, json, os, sys, tempfile, warnings
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

NAME='4_latent_14b_functional_group_count_control_audit'
MAX_JSON_BYTES=10_000_000
FG_TYPES=('Carbonyl','Ester','Amide','Ether','Hydroxyl','Aromatic rings','Nitrile','Sulfonyl')
# Does not imply disjoint chemical groups; e.g. ester carbonyl counts as carbonyl.
SMARTS={
 'Carbonyl':'[CX3]=[OX1]',
 'Ester':'[CX3](=[OX1])[OX2H0]',
 'Amide':'[NX3][CX3](=[OX1])',
 'Ether':'[OX2]([#6])[#6]',
 'Hydroxyl':'[OX2H]',
 'Nitrile':'[CX2]#[NX1]',
 'Sulfonyl':'[SX4](=[OX1])(=[OX1])',
}
WINDEF=[('400–750',400,750),('750–1000',750,1000),('1000–1250',1000,1250),
 ('1250–1500',1250,1500),('1500–1800',1500,1800),('1800–2200',1800,2200),
 ('2200–2800',2200,2800),('2800–3100',2800,3100),('3100–3600',3100,3600),
 ('3600–4100',3600,4100)]
FOCUS=['1000–1250','1500–1800','2800–3100','3100–3600']
MODELS=('G','C','S','GC','GS','GCS','GC64','GCS64')
COL={'C':'#527DA6','S':'#B88E52','G':'#7F95A4','GC':'#4F8CAB',
     'GS':'#B79A68','GCS':'#238C80','GC64':'#8C9BA8','GCS64':'#8276A6',
     'NEG':'#B26664','MUTED':'#788591','GRID':'#E8ECF0','PURPLE':'#8075A5'}


def args_parse():
 p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 p.add_argument('--input-dir',default=None)
 p.add_argument('--output-dir',default=None)
 p.add_argument('--embedding-npz',default=None,help='Preferred verified Polymer embeddings, NPZ keys Item and S')
 p.add_argument('--checkpoint',default=None)
 p.add_argument('--batch-size',type=int,default=64)
 p.add_argument('--target',default='CO2')
 p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026])
 p.add_argument('--folds',type=int,default=5)
 p.add_argument('--inner-folds',type=int,default=3)
 p.add_argument('--c-dim',type=int,default=24)
 p.add_argument('--s-dim',type=int,default=24)
 p.add_argument('--wide-c-dim',type=int,default=64)
 p.add_argument('--alphas',type=float,nargs='+',default=[.1,1.,10.,100.])
 p.add_argument('--bootstrap',type=int,default=2000)
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
 p.add_argument('--dpi',type=int,default=230)
 p.add_argument('--self-test',action='store_true')
 a=p.parse_args()
 if len(a.seeds)!=len(set(a.seeds)) or a.folds<=a.inner_folds or a.inner_folds<2:
  p.error('Require distinct seeds and folds > inner-folds >= 2')
 if min(a.alphas)<=0 or min(a.c_dim,a.s_dim,a.wide_c_dim,a.threads,a.dpi)<1:
  p.error('Dimensions, threads, DPI and alphas must be positive')
 a.encoder_mode='require'
 return a


def import_script(path,modname):
 if not path.is_file():raise FileNotFoundError(f'Missing required helper {path}')
 spec=importlib.util.spec_from_file_location(modname,path)
 m=importlib.util.module_from_spec(spec);sys.modules[modname]=m;spec.loader.exec_module(m)
 return m


def serial(x):
 if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 if isinstance(x,np.ndarray):return serial(x.tolist())
 if isinstance(x,(np.integer,)):return int(x)
 if isinstance(x,(np.floating,float)):
  y=float(x);return round(y,6) if np.isfinite(y) else None
 if isinstance(x,(np.bool_,)):return bool(x)
 return x


def fg_count_matrix(tab,groups):
 from rdkit import Chem, RDLogger
 from rdkit.Chem import rdMolDescriptors
 pats={k:Chem.MolFromSmarts(v) for k,v in SMARTS.items()}
 smi=tab.drop_duplicates('Item').set_index('Item').get('SMILES')
 if smi is None:raise RuntimeError('Cannot audit FG counts: Dataset missing SMILES column')
 raw=np.zeros((len(groups),len(FG_TYPES)),np.int32); invalid=[]
 prev=RDLogger.logger().level if hasattr(RDLogger.logger(),'level') else None
 RDLogger.DisableLog('rdApp.error')
 try:
  for i,g in enumerate(groups):
   if g not in smi.index:invalid.append(str(g));continue
   mol=Chem.MolFromSmiles(str(smi.loc[g]))
   if mol is None:invalid.append(str(g));continue
   for j,k in enumerate(FG_TYPES):
    if k=='Aromatic rings':raw[i,j]=int(rdMolDescriptors.CalcNumAromaticRings(mol))
    else:raw[i,j]=len(mol.GetSubstructMatches(pats[k],uniquify=True))
 finally:RDLogger.EnableLog('rdApp.error')
 if invalid:raise ValueError('FG count parsing failed for matched polymers: '+', '.join(invalid[:12]))
 # Continuous exact counts plus binary presence and capped count-nonlinearity.
 # A G-only linear model is an ADJUSTMENT MODEL, not an exact statistical control.
 G=np.column_stack([raw, (raw>0).astype(float), np.maximum(raw-1,0)])
 return raw,G,{'labels':list(FG_TYPES),
   'smarts':{**SMARTS,'Aromatic rings':'RDKit CalcNumAromaticRings'},
   'non_disjoint_motifs':True,
   'n_positive':{k:int(np.sum(raw[:,j]>0)) for j,k in enumerate(FG_TYPES)},
   'max_count':{k:int(raw[:,j].max()) for j,k in enumerate(FG_TYPES)}}


def signature_diagnostic(counts,groups):
 """Purely structural; all-cohort summary allowed, does not use any FTIR values."""
 n=len(groups)
 profiles={}
 variants={'Exact all 8 FGs':tuple(range(8)),
           'Exact 6 common FGs':tuple(range(6)),
           'Carbonyl count only':(0,),
           'Aromatic count only':(5,)}
 for name,cols in variants.items():
  bucket=defaultdict(list)
  for i,row in enumerate(counts):bucket[tuple(int(row[j]) for j in cols)].append(i)
  eligible=[v for v in bucket.values() if len(v)>1]
  n_pairs=sum(len(v)*(len(v)-1)//2 for v in eligible)
  profiles[name]={'n_signatures':len(bucket),
     'n_matchable_polymers':sum(len(v) for v in eligible),
     'n_possible_pairs':int(n_pairs),'fraction_matchable':sum(len(v) for v in eligible)/n,
     'signature_group_sizes':sorted([len(v) for v in bucket.values()],reverse=True)}
 return profiles


def scale_G(train,test):
 # Keep exact FG count information; discard train-constant columns, including
 # train-constant counts; no test-time statistics used.
 z=np.std(train,axis=0)
 keep=z>1e-8
 if not np.any(keep):return np.zeros((len(train),1)),np.zeros((len(test),1))
 ss=StandardScaler().fit(train[:,keep]);return ss.transform(train[:,keep]),ss.transform(test[:,keep])


def views(G,C,S,tr,te,a,key,base):
 gt,ge=scale_G(G[tr],G[te])
 c,ce=base.embed_view(C[tr],C[te],a.c_dim,key+11)
 s,se=base.embed_view(S[tr],S[te],a.s_dim,key+29)
 cw,cwe=base.embed_view(C[tr],C[te],a.wide_c_dim,key+47)
 return {'G':(gt,ge),'C':(c,ce),'S':(s,se),
         'GC':(np.c_[gt,c],np.c_[ge,ce]),
         'GS':(np.c_[gt,s],np.c_[ge,se]),
         'GCS':(np.c_[gt,c,s],np.c_[ge,ce,se]),
         'GC64':(np.c_[gt,cw],np.c_[ge,cwe]),
         'GCS64':(np.c_[gt,cw,s],np.c_[ge,cwe,se])}


def fit_band(x,y,xt,alphas,choices,wins):
 out=np.zeros((len(xt),y.shape[1]))
 for ai in set(int(i) for i in choices):
  z=Ridge(alpha=float(alphas[ai])).fit(x,y).predict(xt)
  for j,w in enumerate(wins):
   if choices[j]==ai:out[:,w['idx']]=z[:,w['idx']]
 return out


def choose_alphas(G,C,S,F,tr,wins,a,seed,base):
 scores={m:np.zeros((len(a.alphas),len(wins))) for m in MODELS}
 kf=KFold(n_splits=a.inner_folds,shuffle=True,random_state=int(seed%2_147_483_647))
 for it,(itr,iva) in enumerate(kf.split(tr)):
  ti,tv=tr[itr],tr[iva]
  v=views(G,C,S,ti,tv,a,seed+it*101,base)
  y,z,*_=base.scale_spectra(F[ti],F[tv])
  for m,(x,xt) in v.items():
   for ai,alpha in enumerate(a.alphas):
    p=Ridge(alpha=float(alpha)).fit(x,y).predict(xt)
    for k,w in enumerate(wins):
     scores[m][ai,k]+=float(np.sum((z[:,w['idx']]-p[:,w['idx']])**2))
 return {m:np.argmin(z,axis=0) for m,z in scores.items()}


def within_signature_shuffle(X,Gsignature,seed):
 rng=np.random.default_rng(int(seed));perm=np.arange(len(X));changed=0;eligible=0
 for sig in set(Gsignature):
  idx=np.flatnonzero(np.array([x==sig for x in Gsignature]))
  if len(idx)>=2:
   eligible+=len(idx)
   pi=rng.permutation(idx)
   if np.array_equal(pi,idx):pi=np.roll(idx,1)
   perm[idx]=pi
   changed+=np.count_nonzero(pi!=idx)
 return X[perm],{'n_train_eligible':eligible,'n_train_changed':changed,
                  'fraction_train_changed':changed/len(X)}


def pair_delta_audit(std_obs,std_pred,fold_id,signatures,wins,seeds):
 """Pairs must occur in the SAME held-out fold, preserving common scaling & fit."""
 ns,n,nwave=std_obs.shape
 by_signature=defaultdict(lambda:defaultdict(lambda:{'null':[],**{m:[] for m in ('G','GC','GS','GCS','GC64','GCS64')}}))
 pair_r={'null':np.zeros((ns,len(wins))),**{m:np.zeros((ns,len(wins))) for m in ('G','GC','GS','GCS','GC64','GCS64')}}
 pair_n=np.zeros(ns,int);uids=set();paired_groups=set();pair_sid=defaultdict(set)
 by_seed=[]
 for si in range(ns):
  count=0
  for k in np.unique(fold_id[si]):
   ids=np.flatnonzero(fold_id[si]==k)
   sub=defaultdict(list)
   for i in ids:sub[signatures[i]].append(int(i))
   for sig,ind in sub.items():
    if len(ind)<2:continue
    for a in range(len(ind)):
     for b in range(a+1,len(ind)):
      u,v=ind[a],ind[b];count+=1
      uids.add((min(u,v),max(u,v)));paired_groups.update((u,v));pair_sid[sig].add((min(u,v),max(u,v)))
      dy=std_obs[si,u]-std_obs[si,v]
      for j,w in enumerate(wins):
       ix=w['idx'];q=float(np.mean(dy[ix]**2))
       by_signature[sig][j]['null'].append(q);pair_r['null'][si,j]+=q
       for m in ('G','GC','GS','GCS','GC64','GCS64'):
        dz=std_pred[m][si,u]-std_pred[m][si,v]
        err=float(np.mean((dy[ix]-dz[ix])**2))
        by_signature[sig][j][m].append(err);pair_r[m][si,j]+=err
  pair_n[si]=count
  by_seed.append({'seed':int(seeds[si]),'n_count_matched_samefold_pairs':int(count)})
 results=[]
 for j,w in enumerate(wins):
  den=float(np.sum(pair_r['null'][:,j]));info={'name':w['name']}
  for m in ('G','GC','GS','GCS','GC64','GCS64'):
   info['delta_R2_'+m]=float(1-np.sum(pair_r[m][:,j])/den) if den>1e-10 else None
  if den>1e-10:
   info['polymer_conditional_delta_R2']=info['delta_R2_GCS']-info['delta_R2_GC']
   info['wide_conditional_delta_R2']=info['delta_R2_GCS64']-info['delta_R2_GC64']
  else:info['polymer_conditional_delta_R2']=None;info['wide_conditional_delta_R2']=None
  info['pair_denominator_MSE_total']=den
  results.append(info)
 # descriptive signature-balanced index (one weight per available signature)
 sig_bal=[]
 for j,w in enumerate(wins):
  rows=[]
  for sig,data in by_signature.items():
   if j not in data or len(data[j]['null'])==0:continue
   dd=data[j]
   if np.mean(dd['null'])<=1e-9:continue
   rows.append({'signature':sig,'n_pairs_across_seeds':len(dd['null']),
     'R2_GC':1-np.mean(dd['GC'])/np.mean(dd['null']),
     'R2_GCS':1-np.mean(dd['GCS'])/np.mean(dd['null'])})
  sig_bal.append({'name':w['name'],'n_contributing_signatures':len(rows),
    'S_given_GC_equal_signature_mean':float(np.mean([r['R2_GCS']-r['R2_GC'] for r in rows])) if rows else None})
 return {'protocol':'Exact all-8 FG counts, same outer-test fold, same FTIR scaling & mapper; descriptive pair metric',
  'n_unique_samefold_polymer_pairs':len(uids),'n_unique_polymers_with_samefold_match':len(paired_groups),
  'n_exact_signatures_contributing':len(pair_sid),
  'pair_counts_per_seed':by_seed,'n_unique_pairs_by_signature':{'|'.join(map(str,k)):len(v) for k,v in pair_sid.items()},
  'window_pair_delta_R2':results,'signature_balanced':sig_bal}


def run_audit(G,counts,C,S,F,group_ids,wave,wins,a,base):
 n=len(F);ns=len(a.seeds);nb=len(wins);nw=F.shape[1]
 sig=[tuple(int(v) for v in z) for z in counts]
 n_models=list(MODELS)+['GCS_shuffled']
 err={m:np.full((ns,n,nb),np.nan) for m in n_models}; null=np.full((ns,n,nb),np.nan)
 std_obs=np.full((ns,n,nw),np.nan,dtype=np.float32)
 pred={m:np.full((ns,n,nw),np.nan,dtype=np.float32) for m in ('G','GC','GS','GCS','GC64','GCS64')}
 fld=np.full((ns,n),-1,int)
 wav_delta=np.zeros(nw);sig_shuf=[];metadata=[]
 for si,seed in enumerate(tqdm(a.seeds,desc='14b outer-CV seeds',unit='seed')):
  cv=KFold(n_splits=a.folds,shuffle=True,random_state=seed)
  for fold,(tr,te) in enumerate(tqdm(cv.split(np.arange(n)),total=a.folds,desc=f'seed {seed}: held-out groups',leave=False)):
   assert not np.intersect1d(tr,te).size
   selected=choose_alphas(G,C,S,F,tr,wins,a,int(seed)+101*fold,base)
   feat=views(G,C,S,tr,te,a,int(seed)+101*fold+777,base)
   y,z,mu,scale,floor=base.scale_spectra(F[tr],F[te])
   allpred={m:fit_band(x,y,xt,a.alphas,selected[m],wins) for m,(x,xt) in feat.items()}
   # Shuffle only the S block within IDENTICAL train FG-count signatures;
   # keep G,C intact. Test S is never shuffled.
   X,XT=feat['GCS']; nG=feat['G'][0].shape[1];nC=feat['C'][0].shape[1]
   s_permuted,inf=within_signature_shuffle(X[:,nG+nC:],[sig[q] for q in tr],seed+fold*1231+721)
   xperm=np.c_[X[:,:nG+nC],s_permuted]
   allpred['GCS_shuffled']=fit_band(xperm,y,XT,a.alphas,selected['GCS'],wins)
   inf.update({'seed':int(seed),'fold':int(fold)});sig_shuf.append(inf)
   std_obs[si,te,:]=z.astype(np.float32)
   for m in pred:pred[m][si,te,:]=allpred[m].astype(np.float32)
   fld[si,te]=fold
   for j,w in enumerate(wins):
    ix=w['idx'];null[si,te,j]=np.mean(z[:,ix]**2,axis=1)
    for m in n_models:err[m][si,te,j]=np.mean((z[:,ix]-allpred[m][:,ix])**2,axis=1)
   wav_delta+=np.sum((z-allpred['GC'])**2-(z-allpred['GCS'])**2,axis=0)
   metadata.append({'seed':seed,'fold':fold,'n_train':len(tr),'n_test':len(te),
       'n_features':{m:int(v[0].shape[1]) for m,v in feat.items()},
       'train_scaling_noise_floor':float(floor),
       'alpha_by_window':{m:[float(a.alphas[x]) for x in ch] for m,ch in selected.items()}})
  if np.any(fld[si]<0):raise AssertionError('Missing test-group OOF predictions')
 for m in n_models:
  if not np.isfinite(err[m]).all():raise AssertionError(f'Nonfinite {m} errors')
 if not np.isfinite(std_obs).all() or not np.isfinite(null).all():raise AssertionError('Nonfinite OOF targets')
 denom=null.mean(axis=(0,1));loss={m:err[m].mean(axis=(0,1)) for m in n_models}
 R={m:1-loss[m]/np.maximum(denom,1e-12) for m in n_models}
 weights=np.array([len(w['idx']) for w in wins])
 summary={m:float(1-np.dot(loss[m],weights)/np.dot(denom,weights)) for m in n_models}
 rng=np.random.default_rng(14141414)
 boot=rng.integers(n,size=(a.bootstrap,n)) if a.bootstrap>0 else None
 window_info=[]
 for j,w in enumerate(wins):
  d={'name':w['name'],'range_cm1':[w['lo'],w['hi']], 'n_points':len(w['idx']),
     'R2':{m:float(R[m][j]) for m in n_models},
     'S_given_FG_RDKit':float(R['GCS'][j]-R['GC'][j]),
     'S_given_FG_RDKit64':float(R['GCS64'][j]-R['GC64'][j]),
     'C_given_FG_Polymer':float(R['GCS'][j]-R['GS'][j]),
     'shuffled_S_given_FG_RDKit':float(R['GCS_shuffled'][j]-R['GC'][j]),
     'S_gain_per_seed':[float((err['GC'][i,:,j].mean()-err['GCS'][i,:,j].mean())/max(null[i,:,j].mean(),1e-12)) for i in range(ns)]}
  if boot is not None:
   lb=null[:,:,j].mean(axis=0)[boot].mean(axis=1)
   for nm,base_name,joined in [('S_given_FG_RDKit','GC','GCS'),
                                 ('S_given_FG_RDKit64','GC64','GCS64'),
                                 ('C_given_FG_Polymer','GS','GCS')]:
    be=err[base_name][:,:,j].mean(axis=0)[boot].mean(axis=1)
    je=err[joined][:,:,j].mean(axis=0)[boot].mean(axis=1)
    d[nm+'_CI95']=list(np.quantile((be-je)/np.maximum(lb,1e-12),[.025,.975]))
  window_info.append(d)
 matched=pair_delta_audit(std_obs,pred,fld,sig,wins,a.seeds)
 return {'all_spectral_R2':summary,'windows':window_info,
         'exact_count_matched_pairs':matched,'frequency_matched_cohort':signature_diagnostic(counts,group_ids),
         'per_wavenumber':{'grid_cm1':wave.tolist(),
                           'S_given_FG_RDKit_delta_standardized_MSE':(wav_delta/(ns*n)).tolist()},
         'shuffle_within_FG':{'mean_fraction_train_changed':float(np.mean([t['fraction_train_changed'] for t in sig_shuf])),
                               'fold_details':sig_shuf},
         'fold_metadata':metadata,
         'validation':{'same_outer_fold_for_exact_count_pair':True,
          'same_heldout_polymer_groups_across_models':True,
          'no_CO2_labels_used_in_fit_or_analysis':True,
          'FG_counts_only_from_training-independent_chemical_SMILES':True,
          'PCA_scaler_and_ridge_fit_train_only':True,
          'alpha_selected_in_inner_polymer_split':True,
          'shuffle_only_training_groups_with_exact_FG_match':True}}


def plot(data,out,a):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.7,'axes.titlesize':11.1,
  'axes.titleweight':'bold','axes.labelsize':9.4,'xtick.labelsize':8.,'ytick.labelsize':8.,
  'legend.fontsize':8.1,'axes.linewidth':.82,'lines.linewidth':1.8,'lines.markersize':4.8,
  'xtick.major.width':.8,'ytick.major.width':.8,'savefig.facecolor':'white'})
 fig,AA=plt.subplots(3,3,figsize=(18.5,13.3),layout='constrained')
 fig.get_layout_engine().set(w_pad=.10,h_pad=.13,wspace=.055,hspace=.095)
 fig.suptitle('4_latent_14b | FTIR detail beyond functional-group presence and counts',
              fontsize=16.8,fontweight='bold')
 ax=AA.ravel();rs=data['analysis'];W=rs['windows'];names=[r['name'] for r in W];xx=np.arange(len(W))
 def panel(i,title,ylab=None,xlab=None):
  q=ax[i];q.set_title(chr(97+i)+'  '+title,loc='left',pad=8,fontweight='bold')
  if ylab:q.set_ylabel(ylab)
  if xlab:q.set_xlabel(xlab)
  q.spines[['right','top']].set_visible(False)
  q.grid(axis='y',lw=.67,color=COL['GRID']);q.set_axisbelow(True)
  return q
 def ticks(q):q.set_xticks(xx,names,rotation=41,ha='right',fontsize=7.75)
 def zero(q):q.axhline(0,c='#86949D',lw=.75)
 # a. Global comparison
 q=panel(0,'Group-held-out FTIR reconstruction',ylab='All-band spectral R²')
 keys=['G','C','S','GC','GS','GCS','GC64','GCS64'];v=[rs['all_spectral_R2'][k] for k in keys]
 q.bar(np.arange(len(keys)),v,color=[COL[k] for k in keys],width=.72)
 q.set_xticks(range(len(keys)),['FG','C','S','FG+C','FG+S','FG+C+S','FG+C64','FG+C64+S'],rotation=28,ha='right')
 zero(q)
 for j,y in enumerate(v):q.annotate(f'{y:.3f}',(j,y),xytext=(0,4 if y>=0 else -12),textcoords='offset points',ha='center',fontsize=7.2)
 # b. Window heatmap, model R2
 q=panel(1,'Recovery by fixed FTIR window')
 heat=np.array([[r['R2'][k] for r in W] for k in ('G','GC','GS','GCS')])
 from matplotlib.colors import TwoSlopeNorm
 lo=min(-.2,float(np.min(heat)));hi=max(.7,float(np.max(heat)))
 im=q.imshow(heat,aspect='auto',cmap='BrBG',norm=TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi))
 q.set_yticks(range(4),['FG counts','FG+RDKit','FG+Polymer','All three']);ticks(q);q.grid(False)
 fig.colorbar(im,ax=q,fraction=.046,pad=.018).set_label('Held-out FTIR R²',fontsize=8)
 # c. S | FG+C with bootstrap CIs
 q=panel(2,'Polymer utility after FG count + RDKit',ylab='Conditional ΔR² (S | FG,C)')
 gain=np.array([r['S_given_FG_RDKit'] for r in W]);q.bar(xx,gain,color=[COL['GCS'] if z>=0 else COL['NEG'] for z in gain],width=.67)
 if 'S_given_FG_RDKit_CI95' in W[0]:
  ci=np.array([r['S_given_FG_RDKit_CI95'] for r in W]);q.errorbar(xx,gain,
  yerr=np.maximum(0,np.stack([gain-ci[:,0],ci[:,1]-gain])),fmt='none',ecolor=COL['MUTED'],lw=.82,capsize=2)
 ticks(q);zero(q)
 # d. C | FG+S
 q=panel(3,'RDKit utility after FG count + Polymer',ylab='Conditional ΔR² (C | FG,S)')
 gainC=np.array([r['C_given_FG_Polymer'] for r in W]);q.bar(xx,gainC,color=[COL['C'] if z>=0 else COL['NEG'] for z in gainC],width=.67)
 ticks(q);zero(q)
 # e. How stringent matching changes sample coverage
 q=panel(4,'Exact functional-group count matching',ylab='Matchable polymers (%)')
 cov=rs['frequency_matched_cohort'];cat=list(cov);vv=[100*cov[k]['fraction_matchable'] for k in cat]
 q.bar(np.arange(len(cat)),vv,color=['#6D9B91','#88A6B0','#B69C7B','#A9A1B9'],width=.64)
 q.set_ylim(0,108);q.set_xticks(np.arange(len(cat)),['All 8 counts','Common 6 counts','C=O count','Aromatic count'],rotation=15,ha='right')
 for i,(v,k) in enumerate(zip(vv,cat)):q.text(i,v+2,f'{v:.0f}%\n{cov[k]["n_possible_pairs"]} pairs',ha='center',fontsize=7.5)
 q.text(.02,.02,'Strict same-fold pairs are fewer: see panel f / JSON',transform=q.transAxes,
   fontsize=7.4,color=COL['MUTED'],va='bottom')
 # f. Pairwise FTIR differences, target contrast
 q=panel(5,'Exact-count matched ΔFTIR recovery',ylab='Held-out pair ΔFTIR R²')
 chosen=[i for i,x in enumerate(names) if x in FOCUS];pr=rs['exact_count_matched_pairs']
 if pr['n_unique_samefold_polymer_pairs']:
  pp=pr['window_pair_delta_R2'];t=np.arange(len(chosen));ww=.25
  for ofs,k,label in [(-ww,'GC','FG+RDKit'),(0,'GS','FG+Polymer'),(ww,'GCS','All three')]:
   zz=[pp[i]['delta_R2_'+k] for i in chosen]
   q.bar(t+ofs,zz,width=ww,color=COL[k],label=label)
  q.set_xticks(t,[names[i] for i in chosen],rotation=14,ha='right')
  q.legend(frameon=False,fontsize=7.6)
  q.text(.02,.02,f"n={pr['n_unique_samefold_polymer_pairs']} unique pairs · {pr['n_exact_signatures_contributing']} FG signatures",transform=q.transAxes,
   fontsize=7.6,color=COL['MUTED'],va='bottom')
 else:q.text(.5,.5,'No strict same-fold pairs; pair test unavailable',ha='center',va='center',transform=q.transAxes)
 zero(q)
 # g. Physical wavenumber decomposition of count-controlled conditional gain
 q=panel(6,'Polymer-specific spectral detail after FG control',xlab='Wavenumber (cm⁻¹)',
         ylab='Δ spectral MSE: FG+C vs FG+C+S')
 z=rs['per_wavenumber'];wn=np.array(z['grid_cm1']);gg=gaussian_filter1d(np.array(z['S_given_FG_RDKit_delta_standardized_MSE']),1.5)
 q.plot(wn,gg,color=COL['GCS'],lw=1.8)
 for lim in (1000,1250,1500,1800,2800,3100,3600):q.axvline(lim,c='#BFC8CD',lw=.65,ls=':')
 zero(q)
 # h. Seed stability
 q=panel(7,'Count-controlled S gain across seeds',xlab='Predefined FTIR band')
 Z=np.array([[r['S_gain_per_seed'][i] for r in W] for i in range(len(a.seeds))])
 vmax=max(.03,float(np.quantile(np.abs(Z),.92)));im=q.imshow(Z,cmap='PuOr',vmin=-vmax,vmax=vmax,aspect='auto')
 q.set_yticks(np.arange(len(a.seeds)),[str(k) for k in a.seeds]);ticks(q);q.grid(False)
 fig.colorbar(im,ax=q,fraction=.046,pad=.018).set_label('S | FG,C ΔR²',fontsize=8)
 # i. RDKit compression sensitivity. Shuffled-S effect retained in JSON;
 # a very negative shuffle baseline can otherwise flatten all meaningful bars.
 q=panel(8,'Robustness: richer RDKit baseline',ylab='Conditional ΔR²',xlab='Key spectral band')
 t=np.arange(len(chosen));ww=.33
 for ofs,k,label,c in [(-ww/2,'S_given_FG_RDKit','S | FG + C24',COL['GCS']),
                        (ww/2,'S_given_FG_RDKit64','S | FG + C64',COL['PURPLE'])]:
  z=[W[i][k] for i in chosen];q.bar(t+ofs,z,width=ww,color=c,label=label)
 q.set_xticks(t,[names[i] for i in chosen],rotation=15,ha='right');zero(q);q.legend(frameon=False,fontsize=7.7)
 q.text(.98,.025,'Within-count S-shuffle negative control: JSON',transform=q.transAxes,
       ha='right',va='bottom',fontsize=7.2,color=COL['MUTED'])
 fig.savefig(out,dpi=a.dpi,bbox_inches='tight',facecolor='white');plt.close(fig)


def main():
 a=args_parse();root=Path(__file__).resolve().parent
 base=import_script(root/'4_latent_14a_shared_unique_ftir_recoverability_audit.py','stage14b_14a')
 old=import_script(root/'4_latent_13c_spectral_property_cliffs_audit.py','stage14b_13c')
 prior=import_script(root/'4_latent_13d_identity_property_spectral_information_audit.py','stage14b_13d')
 if a.self_test:
  tmp=Path(tempfile.mkdtemp(prefix='stage14b_selftest_'))
  a.input_dir=str(old.synth_source(tmp));a.output_dir=str(tmp/'4_latent_14b_outputs')
  a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.bootstrap=80
  print('[14b] SYNTHETIC SELF-TEST only, not scientific results')
 os.environ.setdefault('OMP_NUM_THREADS',str(a.threads));os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
 out=Path(a.output_dir).resolve() if a.output_dir else root/'4_latent_14b_outputs';out.mkdir(parents=True,exist_ok=True)
 with threadpool_limits(limits=a.threads):
  source=old.locate_source(root,a.input_dir)
  meta,link,tab=old.cohort(source,a.target)
  spectra,wave=old.read_spectra(source,link,meta)
  if a.preprocess=='spectrum_zscore':spectra=old.row_zscore(spectra)
  ids=meta.Item.to_numpy();groups=np.unique(ids)
  F=np.stack([spectra[ids==g].mean(axis=0) for g in groups])
  fp,rdkit_info=old.gen_rdkit_fps(tab,groups,enabled=True)
  C,valid=prior.group_fingerprint(fp,groups)
  if a.self_test:
   rng=np.random.default_rng(141414)
   Sfull=np.c_[F@rng.normal(size=(F.shape[1],9)),rng.normal(size=(len(groups),19))]
   Sinfo={'status':'synthetic','source':'synthetic_using_FTIR','dim':Sfull.shape[1]}
  else:
   Sfull,Sinfo=prior.load_emb(root,meta,groups,a)
   if Sfull is None:raise RuntimeError('Polymer embeddings are required; pass --embedding-npz')
  g=groups[valid];F=F[valid];S=Sfull[valid]
  if not(len(C)==len(S)==len(F)==len(g)):raise AssertionError('C, S, F misalignment')
  if not(np.isfinite(C).all() and np.isfinite(S).all() and np.isfinite(F).all()):raise ValueError('Nonfinite input features')
  counts,G,ginfo=fg_count_matrix(tab,g)
  wins=base.windows_for(wave)
  print(f'[14b] {len(ids)} spectra / {len(groups)} polymers / {len(g)} matched; '
        f'{len(wave)} FTIR points, {len(wins)} bands; Polymer source={Sinfo.get("source")}')
  analysis=run_audit(G,counts,C,S,F,g,wave,wins,a,base)
  result={'stage':NAME,'self_test':a.self_test,
    'question':'Does Polymer recover chemical-environment FTIR variation after controlling exact functional-group presence and counts?',
    'cohort':{'n_spectra':len(ids),'n_source_polymers':len(groups),'n_matched_polymers':len(g),
              'matched_group_ids':[str(v) for v in g]},
    'source_hashes':{'Dataset_sha256':old.file_hash(source/'data/bath1709/Dataset.csv'),
                     'graphs_sha256':old.file_hash(source/'data/bath1709/graphs.csv')},
    'polymer_encoder':Sinfo,'rdkit':rdkit_info,
    'functional_groups':ginfo,'observed_FG_counts':{
       str(group):[int(v) for v in row] for group,row in zip(g,counts)},
    'parameters':{'seeds':a.seeds,'folds':a.folds,'inner_folds':a.inner_folds,
      'c_dim':a.c_dim,'s_dim':a.s_dim,'wide_c_dim':a.wide_c_dim,
      'alphas':a.alphas,'bootstrap':a.bootstrap,'preprocess':a.preprocess,
      'target_for_cohort_only':a.target,'threads':a.threads},
    'analysis':analysis,
    'interpretation_limits':[
      'Functional groups overlap (ester has carbonyl; ester O can match ether); counts are not a minimal disjoint chemistry representation.',
      'Count-adjusted regression is model-conditional; exact-count matching is stronger but may have low coverage and cannot rule out unrecorded chemistry.',
      'Exact pairs are from the SAME outer held-out fold to avoid cross-fold prediction/scaling shift.',
      'Polymer spectral recovery gains do NOT prove physical chain environment or causal functional-group vibrational shifts.',
      'The legacy Stage1R-A uses Bath SMILES lexical proxy, NOT necessarily pretrained tokenizer-equivalent WPSMILES.',
      'All 5 CV seeds reuse polymers; group-bootstrap CI is exploratory and does not cover refitting uncertainty.',
      'No CO2 labels are used, even though CO2 coverage selects the polymer cohort.'
    ]}
  png=out/(NAME+'.png');js=out/(NAME+'.json')
  plot(result,png,a)
  raw=json.dumps(serial(result),ensure_ascii=False,separators=(',',':'),allow_nan=False)
  n=len(raw.encode('utf-8'))
  if n>=MAX_JSON_BYTES:png.unlink(missing_ok=True);raise ValueError(f'JSON {n/1e6:.2f} MB > 10 MB')
  js.write_text(raw,encoding='utf-8')
  print('[14b] Spectral R²:',{k:round(v,4) for k,v in analysis['all_spectral_R2'].items() if k in ('G','GC','GS','GCS','GC64','GCS64')})
  print('[14b] Exact matched same-fold pairs:',analysis['exact_count_matched_pairs']['n_unique_samefold_polymer_pairs'])
  print(f'[14b] PNG: {png}\n[14b] JSON: {js} ({n/1e6:.3f} MB)')

if __name__=='__main__':main()
