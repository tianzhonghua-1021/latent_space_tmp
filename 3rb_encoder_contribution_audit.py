#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 3R-B | Encoder weight, contribution, interpretability and regime audit.

Requires 3ra_dual_channel_downstream.py beside this file and the original
Stage1R-A / Stage2R-A checkpoints in ./weight. Uses repeated outer CV with
train-only preprocessing, never test-label-guided training. Saves ONE JSON and
ONE 3x3 PNG; does NOT write new model weights.

Two critical caveats:
* EDOT/SSA is constant for all PEDOT rows. Polymer attribution measures the
  effect of a fixed contextual vector, NOT chemistry-specific variation.
* Test-region standard deviations/ranges are used for reporting ONLY, never
  for training/selection. Small low-conductivity sample size limits precision.
"""
from __future__ import annotations
import argparse, importlib.util, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import RepeatedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error,r2_score

HERE=Path(__file__).resolve().parent
def get_base():
 p=HERE/'3ra_dual_channel_downstream.py'
 if not p.exists():raise FileNotFoundError(f'Place {p.name} beside this script')
 spec=importlib.util.spec_from_file_location('stage3ra_backend',p)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module
B=get_base()
METHODS=['SVR_RBF','ProcessScratch','ProcessRandomFrozen','ProcessFrozen',
         'ProcessPartial','ProcessFull','FusionFrozen','FusionZero','FusionRandomPoly']
def parse_args():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',type=Path,default=Path(r'D:\TJU\Automatic experiment\DIRL-BO\PEDOT_PSS_dataset.csv'))
 p.add_argument('--stage1-checkpoint',type=Path,default=HERE/'weight'/'1r_a_polymer_encoder.pt')
 p.add_argument('--stage2-checkpoint',type=Path,default=HERE/'weight'/'2r_a_process_encoder.pt')
 p.add_argument('--output',type=Path,default=HERE/'stage3r_b_outputs')
 p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
 p.add_argument('--threads',type=int,default=8);p.add_argument('--seed',type=int,default=42)
 p.add_argument('--splits',type=int,default=5);p.add_argument('--repeats',type=int,default=3)
 p.add_argument('--epochs',type=int,default=110);p.add_argument('--patience',type=int,default=18)
 p.add_argument('--batch-size',type=int,default=32);p.add_argument('--lr',type=float,default=8e-4)
 p.add_argument('--threshold',type=float,default=1.0);p.add_argument('--bootstrap',type=int,default=1000)
 p.add_argument('--perm-repeats',type=int,default=4)
 p.add_argument('--quick',action='store_true')
 p.add_argument('--edot-smiles',default=B.EDOT);p.add_argument('--ssa-smiles',default=B.SSA)
 return p.parse_args()
def tensor_summary(x):
 a=x.detach().cpu().float().numpy()
 return {'shape':list(a.shape),'l2':float(np.linalg.norm(a)),
         'mean':float(a.mean()),'std':float(a.std()),'max_abs':float(np.max(abs(a)))}
def weight_audit(blob,poly_blob):
 stats={'process_shared':{},'polymer':{},'process_total_parameters':0,'polymer_total_parameters':0}
 for name,w in blob['model_state'].items():
  stats['process_total_parameters']+=w.numel()
  if name.startswith('shared.') and w.ndim>0:stats['process_shared'][name]=tensor_summary(w)
 for name,w in poly_blob['model_state'].items():
  stats['polymer_total_parameters']+=w.numel()
  if w.ndim>=2 or name.startswith('norm.'):
   stats['polymer'][name]=tensor_summary(w)
 return stats
def shared_drift(model,source_state):
 delta={};v1=[];v2=[]
 for name,old in source_state.items():
  new=model.shared.state_dict()[name].detach().cpu().float().numpy().reshape(-1)
  prev=old.detach().cpu().float().numpy().reshape(-1)
  cos=float(np.dot(new,prev)/(max(np.linalg.norm(new)*np.linalg.norm(prev),1e-12)))
  rel=float(np.linalg.norm(new-prev)/max(np.linalg.norm(prev),1e-12))
  delta[name]={'cosine_to_pretrained':cos,'relative_l2_change':rel}
  if name.endswith('weight'):v1.append(new);v2.append(prev)
 aa=np.concatenate(v1);bb=np.concatenate(v2)
 return {'per_tensor':delta,'weight_cosine':float(np.dot(aa,bb)/(np.linalg.norm(aa)*np.linalg.norm(bb)+1e-12)),
         'relative_l2_change':float(np.linalg.norm(aa-bb)/(np.linalg.norm(bb)+1e-12))}
def effective_rank(x):
 x=x-x.mean(0,keepdims=True);s=np.linalg.svd(x,compute_uv=False)
 return float(s.sum()**2/(np.sum(s*s)+1e-12))
def process_repr(model,x,device):
 model.eval()
 with torch.no_grad():
  z=model.shared(model.adapter(torch.tensor(x,device=device,dtype=torch.float32))).cpu().numpy()
 return z
def feature_perm(model,pre,df_test,y_test,score_fun,seed,reps=4):
 rng=np.random.default_rng(seed);base=score_fun(pre.transform(df_test))
 gain={}
 for f in B.NUM+B.CAT:
  diffs=[]
  for _ in range(reps):
   tmp=df_test.copy();tmp[f]=rng.permutation(tmp[f].to_numpy())
   diffs.append(float(score_fun(pre.transform(tmp))-base))
  gain[f]=float(np.mean(diffs))
 return gain
def mean_dict(items):
 return {k:float(np.mean([v[k] for v in items])) for k in items[0]}
def balanced_regions(y,p,t,nboot,rng):
 low=np.where(y<t)[0];high=np.where(y>=t)[0]
 if len(low)<2 or len(high)<2:return None
 n=min(len(low),len(high));mae=[];stdnorm=[];rangenorm=[];bias=[]
 for _ in range(nboot):
  a=rng.choice(low,n,replace=False);b=rng.choice(high,n,replace=False)
  ea=np.abs(y[a]-p[a]);eb=np.abs(y[b]-p[b])
  mae.append([float(ea.mean()),float(eb.mean())])
  # Scale-normalized errors use the same form but region-specific scale.
  stdnorm.append([float(ea.mean()/max(y[a].std(),.05)),float(eb.mean()/max(y[b].std(),.05))])
  rangenorm.append([float(ea.mean()/max(np.ptp(y[a]),.05)),float(eb.mean()/max(np.ptp(y[b]),.05))])
  bias.append([float((p[a]-y[a]).mean()),float((p[b]-y[b]).mean())])
 def stat(arr):
  q=np.asarray(arr,float);return {'low':float(q[:,0].mean()),'high':float(q[:,1].mean()),
    'low_minus_high':float((q[:,0]-q[:,1]).mean()),
    'low_minus_high_ci95':[float(x) for x in np.quantile(q[:,0]-q[:,1],[.025,.975])]}
 return {'region_n_each':int(n),'log_mae':stat(mae),'mae_divided_by_region_std':stat(stdnorm),
         'mae_divided_by_region_range':stat(rangenorm),'signed_bias':stat(bias)}
def distribution_audit(df,y,thr):
 low=y<thr;high=~low;features={}
 for key in B.NUM:
  a=pd.to_numeric(df.loc[low,key],errors='coerce').to_numpy(float)
  b=pd.to_numeric(df.loc[high,key],errors='coerce').to_numpy(float)
  a=a[np.isfinite(a)];b=b[np.isfinite(b)]
  pooled=np.sqrt((a.var()+b.var())/2) if len(a)>1 and len(b)>1 else 0
  features[key]={'low_mean':float(a.mean()) if len(a) else None,
   'high_mean':float(b.mean()) if len(b) else None,
   'low_sd':float(a.std()) if len(a) else None,
   'high_sd':float(b.std()) if len(b) else None,
   'standardized_mean_difference':float((a.mean()-b.mean())/pooled) if pooled>0 else None,
   'low_range':float(np.ptp(a)) if len(a) else None,'high_range':float(np.ptp(b)) if len(b) else None}
 cats={str(k):{'low':int(sum(df.loc[low,B.CAT[0]].astype(str)==str(k))),
                'high':int(sum(df.loc[high,B.CAT[0]].astype(str)==str(k)))}
       for k in df[B.CAT[0]].dropna().unique()}
 return {'n_low':int(low.sum()),'n_high':int(high.sum()),
         'y_low_sd':float(y[low].std()),'y_high_sd':float(y[high].std()),
         'y_low_range':float(np.ptp(y[low])),'y_high_range':float(np.ptp(y[high])),
         'numeric':features,'post_solvent_counts':cats}
def plot(out,summary,weights,dist,perm,balances,records):
 fig,axs=plt.subplots(3,3,figsize=(19,14.5),constrained_layout=True)
 fig.suptitle('Stage 3R-B | Encoder weights, contributions and regime audit',fontsize=19)
 x=np.arange(len(METHODS));labels=METHODS
 def bars(ax,values,title):
  ax.bar(x,values,color=['#889ba9']+['#519a97']*(len(METHODS)-1));ax.set_xticks(x,labels,rotation=35,ha='right');ax.set_title(title)
 bars(axs[0,0],[summary[k]['r2_mean'] for k in METHODS],'A | Repeated-CV R² log10 ↑')
 bars(axs[0,1],[summary[k]['mae_mean'] for k in METHODS],'B | Repeated-CV MAE log10 ↓')
 bars(axs[0,2],[summary[k]['paired_gain_over_scratch'] for k in METHODS],'C | Paired ΔR² vs Scratch')
 drift=weights['finetuned_process_drift'];
 axs[1,0].bar(['Frozen','Partial','Full'],[drift[k]['relative_l2_change'] for k in ('ProcessFrozen','ProcessPartial','ProcessFull')],color='#8e8fae')
 axs[1,0].set_title('D | Process trunk relative weight drift')
 keys=list(B.NUM+B.CAT)
 ax=axs[1,1];xx=np.arange(len(keys));wid=.4
 ax.bar(xx-wid/2,[perm['SVR_RBF'].get(k,0) for k in keys],wid,label='SVR')
 ax.bar(xx+wid/2,[perm['ProcessFull'].get(k,0) for k in keys],wid,label='ProcessFull')
 ax.set_xticks(xx,[k.replace(' concentration',' conc.').replace(' temperature',' temp.') for k in keys],rotation=45,ha='right',fontsize=8)
 ax.axhline(0,color='.35');ax.legend();ax.set_title('E | Permutation ΔMAE (test-fold)')
 keys2=list(B.NUM);v=[dist['numeric'][k]['standardized_mean_difference'] or 0 for k in keys2]
 axs[1,2].barh([k.replace(' concentration',' conc.') for k in keys2],v,color='#a987b3')
 axs[1,2].axvline(0,color='.35');axs[1,2].set_title('F | Low vs high: process SMD')
 chosen=['SVR_RBF','ProcessFull','FusionFrozen'];cols=['#b77966','#5c9f9a']
 for i,m in enumerate(chosen):
  a=balances[m];ax=axs[2,i]
  if a is None:continue
  ks=['log_mae','mae_divided_by_region_std','mae_divided_by_region_range'];xx=np.arange(3)
  ax.bar(xx-.18,[a[k]['low'] for k in ks],width=.36,label='Low',color=cols[0])
  ax.bar(xx+.18,[a[k]['high'] for k in ks],width=.36,label='High',color=cols[1])
  ax.set_xticks(xx,['Raw log MAE','MAE / std','MAE / range']);ax.legend()
  ax.set_title(f'{chr(71+i)} | Balanced regions: {m}')
 for ax in axs.flat:ax.grid(axis='y',alpha=.13)
 fig.savefig(out,dpi=170,bbox_inches='tight');plt.close(fig)
def main():
 a=parse_args();torch.set_num_threads(a.threads);B.seed_all(a.seed)
 device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if a.quick:a.epochs=min(a.epochs,5);a.patience=3;a.bootstrap=min(a.bootstrap,100);a.perm_repeats=1
 df,y,discard=B.read_data(a.data)
 pvec,pmeta=B.polymer_embedding(a.stage1_checkpoint,a.edot_smiles,a.ssa_smiles,device)
 sp,ss=B.process_weights(a.stage2_checkpoint);polyblob=B.load_torch(a.stage1_checkpoint)
 weight_stats=weight_audit(sp,polyblob)
 source={'model_config':sp['model_config'],'shared_state':ss}
 rng=np.random.default_rng(a.seed+200)
 random_poly=rng.normal(size=len(pvec)).astype('float32');random_poly*=np.linalg.norm(pvec)/max(np.linalg.norm(random_poly),1e-9)
 folds=list(RepeatedKFold(n_splits=a.splits,n_repeats=a.repeats,random_state=a.seed).split(df))
 if a.quick:folds=folds[:2]
 histories=[];drifts=defaultdict(list);perms=defaultdict(list);all_records=[]
 for fold,(train,test) in enumerate(folds):
  proc=B.preprocessor();xtr=np.asarray(proc.fit_transform(df.iloc[train]),dtype='float32')
  xte=np.asarray(proc.transform(df.iloc[test]),dtype='float32')
  yt=y[train];yy=y[test];pred={};inner={};repranks={};dists={}
  svr=B.baselines(a.seed+fold)['SVR_RBF'];svr.fit(xtr,yt);pred['SVR_RBF']=svr.predict(xte)
  score=lambda q:float(np.mean(abs(svr.predict(q)-yy)))
  perms['SVR_RBF'].append(feature_perm(svr,proc,df.iloc[test],yy,score,a.seed+fold,a.perm_repeats))
  nnnear=NearestNeighbors(n_neighbors=1).fit(xtr)
  dist=nnnear.kneighbors(xte,return_distance=True)[0].reshape(-1)
  for name in METHODS[1:]:
   poly=random_poly if name=='FusionRandomPoly' else pvec
   internal='FusionFrozen' if name=='FusionRandomPoly' else name
   net,m,s,epoch,val=B.fit_net(internal,xtr,yt,a.seed+100*fold,a,source,poly,device)
   pred[name]=B.predict_net(net,xte,m,s,device)
   inner[name]={'epoch':epoch,'val_normalized_mse':val}
   repranks[name]=effective_rank(process_repr(net,xte,device))
   if name in ('ProcessFrozen','ProcessPartial','ProcessFull'):
    drifts[name].append(shared_drift(net,ss))
   if name=='ProcessFull':
    score2=lambda q:float(np.mean(abs(B.predict_net(net,np.asarray(q,dtype='float32'),m,s,device)-yy)))
    perms[name].append(feature_perm(net,proc,df.iloc[test],yy,score2,a.seed+fold,a.perm_repeats))
  rec={'fold':fold,'truth':yy.tolist(),'test_idx':test.tolist(),'nearest_train_process_distance':dist.tolist(),
       'predictions':{k:np.asarray(v).tolist() for k,v in pred.items()},
       'metrics':{k:B.metric(yy,np.asarray(v)) for k,v in pred.items()},
       'representation_rank':repranks,'inner_training':inner}
  all_records.append(rec)
  print(f'[FOLD {fold+1}/{len(folds)}] SVR={rec["metrics"]["SVR_RBF"]["r2_log10"]:.3f} '
        f'Full={rec["metrics"]["ProcessFull"]["r2_log10"]:.3f} '
        f'Fusion={rec["metrics"]["FusionFrozen"]["r2_log10"]:.3f}',flush=True)
 summary={}
 for k in METHODS:
  vals=[r['metrics'][k] for r in all_records]
  gain=np.array([r['metrics'][k]['r2_log10']-r['metrics']['ProcessScratch']['r2_log10'] for r in all_records])
  summary[k]={'r2_mean':float(np.mean([x['r2_log10'] for x in vals])),
    'r2_sd':float(np.std([x['r2_log10'] for x in vals])),
    'mae_mean':float(np.mean([x['mae_log10'] for x in vals])),
    'rmse_mean':float(np.mean([x['rmse_log10'] for x in vals])),
    'paired_gain_over_scratch':float(gain.mean()),'positive_gain_folds':int(sum(gain>0))}
 # Each repeat predicts each row exactly once; use repeat 0 for defensible
 # balanced bootstrap. Repeated CV predictions are correlated, not 15 iid runs.
 first=all_records[:a.splits];pred_first={k:np.full(len(y),np.nan) for k in METHODS}
 for rec in first:
  ix=np.array(rec['test_idx']);
  for k in METHODS:pred_first[k][ix]=rec['predictions'][k]
 # A --quick run intentionally evaluates only two folds: restrict diagnostic
 # bootstrap to the observed OOF rows, without filling missing predictions.
 observed=np.isfinite(pred_first['SVR_RBF'])
 if any(np.any(~np.isfinite(v[observed])) for v in pred_first.values()):
  raise RuntimeError('Inconsistent out-of-fold prediction coverage')
 balances={k:balanced_regions(y[observed],pred_first[k][observed],a.threshold,
                 a.bootstrap,np.random.default_rng(a.seed+42)) for k in METHODS}
 perm={k:mean_dict(rows) for k,rows in perms.items()}
 weight_stats['finetuned_process_drift']={k:{
     'relative_l2_change':float(np.mean([z['relative_l2_change'] for z in rows])),
     'weight_cosine':float(np.mean([z['weight_cosine'] for z in rows]))}
     for k,rows in drifts.items()}
 distribution=distribution_audit(df,y,a.threshold)
 near=[]
 for r in all_records:
  ix=np.array(r['test_idx']);distance=np.array(r['nearest_train_process_distance']);actual=np.array(r['truth'])
  for k in ('SVR_RBF','ProcessFull'):
   err=abs(np.array(r['predictions'][k])-actual)
   for i in range(len(ix)):near.append({'fold':r['fold'],'method':k,'region':'low' if actual[i]<a.threshold else 'high',
                                      'distance':float(distance[i]),'abs_error':float(err[i])})
 distance_analysis={k:{reg:{'mean_distance':float(np.mean([v['distance'] for v in near if v['method']==k and v['region']==reg])),
                           'mean_abs_error':float(np.mean([v['abs_error'] for v in near if v['method']==k and v['region']==reg]))}
                   for reg in ('low','high')} for k in ('SVR_RBF','ProcessFull')}
 output=a.output;output.mkdir(parents=True,exist_ok=True)
 report={'stage':'3R-B','data':str(a.data),'n':len(df),'discarded':discard,
   'threshold_log10':a.threshold,'model_audit':{'polymer_input':pmeta,'polymer_constancy':True,
        'polymer_representation_is_sample_varying':False,'weight_stats':weight_stats},
   'cv':{'splits':a.splits,'repeats':a.repeats,'folds_run':len(all_records),
         'balanced_oof_rows':int(observed.sum()),'seed':a.seed},
   'model_summary':summary,'permutation_importance_delta_mae':perm,'data_regions':distribution,
   'balanced_low_high':balances,'nearest_train_distance':distance_analysis,
   'fold_records':all_records,
   'limitations':['Stage1 polymer vector is constant across all samples; attribution is contextual, not molecular structure causality.',
    'Source training schemas differ from PEDOT; target adapter must be newly trained and remains a confound.',
    'Balanced bootstrap uses ONLY first repeat OOF predictions; confidence intervals reflect resampling not full dataset uncertainty.',
    'Dividing errors by within-region std/range can magnify errors for a narrow target distribution; report raw errors alongside.',
    'Permutation importance is predictive reliance on each feature, not causal physical attribution.',
    'Random-polymer vector is norm matched but cannot prove chemical semantics.',
    'No new checkpoints saved.']}
 js=output/'3rb_encoder_contribution_audit.json';png=output/'3rb_encoder_contribution_audit.png'
 js.write_text(json.dumps(B.safe(report),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 plot(png,summary,report['model_audit']['weight_stats'],distribution,perm,balances,all_records)
 print(f'[DONE] {js} and {png}; no checkpoints saved',flush=True)
if __name__=='__main__':main()
