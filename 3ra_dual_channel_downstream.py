#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 3R-A | PEDOT:PSS dual-channel transfer downstream benchmark.

Standalone downstream script. Reads Stage1R/Stage2R checkpoint formats (no
companion source imports). Compares process baselines, random/frozen/partial/full
process transfer, and polymer+process gated fusion. No weight files are written.

The target contains a single PEDOT:PSS chemistry: EDOT + SSA monomer vectors
are CONSTANT across rows. FusionZero and RandomFrozen are essential controls.
Only outer-train data are used for process feature fitting and target scaling.
Nested early stopping uses a subset of outer-train; outer test never selects
hyperparameters or checkpoints. All models use the same repeated KFold splits.

Example (PowerShell):
 python .\3ra_dual_channel_downstream.py `
  --data "D:\\TJU\\Automatic experiment\\DIRL-BO\\PEDOT_PSS_dataset.csv" `
  --stage1-checkpoint .\weight\1r_a_polymer_encoder.pt `
  --stage2-checkpoint .\weight\2r_a_process_encoder.pt `
  --device cpu --threads 8 --splits 5 --repeats 3
"""
from __future__ import annotations
import argparse, copy, json, hashlib, random, re, warnings
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error

HERE=Path(__file__).resolve().parent
NUM=['DMSO concentration (Vol%)','EG concentration (Vol%)','Coating speed (mm/sec)',
     'Coating temperature (Celsius)','Post coating speed (mm/sec)',
     'Post coating temperature (Celsius)']
CAT=['Post-processing solvent No.']
TARGET='Average conductivity (S/cm)'
# Candidate MONOMER SMILES (not polymer PSMILES). If desired, override on CLI.
EDOT='C1COC2=C(O1)SC=C2'
SSA='C=CC1=CC=C(C=C1)S(=O)(=O)O'
SMILES_REGEX=re.compile(r'\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Sn|Ag|Au|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]|[^\s]')
NEURAL=['ProcessScratch','ProcessRandomFrozen','ProcessFrozen','ProcessPartial','ProcessFull',
        'FusionFrozen','FusionPartial','FusionZero']
BASE=['SVR_RBF','GP_Matern']
ALL=BASE+NEURAL
def cli():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',type=Path,default=Path(r'D:\TJU\Automatic experiment\DIRL-BO\PEDOT_PSS_dataset.csv'))
 p.add_argument('--stage1-checkpoint',type=Path,default=HERE/'weight'/'1r_a_polymer_encoder.pt')
 p.add_argument('--stage2-checkpoint',type=Path,default=HERE/'weight'/'2r_a_process_encoder.pt')
 p.add_argument('--output',type=Path,default=HERE/'stage3r_a_outputs')
 p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--threads',type=int,default=8)
 p.add_argument('--splits',type=int,default=5);p.add_argument('--repeats',type=int,default=3)
 p.add_argument('--epochs',type=int,default=120);p.add_argument('--patience',type=int,default=18)
 p.add_argument('--seed',type=int,default=42);p.add_argument('--lr',type=float,default=8e-4)
 p.add_argument('--batch-size',type=int,default=32);p.add_argument('--low-threshold',type=float,default=1.0)
 p.add_argument('--edot-smiles',default=EDOT);p.add_argument('--ssa-smiles',default=SSA)
 p.add_argument('--quick',action='store_true',help='Two folds and six epochs, for checking IO/training only')
 return p.parse_args()
def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def safe(v):
 if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [safe(x) for x in v]
 if isinstance(v,np.ndarray):return safe(v.tolist())
 if isinstance(v,(np.integer,)):return int(v)
 if isinstance(v,(np.floating,)):return safe(float(v))
 if isinstance(v,(np.bool_,)):return bool(v)
 if isinstance(v,float) and not np.isfinite(v):return None
 return v
def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def load_torch(path):
 try:return torch.load(path,map_location='cpu',weights_only=True)
 except TypeError:return torch.load(path,map_location='cpu')
def read_data(path):
 df=pd.read_csv(path,encoding='utf-8-sig')
 missing=[k for k in NUM+CAT+[TARGET] if k not in df]
 if missing:raise KeyError(f'PEDOT dataset missing fields {missing}')
 for k in NUM+[TARGET]:df[k]=pd.to_numeric(df[k],errors='coerce')
 df[CAT[0]]=df[CAT[0]].astype('string').fillna('<MISSING>').astype(str)
 keep=np.isfinite(df[TARGET])&(df[TARGET]>0)
 discarded=int((~keep).sum());df=df.loc[keep].reset_index(drop=True)
 if len(df)<30:raise ValueError(f'Only {len(df)} rows have positive conductivity')
 return df,np.log10(df[TARGET].to_numpy(dtype=float)),discarded
def preprocessor():
 return ColumnTransformer([
  ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),
  ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)],sparse_threshold=0)
def baselines(seed):
 return {
  'SVR_RBF':SVR(C=5.0,epsilon=.2,gamma='scale'),
  'GP_Matern':GaussianProcessRegressor(kernel=ConstantKernel(1.,constant_value_bounds='fixed')*
        Matern(length_scale=2.,length_scale_bounds='fixed',nu=1.5)+
        WhiteKernel(noise_level=.1,noise_level_bounds='fixed'),optimizer=None,normalize_y=True,random_state=seed)}

class PolymerTransformer(nn.Module):
 """Architecture identical to original Stage1R checkpoint polymer submodule."""
 def __init__(self,cfg):
  super().__init__();d=cfg['d_model']
  self.embedding=nn.Embedding(cfg['vocab_size'],d,padding_idx=0)
  self.position=nn.Embedding(cfg['max_len'],d)
  layer=nn.TransformerEncoderLayer(d_model=d,nhead=cfg['heads'],dim_feedforward=cfg['ffn'],
     dropout=cfg['dropout'],activation='gelu',batch_first=True,norm_first=False)
  self.encoder=nn.TransformerEncoder(layer,num_layers=cfg['layers'],enable_nested_tensor=False)
  self.norm=nn.LayerNorm(d);self.dropout=nn.Dropout(cfg['dropout'])
  self.head=nn.Linear(d,cfg['n_targets'])
 def encode(self,ids):
  keep=ids.ne(0);positions=torch.arange(ids.shape[1],device=ids.device).unsqueeze(0)
  h=self.embedding(ids)+self.position(positions)
  h=self.encoder(h,src_key_padding_mask=~keep)
  return self.norm(h[:,0])
 def forward(self,ids):return self.head(self.dropout(self.encode(ids)))
def monomer_tokens(a,b):
 # This is NOT a complete WPSMILES string and contains no polymer connectivity.
 tokens=['[CLS]']
 for j,s in enumerate((a,b)):
  parts=SMILES_REGEX.findall(s.strip())
  if ''.join(parts)!=s.strip():raise ValueError('Monomer SMILES tokenizer did not roundtrip')
  if j:tokens.append('.')
  tokens+=parts
 return tokens+['[SEP]']
def polymer_embedding(checkpoint,edot,ssa,device):
 blob=load_torch(checkpoint)
 if blob.get('stage')!='1R-A':raise ValueError('Stage1 checkpoint does not have stage=1R-A')
 cfg=blob['model_config'];vocab=blob['vocab'];tokens=monomer_tokens(edot,ssa)
 ids=np.zeros((1,cfg['max_len']),dtype=np.int64)
 if len(tokens)>cfg['max_len']:raise ValueError('Monomer pair exceeds Stage1 max length')
 unknown=[t for t in tokens if t not in vocab]
 for j,t in enumerate(tokens):ids[0,j]=vocab.get(t,vocab['[UNK]'])
 model=PolymerTransformer(cfg);model.load_state_dict(blob['model_state'],strict=True)
 model.to(device).eval()
 with torch.no_grad():vec=model.encode(torch.tensor(ids,device=device)).cpu().numpy()[0]
 return vec.astype('float32'),{'mode':'constant_EDOT_SSA_monomer_pair_not_PSMILES',
     'sequence_mode_pretrained':blob['sequence_mode'],'tokens':len(tokens),
     'unknown_token_count':len(unknown),'unknown_tokens':sorted(set(unknown)),
     'embedding_norm':float(np.linalg.norm(vec))}
def process_weights(checkpoint):
 blob=load_torch(checkpoint)
 if blob.get('stage')!='2R-A':raise ValueError('Stage2 checkpoint does not have stage=2R-A')
 state={k[len('shared.'):]:v for k,v in blob['model_state'].items() if k.startswith('shared.')}
 if not state:raise ValueError('Stage2 checkpoint has no shared process trunk')
 return blob,state
class TransferNet(nn.Module):
 def __init__(self,input_dim,hidden,drop,mode,source,poly_const):
  super().__init__();self.mode=mode
  self.adapter=nn.Sequential(nn.Linear(input_dim,hidden),nn.LayerNorm(hidden),nn.GELU())
  self.shared=nn.Sequential(nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(drop),
                            nn.Linear(hidden,hidden),nn.LayerNorm(hidden))
  if mode not in ('ProcessScratch','ProcessRandomFrozen'):
   self.shared.load_state_dict(source,strict=True)
  self.head=nn.Sequential(nn.GELU(),nn.Linear(hidden,64),nn.GELU(),nn.Linear(64,1))
  self.use_fusion=mode.startswith('Fusion')
  if self.use_fusion:
   self.register_buffer('poly',torch.tensor(poly_const))
   self.poly_proj=nn.Linear(len(poly_const),hidden,bias=False)
   self.gate=nn.Sequential(nn.Linear(hidden+len(poly_const),hidden),nn.Sigmoid())
  if mode in ('ProcessFrozen','ProcessRandomFrozen','FusionFrozen','FusionZero'):
   for p in self.shared.parameters():p.requires_grad_(False)
  elif mode in ('ProcessPartial','FusionPartial'):
   for p in self.shared.parameters():p.requires_grad_(False)
   for p in self.shared[4].parameters():p.requires_grad_(True)
   for p in self.shared[5].parameters():p.requires_grad_(True)
 def train(self,on=True):
  super().train(on)
  if all(not p.requires_grad for p in self.shared.parameters()):self.shared.eval()
  return self
 def forward(self,x):
  z=self.shared(self.adapter(x))
  if self.use_fusion:
   poly=self.poly.unsqueeze(0).expand(len(x),-1)
   z=z+self.gate(torch.cat([z,poly],dim=1))*self.poly_proj(poly)
  return self.head(z).squeeze(-1)
def fit_net(mode,x,y,seed,args,pretrained,poly,device):
 seed_all(seed)
 hidden=int(pretrained['model_config']['hidden']);drop=float(pretrained['model_config']['dropout'])
 if len(poly)==0:raise RuntimeError('Empty polymer representation')
 p=np.zeros_like(poly) if mode=='FusionZero' else poly
 model=TransferNet(x.shape[1],hidden,drop,mode,pretrained['shared_state'],p).to(device)
 # Inner validation for early stopping; never use test labels.
 tr,va=train_test_split(np.arange(len(y)),test_size=.2,random_state=seed)
 mean=float(y[tr].mean());std=max(float(y[tr].std()),1e-6)
 xx=torch.tensor(x,dtype=torch.float32,device=device)
 yy=torch.tensor((y-mean)/std,dtype=torch.float32,device=device)
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=.01)
 best=float('inf');best_epoch=0;best_state=None;hist=[]
 for epoch in range(1,args.epochs+1):
  model.train();idx=np.random.permutation(tr);running=[]
  for start in range(0,len(idx),args.batch_size):
   b=idx[start:start+args.batch_size];opt.zero_grad(set_to_none=True)
   loss=(model(xx[b])-yy[b]).square().mean()
   loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();running.append(float(loss.item()))
  model.eval()
  with torch.no_grad():val=float((model(xx[va])-yy[va]).square().mean().item())
  hist.append((float(np.mean(running)),val))
  if val<best-1e-4:best=val;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
  if epoch-best_epoch>=args.patience:break
 model.load_state_dict(best_state);model.eval()
 return model,mean,std,best_epoch,best
def predict_net(model,x,mean,std,device):
 with torch.no_grad():return model(torch.tensor(x,dtype=torch.float32,device=device)).cpu().numpy()*std+mean
def metric(y,p):
 return {'r2_log10':float(r2_score(y,p)),'rmse_log10':float(np.sqrt(mean_squared_error(y,p))),
         'mae_log10':float(mean_absolute_error(y,p)),
         'mae_conductivity':float(np.mean(np.abs(np.power(10,np.clip(y,-20,12))-
                                              np.power(10,np.clip(p,-20,12)))))}
def region(y,p,t):
 return {label:{'n':int(mask.sum()),'mae_log10':float(np.mean(abs(y[mask]-p[mask]))) if mask.any() else None,
                'bias_log10':float(np.mean(p[mask]-y[mask])) if mask.any() else None}
         for label,mask in [('low',y<t),('high',y>=t)]}
def aggregate(records):
 out={};
 for name in ALL:
  m=[f['metrics'][name] for f in records]
  out[name]={k:{'mean':float(np.mean([a[k] for a in m])),
                'sd':float(np.std([a[k] for a in m]))} for k in m[0]}
  for reg in ('low','high'):
   out[name][reg]={k:float(np.mean([f['regions'][name][reg][k] for f in records if f['regions'][name][reg][k] is not None]))
      for k in ('mae_log10','bias_log10')}
 return out
def plot(records,summary,df,y,poly_audit,output,t):
 fig,axs=plt.subplots(3,3,figsize=(19,14.6),constrained_layout=True)
 fig.suptitle('Stage 3R-A | Dual-channel PEDOT:PSS downstream transfer',fontsize=19)
 colors=['#9da8b4']*len(BASE)+['#5c9f9a']*len(NEURAL)
 def bar(ax,fn,title):
  ax.bar(range(len(ALL)),[fn(n) for n in ALL],color=colors)
  ax.set_xticks(range(len(ALL)),ALL,rotation=35,ha='right');ax.set_title(title)
 bar(axs[0,0],lambda n:summary[n]['r2_log10']['mean'],'A | Repeated CV R² log10 ↑')
 bar(axs[0,1],lambda n:summary[n]['rmse_log10']['mean'],'B | Repeated CV RMSE log10 ↓')
 bar(axs[0,2],lambda n:summary[n]['mae_log10']['mean'],'C | Repeated CV MAE log10 ↓')
 axs[1,0].hist(y,bins=18,color='#749cb3',edgecolor='white');axs[1,0].axvline(t,color='#c4775d',ls='--')
 axs[1,0].set_title('D | Conductivity target distribution')
 xx=np.arange(len(ALL));wid=.39
 axs[1,1].bar(xx-wid/2,[summary[n]['low']['mae_log10'] for n in ALL],width=wid,label=f'Low (<{t:g})',color='#c48c76')
 axs[1,1].bar(xx+wid/2,[summary[n]['high']['mae_log10'] for n in ALL],width=wid,label='High',color='#5c9f9a')
 axs[1,1].set_xticks(xx,ALL,rotation=35,ha='right');axs[1,1].legend();axs[1,1].set_title('E | Region MAE')
 axs[1,2].bar(range(len(ALL)),[summary[n]['low']['bias_log10'] for n in ALL],color=colors)
 axs[1,2].axhline(0,color='.4');axs[1,2].set_xticks(range(len(ALL)),ALL,rotation=35,ha='right')
 axs[1,2].set_title('F | Low-conductivity signed bias')
 for j,name in enumerate(('SVR_RBF','ProcessFrozen','FusionFrozen')):
  yy=[];pp=[]
  for rec in records:
   yy.extend(rec['truth']);pp.extend(rec['predictions'][name])
  yy=np.asarray(yy);pp=np.asarray(pp)
  axis=axs[2,j];axis.scatter(yy,pp,s=13,c='#5c9f9a',alpha=.35)
  lo=min(yy.min(),pp.min());hi=max(yy.max(),pp.max());axis.plot([lo,hi],[lo,hi],ls='--',c='.3')
  axis.axvline(t,ls=':',c='#c4775d');axis.set_xlabel('True log10 conductivity');axis.set_ylabel('Predicted')
  axis.set_title(f'{chr(71+j)} | {name} pooled OOF parity')
 for axis in axs.flat:axis.grid(axis='y',alpha=.12)
 fig.savefig(output,dpi=170,bbox_inches='tight');plt.close(fig)
def main():
 a=cli();torch.set_num_threads(a.threads);seed_all(a.seed)
 device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
 if a.quick:a.epochs=min(a.epochs,6);a.patience=min(a.patience,3)
 df,y,discarded=read_data(a.data)
 poly,poly_audit=polymer_embedding(a.stage1_checkpoint,a.edot_smiles,a.ssa_smiles,device)
 s2,shared=process_weights(a.stage2_checkpoint);source={'model_config':s2['model_config'],'shared_state':shared}
 if s2['model_config']['hidden']!=len(shared['0.bias']):raise RuntimeError('Stage2 hidden dimension mismatch')
 print(f'[DATA] n={len(df)} discarded={discarded}; low={int((y<a.low_threshold).sum())} high={int((y>=a.low_threshold).sum())}',flush=True)
 print(f'[WEIGHTS] Stage1 vocab={poly_audit["unknown_token_count"]} OOV; Stage2 hidden={s2["model_config"]["hidden"]}',flush=True)
 print('[CHEMISTRY] EDOT monomer:',a.edot_smiles,'SSA monomer:',a.ssa_smiles,flush=True)
 folds=list(RepeatedKFold(n_splits=a.splits,n_repeats=a.repeats,random_state=a.seed).split(df))
 if a.quick:folds=folds[:2]
 records=[]
 for fi,(train,test) in enumerate(folds):
  processor=preprocessor();xtr=np.asarray(processor.fit_transform(df.iloc[train]),dtype='float32')
  xte=np.asarray(processor.transform(df.iloc[test]),dtype='float32')
  yy=y[train];actual=y[test];pred={};training_info={}
  for name,model in baselines(a.seed+fi).items():
   model.fit(xtr,yy);pred[name]=np.asarray(model.predict(xte),dtype=float)
  for name in NEURAL:
   # Paired initialization / inner-val partition across neural controls.
   net,mean,std,epoch,val=fit_net(name,xtr,yy,a.seed+fi*100,a,source,poly,device)
   pred[name]=predict_net(net,xte,mean,std,device)
   training_info[name]={'best_epoch':epoch,'best_inner_val_mse':val}
  result={'fold':fi,'train_size':int(len(train)),'test_size':int(len(test)),'test_indices':test.tolist(),
          'truth':actual.tolist(),'predictions':{n:pred[n].tolist() for n in ALL},
          'metrics':{n:metric(actual,pred[n]) for n in ALL},
          'regions':{n:region(actual,pred[n],a.low_threshold) for n in ALL},'training':training_info}
  records.append(result)
  ranking=sorted([(n,result['metrics'][n]['r2_log10']) for n in ALL],key=lambda t:-t[1])
  print(f'[CV {fi+1}/{len(folds)}] best R²={[(n,round(v,3)) for n,v in ranking[:3]]}',flush=True)
 summary=aggregate(records);a.output.mkdir(parents=True,exist_ok=True)
 report={'stage':'3R-A','created_utc':datetime.now(timezone.utc).isoformat(),'n':len(df),'discarded':discarded,
         'data_path':str(a.data),'data_sha256':sha256(a.data),
         'checkpoint_sha256':{'stage1':sha256(a.stage1_checkpoint),'stage2':sha256(a.stage2_checkpoint)},
         'polymer_input':{'edot_smiles':a.edot_smiles,'ssa_smiles':a.ssa_smiles,**poly_audit},
         'cv':{'splits':a.splits,'repeats':a.repeats,'actual_folds':len(records),'seed':a.seed,
               'inner_validation_fraction':.2,'strict_outer_train_preprocessing':True},
         'summary':summary,'fold_records':records,
         'limitations':['The monomer pair is identical for all PEDOT rows and provides no sample-varying structural information.',
           'Stage1 was trained on WPSMILES; monomer-pair embedding is out-of-distribution and not a chemically validated polymer representation.',
           'Frozen polymer channel is a fixed embedding, not a per-sample learned chemistry variable.',
           'Neural methods reserve 20% of outer-training data for early stopping; classical baselines train on all outer-training data.',
           'No new checkpoints are saved; no test folds are used for parameter selection.']}
 js=a.output/'3ra_dual_channel_downstream.json';png=a.output/'3ra_dual_channel_downstream.png'
 js.write_text(json.dumps(safe(report),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
 plot(records,summary,df,y,poly_audit,png,a.low_threshold)
 print(f'[DONE] JSON={js} PNG={png}; no new weight files saved',flush=True)
if __name__=='__main__':main()
