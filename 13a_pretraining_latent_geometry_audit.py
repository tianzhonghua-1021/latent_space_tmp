#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 13a | Pretraining-objective latent geometry & accessibility audit.

CPU-only, FROZEN comparison of the FOUR original Stage-1.3 PolyBench2026
checkpoints on exactly identical polymer records. Preserves the Stage-1.3
record_tokens/encode_sequences preprocessing, vocab, and model.encode(ids).

Questions:
  (1) How do four pretraining objectives change 128D latent geometry?
  (2) Are different physical-property labels linearly accessible?
  (3) Does including Tg increase accessible Tg information (not a causal test)?
  (4) How different are their representation geometries (linear CKA)?

Output: ONE 3x3 PNG + ONE compact JSON (<10 MB). No embeddings saved.
A supplementary *descriptive* transfer audit, not yet a CO2 benchmark.
The original PolyBench split is NOT monomer-disjoint. A Ridge probe on a
supervised pretraining task is NOT an independent downstream validation.

Place beside 1_3_transformer_pretraining.py in polybench2026. The four
checkpoint .pt files must be in ./1_3_checkpoints/ (auto-discovered), and
0_2_master.csv under ./data/ or ./stage0_2_outputs/. No zip is needed.

Normal CPU run, Windows PowerShell (run from polybench2026):
 python .\13a_pretraining_latent_geometry_audit.py --threads 4 --max-rows 2400

Optional explicit checkpoint directory:
 python .\13a_pretraining_latent_geometry_audit.py --checkpoint-dir "D:\TJU\Automatic experiment\meso_encoder\polybench2026\1_3_checkpoints" --threads 4

Quick test using synthetic records and the REAL checkpoint files:
 python .\13a_pretraining_latent_geometry_audit.py --self-test --max-rows 180 --batch-size 32

Full data (may be much slower): --max-rows 0
"""
from __future__ import annotations
import argparse
import importlib.util
import io
import json
import math
import os
import sys
import zipfile
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

STAGE='13a_pretraining_latent_geometry_audit'
VARIANTS=('P0_SIX_160','P1_SIX_256','P2_MD5_256','P3_SIX_WEIGHTED_256')
TARGETS=('Cp','Cv','Rg','density','refractive_index','Tg_K')
ALPHAS=(0.1,1.,10.,100.)
COLORS=('#6387a7','#268a76','#b18a54','#8970a6')
EPS=1e-12

def args():
 p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--checkpoint-dir',default='1_3_checkpoints',help='Unzipped directory containing four original .pt files (relative to script by default)')
 p.add_argument('--checkpoint-zip',default=None,help='Optional legacy .zip source; overrides checkpoint directory if supplied')
 p.add_argument('--data',default=None,help='0_2_master.csv with canonical Stage 1.3 columns')
 p.add_argument('--legacy-script',default=None,help='Exact original 1_3_transformer_pretraining.py')
 p.add_argument('--output-dir',default=None)
 p.add_argument('--max-rows',type=int,default=2400,help='Stratified subsample; 0=all 46,300 rows')
 p.add_argument('--seed',type=int,default=42)
 p.add_argument('--device',choices=['cpu'],default='cpu')
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--batch-size',type=int,default=64)
 p.add_argument('--dpi',type=int,default=220)
 p.add_argument('--self-test',action='store_true',help='Synthetic input to verify real-checkpoint loading, NOT actual science')
 p.add_argument('--no-progress',action='store_true',help='Disable tqdm progress bars (e.g. in automated logs)')
 a=p.parse_args()
 if a.max_rows<0 or min(a.threads,a.batch_size,a.dpi)<1:p.error('Invalid resource arguments')
 return a

def get_legacy(path):
 if not path.is_file():raise FileNotFoundError(f'Stage 1.3 tokenizer/model script missing: {path}')
 spec=importlib.util.spec_from_file_location('stage13_legacy',path)
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 assert hasattr(mod,'record_tokens') and hasattr(mod,'encode_sequences') and hasattr(mod,'PolymerTransformer')
 return mod

def locate(root,p,options):
 if p:
  q=Path(p)
  if q.exists():return q.resolve()
  q=root/p
  if q.exists():return q.resolve()
  raise FileNotFoundError(f'Not found: {p}')
 for opt in options:
  q=root/opt
  if q.is_file():return q
 raise FileNotFoundError(f'No file found among: {options}; please supply explicit path')

def sha256(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def checkpoints(a,root):
 """Prefer the four unzipped checkpoint files; optional explicit zip fallback."""
 if a.checkpoint_zip is not None:
  archive=locate(root,a.checkpoint_zip,[])
  with zipfile.ZipFile(archive) as z:
   files=set(z.namelist())
   ck={}
   for v in tqdm(VARIANTS,desc='Loading checkpoints',unit='model',disable=a.no_progress):
    name=f'1_3_{v}_best.pt'
    if name not in files:raise FileNotFoundError(f'Missing in zip: {name}')
    ck[v]=torch.load(io.BytesIO(z.read(name)),map_location='cpu',weights_only=True)
  return ck,{'source_file':str(archive),'source_sha256':sha256(archive)}

 directory=Path(a.checkpoint_dir)
 if not directory.is_absolute():directory=root/directory
 if not directory.is_dir():
  # Backward-compatible auto-discovery only when using the default directory.
  candidate=root/'1_3_checkpoints.zip'
  if a.checkpoint_dir=='1_3_checkpoints' and candidate.is_file():
   a.checkpoint_zip=str(candidate)
   tqdm.write(f'[13a] Directory not found, falling back to archive: {candidate}')
   return checkpoints(a,root)
  raise FileNotFoundError(f'Checkpoint directory missing: {directory}\n'
                          'Extract all four .pt files there or pass --checkpoint-dir.')
 missing=[f'1_3_{v}_best.pt' for v in VARIANTS
          if not (directory/f'1_3_{v}_best.pt').is_file()]
 if missing:raise FileNotFoundError(f'Missing checkpoint(s) in {directory}: {missing}')
 ck={}
 for v in tqdm(VARIANTS,desc='Loading checkpoints',unit='model',disable=a.no_progress):
  ck[v]=torch.load(directory/f'1_3_{v}_best.pt',map_location='cpu',weights_only=True)
 return ck,{'source_dir':str(directory.resolve()),'files':[f'1_3_{v}_best.pt' for v in VARIANTS]}

def verify_ckpts(ck):
 vb=ck[VARIANTS[0]]['vocab'];source=ck[VARIANTS[0]]['source_sha256']
 audit={}
 for name,item in ck.items():
  for k in ('state_dict','vocab','model_config','targets','target_mean','target_std','max_monomers','source_sha256'):
   if k not in item:raise ValueError(f'{name}: missing {k}')
  if item['source_sha256']!=source:raise ValueError('Not the same original master dataset')
  cfg=item['model_config'];n=len(item['targets'])
  if cfg['d_model']!=128 or cfg['n_targets']!=n or item['vocab']!=vb:raise ValueError('Config/vocab mismatch')
  audit[name]={'max_len':int(cfg['max_len']),'n_targets':n,'targets':item['targets'],
               'best_epoch':int(item['best_epoch']),'split_policy':item['split_policy'],
               'loss_scheme':item['loss_scheme'],'task_weights':list(map(float,item['task_weights'])),
               'vocab_size':int(cfg['vocab_size']),'input_source_sha256':item['source_sha256']}
 return audit

def fake_data(n,seed):
 rng=np.random.default_rng(seed+7)
 monos=['C=C','CC','c1ccccc1','CO','C(=O)O','NCC','CCO','C#N','CC(=O)C']
 arch=['homopolymer','alternating','block','random']
 rows=[]
 for i in range(n):
  m=rng.choice(len(monos),int(rng.choice([1,2])),replace=False)
  fractions=[1.] if len(m)==1 else [.4,.6]
  z=float(m.sum());r={'monomers_json':json.dumps([monos[j] for j in m]),
    'fractions_json':json.dumps(fractions),'architecture':arch[i%4],
    'split':'train' if i%10<7 else ('val' if i%10<9 else 'test')}
  for k,t in enumerate(TARGETS):r[t]=float(.7*z + rng.normal(scale=1.2)+k*.3)
  rows.append(r)
 return pd.DataFrame(rows)

def sample_rows(df,n,seed):
 if n==0 or len(df)<=n:return df.reset_index(drop=True)
 frac=df['split'].value_counts(normalize=True)
 # Preserve all three source splits at usable sizes for holdout evaluation.
 ns={s:max(3,round(n*float(frac.get(s,0)))) for s in ('train','val','test')}
 ns['train']+=n-sum(ns.values())
 rng=np.random.default_rng(seed)
 chunks=[]
 for s in ('train','val','test'):
  ids=np.flatnonzero(df['split'].eq(s).values)
  if len(ids)==0:raise ValueError(f'Data lacks required split {s}')
  chunks.append(df.iloc[np.sort(rng.choice(ids,min(ns[s],len(ids)),replace=False))])
 return pd.concat(chunks,ignore_index=True)

def embeddings(legacy,frame,item,a):
 vocab=item['vocab'];cfg=item['model_config'];len_max=int(cfg['max_len'])
 seq=[legacy.record_tokens(row,item['max_monomers'])
      for _,row in tqdm(frame.iterrows(),total=len(frame),desc='  Tokenizing',unit='polymer',
                        leave=False,disable=a.no_progress,mininterval=0.25)]
 tok,truncated,unknown=legacy.encode_sequences(seq,vocab,len_max)
 model=legacy.PolymerTransformer(**cfg)
 model.load_state_dict(item['state_dict'],strict=True)
 model.to('cpu').eval()
 Z=[];P=[]
 with torch.inference_mode():
  for idx in tqdm(range(0,len(tok),a.batch_size),desc='  CPU inference',unit='batch',
                  leave=False,disable=a.no_progress,mininterval=0.25):
   ids=torch.from_numpy(tok[idx:idx+a.batch_size]).long()
   Z.append(model.encode(ids).cpu().numpy())
   P.append(model(ids).cpu().numpy())
 z=np.concatenate(Z);pred=np.concatenate(P)
 if z.shape!=(len(frame),128) or not np.isfinite(z).all():raise ValueError('Invalid embedding')
 return z,pred,{'truncated_count':int(truncated),'truncated_fraction':float(truncated/len(tok)),
                'unknown_token_count':int(sum(unknown.values())),'unknown_tokens':dict(unknown)}

def effective_rank(z):
 z=z-z.mean(0);s=np.linalg.svd(z,full_matrices=False,compute_uv=False)
 ev=s*s;ev=ev/max(ev.sum(),EPS);ev=ev[ev>EPS]
 return float(np.exp(-(ev*np.log(ev)).sum())),np.cumsum(ev) if len(ev) else np.array([0.])

def linear_cka(x,y):
 X=x-x.mean(0);Y=y-y.mean(0)
 xx=X.T@X;yy=Y.T@Y;xy=X.T@Y
 return float(np.sum(xy*xy)/max(np.sqrt(np.sum(xx*xx)*np.sum(yy*yy)),EPS))

def property_audit(frame,z,raw_pred,ck,show_progress=True):
 s=frame['split'].astype(str).to_numpy()
 out={};axes={n:i for i,n in enumerate(ck['targets'])}
 for label in tqdm(TARGETS,desc='  Property probes',unit='task',leave=False,
                   disable=not show_progress,mininterval=0.25):
  if label not in frame:continue
  y=pd.to_numeric(frame[label],errors='coerce').to_numpy(float)
  masks={spl:(s==spl)&np.isfinite(y) for spl in ('train','val','test')}
  count={key:int(v.sum()) for key,v in masks.items()}
  if count['train']<25 or count['val']<5 or count['test']<5:
   out[label]={'status':'insufficient_labels','n':count};continue
  train,val,test=(masks[x] for x in ('train','val','test'))
  scaler=StandardScaler().fit(z[train]);xt=scaler.transform(z[train]);xv=scaler.transform(z[val]);xs=scaler.transform(z[test])
  sd=max(float(np.std(y[train])),1e-12);mu=float(np.mean(y[train]))
  yt=(y[train]-mu)/sd
  opts=[]
  for al in ALPHAS:
   m=Ridge(alpha=al).fit(xt,yt);pv=m.predict(xv)*sd+mu
   opts.append((mean_absolute_error(y[val],pv),al,m))
  _,alpha,model=min(opts,key=lambda x:(x[0],x[1]))
  pred=model.predict(xs)*sd+mu
  results={'status':'ok','n':count,'selected_alpha':float(alpha),
           'test_probe_R2':float(r2_score(y[test],pred)),'test_probe_MAE':float(mean_absolute_error(y[test],pred))}
  if label in axes:
   pp=raw_pred[test,axes[label]]*float(ck['target_std'][axes[label]])+float(ck['target_mean'][axes[label]])
   results['test_pretrained_head_R2']=float(r2_score(y[test],pp))
  out[label]=results
 return out

def compact(x):
 if isinstance(x,dict):return {str(k):compact(v) for k,v in x.items()}
 if isinstance(x,(tuple,list,np.ndarray)):return [compact(v) for v in x]
 if isinstance(x,np.generic):return compact(x.item())
 if isinstance(x,float):return round(x,7) if np.isfinite(x) else None
 return x

def plot(report,embeddings_by_name,frame,path,dpi):
 fig,axs=plt.subplots(3,3,figsize=(17.5,12.5),constrained_layout=True)
 names=list(VARIANTS);nn=np.arange(4)
 cmap={n:COLORS[i] for i,n in enumerate(names)}
 er=[report['geometry'][n]['effective_rank'] for n in names]
 axs[0,0].bar(nn,er,color=COLORS);axs[0,0].set_xticks(nn,[n.split('_')[0] for n in names]);axs[0,0].set_title('a  Effective rank of 128D CLS')
 for n in names:axs[0,1].plot(report['geometry'][n]['cumulative_variance'][:22],label=n.split('_')[0],lw=2)
 axs[0,1].set_xlabel('PC rank');axs[0,1].set_ylabel('Cumulative fraction');axs[0,1].set_title('b  Latent variance spectrum');axs[0,1].legend(fontsize=8)
 sim=np.asarray(report['CKA']['values']);im=axs[0,2].imshow(sim,vmin=0,vmax=1,cmap='Blues')
 axs[0,2].set_xticks(nn,[n.split('_')[0] for n in names]);axs[0,2].set_yticks(nn,[n.split('_')[0] for n in names]);axs[0,2].set_title('c  Across-checkpoint linear CKA')
 for i in range(4):
  for j in range(4):axs[0,2].text(j,i,f'{sim[i,j]:.2f}',ha='center',va='center',fontsize=9)
 fig.colorbar(im,ax=axs[0,2],fraction=.05)
 lab=list(TARGETS)
 vals=np.array([[report['probes'][n][t].get('test_probe_R2',np.nan) for t in lab] for n in names],float)
 im=axs[1,0].imshow(vals,cmap='RdYlGn',vmin=-.2,vmax=1,aspect='auto')
 axs[1,0].set_yticks(nn,[n.split('_')[0] for n in names]);axs[1,0].set_xticks(np.arange(6),['Cp','Cv','Rg','rho','n','Tg']);axs[1,0].set_title('d  Frozen latent → property Ridge R²');fig.colorbar(im,ax=axs[1,0],fraction=.05)
 raw=np.array([[report['probes'][n][t].get('test_pretrained_head_R2',np.nan) for t in lab] for n in names])
 im=axs[1,1].imshow(raw,cmap='RdYlGn',vmin=-.2,vmax=1,aspect='auto')
 axs[1,1].set_yticks(nn,[n.split('_')[0] for n in names]);axs[1,1].set_xticks(np.arange(6),['Cp','Cv','Rg','rho','n','Tg']);axs[1,1].set_title('e  Original pretrained head test R²');fig.colorbar(im,ax=axs[1,1],fraction=.05)
 tg=vals[:,-1];axs[1,2].bar(nn,np.nan_to_num(tg,nan=0),color=COLORS)
 axs[1,2].set_ylim(min(-.2,np.nanmin(tg)-.1) if np.any(np.isfinite(tg)) else -.2,1)
 axs[1,2].set_xticks(nn,[n.split('_')[0] for n in names]);axs[1,2].set_title('f  Tg probe (no head on P2)')
 axs[2,0].bar(nn,[report['encoding'][n]['truncated_fraction'] for n in names],color=COLORS)
 axs[2,0].set_xticks(nn,[n.split('_')[0] for n in names]);axs[2,0].set_title('g  Token truncation fraction')
 XX=embeddings_by_name['P2_MD5_256'];pcs=PCA(n_components=2).fit_transform(XX)
 d=pd.to_numeric(frame.get('density',pd.Series(np.zeros(len(frame)))),errors='coerce').to_numpy(float)
 norm=np.isfinite(d)
 axs[2,1].scatter(pcs[~norm,0],pcs[~norm,1],s=7,c='lightgray')
 sc=axs[2,1].scatter(pcs[norm,0],pcs[norm,1],c=d[norm],s=9,cmap='viridis',alpha=.7)
 axs[2,1].set_title('h  P2 PCA geometry · density');fig.colorbar(sc,ax=axs[2,1],fraction=.05)
 axs[2,2].axis('off')
 lines=['i  Scope & limitations','',f'Rows: {report["n_sampled"]} of {report["n_master"]}',
        'Four frozen pretrained checkpoints','Original Stage 1.3 tokenizer + vocabulary',
        'Stage 1.3 ORIGINAL split is not monomer-disjoint',
        'Source pretraining target probe is not', 'independent downstream transfer evidence.',
        'P1/P2 differ in both target set and training rows.',
        'No CO2 comparison is performed in Stage 13a.',
        f'Synthetic test: {report["self_test"]}']
 axs[2,2].text(.01,.96,'\n'.join(lines),va='top',fontsize=10,transform=axs[2,2].transAxes)
 fig.suptitle('Stage 13a | Pretraining objectives shape polymer latent geometry',fontsize=16,weight='bold')
 fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig)

def main():
 a=args();torch.set_num_threads(a.threads)
 root=Path(__file__).resolve().parent
 tqdm.write(f'[13a] Project root: {root}')
 legacy_path=locate(root,a.legacy_script,['1_3_transformer_pretraining.py'])
 legacy=get_legacy(legacy_path)
 ck,src=checkpoints(a,root);audit=verify_ckpts(ck)
 if a.self_test:
  df=fake_data(max(a.max_rows,180),a.seed)
  master={'mode':'synthetic','sha256':None}
 else:
  path=locate(root,a.data,['stage0_2_outputs/0_2_master.csv','data/0_2_master.csv','PolymerBenchmark2026/stage0_2_outputs/0_2_master.csv'])
  tqdm.write(f'[13a] Reading source CSV: {path}')
  df=pd.read_csv(path,low_memory=False);master={'mode':'real','path':str(path),'sha256':sha256(path)}
  if master['sha256']!=audit[VARIANTS[0]]['input_source_sha256']:
   raise ValueError('0_2_master.csv SHA256 differs from checkpoint source. Refuse potentially mismatched raw input.')
 req={'monomers_json','fractions_json','architecture','split'}
 if not req.issubset(df.columns):raise ValueError(f'CSV missing: {sorted(req-set(df.columns))}')
 if set(df.split.unique())!={'train','val','test'}:raise ValueError('Requires original train/val/test split labels')
 n_all=len(df);frame=sample_rows(df,a.max_rows,a.seed)
 emb={};enc={};probes={};geometry={}
 with threadpool_limits(limits=a.threads):
  for n in tqdm(VARIANTS,desc='Checkpoints analysed',unit='model',disable=a.no_progress):
   tqdm.write(f'[13a] Analysing {n} | {len(frame)} polymers on CPU')
   x,p,stats=embeddings(legacy,frame,ck[n],a)
   er,ev=effective_rank(x)
   geometry[n]={'effective_rank':er,'top5_variance_fraction':float(ev[min(4,len(ev)-1)]),
                'cumulative_variance':[float(v) for v in ev[:80]],
                'embedding_dim':int(x.shape[1]),'centered_norm_mean':float(np.linalg.norm(x-x.mean(0),axis=1).mean())}
   probes[n]=property_audit(frame,x,p,ck[n],show_progress=not a.no_progress);emb[n]=x;enc[n]=stats
   tqdm.write(f'[13a] {n}: effective rank={er:.2f}; truncated={stats["truncated_count"]}/{len(frame)}')
 tqdm.write('[13a] Computing checkpoint-to-checkpoint CKA ...')
 sim=np.array([[linear_cka(emb[x],emb[y]) for y in VARIANTS] for x in VARIANTS])
 report={'stage':STAGE,'revision':'v1.1_cpu_directory_tqdm','self_test':a.self_test,'data':master,'checkpoint':src,
         'n_master':n_all,'n_sampled':len(frame),'sample_split_counts':frame.split.value_counts().to_dict(),
         'params':{'seed':a.seed,'max_rows':a.max_rows,'batch_size':a.batch_size,'threads':a.threads,'progress_enabled':not a.no_progress},
         'architecture':audit,'encoding':enc,'geometry':geometry,'CKA':{'order':list(VARIANTS),'values':sim.tolist()},'probes':probes,
         'interpretation_limits':[
          'Stage 1.3 uses monomers_json/fractions_json/architecture, not the legacy WPSMILES tokenizer of Stage 11c.',
          'P1/P2 difference is confounded by supervised label availability and training-row composition.',
          'Original pretraining split shares monomers across partitions and is not monomer-disjoint.',
          'Ridge probes of pretraining tasks are descriptive and not an independent transfer benchmark.',
          'Subsampling impacts low-label tasks; do not compare missing task scores.',
          'No CO2 outcomes or multimodal fusion evaluated in 13a.'
         ]}
 out=Path(a.output_dir) if a.output_dir else root/'stage13_13a_outputs';out.mkdir(parents=True,exist_ok=True)
 png=out/(STAGE+'.png');jpath=out/(STAGE+'.json')
 tqdm.write('[13a] Rendering 9-panel PNG ...')
 plot(report,emb,frame,png,a.dpi)
 js=json.dumps(compact(report),ensure_ascii=False,separators=(',',':')).encode('utf-8')
 if len(js)>=10_000_000:raise RuntimeError('JSON >=10 MB; stopping instead of producing oversized artifact')
 jpath.write_bytes(js)
 print(f'[13a] PNG: {png} | JSON: {jpath} ({len(js)/1e6:.3f} MB)')

if __name__=='__main__':main()
