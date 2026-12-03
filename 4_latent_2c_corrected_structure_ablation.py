#!/usr/bin/env python
"""Matched-cohort structure annotation ablation for Bath FTIR / CO2.
Requires the existing 4_latent_1, 4_latent_2 and 2_spec_3 scripts.
No mutation of source data. Outputs one JSON and one 600-dpi PNG.
"""
from __future__ import annotations
import argparse, json, sys, importlib.util, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

STAGE='4_latent_2c_corrected_structure_ablation'
NAMES=['D0_original','D1_exclusion','D2_corrected','D3_recovered','D4_mask_D','D5_mask_CD']
SHORT=['Original','Exclude','Corrected','Recovered','Mask D','Mask C+D']
COLORS=['#406D9B','#BE8844','#228577','#8D73AD','#B75C61','#637580']
EXCLUDED={78,80,142,143,149,150,170,171,178,179}

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or not path.is_file(): raise FileNotFoundError(path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def config():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('root','input-dir','checkpoint','output-dir','audit-json'):p.add_argument('--'+x)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--lambdas',nargs='+',type=float,default=[0,.01,.1,.5,1,5,10])
    for k,v in {'folds':5,'inner-folds':4,'epochs':200,'threads':4,'batch-size':64,'latent-dim':16,'ftir-dim':24,'poly-dim':32,'random-controls':3,'dpi':600}.items():p.add_argument('--'+k,type=int,default=v)
    for k,v in {'alpha':10.,'mapping-alpha':10.,'learning-rate':.02}.items():p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed');p.add_argument('--no-bottleneck',action='store_true',help='Also run full FTIR-PCA dimension tied projection (requires poly-dim >= ftir-dim)')
    a=p.parse_args();a.regressor='ridge';a.iterations=400
    if min(a.folds,a.inner_folds)<2 or min(a.epochs,a.threads,a.batch_size,a.latent_dim,a.ftir_dim,a.poly_dim,a.dpi)<1 or a.random_controls<0 or a.latent_dim>min(a.ftir_dim,a.poly_dim) or (a.no_bottleneck and a.poly_dim<a.ftir_dim):p.error('Invalid dimensions/counts')
    if not np.isfinite(a.lambdas).all() or 0 not in a.lambdas or min(a.lambdas)<0 or len(set(a.lambdas))!=len(a.lambdas) or len(set(a.seeds))!=len(a.seeds) or not all(np.isfinite(x) and x>0 for x in (a.alpha,a.mapping_alpha,a.learning_rate)):p.error('Invalid lambdas/seeds/hyperparameters')
    a.lambdas=sorted(a.lambdas);return a

def prepare_records(audit):
    records=sorted([r for r in audit['records'] if r['target_and_spectra_eligible']],key=lambda r:int(r['Item']))
    ids=np.array([int(r['Item']) for r in records]);assert len(set(ids))==len(ids)
    grades=np.array([r['grade'] for r in records]);orig=np.array([r['original_psmiles'] or '' for r in records],object)
    native=np.array([r['stage2_complete_case'] for r in records],bool)
    if not EXCLUDED.issubset(set(ids[native])):raise ValueError('Missing prespecified exclusion Items')
    corr=orig.copy();sel=np.array([r['selected_psmiles'] or '' for r in records],object)
    for j,r in enumerate(records):
        if grades[j]=='B':
            rec=audit['candidate_overrides_for_exploratory_2c'].get(str(ids[j]))
            if not rec or rec['candidate_psmiles']!=sel[j] or rec['original_smiles']!=orig[j]:raise ValueError(f'Invalid B mapping: {ids[j]}')
            corr[j]=sel[j]
    if np.any(corr==''):raise ValueError('Recovery incomplete for eligible Items')
    # D3 preserves the original D strings. D4/5 exclude D (and C) from every structural fit.
    # D candidates remain in audit, never enter a model; D3 is explicitly legacy-structure exposure.
    full=np.ones(len(ids),bool);none=np.ones(len(ids),bool);allowed=np.array([r['alignment_eligible'] for r in records],bool)
    policies=[(native,none,'orig'),(native & ~np.isin(ids,list(EXCLUDED)),none,'orig'),(native,none,'corr'),(full,none,'corr'),(full,allowed,'corr'),(full,allowed & np.isin(grades,['A','B']),'corr')]
    y=np.log10([float(r['target_value']) for r in records]);counts=np.array([len(r['spectrum_ids']) for r in records]);assert np.isfinite(y).all() and (counts>0).all()
    return records,ids,grades,orig,corr,sel,y,counts,dict(zip(NAMES,policies))

def groups_union(ids, records, token_sets, audit):
    parent={int(i):int(i) for i in ids}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        if a in parent and b in parent:parent[find(b)]=find(a)
    # Same key across versions also merges (not just within version).
    seen={}
    for keymap in token_sets:
        for i,h in keymap.items():
            if not h:continue
            if h in seen:union(i,seen[h])
            else:seen[h]=i
    for paths in ('original_periodic','selected_periodic','original_literal','selected_literal','original_token','selected_token'):
        for g in audit['collisions']['eligible'].get(paths,[]):
            for i in g[1:]:union(g[0],i)
    # Cross-version canonical and periodic graph keys from audit, conservative grouping even review-only candidates.
    seen={}
    for r in records:
        i=int(r['Item'])
        for field in ('original_structure_audit','selected_structure_audit'):
            d=r.get(field) or {}
            for kind in ('canonical_unmapped','periodic_constitution_key'):
                h=d.get(kind)
                if h:
                    key=(kind,h)
                    if key in seen:union(i,seen[key])
                    else:seen[key]=i
    return np.array([find(int(i)) for i in ids])

def read_inputs(root,a,audit,a1,a2,base,device):
    records,ids,grades,orig,corr,sel,y,counts,policies=prepare_records(audit)
    source=Path(base.find_dataset(root,a.input_dir));ckpt=Path(a.checkpoint).resolve() if a.checkpoint else root/'weight/1r_a_polymer_encoder.pt'
    for f,key in [('Dataset.csv','source_csv_sha256'),('graphs.csv','graphs_csv_sha256')]:
        if sha(source/'data/bath1709'/f)!=audit[key]:raise ValueError(f'Source checksum mismatch: {f}; rerun annotation audit')
    if audit.get('tokenizer',{}).get('sha256') and sha(ckpt)!=audit['tokenizer']['sha256']:raise ValueError('Checkpoint differs from audit')
    if audit.get('tokenizer',{}).get('attachment_mode') not in (None,a.attachment_mode):raise ValueError('Attachment mode differs from audit')
    rows=[]
    for r in records:
        for sid in r['spectrum_ids']:
            rows.append({**r['source_metadata'],'Item':int(r['Item']),'sid':int(sid),'SMILES':r['original_psmiles'],'CO2':float(r['target_value'])})
    meta=pd.DataFrame(rows);raw=a1.read_spectra(source,meta);items=meta.Item.to_numpy(int)
    # Validate against actual legacy pipeline so D0 matches its input set; recover missing only from audit.
    old=base.prepare_table(source,a.target);old=old.loc[old.SMILES.notna() & old.SMILES.astype(str).str.strip().ne('')]
    oldpairs=set(zip(old.Item.astype(int),old.sid.astype(int)));expected=set(zip(meta.loc[meta.Item.isin(ids[policies[NAMES[0]][0]]),'Item'],meta.loc[meta.Item.isin(ids[policies[NAMES[0]][0]]),'sid']))
    if oldpairs!=expected:raise ValueError('Legacy dataset and audited D0 spectrum pairs differ')
    audit_y={int(r['Item']):float(r['target_value']) for r in records}
    if any(not np.isclose(float(v),audit_y[int(i)],rtol=1e-10,atol=0) for i,v in zip(old.Item,old[base.TARGETS[a.target]])):raise ValueError('Legacy target and audit mismatch')
    lookup=old.groupby('Item').SMILES.first().astype(str).to_dict()
    if any(str(orig[j]).strip()!=str(lookup[int(i)]).strip() for j,i in enumerate(ids) if int(i) in lookup):raise ValueError('Legacy structure mismatch')
    # Embed one row per unique Item/representation; same historical encoder interface.
    ck=torch.load(ckpt,map_location='cpu',weights_only=True);legacy=base.load_legacy_model(root);vocab=ck['vocab'];maxlen=ck['model_config']['max_len']
    embs={};enc_audit={};token_sets=[];token_details={}
    for label,strings in [('orig',orig),('corr',corr),('selected',sel)]:
        tok={int(i):a2.tokenize(str(s),legacy,vocab,maxlen,a.attachment_mode) for i,s in zip(ids,strings) if str(s).strip()}
        if any(t['error'] or t['oov_tokens'] or t['truncated'] for t in tok.values()):raise ValueError(f'Token incompatibility: {label}, inspect annotation records')
        token_sets.append({i:t['token_sha256'] for i,t in tok.items()});token_details[label]=token_sets[-1]
        if label=='selected':continue
        valid=np.array([bool(str(s).strip()) for s in strings]);m=meta.drop_duplicates('Item').set_index('Item').loc[ids[valid]].reset_index();m['SMILES']=strings[valid]
        z,ea=base.tensor_embeddings(root,m,ckpt,device,a.batch_size,a.attachment_mode);z=np.asarray(z,float)
        if z.ndim!=2 or len(z)!=valid.sum() or not np.isfinite(z).all():raise ValueError(f'Invalid embeddings {label}')
        zz=np.full((len(ids),z.shape[1]),np.nan);zz[valid]=z;embs[label]=zz;enc_audit[label]=ea
    # Group exact embedding collisions across versions too, including unchanged originals.
    token_sets.append({int(i):hashlib.sha256(np.asarray(z,dtype='<f8').tobytes()).hexdigest() for i,z in zip(ids,embs['orig']) if np.isfinite(z).all()})
    token_sets.append({int(i):hashlib.sha256(np.asarray(z,dtype='<f8').tobytes()).hexdigest() for i,z in zip(ids,embs['corr']) if np.isfinite(z).all()})
    groups=groups_union(ids,records,token_sets,audit)
    return records,ids,grades,y,counts,policies,raw,items,embs,groups,{'source':str(source),'checkpoint':str(ckpt),'encoder':enc_audit,'token_hashes':token_details,'embedding_changes':{str(i):float(np.linalg.norm(x-z)) for i,x,z in zip(ids,embs['orig'],embs['corr']) if np.isfinite(x).all()}}

def fold_features(a1,a2,raw,items,ids,tr,te,z,allow,a,k):
    rtr=np.flatnonzero(np.isin(items,ids[tr]));rte=np.flatnonzero(np.isin(items,ids[te]));itr=items[rtr];ite=items[rte]
    grid=a1.fit_grid(raw,rtr);xtr,etr=a1.resample(raw,rtr,grid);xte,ete=a1.resample(raw,rte,grid)
    ct=a1.mean_by(xtr,itr,ids[tr]);fp=a1.fit_pca(ct,a.ftir_dim);ft=fp.transform(xtr);fe=fp.transform(xte);fc=a1.mean_by(ft,itr,ids[tr]);fce=a1.mean_by(fe,ite,ids[te]);scale=a2.scalar_scale(fc[:,:k]);
    maskt=allow[tr];maske=allow[te]
    if maskt.sum()<=k:raise ValueError('Insufficient trusted structure training Items for fixed latent dimension')
    zp=a1.fit_pca(z[tr[maskt]],a.poly_dim);zt=np.zeros((len(tr),zp.n_components_));ze=np.zeros((len(te),zp.n_components_));zt[maskt]=zp.transform(z[tr[maskt]]);ze[maske]=zp.transform(z[te[maske]]) if maske.any() else ze[maske]
    if min(zt.shape[1],ft.shape[1])<k:raise ValueError('Requested latent dimension unavailable')
    asc=a2.scalar_scale(zt[maskt,:k]);idx=np.searchsorted(ids[tr],itr);assert np.array_equal(ids[tr][idx],itr)
    return dict(ft=ft/scale,fe=fe/scale,fct=fc/scale,fce=fce/scale,zt=zt,ze=ze,at=zt[:,:k]/asc,ae=ze[:,:k]/asc,itr=itr,ite=ite,groupidx=idx,k=k,mt=maskt,me=maske,edge_train=float(etr.mean()),edge_test=float(ete.mean()),fp_var=float(fp.explained_variance_ratio_.sum()),zp_var=float(zp.explained_variance_ratio_.sum()))

def train_masked(f,lam,mode,a,device):
    x=torch.as_tensor(f['ft'],dtype=torch.float32,device=device);anchor=torch.as_tensor(f['at'],dtype=torch.float32,device=device);idx=torch.as_tensor(f['groupidx'],device=device);m=torch.as_tensor(f['mt'],dtype=torch.bool,device=device)
    n=len(anchor);cnt=torch.bincount(idx,minlength=n).float();w=1/cnt[idx]/n;wm=m[idx].float()/cnt[idx]/m.sum();k=f['k']
    W=torch.nn.Parameter(torch.eye(x.shape[1],device=device)[:k].clone());opt=torch.optim.Adam([W],lr=a.learning_rate)
    for epoch in range(a.epochs):
        opt.zero_grad();z=x@W.T;cent=torch.zeros((n,k),device=device).index_add(0,idx,z)/cnt[:,None];rec=((z@W-x).square().mean(1)*w).sum();align=(cent[m]-anchor[m]).square().mean();within=((z-cent[idx]).square().mean(1)*wm).sum();loss=rec+lam*(align+(within if mode=='sample' else 0))
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        loss.backward();opt.step()
    return W.detach().cpu().numpy().astype(float),{'loss':float(loss.detach().cpu()),'reconstruction':float(rec.detach().cpu()),'centroid':float(align.detach().cpu()),'within':float(within.detach().cpu())}

def reg(x,y,a):return make_pipeline(StandardScaler(),Ridge(alpha=a.alpha)).fit(x,y)

def probes(f,yy,a,at=None,ae=None):
    mt,me=f['mt'],f['me'];zt,ze=f['zt'],f['ze'];ft,fe=(f['fct'],f['fce']) if at is None else (at,ae)
    sp=np.full(len(me),np.nan);fp=reg(ft,yy,a).predict(fe);joint=fp.copy()
    if me.any():
        sp[me]=reg(zt[mt],yy[mt],a).predict(ze[me]);joint[me]=reg(np.c_[zt[mt],ft[mt]],yy[mt],a).predict(np.c_[ze[me],fe[me]])
    # No fake zero-valued structure prediction for masked test Items. Joint falls back to FTIR trained on all.
    return sp,fp,joint

def geom(a1,a2,f,W,testids,mask):
    rr=np.isin(f['ite'],testids[mask]);ff=dict(f,fe=f['fe'][rr],ite=f['ite'][rr],ae=f['ae'][mask]);g=a2.geometry(a1,ff,W,testids[mask]);
    # Alignment error is defined only where structure is trusted; measure on shared trusted cohort.
    return g

def evaluate(a1,a2,ids,grades,y,counts,policies,raw,items,embs,groups,a,device):
    # Single universal partition. D0/D2 equal cohort, D3/D4/D5 equal cohort.
    common=policies[NAMES[1]][0];trusted_common=common & np.isin(grades,['A','B']);orig_common=policies[NAMES[0]][0];allmask=np.ones(len(ids),bool)
    run=[];foldlogs=[];oof=[];randlogs=[];random_runs=[]
    keys=[(k,mode,float(l)) for k in ([a.latent_dim,a.ftir_dim] if a.no_bottleneck and a.ftir_dim!=a.latent_dim else [a.latent_dim]) for mode in ('sample','centroid') for l in a.lambdas]
    for seed in a.seeds:
        parts=list(a1.split_group(groups,seed,a.folds));seed_results={}
        for name,(eligible,allow,version) in policies.items():
            basep={m:np.full(len(ids),np.nan) for m in ('structure','ftir','concat')};pred={k:{m:np.full(len(ids),np.nan) for m in ('aligned_ftir','joint')} for k in keys};geo={k:[] for k in keys}
            for fold,(tr0,te0) in enumerate(parts):
                tr=tr0[eligible[tr0]];te=te0[eligible[te0]]
                if not len(te):continue
                assert not set(groups[tr])&set(groups[te]);log={'seed':seed,'dataset':name,'fold':fold,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'trusted_train_items':ids[tr[allow[tr]]].tolist(),'conditions':[]}
                f=fold_features(a1,a2,raw,items,ids,tr,te,embs[version],allow,a,a.latent_dim);yy=y[tr]
                for key,v in zip(basep,probes(f,yy,a)):basep[key][te]=v
                log['preprocessing']={k:f[k] for k in ('edge_train','edge_test','fp_var','zp_var')};zero={};features={a.latent_dim:f}
                for k,mode,lam in keys:
                    if k not in features:features[k]=fold_features(a1,a2,raw,items,ids,tr,te,embs[version],allow,a,k)
                    ff=features[k]
                    if lam==0 and k in zero:W,hist=zero[k]
                    else:
                        W,hist=train_masked(ff,lam,mode,a,device)
                        if lam==0:zero[k]=(W,hist)
                    _,p,j=probes(ff,yy,a,ff['fct']@W.T,ff['fce']@W.T);pred[k,mode,lam]['aligned_ftir'][te]=p;pred[k,mode,lam]['joint'][te]=j
                    mask=trusted_common[te]&ff['me'];g=geom(a1,a2,ff,W,ids[te],mask) if mask.sum()>1 else None
                    if g:geo[k,mode,lam].append(g)
                    log['conditions'].append({'dim':k,'mode':mode,'lambda':lam,'geometry_trusted_common':g,'last_loss':hist})
                foldlogs.append(log);print(f'[CV] {name} seed={seed} fold={fold+1}/{a.folds} train={len(tr)} test={len(te)}',flush=True)
            scopes={'native':eligible,'common118':common & eligible,'common128':orig_common & eligible,'trusted_common':trusted_common & eligible}
            for scope,mask in scopes.items():
                for k,mode,lam in keys:
                    pp={**basep,**pred[k,mode,lam]};metrics={}
                    for m,v in pp.items():
                        mm=mask&np.isfinite(v)
                        if m!='structure' and mm.sum()!=mask.sum():raise RuntimeError('Missing OOF predictions')
                        metrics[m]={**a1.score(y[mm],v[mm]),'n':int(mm.sum())} if mm.any() else {'R2':None,'MAE':None,'RMSE':None,'n':0}
                    gs=geo[k,mode,lam];gm={m:a1.stats([q[m] for q in gs])['mean'] for m in gs[0] if m!='encoder_singular_values'} if gs else {}
                    run.append({'seed':seed,'dataset':name,'scope':scope,'dim':k,'mode':mode,'lambda':lam,'metrics':metrics,'geometry_trusted_common':gm})
            oof.append({'seed':seed,'dataset':name,'items':ids[eligible].tolist(),'y':y[eligible].tolist(),'baseline':{k:v[eligible].tolist() for k,v in basep.items()},'conditions':[{'dim':k,'mode':m,'lambda':l,'predictions':{n:v[eligible].tolist() for n,v in pp.items()}} for (k,m,l),pp in pred.items()]})
            seed_results[name]=basep
        # Matched-size training-only random deletion, independent of labels. Same D1 training count each fold.
        for rep in range(a.random_controls):
            pp={m:np.full(len(ids),np.nan) for m in ('structure','ftir','concat')}
            for fold,(tr0,te0) in enumerate(parts):
                native=policies[NAMES[0]][0];tr=tr0[native[tr0]];te=te0[common[te0]];n=int(np.sum(~common[tr]));rng=np.random.default_rng(seed*100003+rep*1009+fold);removed=rng.choice(tr,n,replace=False);tr=np.setdiff1d(tr,removed)
                if not len(te):continue
                f=fold_features(a1,a2,raw,items,ids,tr,te,embs['orig'],np.ones(len(ids),bool),a,a.latent_dim)
                for key,v in zip(pp,probes(f,y[tr],a)):pp[key][te]=v
                randlogs.append({'seed':seed,'rep':rep,'fold':fold,'removed_train_items':ids[removed].tolist(),'test_items':ids[te].tolist()})
            random_runs.append({'seed':seed,'rep':rep,'metrics':{m:a1.score(y[common],v[common]) for m,v in pp.items()},'predictions':{m:v[common].tolist() for m,v in pp.items()}})
    return run,foldlogs,oof,random_runs,randlogs

def summarize(a1,runs,a):
    out=[];bins=defaultdict(list)
    for r in runs:bins[r['dataset'],r['scope'],r['dim'],r['mode'],r['lambda']].append(r)
    for (d,s,k,m,l),rr in bins.items():
        met={n:{q:a1.stats([x['metrics'][n][q] for x in rr]) for q in ('R2','MAE','RMSE','n')} for n in rr[0]['metrics']}
        geo={n:a1.stats([x['geometry_trusted_common'].get(n) for x in rr]) for n in rr[0]['geometry_trusted_common']}
        gain=a1.stats([x['metrics']['joint']['R2']-x['metrics']['aligned_ftir']['R2'] for x in rr if x['metrics']['joint']['R2'] is not None and x['metrics']['aligned_ftir']['R2'] is not None])
        out.append(dict(dataset=d,scope=s,dim=k,mode=m,lambda_=l,metrics=met,geometry=geo,joint_minus_aligned_ftir_R2=gain))
    return out

def paired(a1,runs,random_runs,a):
    idx={(r['seed'],r['dataset'],r['scope'],r['dim'],r['mode'],r['lambda']):r for r in runs}; out=[]
    comparisons=[(NAMES[0],NAMES[1],'common118','targeted_exclusion'),(NAMES[0],NAMES[2],'common128','B_repair'),(NAMES[2],NAMES[3],'common128','recover_PE'),(NAMES[3],NAMES[4],'native','mask_D'),(NAMES[4],NAMES[5],'native','additional_mask_C')]
    for before,after,scope,tag in comparisons:
        for k in sorted({r['dim'] for r in runs}):
            for mode in ('sample','centroid'):
                for lam in a.lambdas:
                    for metric in ('structure','ftir','concat','aligned_ftir','joint'):
                        # For mask comparisons restrict structure-only to the same A+B common test Items; other comparisons use the full paired cohort.
                        s='trusted_common' if metric=='structure' and tag in ('mask_D','additional_mask_C') else scope; vals=[]
                        for seed in a.seeds:
                            x=idx[seed,before,s,k,mode,lam]['metrics'][metric];z=idx[seed,after,s,k,mode,lam]['metrics'][metric]
                            if x['n']!=z['n']:raise RuntimeError(f'Unequal paired evaluation sizes: {tag}/{metric}')
                            if x['R2'] is not None and z['R2'] is not None:vals.append({'seed':seed,'delta_R2':z['R2']-x['R2'],'delta_MAE':z['MAE']-x['MAE']})
                        out.append(dict(comparison=tag,before=before,after=after,scope=s,dim=k,mode=mode,lambda_=lam,model=metric,per_seed=vals,delta_R2=a1.stats([v['delta_R2'] for v in vals]),delta_MAE=a1.stats([v['delta_MAE'] for v in vals])))
    control=[]
    for n in ('structure','ftir','concat'):
        for seed in a.seeds:
            x=idx[seed,NAMES[0],'common118',a.latent_dim,'sample',0.]['metrics'][n]['R2'];z=idx[seed,NAMES[1],'common118',a.latent_dim,'sample',0.]['metrics'][n]['R2'];rr=[r['metrics'][n]['R2'] for r in random_runs if r['seed']==seed];control.append(dict(seed=seed,model=n,targeted_delta=z-x,random_deltas=[q-x for q in rr]))
    return out,control

def negative_control(oof,ids,policies,a):
    # Exact same FTIR training set and PCA: structure-only changes cannot modify raw FTIR predictions.
    lookup={(r['seed'],r['dataset']):r for r in oof};result=[]
    for seed in a.seeds:
        for x,z in [(NAMES[0],NAMES[2]),(NAMES[3],NAMES[4]),(NAMES[3],NAMES[5])]:
            r,s=lookup[seed,x],lookup[seed,z];assert r['items']==s['items'];d=float(np.max(np.abs(np.asarray(r['baseline']['ftir'])-np.asarray(s['baseline']['ftir']))));result.append(dict(seed=seed,before=x,after=z,max_abs_prediction_delta=d,passed=d<1e-9))
    if not all(r['passed'] for r in result):raise RuntimeError('FTIR negative control failed')
    return result

def plot(path,report,a):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':1.2,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':1.1,'ytick.major.width':1.1,'axes.titleweight':'medium','savefig.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(15.7,11.5),constrained_layout=True);axs=axs.ravel();S={(r['dataset'],r['scope'],r['dim'],r['mode'],r['lambda_']):r for r in report['summary']};x=np.arange(len(NAMES));L=a.lambdas
    def stat(d,scope,mo,l,metric,q='R2'):
        r=S[d,scope,a.latent_dim,mo,l];return r['metrics'][metric][q]
    def bar(ax,model,scope):
        ss=[stat(d,scope,'sample',0.,model) for d in NAMES];ax.bar(x,[s['mean'] for s in ss],yerr=[s['sd'] for s in ss],color=COLORS,capsize=3);ax.axhline(0,color='.55',lw=.8);ax.set_xticks(x,SHORT,rotation=30,ha='right');ax.set_ylabel('Item-level OOF $R^2$')
    cov=report['coverage'];axs[0].bar(x-.18,[cov[d]['items'] for d in NAMES],.36,color='#406D9B',label='All Items');axs[0].bar(x+.18,[cov[d]['structure_allowed'] for d in NAMES],.36,color='#228577',label='Structure allowed');axs[0].set_xticks(x,SHORT,rotation=30,ha='right');axs[0].set_ylabel('Items');axs[0].legend(frameon=False,fontsize=9)
    bar(axs[1],'structure','trusted_common');bar(axs[2],'ftir','common118');
    ax=axs[3];s=[stat(d,'common118','sample',0.,'concat') for d in NAMES];b=[stat(d,'common118','sample',0.,'ftir') for d in NAMES];
    ax.bar(x-.18,[v['mean'] for v in b],.36,yerr=[v['sd'] for v in b],color='#228577',label='Raw FTIR',capsize=2);ax.bar(x+.18,[v['mean'] for v in s],.36,yerr=[v['sd'] for v in s],color='#BE8844',label='Concat / fallback',capsize=2);ax.set_xticks(x,SHORT,rotation=30,ha='right');ax.axhline(0,color='.6',lw=.8);ax.set_ylabel('OOF $R^2$');ax.legend(frameon=False,fontsize=9)
    def lines(ax,key,geometry=True):
        for d,c,short in zip(NAMES,COLORS,SHORT):
            for mode,ls in [('sample','-'),('centroid','--')]:
                vals=[S[d,'common118',a.latent_dim,mode,l]['geometry'][key]['mean'] if geometry else stat(d,'common118',mode,l,key)['mean'] for l in L];ax.plot(range(len(L)),vals,marker='o',ms=3.6,lw=1.5,ls=ls,color=c,label=short if mode=='sample' else None)
        ax.set_xticks(range(len(L)),[f'{l:g}' for l in L]);ax.set_xlabel('Alignment weight $\\lambda$')
    lines(axs[4],'centroid_alignment_mse');axs[4].set_ylabel('Anchor MSE');lines(axs[5],'centroid_effective_rank');axs[5].set_ylabel('Effective rank');lines(axs[6],'within_retention_vs_input');axs[6].set_ylabel('Within variance retention');axs[6].axhline(1,color='.6',ls=':',lw=.8);lines(axs[7],'aligned_ftir',False);axs[7].set_ylabel('OOF $R^2$ (aligned FTIR)');axs[7].legend(frameon=False,fontsize=8,ncol=2)
    ax=axs[8];deltas=report['paired_deltas'];
    for tag,color in [('B_repair','#228577'),('recover_PE','#8D73AD'),('mask_D','#B75C61'),('additional_mask_C','#637580')]:
        rr=[next(r for r in deltas if r['comparison']==tag and r['dim']==a.latent_dim and r['mode']=='sample' and r['lambda_']==l and r['model']=='joint') for l in L];v=np.array([r['delta_R2']['mean'] for r in rr]);sd=np.array([r['delta_R2']['sd'] for r in rr]);ax.plot(range(len(L)),v,marker='o',ms=4,color=color,label=tag);ax.fill_between(range(len(L)),v-sd,v+sd,color=color,alpha=.12)
    ax.axhline(0,color='.6',lw=.9);ax.set_xticks(range(len(L)),[f'{l:g}' for l in L]);ax.set_xlabel('Alignment weight $\\lambda$');ax.set_ylabel('Paired $\\Delta R^2$ (joint)');ax.legend(frameon=False,fontsize=8)
    titles=['Dataset / modality coverage','Structure probe (common trusted)','Raw FTIR negative control','Raw fusion vs FTIR','Held-out alignment error','Effective information dimension','Within-Item variance retention','Aligned FTIR prediction','Paired intervention effect']
    for i,(ax,t) in enumerate(zip(axs,titles)):ax.set_title(chr(97+i)+'  '+t,loc='left',fontsize=12,pad=9);ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
    fig.suptitle('4_latent_2c | CO2 | Structure recovery and modality reliability\nSolid: sample; dashed: centroid | geometry: shared A+B test Items | SD across seeds',fontsize=17,fontweight='bold');fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def main():
    a=config();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/'4_latent_2c_outputs';auditpath=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    audit=json.loads(auditpath.read_text(encoding='utf-8-sig'));assert audit['target']==a.target
    a1=load_module(root/'4_latent_1_information_audit.py','latent1_2c');a2=load_module(root/'4_latent_2_alignment_strength_sweep.py','latent2_2c');base=load_module(root/'2_spec_3_polymer_rep_fusion.py','legacy_2c')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    torch.set_num_threads(a.threads)
    records,ids,grades,y,counts,policies,raw,items,embs,groups,source=read_inputs(root,a,audit,a1,a2,base,device)
    coverage={d:{'items':int(mask.sum()),'spectra':int(counts[mask].sum()),'structure_allowed':int((mask&allow).sum()),'structure_allowed_spectra':int(counts[mask&allow].sum()),'items_ids':ids[mask].tolist(),'masked_structure_items':ids[mask&~allow].tolist()} for d,(mask,allow,_) in policies.items()};print('[coverage]',{d:(x['items'],x['spectra'],x['structure_allowed']) for d,x in coverage.items()},flush=True)
    runs,folds,oof,random_runs,random_folds=evaluate(a1,a2,ids,grades,y,counts,policies,raw,items,embs,groups,a,device);summary=summarize(a1,runs,a);deltas,control=paired(a1,runs,random_runs,a);negative=negative_control(oof,ids,policies,a)
    report={'stage':STAGE,'target':a.target,'target_transform':'log10','audit_json':str(auditpath),'audit_sha256':sha(auditpath),'config':vars(a),'source':source,'coverage':coverage,'common118_items':ids[policies[NAMES[1]][0]].tolist(),'common128_items':ids[policies[NAMES[0]][0]].tolist(),'union_groups':{str(i):int(g) for i,g in zip(ids,groups)},'records':[{'Item':int(r['Item']),'grade':r['grade'],'original':r['original_psmiles'],'provisional':r['selected_psmiles'],'name':r['name'],'structure_used_corrected':r['selected_psmiles'] if r['grade']=='B' else r['original_psmiles'],'approved':r['human_approved']} for r in records],'summary':summary,'paired_deltas':deltas,'negative_control':negative,'random_deletion_baselines':random_runs,'random_deletion_folds':random_folds,'random_deletion_vs_targeted':control,'folds':folds,'runs':runs,'oof_predictions':oof,'protocol':{'D0':'legacy original incl invalid but tokenizable strings','D1':'same original minus 10 prespecified Items','D2':'same 128 as D0, B replacements only; D original retained','D3':'D2 plus polyethylene recovery','D4':'D3 population, D excluded from structural PCA, structure regression, joint training and alignment; FTIR fallback at test','D5':'D4 plus C masked','geometry':'all geometry evaluated only on identical A+B subset of common118; fold-averaged then seed-averaged','random_control':'baseline probes only; fold-local random training removal matched to D1 removed count; common118 test','limits':['Name-derived repair candidates are not verified experimental identities. D3 retains untrusted original structure specifically as mask comparator.','Grouping is union of known periodic/literal/token/exact embedding collisions; unresolved graph equivalences remain possible.','Repeated CV seeds are dependent. Selection of lambda by OOF scores requires independent confirmation.','All spectra in held-out Item used as centroid; property labels are Item-level.','No residual correction probe in this stage: focus on controlled structure repair and mask/fallback.','No canonical re-serialization control; raw strings retained except actual B replacements. Thus representation changes combine topology and string format.','Optional full PCA-dimension projection is not an unrestricted nonlinear encoder.','Only mapped spectra read/validated for numeric content; no independent sample identity verification.']}}
    out.mkdir(parents=True,exist_ok=True);stem='4_latent_2c_co2_corrected_structure_ablation';plot(out/(stem+'.png'),report,a);(out/(stem+'.json')).write_text(json.dumps(a2.clean(report),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');print('[done]',out,flush=True)

if __name__=='__main__':main()
