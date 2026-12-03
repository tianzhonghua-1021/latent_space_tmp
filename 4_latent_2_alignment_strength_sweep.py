#!/usr/bin/env python
"""4_latent_2: controlled, frozen-structure FTIR alignment and duplicate ablation.
Place beside 4_latent_1_information_audit.py and the original Stage3/Stage1 loaders.
Only one 600-dpi PNG and one JSON are generated. No source data are modified.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PAIRS=((78,80),(142,143),(149,150),(170,171),(178,179))
MODES=('sample','centroid')
C={'sample':'#B65D58','centroid':'#287C83','full':'#446D9D','masked':'#BD8A45'}

def module(path, name):
    if not path.is_file(): raise FileNotFoundError(f'Missing required script: {path}')
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def tokenize(s,legacy,vocab,maxlen,mode):
    # Exact transformation in the inspected Stage3 tensor_embeddings loader.
    err=None
    try: raw=legacy.smiles_tokens(str(s).strip())
    except Exception as e:raw=['[UNK]'];err=type(e).__name__
    adapted=[]; seen=0
    for t in raw:
        if t=='*' and mode=='indexed':
            seen+=1; candidate=f'[*:{seen}]'
            if candidate in vocab:t=candidate
        adapted.append(t)
    seq=['[CLS]']+adapted+['[SEP]']; before=len(seq)
    if before>maxlen:seq=seq[:maxlen-1]+['[SEP]']
    ids=[int(vocab.get(t,vocab['[UNK]'])) for t in seq]+[0]*(maxlen-len(seq))
    return {'stripped':str(s).strip(),'raw_tokens':raw,'adapted_tokens':adapted,'sequence':seq,
            'token_ids':ids,'token_sha256':hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest(),
            'oov_tokens':[t for t in seq if t not in vocab],'truncated':before>maxlen,'error':err}

def canonical(s):
    try:
        from rdkit import Chem, rdBase
        with rdBase.BlockLogs():m=Chem.MolFromSmiles(s)
        return {'canonical_isomeric_smiles':Chem.MolToSmiles(m,isomericSmiles=True) if m else None,'status':'ok' if m else 'invalid'}
    except ImportError:return {'canonical_isomeric_smiles':None,'status':'RDKit unavailable'}
    except Exception as e:return {'canonical_isomeric_smiles':None,'status':type(e).__name__}

def audit_pairs(source,meta,raw,z,ids,items,y,tokens,target_col,a1):
    dpath=source/'data/bath1709/Dataset.csv';gpath=source/'data/bath1709/graphs.csv'
    orig=pd.read_csv(dpath,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    mapping=pd.read_csv(gpath,header=None,names=['sid','Item'],dtype=str,keep_default_na=False)
    orig_id=pd.to_numeric(orig.Item,errors='coerce');map_id=pd.to_numeric(mapping.Item,errors='coerce')
    all_rows=np.arange(len(items)); grid=a1.fit_grid(raw,all_rows); x,_=a1.resample(raw,all_rows,grid)
    centroid=a1.mean_by(x,items,ids);emb=a1.mean_by(z,items,ids)
    info=[]; excluded=set(); missing=[]
    for left,right in PAIRS:
        if left not in ids or right not in ids:
            missing.append([left,right]);continue
        records=[]
        for i in (left,right):
            rr=orig.loc[orig_id==i]; mm=mapping.loc[map_id==i]; used=meta.loc[meta.Item==i]
            if len(rr)!=1:raise ValueError(f'Expected exactly one original metadata row for Item {i}; found {len(rr)}')
            row=rr.iloc[0].to_dict(); sids=used.sid.astype(int).tolist(); spectra=[]
            for sid,ri in zip(sids,np.flatnonzero(items==i)):
                p=source/'sources/ftir_prior/data'/f'{sid}.csv';xx,yy=raw[ri]
                spectra.append({'sid':sid,'path':str(p),'sha256':digest(p),'n_unique_wavenumbers':len(xx),
                    'wavenumber_range':[xx.min(),xx.max()],'intensity_range':[yy.min(),yy.max()]})
            s=str(used.SMILES.iloc[0]); original=row['SMILES']; ix=int(np.flatnonzero(ids==i)[0]);
            records.append({'Item':i,'original_csv_record_index_zero_based':int(rr.index[0]),'original_metadata':row,
                'original_smiles':original,'original_smiles_repr':repr(original),'loaded_smiles':s,'loaded_smiles_repr':repr(s),
                'original_equals_loaded':original==s,'original_canonical':canonical(original.strip()),'loaded_canonical':canonical(s.strip()),
                'encoder_input_reconstruction':tokens[i],'raw_target_csv':row.get(target_col),'loaded_target':float(10**y[ix]),
                'log10_target':float(y[ix]),'all_original_graph_rows':mm.to_dict('records'),
                'used_spectrum_ids':sids,'original_mapping_count':len(mm),'used_count':len(sids),'spectra':spectra,
                'within_spectral_rms':float(np.sqrt(np.mean(np.sum((x[items==i]-centroid[ix])**2,axis=1))))})
        a,b=records; ia,ib=[int(np.flatnonzero(ids==i)[0]) for i in (left,right)]
        original_equal=a['original_smiles']==b['original_smiles'];loaded_equal=a['loaded_smiles']==b['loaded_smiles'];strip_equal=a['loaded_smiles'].strip()==b['loaded_smiles'].strip();token_equal=tokens[left]['token_ids']==tokens[right]['token_ids']
        ca=a['original_canonical']['canonical_isomeric_smiles'];cb=b['original_canonical']['canonical_isomeric_smiles']
        if original_equal:status='identical_in_local_source_csv'
        elif loaded_equal:status='collision_at_csv_loading_or_metadata_processing'
        elif strip_equal:status='collision_after_whitespace_strip'
        elif token_equal:status='collision_at_tokenization_or_vocab_adaptation'
        else:status='not_identical_at_these_stages'
        sa,sb=centroid[ia],centroid[ib];den=np.linalg.norm(sa)*np.linalg.norm(sb)
        delta=float(abs(y[ia]-y[ib])); excluded.update((left,right))
        info.append({'pair':[left,right],'classification':status,'original_smiles_exact_equal':original_equal,'loaded_smiles_exact_equal':loaded_equal,
            'stripped_smiles_equal':strip_equal,'raw_tokens_equal':tokens[left]['raw_tokens']==tokens[right]['raw_tokens'],
            'adapted_tokens_equal':tokens[left]['adapted_tokens']==tokens[right]['adapted_tokens'],'padded_token_ids_equal':token_equal,
            'canonical_smiles_equal':ca==cb if ca is not None and cb is not None else None,
            'actual_embedding_l2':float(np.linalg.norm(emb[ia]-emb[ib])),'actual_embedding_max_abs':float(np.max(abs(emb[ia]-emb[ib]))),
            'actual_embedding_allclose':bool(np.allclose(emb[ia],emb[ib],rtol=1e-6,atol=1e-7)),
            'target_fold_difference':10**delta,'target_log10_abs_difference':delta,
            'different_original_metadata_fields':{k:{str(left):v,str(right):b['original_metadata'][k]} for k,v in a['original_metadata'].items() if v!=b['original_metadata'][k]},
            'identical_original_metadata_fields':[k for k,v in a['original_metadata'].items() if v==b['original_metadata'][k]],
            'shared_spectrum_ids':sorted(set(a['used_spectrum_ids'])&set(b['used_spectrum_ids'])),
            'shared_exact_spectrum_file_hashes':sorted(set(q['sha256'] for q in a['spectra'])&set(q['sha256'] for q in b['spectra'])),
            'descriptive_spectral_centroid_l2':float(np.linalg.norm(sa-sb)), 'descriptive_spectral_centroid_cosine':float(sa@sb/den) if den else None,
            'records':records})
    if missing:raise ValueError(f'Requested pre-specified pairs absent from complete-case data: {missing}; cannot silently change ablation.')
    return {'source_csv':str(dpath),'source_csv_sha256':digest(dpath),'graphs_csv':str(gpath),'graphs_csv_sha256':digest(gpath),
            'scope':'Exact decoded CSV field in local source; not proof of upstream experimental identity. Token inputs reconstructed from inspected Stage3 logic; embedding distances from actual loader output. RDKit is diagnostic only and not a polymer identity proof.',
            'original_columns':list(orig.columns),'all_pairs':info,'excluded_items':sorted(excluded),'excluded_spectra':int(np.isin(items,list(excluded)).sum()),
            'descriptive_pair_grid_bins':len(grid),'descriptive_pair_grid_range':[grid[0],grid[-1]]}

def fit_reg(x,y,args,seed):
    if args.regressor=='ridge':return make_pipeline(StandardScaler(),Ridge(alpha=args.alpha)).fit(x,y)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=args.iterations,depth=5,learning_rate=.05,loss_function='RMSE',random_seed=seed,thread_count=args.threads,verbose=False,allow_writing_files=False).fit(x,y)

def map_reg(x,y,args):return make_pipeline(StandardScaler(),Ridge(alpha=args.mapping_alpha)).fit(x,y)

def scalar_scale(x):return max(float(np.sqrt(np.mean(x*x))),1e-12)

def make_fold(a1,raw,zitem,items,ids,tr,te,args):
    rtr=np.flatnonzero(np.isin(items,ids[tr]));rte=np.flatnonzero(np.isin(items,ids[te]))
    grid=a1.fit_grid(raw,rtr);xtr,etr=a1.resample(raw,rtr,grid);xte,ete=a1.resample(raw,rte,grid)
    itr=items[rtr];ite=items[rte]; ct=a1.mean_by(xtr,itr,ids[tr]);ce=a1.mean_by(xte,ite,ids[te])
    k=min(args.latent_dim,args.ftir_dim,args.poly_dim,len(tr)-1,ct.shape[1],zitem.shape[1])
    if k!=args.latent_dim:raise ValueError(f'Cannot maintain requested latent dim {args.latent_dim} in fold; available {k}')
    fp=a1.fit_pca(ct,args.ftir_dim);zp=a1.fit_pca(zitem[tr],args.poly_dim)
    ft=fp.transform(xtr);fe=fp.transform(xte);zs=zp.transform(zitem[tr]);ze=zp.transform(zitem[te])
    fc=a1.mean_by(ft,itr,ids[tr]);scale=scalar_scale(fc[:,:k]);anchor_scale=scalar_scale(zs[:,:k]);
    groupidx=np.searchsorted(ids[tr],itr); assert np.array_equal(ids[tr][groupidx],itr)
    return {'ft':ft/scale,'fe':fe/scale,'fct':fc/scale,'fce':a1.mean_by(fe,ite,ids[te])/scale,
            'zt':zs,'ze':ze,'at':zs[:,:k]/anchor_scale,'ae':ze[:,:k]/anchor_scale,
            'itr':itr,'ite':ite,'groupidx':groupidx,'k':k,'fp_var':float(fp.explained_variance_ratio_.sum()),
            'zp_var':float(zp.explained_variance_ratio_.sum()),'edge_train':float(etr.mean()),'edge_test':float(ete.mean()),'grid_bins':len(grid),
            'scale':scale,'anchor_scale':anchor_scale,'raw_test_rank':a1.spectrum(a1.mean_by(fe,ite,ids[te]))['effective_rank']}

def train_alignment(f,lam,mode,args,device):
    # Tied linear encoder/decoder. No decoder rescaling escape; fixed anchor.
    # All losses give every training Item equal weight.
    x=torch.as_tensor(f['ft'],dtype=torch.float32,device=device);a=torch.as_tensor(f['at'],dtype=torch.float32,device=device)
    idx=torch.as_tensor(f['groupidx'],dtype=torch.long,device=device);n=len(a);cnt=torch.bincount(idx,minlength=n).float();wrow=1/cnt[idx]/n
    k=f['k'];d=x.shape[1];W=torch.nn.Parameter(torch.eye(d,device=device)[:k].clone());opt=torch.optim.Adam([W],lr=args.learning_rate)
    logs=[]
    for epoch in range(args.epochs):
        opt.zero_grad();z=x@W.T; rec=z@W
        cent=torch.zeros((n,k),device=device).index_add(0,idx,z)/cnt[:,None]
        recon=((rec-x).square().mean(1)*wrow).sum()
        lc=(cent-a).square().mean();within=((z-cent[idx]).square().mean(1)*wrow).sum()
        la=lc+within if mode=='sample' else lc
        loss=recon+lam*la
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at lambda={lam}')
        loss.backward();opt.step()
        if epoch==0 or epoch==args.epochs-1 or (epoch+1)%50==0:logs.append({'epoch':epoch+1,'loss':float(loss.detach().cpu()),'reconstruction':float(recon.detach().cpu()),'centroid_alignment':float(lc.detach().cpu()),'within_alignment_term':float(within.detach().cpu())})
    return W.detach().cpu().numpy().astype(float),logs

def corrected(a1,zt,ze,ft,fe,y,g,args,seed,structure_pred):
    # Outer-train unsupervised projection is fixed; inner crossfit mapping and target regressors.
    pf=np.full_like(ft,np.nan);py=np.full(len(y),np.nan)
    for j,(a,b) in enumerate(a1.split_group(g,seed,min(args.inner_folds,len(np.unique(g))))):
        pf[b]=map_reg(zt[a],ft[a],args).predict(zt[b]);py[b]=fit_reg(zt[a],y[a],args,seed+j).predict(zt[b])
    pred_ft=map_reg(zt,ft,args).predict(ze);rtr=ft-pf;rte=fe-pred_ft
    return structure_pred+fit_reg(rtr,y-py,args,seed).predict(rte)


def geometry(a1,f,W,ids_te):
    z=f['fe']@W.T;cent=a1.mean_by(z,f['ite'],ids_te);g=a1.decompose(z,f['ite'],ids_te)
    ref=a1.decompose(f['fe'],f['ite'],ids_te);re=z@W
    werr=float(a1.mean_by(np.mean((re-f['fe'])**2,axis=1)[:,None],f['ite'],ids_te).mean())
    rawenergy=float(a1.mean_by(np.mean(f['fe']**2,axis=1)[:,None],f['ite'],ids_te).mean())
    row_anchor=f['ae'][np.searchsorted(ids_te,f['ite'])];
    row_mse=float(a1.mean_by(np.mean((z-row_anchor)**2,axis=1)[:,None],f['ite'],ids_te).mean());cmse=float(np.mean((cent-f['ae'])**2))
    def ratio(a,b):return a/b if b>1e-15 else None
    return {'centroid_alignment_mse':cmse,'sample_alignment_mse':row_mse,'alignment_within_term':row_mse-cmse,
        'centroid_effective_rank':a1.spectrum(cent)['effective_rank'],'row_effective_rank':a1.spectrum(z)['effective_rank'],
        'anchor_effective_rank':a1.spectrum(f['ae'])['effective_rank'],'within_variance':g['within'],'between_variance':g['between'],
        'within_fraction':g['within_fraction'],'within_retention_vs_input':ratio(g['within'],ref['within']),
        'between_retention_vs_input':ratio(g['between'],ref['between']),'input_within_fraction':ref['within_fraction'],
        'reconstruction_nmse':ratio(werr,rawenergy),'encoder_singular_values':np.linalg.svd(W,compute_uv=False).tolist()}

def evaluate(a1,raw,z,items,ids,y,groups,excluded,args,device):
    zitem=a1.mean_by(z,items,ids);keep=~np.isin(ids,excluded);common_ids=ids[keep];runs=[];foldlog=[];oof_records=[]
    keys=[(mode,float(lam)) for mode in MODES for lam in args.lambdas]
    for seed in args.seeds:
        # Split full cohort once; masked uses same assignment, with all excluded Items removed before fitting ANY transform.
        parts=list(a1.split_group(groups,seed,args.folds))
        for cohort in ('full','masked'):
            eligible=np.ones(len(ids),bool) if cohort=='full' else keep
            baseline={m:np.full(len(ids),np.nan) for m in ('structure','ftir','concat')}
            pred={k:{m:np.full(len(ids),np.nan) for m in ('aligned_ftir','joint','residual_corrected')} for k in keys};geo={k:[] for k in keys}
            for fold,(tr0,te0) in enumerate(parts):
                tr=tr0[eligible[tr0]];te=te0[eligible[te0]]
                if not len(te):continue
                assert not set(groups[tr])&set(groups[te]);local=seed+1009*(fold+1)
                f=make_fold(a1,raw,zitem,items,ids,tr,te,args);yy=y[tr];gg=groups[tr]
                zt,ze,ft,fe=f['zt'],f['ze'],f['fct'],f['fce']
                sp=fit_reg(zt,yy,args,local).predict(ze);baseline['structure'][te]=sp
                baseline['ftir'][te]=fit_reg(ft,yy,args,local).predict(fe)
                baseline['concat'][te]=fit_reg(np.c_[zt,ft],yy,args,local).predict(np.c_[ze,fe])
                common=keep[te];test_ids=ids[te]; zero=None
                log={'seed':seed,'cohort':cohort,'fold':fold,'train_items':ids[tr].tolist(),'test_items':test_ids.tolist(),
                    'common_test_items':test_ids[common].tolist(),'preprocessing':{k:f[k] for k in ('fp_var','zp_var','edge_train','edge_test','grid_bins','scale','anchor_scale','raw_test_rank')},'conditions':[]}
                for mode,lam in keys:
                    if lam==0 and zero is not None:W,hist=zero
                    else:
                        W,hist=train_alignment(f,lam,mode,args,device)
                        if lam==0:zero=(W,hist)
                    at=ft@W.T;ae=fe@W.T;pp=pred[(mode,lam)]
                    pp['aligned_ftir'][te]=fit_reg(at,yy,args,local).predict(ae)
                    pp['joint'][te]=fit_reg(np.c_[zt,at],yy,args,local).predict(np.c_[ze,ae])
                    pp['residual_corrected'][te]=corrected(a1,zt,ze,at,ae,yy,gg,args,local,sp)
                    # Geometry evaluated on common held-out items so ablation compares same test identities.
                    if common.any():
                        commonrows=np.isin(f['ite'],test_ids[common]);ff=dict(f,fe=f['fe'][commonrows],ite=f['ite'][commonrows],ae=f['ae'][common]);gm=geometry(a1,ff,W,test_ids[common]);geo[(mode,lam)].append(gm)
                    else:gm=None
                    log['conditions'].append({'mode':mode,'lambda':lam,'geometry_common_test':gm,'training_history':hist})
                foldlog.append(log);print(f'[CV] {cohort} seed={seed} fold={fold+1}/{args.folds} | train={len(tr)} test={len(te)}',flush=True)
            for scope,mask in [('native',eligible),('common',keep)]:
                if scope=='common' and cohort=='masked':pass
                for mode,lam in keys:
                    p=pred[(mode,lam)];allp={**baseline,**p};assert all(np.isfinite(v[mask]).all() for v in allp.values())
                    metrics={m:a1.score(y[mask],v[mask]) for m,v in allp.items()};den=np.sum((y[mask]-baseline['structure'][mask])**2)
                    q=1-np.sum((y[mask]-p['residual_corrected'][mask])**2)/den if den>0 else None
                    gm={m:a1.stats([g[m] for g in geo[(mode,lam)]])['mean'] for m in geo[(mode,lam)][0] if m!='encoder_singular_values'} if geo[(mode,lam)] else {}
                    runs.append({'seed':seed,'cohort':cohort,'scope':scope,'mode':mode,'lambda':lam,'n_test_items':int(mask.sum()),'metrics':metrics,'residual_Q2':q,'geometry_common_test_fold_mean':gm})
            oof_records.append({'seed':seed,'cohort':cohort,'items':ids[eligible].tolist(),'y':y[eligible].tolist(),
                'baselines':{m:v[eligible].tolist() for m,v in baseline.items()},'conditions':[{'mode':mo,'lambda':la,'predictions':{m:v[eligible].tolist() for m,v in p.items()}} for (mo,la),p in pred.items()]})
    summary=[];deltas=[]
    for mode,lam in keys:
        for cohort in ('full','masked'):
            for scope in ('native','common'):
                rr=[r for r in runs if r['mode']==mode and r['lambda']==lam and r['cohort']==cohort and r['scope']==scope]
                summary.append({'mode':mode,'lambda':lam,'cohort':cohort,'scope':scope,
                  'metrics':{m:{k:a1.stats([r['metrics'][m][k] for r in rr]) for k in ('R2','MAE','RMSE')} for m in rr[0]['metrics']},
                  'residual_Q2':a1.stats([r['residual_Q2'] for r in rr]),'geometry':{k:a1.stats([r['geometry_common_test_fold_mean'].get(k) for r in rr]) for k in rr[0]['geometry_common_test_fold_mean']}})
        for model in ('structure','ftir','concat','aligned_ftir','joint','residual_corrected'):
            for metric in ('R2','MAE','RMSE'):
                vals=[]
                for seed in args.seeds:
                    rr={r['cohort']:r for r in runs if r['mode']==mode and r['lambda']==lam and r['scope']=='common' and r['seed']==seed}
                    a=rr['full']['metrics'][model][metric];b=rr['masked']['metrics'][model][metric]
                    if a is not None and b is not None:vals.append({'seed':seed,'masked_minus_full':b-a})
                deltas.append({'mode':mode,'lambda':lam,'model':model,'metric':metric,'per_seed':vals,'summary':a1.stats([v['masked_minus_full'] for v in vals])})
    return runs,summary,deltas,foldlog,oof_records

def plot(path,report):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':12,'axes.titlesize':13,
        'axes.linewidth':1.4,'xtick.major.width':1.2,'ytick.major.width':1.2,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(3,3,figsize=(16,12),layout='constrained');ax=list(axs.flat)
    ls=report['lambdas'];xx=np.arange(len(ls));lookup={(r['cohort'],r['scope'],r['mode'],r['lambda']):r for r in report['summary']}
    def curve(axis,cohort,mode,extract,label=None,style='-'):
        st=[extract(lookup[(cohort,'common',mode,l)]) for l in ls];mu=np.array([q['mean'] if q['mean'] is not None else np.nan for q in st]);sd=np.array([q['sd'] for q in st]);color=C[mode]
        axis.plot(xx,mu,style,marker='o' if cohort=='full' else 's',ms=4.5,lw=1.8,color=color,label=label)
        if cohort=='full':axis.fill_between(xx,mu-sd,mu+sd,color=color,alpha=.10)
    panels=[('centroid_alignment_mse','a  Held-out alignment error','Centroid alignment MSE'),('centroid_effective_rank','b  Effective information dimension','Centroid effective rank'),('within_retention_vs_input','c  Within-Item variance retention','Within variance / input variance'),('between_retention_vs_input','d  Between-Item variance retention','Between variance / input variance'),('reconstruction_nmse','e  Spectral reconstruction','Held-out reconstruction NMSE')]
    for i,(key,title,ylabel) in enumerate(panels):
        for mode in MODES:
            for co,st in [('full','-'),('masked','--')]:curve(ax[i],co,mode,lambda r:r['geometry'][key],f'{mode.capitalize()} / {co}',st)
        ax[i].set(title=title,ylabel=ylabel)
        if i in (2,3):ax[i].axhline(1,color='.6',ls=':',lw=1)
    # Same test cohort and splits across all four lines.
    for mode in MODES:
        for co,st in [('full','-'),('masked','--')]:
            curve(ax[5],co,mode,lambda r:r['metrics']['aligned_ftir']['R2'],f'{mode} / {co}',st)
            curve(ax[6],co,mode,lambda r:r['metrics']['joint']['R2'],f'{mode} / {co}',st)
            curve(ax[7],co,mode,lambda r:r['residual_Q2'],f'{mode} / {co}',st)
    for i,title in [(5,'f  FTIR-only property prediction'),(6,'g  Structure + aligned FTIR'),(7,'h  Conditional residual contribution')]:
        ax[i].set(title=title,ylabel='Item-level OOF $R^2$' if i!=7 else 'Residual correction $Q^2$');ax[i].axhline(0,color='.65',ls=':',lw=1)
    for co,st in [('full','-'),('masked','--')]:
        r=lookup[(co,'common','sample',ls[0])];ax[5].axhline(r['metrics']['ftir']['R2']['mean'],color=C[co],ls=st,lw=1.1,alpha=.65,label=f'Raw FTIR / {co}')
        ax[6].axhline(r['metrics']['concat']['R2']['mean'],color=C[co],ls=st,lw=1.1,alpha=.65,label=f'Raw concat / {co}')
    dl={(d['mode'],d['lambda'],d['model'],d['metric']):d for d in report['paired_common_deltas']}
    for mode in MODES:
        for model,sty in [('aligned_ftir','-'),('joint','--')]:
            st=[dl[(mode,l,model,'R2')]['summary'] for l in ls];mu=[s['mean'] for s in st];sd=[s['sd'] for s in st]
            ax[8].errorbar(xx,mu,yerr=sd,color=C[mode],ls=sty,marker='o' if model=='aligned_ftir' else 's',ms=4,capsize=2,lw=1.5,label=f'{mode} / {model}')
    ax[8].axhline(0,color='.5',ls=':',lw=1);ax[8].set(title='i  Duplicate exclusion: paired effect',ylabel='Masked − full OOF $R^2$')
    for a in ax:a.set(xticks=xx,xticklabels=[f'{v:g}' for v in ls],xlabel='Alignment weight $\\lambda$')
    ax[0].legend(frameon=False,loc='best',ncol=2);ax[5].legend(frameon=False,loc='best',fontsize=8);ax[6].legend(frameon=False,loc='best',fontsize=8);ax[8].legend(frameon=False,loc='best',fontsize=8)
    fig.suptitle(f"4_latent_2 | {report['target']} | Frozen structure anchor | Full {report['n_items_full']} vs masked {report['n_items_masked']} Items\nAll curves evaluated on common held-out Items; bands = SD across seeds (full)",fontsize=16,fontweight='bold')
    fig.savefig(path,dpi=600,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root');p.add_argument('--input-dir');p.add_argument('--checkpoint');p.add_argument('--output-dir')
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=4)
    p.add_argument('--lambdas',nargs='+',type=float,default=[0,.01,.1,.5,1,5,10]);p.add_argument('--latent-dim',type=int,default=16);p.add_argument('--poly-dim',type=int,default=32);p.add_argument('--ftir-dim',type=int,default=24)
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--learning-rate',type=float,default=.02);p.add_argument('--alpha',type=float,default=10);p.add_argument('--mapping-alpha',type=float,default=10)
    p.add_argument('--regressor',choices=['ridge','catboost'],default='ridge');p.add_argument('--iterations',type=int,default=400);p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed');args=p.parse_args()
    if not args.lambdas or not np.isfinite(args.lambdas).all() or min(args.lambdas)<0 or 0 not in args.lambdas or len(set(args.lambdas))!=len(args.lambdas):p.error('Provide distinct finite nonnegative lambdas including zero')
    args.lambdas=sorted(args.lambdas)
    if len(set(args.seeds))!=len(args.seeds) or min(args.folds,args.inner_folds)<2 or min(args.epochs,args.threads,args.batch_size,args.iterations,args.latent_dim,args.ftir_dim,args.poly_dim)<1 or not all(np.isfinite(v) and v>0 for v in (args.alpha,args.mapping_alpha,args.learning_rate)):p.error('Invalid configuration')
    if args.latent_dim>min(args.ftir_dim,args.poly_dim):p.error('latent-dim cannot exceed PCA dimensions')
    root=Path(args.root).expanduser().resolve() if args.root else Path(__file__).resolve().parent
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/'4_latent_2_outputs'
    a1=module(root/'4_latent_1_information_audit.py','latent1_for_latent2');base=module(root/'2_spec_3_polymer_rep_fusion.py','stage3_for_latent2')
    source=base.find_dataset(root,args.input_dir);ckpt=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/'weight/1r_a_polymer_encoder.pt'
    if not ckpt.is_file():raise FileNotFoundError(ckpt)
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(args.threads)
    meta=base.prepare_table(source,args.target);n0=len(meta);meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne('')].reset_index(drop=True)
    raw=a1.read_spectra(source,meta);z,enc=base.tensor_embeddings(root,meta,ckpt,device,args.batch_size,args.attachment_mode);z=np.asarray(z,float)
    items=meta.Item.to_numpy(dtype=int);ids=np.unique(items);yr=np.log10(meta[base.TARGETS[args.target]].to_numpy(float));y=a1.mean_by(yr[:,None],items,ids).ravel()
    if not np.isfinite(z).all() or not np.isfinite(yr).all():raise ValueError('Nonfinite data')
    if any(np.ptp(yr[items==i])>1e-10 for i in ids):raise ValueError('Target varies within Item; this protocol assumes Item-level labels')
    if any(meta.loc[items==i,'SMILES'].nunique()!=1 for i in ids):raise ValueError('Multiple SMILES for one Item')
    ck=torch.load(ckpt,map_location='cpu',weights_only=True);legacy=base.load_legacy_model(root);vocab=ck['vocab'];maxlen=ck['model_config']['max_len']
    smi={int(i):str(meta.loc[items==i,'SMILES'].iloc[0]) for i in ids};tokens={i:tokenize(s,legacy,vocab,maxlen,args.attachment_mode) for i,s in smi.items()}
    # Group by input token identity in addition to literal SMILES, so even tokenizer collisions cannot cross CV folds.
    # For deterministic tokenizer, identical literal SMILES necessarily have identical token IDs.
    groups=np.array([tokens[int(i)]['token_sha256'] for i in ids]);collisions=[]
    for h in np.unique(groups):
        li=ids[groups==h].tolist()
        if len(li)>1:collisions.append({'items':li,'distinct_literal_smiles':sorted(set(smi[i] for i in li)),'token_sha256':h})
    audit=audit_pairs(source,meta,raw,z,ids,items,y,tokens,base.TARGETS[args.target],a1);excluded=audit['excluded_items'];keep=~np.isin(ids,excluded)
    print(f'[audit] full={len(ids)} Items/{len(items)} spectra; masked={keep.sum()} Items/{np.isin(items,ids[keep]).sum()} spectra; input groups={len(np.unique(groups))}',flush=True)
    for q in audit['all_pairs']:print(f"[pair] {q['pair']}: {q['classification']}; CO2 ratio={q['target_fold_difference']:.3f}; embedding L2={q['actual_embedding_l2']:.3g}",flush=True)
    runs,summary,deltas,foldlog,oof=evaluate(a1,raw,z,items,ids,y,groups,excluded,args,device)
    report={'stage':'4_latent_2_alignment_strength_sweep','target':args.target,'target_transform':'log10','source':str(source),'checkpoint':str(ckpt),'parameters':vars(args),'lambdas':args.lambdas,
        'n_items_full':len(ids),'n_items_masked':int(keep.sum()),'n_spectra_full':len(items),'n_spectra_masked':int(np.isin(items,ids[keep]).sum()),'removed_missing_smiles_spectra':n0-len(meta),
        'n_unique_literal_smiles':len(set(smi.values())),'n_unique_encoder_input_groups':len(np.unique(groups)),'split_group_collisions':collisions,'encoder_audit':enc,'duplicate_smiles_audit':audit,
        'common_test_items':ids[keep].tolist(),'runs':runs,'summary':summary,'paired_common_deltas':deltas,'fold_records':foldlog,'oof_predictions':oof,
        'method':{'anchor':'Frozen Stage1 Transformer, fold-local PCA, first latent_dim PCs scaled by one training RMS (not per-component whitening). Anchor fixed during alignment.',
            'spectral':'Fold-local nearest interpolation grid, PCA fitted to equal-weight training Item centroids, applied to all individual spectra; one scalar RMS normalization. Train a tied linear autoencoder W, decoder W transpose. Same initialization, optimization and dimensions for every setting.',
            'loss':'Item-balanced mean PCA reconstruction MSE + lambda * alignment MSE. Sample loss = centroid loss + within-Item variance term (both divided by latent dimension). At lambda=0 both modes reuse identical W.',
            'evaluation':'One outer 5-fold partition per seed based on exact reconstructed padded token IDs. Masked removes all 10 prespecified Items and spectra from each matched fold BEFORE preprocessing and training. Native metrics refer to each cohort; common metrics use only retained Item IDs for both. Geometry computed on common held-out Items; SD across seeds after unweighted fold averaging. All metrics use one label per Item.',
            'probes':'Ridge (or optional CatBoost) on structure PCA, full FTIR PCA centroids, their concat, aligned FTIR centroid, structure+aligned centroid, and cross-fitted residual correction. Inner folds reuse outer-training unsupervised representations, and no outer test values fit any model.',
            'variance_retention':'Squared latent deviations relative to pre-projection fold-scaled FTIR PCA variance, not a bounded proportion. Encoder scaling can change variance; effective rank and within fraction distinguish some scale effects. Different cohorts fit their own preprocessing, so compare within each cohort against lambda=0 as well.',
            'reconstruction':'Normalized held-out PCA-space reconstruction MSE, not raw-spectrum recovery.',
            'limitations':['Bath source has Item-level, not paired sample-level, property labels. Within-Item variation may be noise or physical signal.','Five pairs were noticed in earlier analysis; exclusion is exploratory sensitivity, not evidence of erroneous measurements.','Only local Dataset.csv is audited, not upstream raw experimental records or their preprocessing.','SMILES proxy for WPSMILES, no audit of Stage1 pretraining overlap. Token ID grouping is not canonical chemical grouping.','Fixed structure anchor and tied linear projection are a controlled asymmetric intervention, not a full nonlinear contrastive architecture.','Effective rank does not measure mutual information. A decrease in variance is not necessarily useful information loss.','Repeated CV seeds are dependent; SD is descriptive, not a confidence interval. Selecting lambda by outer test would require independent validation.','Inner residual crossfit reuses outer-training unsupervised PCA/alignment fit; outer evaluation remains isolated.']},
        'environment':{'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'device':device}}
    out.mkdir(parents=True,exist_ok=True);stem='4_latent_2_co2_alignment_strength_sweep';png=out/(stem+'.png');js=out/(stem+'.json')
    plot(png,report);js.write_text(json.dumps(clean(report),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');print(f'[done] {png}\n[done] {js}',flush=True)

if __name__=='__main__':main()
