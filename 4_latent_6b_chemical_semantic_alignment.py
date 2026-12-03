#!/usr/bin/env python
"""6b | Chemical concept alignment and geometry attribution. One PNG + JSON.
Requires 6a, 4b and 5a in the project root. No CO2 target fitting, no encoder tuning.
All fitted maps are train-fold local; held-out union-group centroids for geometry.
Run --self-test for standalone synthetic validation (requires only 6a helper).
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import pdist, cdist
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_6b_chemical_semantic_alignment'
STEM='4_latent_6b_co2_chemical_semantic_alignment'
EPS=1e-10
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580','#999999']
FAMILIES={
 'Aromatic/conjugation':['aromatic_atom_frac','ring_atom_frac','conjugated_bond_frac'],
 'Aliphatic':['aliphatic_CH2','aliphatic_CH3'],
 'Carbonyl chemistry':['carbonyl','ester','amide','carboxylic_acid','carbonate','ketone','imide','urethane'],
 'Polar chemistry':['ether','hydroxyl','amine','nitrile','thioether','sulfone','sulfoxide','hbd_per_heavy','hba_per_heavy','tpsa_per_heavy'],
 'Backbone/topology':['backbone_atom_frac','backbone_rotatable_frac','backbone_aromatic_frac','branch_atom_frac'],
 'Composition/other':['frac_O','frac_N','frac_S','frac_F','frac_Cl','frac_Br_I','mr_per_heavy','alkene']}

def load(path,name):
    if not path.exists():raise FileNotFoundError(f'Required upstream script: {path}')
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','checkpoint','audit-json','output-dir','reference-json'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--dims',nargs='+',type=int,default=[4,8,12])
    for k,v in {'folds':5,'inner-folds':4,'threads':4,'batch-size':64,'poly-dim':32,'ftir-dim':24,'min-positive':5,'dpi':600,'random-controls':3,'permutations':100,'bootstrap':2000}.items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--probe-alpha',type=float,default=10.);p.add_argument('--residual-alpha',type=float,default=10.);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    a.skip_historical=True;a.skip_krr=False;a.iterations=400;a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge';a.strengths=[0.,.1,.25,.5,.75,1.];a.alphas=[.1,1,10];a.gammas=[.25,1,4];a.fg_weights=[.1,.25,.5];a.beta=.75;a.cca_dim=4;a.cca_reg=.25;a.control_alpha=10.;a.betas=[.25,.5,.75];a.f_weights=[.1,.25,.5];a.stability_repeats=4
    if min(a.folds,a.inner_folds)<2 or min(a.threads,a.batch_size,a.poly_dim,a.ftir_dim,a.min_positive,a.dpi,a.random_controls,a.permutations,a.bootstrap)<1 or min(a.probe_alpha,a.residual_alpha)<=0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid parameters')
    return a

def corr_matrix(h,x,y,min_n=6):
    mx=np.isfinite(x).astype(float);my=np.isfinite(y).astype(float);x=np.nan_to_num(x,nan=0);y=np.nan_to_num(y,nan=0);n=mx.T@my
    sx=x.T@my;sy=mx.T@y;div=lambda z:np.divide(z,n,out=np.zeros_like(z),where=n>0)
    vx=(x*x).T@my-div(sx*sx);vy=mx.T@(y*y)-div(sy*sy);den=np.sqrt(np.maximum(vx,0)*np.maximum(vy,0))
    out=np.divide(x.T@y-div(sx*sy),den,out=np.full_like(den,np.nan),where=(n>=min_n)&(den>EPS));return np.clip(out,-1,1),n.astype(int)

def group_nan(x,gi,G):
    valid=np.isfinite(x);s=np.zeros((G,x.shape[1]));n=np.zeros_like(s);np.add.at(s,gi,np.where(valid,x,0));np.add.at(n,gi,valid);return np.divide(s,n,out=np.full_like(s,np.nan),where=n>0)

def geometry(h,x,y,perms):
    # Same group pairs for observed and null; recalibrate null for EACH representation.
    out={k:np.nan for k in ('CKA','RSA','CKA_null','RSA_null','CKA_excess','RSA_excess','CKA_null95','RSA_null95','CKA_p','RSA_p')}
    if len(x)<4 or x.shape[1]==0 or y.shape[1]==0:return out
    x=x-x.mean(0);y=y-y.mean(0);gx=x@x.T;gy=y@y.T;den=np.linalg.norm(gx)*np.linalg.norm(gy)
    i,j=np.triu_indices(len(x),1);rx=rankdata(pdist(x));ry=rankdata(pdist(y));dist=np.zeros_like(gy);dist[i,j]=ry;dist[j,i]=ry
    obs=[float(np.sum(gx*gy)/den) if den>EPS else np.nan,h.pearson(rx,ry)]
    nul=np.array([[float(np.sum(gx*gy[np.ix_(z,z)])/den) if den>EPS else np.nan,h.pearson(rx,dist[z[i],z[j]])] for z in perms])
    for k,m in enumerate(('CKA','RSA')):
        v=nul[:,k];v=v[np.isfinite(v)];out[m]=obs[k]
        if len(v) and np.isfinite(obs[k]):out.update({m+'_null':float(v.mean()),m+'_excess':float(obs[k]-v.mean()),m+'_null95':float(np.quantile(v,.95)),m+'_p':float((1+np.sum(v>=obs[k]))/(1+len(v)))})
    return out

def decompose(Ct,Ce,Zt,Ze,alpha):
    # All input scales already fitted on training items. No restandardization of residuals.
    if Ct.shape[1]:pred=Ridge(alpha=alpha).fit(Ct,Zt).predict(Ce)
    else:pred=np.broadcast_to(Zt.mean(0),Ze.shape).copy()
    res=Ze-pred;den=np.sum((Ze-Zt.mean(0))**2);r2=1-np.sum(res**2)/den if den>EPS else np.nan
    assert np.allclose(pred+res,Ze,rtol=1e-9,atol=1e-9)
    return pred,res,float(r2)

def retrieval(x,y,C,perms):
    # Group matching within same held-out fold, using concept coordinates only.
    # Tie-aware fractional recall; oracle C->C exposes indistinguishable chemistry.
    def one(D):
        diagonal=np.diag(D)[:,None];tol=1e-10*np.maximum(1,np.abs(diagonal));less=(D<diagonal-tol).sum(1);equal=(np.abs(D-diagonal)<=tol).sum(1)
        return {f'R@{k}':float(np.mean(np.clip((k-less)/np.maximum(equal,1),0,1))) for k in (1,5)}|{'mean_rank':float(np.mean(less+(equal+1)/2))}
    D=cdist(x,y,'sqeuclidean');a=one(D);b=one(D.T);o=one(cdist(C,C,'sqeuclidean'))
    n=[one(D[:,z]) for z in perms];return {f'S_to_F_{k}':v for k,v in a.items()}|{f'F_to_S_{k}':v for k,v in b.items()}|{f'Oracle_{k}':v for k,v in o.items()}|{f'Shuffle_{k}':float(np.mean([q[k] for q in n])) for k in a}

def boot_diag(h,runs,G,a):
    # Global group draws reused across seeds; fixed OOF probe predictions.
    rng=np.random.default_rng(61830);w=rng.multinomial(G,np.full(G,1/G),size=a.bootstrap).astype(float);out=[]
    for x,y in runs:
        m=np.isfinite(x)&np.isfinite(y);x=np.where(m,x,0);y=np.where(m,y,0);n=w@m.astype(float);sx=w@x;sy=w@y
        div=lambda z:np.divide(z,n,out=np.zeros_like(z),where=n>0)
        vx=w@(x*x)-div(sx*sx);vy=w@(y*y)-div(sy*sy);den=np.sqrt(np.maximum(vx,0)*np.maximum(vy,0));out.append(np.divide(w@(x*y)-div(sx*sy),den,out=np.full_like(den,np.nan),where=(den>EPS)&(n>=6)))
    v=h.avg(out);return [{'lo':float(np.nanquantile(t,.025)) if np.isfinite(t).any() else np.nan,'hi':float(np.nanquantile(t,.975)) if np.isfinite(t).any() else np.nan,'valid_draws':int(np.isfinite(t).sum())} for t in v.T]

def run(h,b,p,d,X,a):
    names=list(p.NAMES);N,J=X.shape;smart=len(p.SMARTS);trusted=np.asarray(d.trusted,bool);_,gi=np.unique(d.groups,return_inverse=True);G=gi.max()+1
    fam={k:np.array([names.index(n) for n in v if n in names],int) for k,v in FAMILIES.items()};assigned=[i for v in fam.values() for i in v];assert len(assigned)==len(set(assigned))
    other=np.array(sorted(set(range(J))-set(assigned)),int)
    if len(other):fam['Unassigned']=other
    hashes={};foldlog=[];seedgeo=[];seedfam=[];seedretr=[];seedfit=[];seedmat=[];seedcounts=[];seeddec=[];boot=[]
    for seed in a.seeds:
        pred={m:np.full((N,J),np.nan) for m in ('S','F')};binary={m:np.full((N,smart),np.nan) for m in pred};valid=np.zeros((N,J),bool);seen=np.zeros(N,int);hash_=hashlib.sha256();fg=[];ff=[];fr=[];fz=[]
        for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
            assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);hash_.update(np.asarray(te,dtype='<i8').tobytes());f,it,ie,_,_,verified=h.fold_data(b,d,a,tr,te);seen[ie]+=1
            xt=X[it];ok=h.eligible(xt,smart,a);valid[ie]=ok;S=h.standard(f['s']);F=h.standard(f['v']);C=h.standard((xt,X[ie]));m=trusted[ie]
            for k,pair in [('S',S),('F',F)]:pred[k][ie],binary[k][ie]=h.probe(pair,xt,smart,a)
            gt=d.groups[it];ge=d.groups[ie][m];st,ft,ct=(h.centroids(v[0],gt) for v in (S,F,C));se,fe,ce=(h.centroids(v[1][m],ge) for v in (S,F,C));ng=len(se)
            # Same fold-local item-based scale as 6a. Regression uses equal-weight train group centroids.
            rng=np.random.default_rng(seed+1009*(fold+1));perms=[rng.permutation(ng) for _ in range(a.permutations)];ix=np.flatnonzero(ok);raw=geometry(h,se,fe,perms)
            def calc(cols,train=None,test=None):
                c=ct[:,cols] if train is None else train;q=ce[:,cols] if test is None else test
                ps,rs,r2s=decompose(c,q,st,se,a.residual_alpha);pf,rf,r2f=decompose(c,q,ft,fe,a.residual_alpha)
                return ps,pf,rs,rf,r2s,r2f
            ps,pf,rs,rf,r2s,r2f=calc(ix);geo={'Raw':raw,'Chem explained':geometry(h,ps,pf,perms),'Residual':geometry(h,rs,rf,perms),'ChemS–resF':geometry(h,ps,rf,perms),'resS–ChemF':geometry(h,rs,pf,perms)}
            # Shared permuted chemistry preserves joint descriptor distribution but destroys group pairing.
            # Random covariates same number of columns, shared across modalities, independent from Z.
            controls=defaultdict(list);control_fit=defaultdict(list)
            for rep in range(a.random_controls):
                for k,c,q in [('Shuffle',ct[rng.permutation(len(ct))][:,ix],ce[rng.permutation(ng)][:,ix]),('Gaussian',rng.normal(size=(len(ct),len(ix))),rng.normal(size=(ng,len(ix))))]:
                    if k=='Gaussian':c,q=h.standard((c,q))
                    u,v,w,z,r_s,r_f=calc(ix,c,q);controls[k+' explained'].append(geometry(h,u,v,perms));controls[k+' residual'].append(geometry(h,w,z,perms));control_fit[k].append([r_s,r_f])
            for k,rows in controls.items():geo[k]={j:h.avg([r[j] for r in rows]) for j in raw};geo[k]['CKA_p']=geo[k]['RSA_p']=np.nan # replicate-average p-values invalid
            fit={'Chem':[r2s,r2f],**{k:h.avg(v) for k,v in control_fit.items()}};family={}
            for k,cols in fam.items():
                use=np.intersect1d(ix,cols);remain=np.setdiff1d(ix,use)
                if not len(use):continue
                _,_,u,v,_,_=calc(use);marg=geometry(h,u,v,perms);_,_,u,v,_,_=calc(remain);rest=geometry(h,u,v,perms)
                family[k]={'n_columns':len(use),'columns':[names[i] for i in use],'marginal_residual':marg,'others_residual':rest,'marginal':{z:raw[z]-marg[z] for z in ('CKA','RSA','CKA_excess','RSA_excess')},'conditional':{z:rest[z]-geo['Residual'][z] for z in ('CKA','RSA','CKA_excess','RSA_excess')}}
            # Retrieval in train-standardized descriptor coordinates, not latent coordinates.
            scale=np.where(xt.std(0)>EPS,xt.std(0),1.);mu=xt.mean(0)
            sp=h.centroids(((pred['S'][ie]-mu)/scale)[m][:,ix],ge);fp=h.centroids(((pred['F'][ie]-mu)/scale)[m][:,ix],ge)
            ret=retrieval(sp,fp,ce[:,ix],perms) if len(ix) and ng>=4 else {}
            fg.append(geo);ff.append(family);fr.append(ret);fz.append(fit)
            foldlog.append({'seed':seed,'fold':fold+1,'train_items':len(it),'test_items':len(ie),'trusted_test_items':int(m.sum()),'train_groups':len(st),'trusted_test_groups':ng,'eligible_concepts':[names[i] for i in ix],'spectral_basis_verified':verified,'geometry':geo,'family_ablation':family,'latent_prediction_skill':fit,'retrieval':ret})
            print(f'seed {seed} fold {fold+1}/{a.folds} | groups={ng} | CKA raw={raw["CKA"]:.3f} residual={geo["Residual"]["CKA"]:.3f} | RSA raw={raw["RSA"]:.3f} residual={geo["Residual"]["RSA"]:.3f}',flush=True)
        assert np.all(seen==1);hashes[str(seed)]=hash_.hexdigest();valid &= trusted[:,None]
        for k in pred:assert np.isfinite(pred[k][trusted]).all()
        dr={k:h.scores(X,pred[k],binary[k],valid,smart,a)['R2'] for k in pred};seeddec.append(dr)
        mask=valid&np.isfinite(dr['S'])[None,:]&np.isfinite(dr['F'])[None,:]
        x,y,c=[group_nan(np.where(mask,v,np.nan),gi,G) for v in (pred['S'],pred['F'],X)];boot.append((x,y))
        mats={};counts={}
        for k,u,v in [('S_F',x,y),('True',c,c),('S_True',x,c),('F_True',y,c),('Error_S_F',x-c,y-c)]:mats[k],counts[k]=corr_matrix(h,u,v)
        # Group shuffle on pooled OOF predictions within seed; keep absent rows excluded.
        active=np.flatnonzero(np.isfinite(x).any(1)&np.isfinite(y).any(1));rng=np.random.default_rng(seed+78539);sh=[];ab=[];sc=[]
        for _ in range(a.permutations):
            mat,n=corr_matrix(h,x[active],y[rng.permutation(active)]);sh.append(mat);ab.append(np.abs(mat));sc.append(n)
        mats['Shuffle']=h.avg(sh);mats['Shuffle_abs']=h.avg(ab);counts['Shuffle']=h.avg(sc);seedmat.append(mats);seedcounts.append(counts)
        seedgeo.append({k:{z:h.avg([v[k][z] for v in fg]) for z in fg[0][k]} for k in fg[0]});seedfit.append({k:h.avg([v[k] for v in fz]) for k in fz[0]});seedretr.append({k:h.avg([v.get(k,np.nan) for v in fr]) for k in set().union(*(v.keys() for v in fr))})
        seedfam.append({k:{mode:{z:h.avg([v[k][mode][z] for v in ff if k in v]) for z in ('CKA','RSA','CKA_excess','RSA_excess')} for mode in ('marginal','conditional')} for k in fam if any(k in v for v in ff)})
    metrics={k:{n:h.stat([v[k][i] for v in seeddec]) for i,n in enumerate(names)} for k in ('S','F')}
    matrices={k:h.avg([v[k] for v in seedmat]) for k in seedmat[0]};ci=boot_diag(h,boot,G,a)
    diag={n:{**h.stat([v['S_F'][j,j] for v in seedmat]),'bootstrap95':ci[j],'S_true':float(matrices['S_True'][j,j]),'F_true':float(matrices['F_True'][j,j]),'error_correlation':float(matrices['Error_S_F'][j,j]),'mean_abs_shuffle':float(matrices['Shuffle_abs'][j,j]),'mean_group_support':float(h.avg([v['S_F'][j,j] for v in seedcounts]))} for j,n in enumerate(names)}
    geometry_summary={k:{z:h.stat([v[k][z] for v in seedgeo]) for z in seedgeo[0][k] if not z.endswith('_p')} for k in seedgeo[0]}
    # Paired fold-level differences, not differences across nonmatching valid folds.
    delta={k:{z:h.stat([h.avg([q['geometry']['Raw'][z]-q['geometry'][k][z] for q in foldlog if q['seed']==seed]) for seed in a.seeds]) for z in ('CKA','RSA','CKA_excess','RSA_excess')} for k in ('Residual','Shuffle residual','Gaussian residual')}
    family_summary={k:{mode:{z:h.stat([v.get(k,{}).get(mode,{}).get(z,np.nan) for v in seedfam]) for z in ('CKA','RSA','CKA_excess','RSA_excess')} for mode in ('marginal','conditional')} for k in fam if any(k in v for v in seedfam)}
    fit={k:{m:h.stat([v[k][i] for v in seedfit]) for i,m in enumerate(('S','F'))} for k in seedfit[0]}
    ret={k:h.stat([v.get(k,np.nan) for v in seedretr]) for k in sorted(set().union(*(v.keys() for v in seedretr)))}
    return {'probe_R2':metrics,'concept_matrices':matrices,'concept_pair_group_support':{k:h.avg([v[k] for v in seedcounts]) for k in seedcounts[0]},'diagonal_alignment':diag,'geometry':geometry_summary,'paired_geometry_drop':delta,'family_ablation':family_summary,'family_members':{k:[names[i] for i in v] for k,v in fam.items()},'latent_prediction_skill':fit,'retrieval':ret,'fold_log':foldlog,'checks':{'partition_hashes':hashes,'structure_overlap':0,'complete_item_oof':True,'spectral_basis_verified_folds':sum(q['spectral_basis_verified'] for q in foldlog),'spectral_total_folds':len(foldlog)}}

def reference(root,a,r,names):
    if a.self_test:return {'status':'synthetic'}
    path=Path(a.reference_json).resolve() if a.reference_json else root/'4_latent_6a_outputs'/'4_latent_6a_co2_dual_modal_semantic_probe.json'
    if not path.exists() and not a.reference_json:path=root/path.name
    if not path.exists():
        if a.reference_json:raise FileNotFoundError(path)
        return {'status':'reference not found','expected':str(path)}
    j=json.loads(path.read_text(encoding='utf-8-sig'));old=j['checks']['partition_hashes'];new=r['checks']['partition_hashes'];matches={k:old[k]==v for k,v in new.items() if k in old}
    if not all(matches.values()):raise ValueError(f'6a partition mismatch: {matches}')
    if j['descriptor_names']!=names:raise ValueError('6a descriptor order mismatch')
    same=all(j['config'].get(k)==getattr(a,k) for k in ('folds','poly_dim','ftir_dim','attachment_mode','min_positive','probe_alpha','seeds'))
    pd={};gd={}
    for m in ('S','F'):
        for n in names:
            x=r['probe_R2'][m][n]['mean'];y=j['metrics'][m]['R2'][n]['mean'];
            if y is not None and np.isfinite(x):pd[m+'/'+n]=x-y
            elif same and (y is not None or np.isfinite(x)):raise ValueError(f'6a probe eligibility mismatch: {m}/{n}')
    for k in ('CKA','RSA'):gd[k]=r['geometry']['Raw'][k]['mean']-j['geometry'][k]['mean']
    if same and len(matches)==len(new) and (any(abs(x)>1e-7 for x in pd.values()) or any(abs(x)>1e-7 for x in gd.values())):raise ValueError('6a baseline mismatch despite identical config: '+str(gd))
    return {'status':'matched' if len(matches)==len(new) else 'partial/no matching seed IDs','path':str(path),'partition_matches':matches,'same_config':same,'probe_R2_delta':pd,'raw_geometry_delta':gd,'max_abs_probe_delta':max(map(abs,pd.values()),default=np.nan),'note':'Raw observed geometry and probe scores must reproduce for matching configurations; null draws differ.'}

def plot(h,r,p,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'savefig.facecolor':'white','figure.facecolor':'white'})
    fig,axs=plt.subplots(3,4,figsize=(23,15),layout='constrained');ax=axs.ravel();names=list(p.NAMES);F=[n for n in h.FOCUS if n in names] or names;ii=[names.index(n) for n in F];labs=[h.SHORT[h.FOCUS.index(n)] if n in h.FOCUS else n for n in F];M=r['concept_matrices'];G=r['geometry'];D=r['diagonal_alignment'];K=list(r['family_ablation'])
    def hm(z,axis,label):
        c=plt.get_cmap('RdBu_r').copy();c.set_bad('#eeeeee');im=axis.imshow(np.ma.masked_invalid(np.asarray(z,float)[np.ix_(ii,ii)]),vmin=-1,vmax=1,cmap=c,aspect='auto');axis.set_xticks(range(len(labs)),labs,rotation=55,ha='right');axis.set_yticks(range(len(labs)),labs);fig.colorbar(im,ax=axis,shrink=.68,label=label)
    hm(M['S_F'],ax[0],'Pearson r');ax[0].set(xlabel='FTIR decoded concept',ylabel='Polymer decoded concept');hm(M['True'],ax[1],'Pearson r');hm(M['Error_S_F'],ax[2],'Pearson r');hm(M['Shuffle'],ax[3],'Mean shuffled r')
    y=np.arange(len(F));
    for i,n in enumerate(F):
        q=D[n];v=q['mean'];ci=q['bootstrap95'];ax[4].plot([ci['lo'],ci['hi']],[i,i],color=COL[0]);ax[4].scatter(v,i,s=25,color=COL[0]);ax[4].scatter(q['mean_abs_shuffle'],i,s=18,marker='x',color='.45');
    ax[4].set_yticks(y,labs);ax[4].invert_yaxis();ax[4].axvline(0,color='.5');ax[4].set_xlabel('Same-concept r | group bootstrap 95%');ax[4].scatter([],[],marker='x',color='.45',label='Mean |shuffled r|');ax[4].legend()
    def bars(axis,keys,labels,metrics,source):
        x=np.arange(len(keys));w=.75/len(metrics)
        for i,z in enumerate(metrics):
            vals=[source[k][z]['mean'] for k in keys];sd=[source[k][z]['sd'] for k in keys];axis.bar(x+(i-(len(metrics)-1)/2)*w,vals,w,yerr=np.nan_to_num(sd),capsize=2,color=COL[i],label=z.replace('_',' '))
        axis.set_xticks(x,labels,rotation=42,ha='right');axis.axhline(0,color='.5',lw=.6);axis.legend()
    keys=['Raw','Chem explained','Residual','Shuffle explained','Shuffle residual','Gaussian explained','Gaussian residual'];labels=['Raw','Chem expl.','Chem res.','Shuffle expl.','Shuffle res.','Gaussian expl.','Gaussian res.']
    bars(ax[5],keys,labels,['CKA','CKA_excess'],G);ax[5].set_ylabel('Held-out group CKA');bars(ax[6],keys,labels,['RSA','RSA_excess'],G);ax[6].set_ylabel('Held-out group RSA')
    bars(ax[7],['Chem','Shuffle','Gaussian'],['Chemistry','Shuffle','Gaussian'],['S','F'],r['latent_prediction_skill']);ax[7].set_ylabel('Held-out latent skill vs train mean')
    for k,axis in [('marginal',ax[8]),('conditional',ax[9])]:
        xx=np.arange(len(K));w=.36
        for i,z in enumerate(('CKA_excess','RSA_excess')):
            vals=[r['family_ablation'][n][k][z]['mean'] for n in K];sd=[r['family_ablation'][n][k][z]['sd'] for n in K];axis.barh(xx+(i-.5)*w,vals,w,xerr=np.nan_to_num(sd),color=COL[i],capsize=2,label=z.replace('_',' '))
        axis.set_yticks(xx,K);axis.invert_yaxis();axis.axvline(0,color='.5');axis.set_xlabel('Paired drop in excess alignment');axis.legend()
    ret=r['retrieval'];x=np.arange(4)
    for i,z in enumerate(('R@1','R@5')):
        keys2=[k+'_'+z for k in ('S_to_F','F_to_S','Oracle','Shuffle')];ax[10].bar(x+(i-.5)*.35,[ret.get(k,{}).get('mean',np.nan) for k in keys2],.35,yerr=np.nan_to_num([ret.get(k,{}).get('sd',np.nan) for k in keys2]),color=COL[i],capsize=2,label=z)
    ax[10].set_xticks(x,['S→F','F→S','True C','Shuffle']);ax[10].set_ylabel('Tie-aware group recall');ax[10].set_ylim(0,1.1);ax[10].legend()
    ax[11].axis('off');ch=r['checks'];ref=r['reference_6a_check'];cov=r['coverage'];lines=[f"Items / groups: {cov['matched_items']} / {cov['groups']}",f"Trusted A+B: {cov['AB_test_items']}",f'CV: {a.folds} folds × {len(a.seeds)} seeds',f'Latent dims: S={a.poly_dim}, F={a.ftir_dim}',f'Probe / residual α: {a.probe_alpha:g} / {a.residual_alpha:g}',f'Null perms: {a.permutations}; controls: {a.random_controls}',f'Group bootstrap (diagonal): {a.bootstrap}',f"PCA verified: {ch['spectral_basis_verified_folds']}/{ch['spectral_total_folds']}",f"6a reference: {ref['status']}", 'CKA excess = CKA − pairing null mean', 'Residualization ≠ causal attribution / PID', 'Explained blocks share descriptor inputs', 'Seed SD ≠ independent uncertainty', 'No CO2 fitting; no encoder fine-tuning'];ax[11].text(.02,.97,'\n'.join(lines),va='top',transform=ax[11].transAxes,linespacing=1.5)
    titles=['Decoded chemical correspondence','True chemical correlation','Cross-modal probe error correlation','Shuffled concept pairing','Same-concept agreement','Linear geometry attribution','Distance geometry attribution','Chemistry → latent prediction','Family marginal ablation','Family conditional ablation','Concept-space group retrieval','Audit checks and limitations']
    for i,z in enumerate(ax):z.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='bold');z.spines[['top','right']].set_visible(False)
    fig.suptitle('4_latent_6b | CO2 cohort | Chemical semantic alignment and geometry attribution\nD4 matched | A+B evaluation | frozen features | grouped held-out analysis'+(' | SYNTHETIC' if a.self_test else ''),fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','helper6a6b');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:a.seeds=[40,42];a.folds=3;a.poly_dim=a.ftir_dim=10;a.min_positive=3;a.random_controls=2;a.permutations=25;a.bootstrap=100;a.dpi=100;a.threads=2
    print(f'[{STAGE}] v1.0',flush=True)
    with threadpool_limits(limits=a.threads):
        if a.self_test:b,p,d,X=h.synthetic(a);source={'synthetic':True,'note':'Mock 4b/5a interfaces from 6a; not real-data integration.'}
        else:b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','base4b6b');p=load(root/'4_latent_5a_chemical_latent_probing.py','probe5a6b');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all() and np.array_equal(np.sort(d.ids),d.ids) and len(np.unique(d.ids))==len(d.ids);r=run(h,b,p,d,X,a)
    r.update(stage=STAGE,revision='v1.0',target='RDKit chemistry; CO2 matched cohort only',config=vars(a),source=source,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB_test_items':int(np.sum(d.trusted)),'descriptors':len(p.NAMES)},descriptor_names=list(p.NAMES),chemistry_checks=p.chemistry_tests(),protocol={
    'cohort':'Identical 6a data and fold-local features, item Ridge probes and masks; A+B trusted test items, all eligible train items. No property labels for fitting.',
    'concept_alignment':'Pool held-out predictions in original descriptor units within each seed; aggregate by union group, using common 6a concept eligibility and score support across S/F. Pearson pairwise complete correlations; full matrices and counts in JSON. True C uses same mask. Error S_F correlates prediction minus true descriptor, not conditional independence. Shuffle whole held-out group rows across pooled OOF; mean signed and absolute null correlation. Shared targets naturally induce diagonal agreement; not evidence of spontaneous alignment.',
    'bootstrap':'Same global union-group draws across seeds, resample fixed OOF group predictions; percentile intervals for same-concept Pearson r. Conditional on fitted models, no retraining or multiplicity correction. Geometry and family panels show descriptive seed SD only.',
    'decomposition':'Fold-train item standardization as 6a, then equal-weight union-group centroids; fit Ridge C→S/F on TRAIN group centroids using train-eligible descriptors. Test predictions + residual exactly reconstruct test Z. True held-out C is used for diagnostic residualization only, not deployable prediction. Skill = 1 - held-out SSE / SSE of training latent mean. No residual rescaling, no orthogonality or independence assumed.',
    'geometry':'Within-fold CKA and Spearman RSA on trusted group centroids with common test permutations for all blocks; calculate null mean, 95th percentile, and excess (observed minus own null mean). Raw geometry matches 6a; null draws differ. Excess is descriptive bias calibration, not unbiased CKA. Equal fold then seed means; per-fold permutation p values are descriptive, unadjusted and non-independent. Paired drops computed before aggregation. Cross terms included in JSON only.',
    'controls':'Permute train and held-out C jointly across group rows separately, same permuted C for both modalities; preserves covariate distribution and destroys pairing. Independent Gaussian covariates with same column count, train-standardized, shared between modalities. Average metrics over independent control replicates, not best replicate. These control shared-input and dimensional artifacts but are not effective-rank matched. Explained-block alignment can be high even for null C because both maps use same covariates.',
    'families':'Prespecified disjoint descriptor families, eligibility train-local. Marginal = raw alignment minus residual after removing family alone. Conditional = residual after other families minus residual after all families. Same folds, ridge penalty, and null calibration. Drops not additive or causal; correlated concepts and regularization affect attribution. No family selected based on test outcome.',
    'retrieval':'Within held-out fold, compare paired S/F decoded concepts in training descriptor standardized units with equal weights; group-centroid squared Euclidean, fractional tie-aware R@1/R@5, mean rank. True-C self-match is a chemistry reference, not deployable upper bound. Shuffle candidate pairing; retrieval only within fold, not full-dataset identity or prospective performance.',
    'limits':'No proof of causality, strict information decomposition, pretraining-specific contribution or physical spectral grounding. Correlations may reflect polymer-family composition. No translator or wavenumber claims; intended for 6c design after results.'})
    r['reference_6a_check']=reference(root,a,r,list(p.NAMES));out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_6b_self_test_outputs' if a.self_test else '4_latent_6b_outputs');out.mkdir(parents=True,exist_ok=True);j=out/(STEM+'.json');im=out/(STEM+'.png');plot(h,r,p,a,im);j.write_text(json.dumps(h.clean(r),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)\n{im}',flush=True)
if __name__=='__main__':main()
