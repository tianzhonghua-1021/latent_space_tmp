#!/usr/bin/env python
"""Bath CO2 benchmark reassessment. Run in existing polybench2026 project.
One compact JSON + PNG. Historical diagnostic is separate from matched CV.
"""
from __future__ import annotations
import argparse, json, hashlib, importlib.util, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_4b_paper_benchmark_reassessment'
FAMILY=['Acrylic','Fluoropolymer','Phenolic','Polyacetal','Polyamide','Polyanhydride','Polycarbonate','Polydiene','Polyester','Polyether','Polyketone','Polyolefin','Polystyrene','Polysulfone','Polyurethane','Polyvinyl']
MODELS=['F95','F95_category','F95_family','F95_meta','S','SF95','SF95_meta','F24','SF24']
KM=['KRR_S','KRR_F','KRR_concat','KRR_mixed']
PROTOCOLS=[('random_spectrum','row'),('item_group','row'),('structure_group','row'),('structure_group','item')]
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']

def load(p,n):
    if not p.is_file():raise FileNotFoundError(p)
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--alphas',nargs='+',type=float,default=[.1,1,10]);p.add_argument('--gammas',nargs='+',type=float,default=[.25,1,4]);p.add_argument('--betas',nargs='+',type=float,default=[.25,.5,.75])
    for k,v in {'iterations':400,'folds':5,'inner-folds':4,'threads':4,'batch-size':64,'poly-dim':32,'ftir-dim':24,'dpi':600}.items():p.add_argument('--'+k,type=int,default=v)
    for k in ('skip-historical','skip-krr','self-test'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args();a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge'
    if min(a.folds,a.inner_folds)<2 or min(a.iterations,a.threads,a.batch_size,a.poly_dim,a.ftir_dim,a.dpi)<1 or min(a.alphas+a.gammas)<=0 or not all(0<b<1 for b in a.betas) or len(set(a.seeds))!=len(a.seeds):p.error('Invalid arguments')
    return a

def splits(g,seed,k):
    g=np.asarray(g);u=np.unique(g)
    if len(u)<k:raise ValueError('Insufficient independent groups')
    for t,v in KFold(k,shuffle=True,random_state=seed).split(u):yield np.flatnonzero(np.isin(g,u[t])),np.flatnonzero(np.isin(g,u[v]))

def metadata(df):
    cat=df['Category'].fillna('').astype(str).str.strip();fam=df['Chemical Family'].fillna('').astype(str).str.strip()
    return np.column_stack([(cat==v).to_numpy(float) for v in ['Amorphous','Semi-crystalline']]+[(fam==v).to_numpy(float) for v in FAMILY])

def cat(a,x,y):return CatBoostRegressor(depth=6,iterations=a.iterations,learning_rate=.05,l2_leaf_reg=5,loss_function='RMSE',random_seed=42,verbose=False,thread_count=a.threads,allow_writing_files=False).fit(x,y)

def williams(x,y,p,sigma=None):
    xi=np.c_[np.ones(len(x)),x];h=np.einsum('ij,jk,ik->i',xi,np.linalg.pinv(xi.T@xi),xi);sigma=np.sqrt(np.mean((y-p)**2)) if sigma is None else sigma
    return (np.abs((y-p)/(max(float(sigma),1e-12)*np.sqrt(np.clip(1-h,1e-10,None))))>2)|(h>2*xi.shape[1]/len(x))

def score(y,p):return {'R2':float(r2_score(y,p)),'MAE':float(np.mean(abs(y-p))),'RMSE':float(np.sqrt(np.mean((y-p)**2)))}
def agg(x,g,u):return np.stack([x[g==i].mean(axis=0) for i in u])
def metrics(y,p,g,mask):
    y,p,g=y[mask],p[mask],g[mask];assert np.isfinite(p).all();u=np.unique(g)
    return {'spectrum':score(y,p),'item':score(agg(y,g,u),agg(p,g,u))}
def sm(v):
    v=np.asarray(v,float);return {'mean':float(v.mean()),'sd':float(v.std(ddof=1)) if len(v)>1 else 0.,'per_seed':v.round(8).tolist()}
def grid(raw,r):return np.linspace(min(raw[i][0][0] for i in r),max(raw[i][0][-1] for i in r),max(len(raw[i][0]) for i in r))
def resample(raw,r,g):return np.stack([interp1d(raw[i][0],raw[i][1],kind='nearest',bounds_error=False,fill_value='extrapolate')(g) for i in r])
def pca(x,n):return PCA(n_components=min(n,len(x)-1,x.shape[1]) if isinstance(n,int) else n,svd_solver='full').fit(x)

class Data:
    def __init__(self,raw,items,ids,grades,y,emb,groups,meta):
        self.raw=raw;self.items=np.asarray(items);self.ids=np.asarray(ids);self.grades=np.asarray(grades);self.y=np.asarray(y);self.emb=np.asarray(emb);self.groups=np.asarray(groups);self.meta=np.asarray(meta);self.idx=np.searchsorted(self.ids,self.items)
        assert np.array_equal(self.ids[self.idx],self.items) and np.isfinite(self.emb).all() and np.isfinite(self.y).all()
        self.ry=self.y[self.idx];self.rg=self.groups[self.idx];self.trusted=np.isin(self.grades,['A','B']);self.rt=self.trusted[self.idx]
    def features(self,tr,te,a,grain,global_pca=False):
        g=grid(self.raw,tr);xt=resample(self.raw,tr,g);xe=resample(self.raw,te,g);ut=np.unique(self.items[tr]);ue=np.unique(self.items[te]);it=np.searchsorted(self.ids,ut);ie=np.searchsorted(self.ids,ue)
        sp=pca(self.emb[it],a.poly_dim);s=sp.transform(self.emb[it]);se=sp.transform(self.emb[ie])
        if grain=='item':
            xt=agg(xt,self.items[tr],ut);xe=agg(xe,self.items[te],ue);mt,me=self.meta[it],self.meta[ie];yt,ye=self.y[it],self.y[ie];ti,vi=ut,ue
        else:
            s=s[np.searchsorted(ut,self.items[tr])];se=se[np.searchsorted(ue,self.items[te])];mt,me=self.meta[self.idx[tr]],self.meta[self.idx[te]];yt,ye=self.ry[tr],self.ry[te];ti,vi=self.items[tr],self.items[te]
        # Global PCA diagnostic uses identical train-defined grid, changes only fitting population.
        fit=resample(self.raw,np.arange(len(self.raw)),g) if global_pca else xt
        f=pca(fit,.95);v=pca(xt,a.ftir_dim)
        return {'s':(s,se),'f':(f.transform(xt),f.transform(xe)),'v':(v.transform(xt),v.transform(xe)),'m':(mt,me),'yt':yt,'ye':ye,'ti':ti,'vi':vi,'n95':int(f.n_components_)}

def cats(f):
    s,u,v,m=f['s'],f['f'],f['v'],f['m'];c=tuple(x[:,:2] for x in m);fam=tuple(x[:,2:] for x in m)
    def j(*xs):return tuple(np.column_stack(z) for z in zip(*xs))
    return dict(zip(MODELS,[u,j(u,c),j(u,fam),j(u,m),s,j(s,u),j(s,u,m),v,j(s,v)]))

def scale(x,z,t):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-10,sd,1.);return (x-mu)/sd**t,(z-mu)/sd**t

def distance(x,z):
    d=cdist(x,x,'sqeuclidean');e=cdist(z,x,'sqeuclidean');v=d[np.triu_indices(len(d),1)];v=v[v>1e-12];s=float(np.median(v)) if len(v) else 1.;return d/s,e/s

def geom(f,a):
    s=distance(*scale(*f['s'],0));v=distance(*scale(*f['v'],1));x,z=scale(*f['s'],1);q,w=scale(*f['v'],1)
    out={'KRR_S':s,'KRR_F':v,'KRR_concat':distance(np.c_[x,q],np.c_[z,w])}
    for b in a.betas:out[f'mix_{b:g}']=tuple(b*x+(1-b)*y for x,y in zip(s,v))
    return out

def kp(d,y,g,al):
    k=np.exp(-g*d[0]);k.flat[::len(k)+1]+=al;mu=y.mean();return np.exp(-g*d[1])@cho_solve(cho_factor(k,lower=True,check_finite=False),y-mu,check_finite=False)+mu

def tune(a,inner):
    loss=defaultdict(float)
    for f,D in inner:
        for k,d in D.items():
            for g in a.gammas:
                for al in a.alphas:
                    p=kp(d,f['yt'],g,al);e=agg(f['ye']-p,f['vi'],np.unique(f['vi']));loss[k,g,al]+=float(e@e)
    return {m:min((k for k in loss if k[0]==m or (m=='KRR_mixed' and k[0].startswith('mix_'))),key=lambda k:(round(loss[k],12),-k[2],str(k))) for m in KM}

def evaluate(d,a,seed,mode,grain,selected):
    g=np.arange(len(d.raw)) if mode=='random_spectrum' else d.items if mode=='item_group' else d.rg
    names=MODELS+(['F95_meta_global','F95_meta_trainfilter'] if grain=='row' else [])+([] if a.skip_krr else KM)
    preds={k:np.full(len(d.raw),np.nan) for k in names};over=[];frac=[];removed=[];dims=[];h=hashlib.sha256()
    for fold,(tr,te) in enumerate(splits(g,seed,a.folds)):
        same=set(d.items[tr])&set(d.items[te]);over.append(len(same));frac.append(float(np.isin(d.items[te],list(same)).mean()));h.update(np.asarray(te,dtype='<i8').tobytes());assert mode=='random_spectrum' or not same;assert mode!='structure_group' or not set(d.rg[tr])&set(d.rg[te])
        f=d.features(tr,te,a,grain);dims.append(f['n95']);ft=cats(f)
        def put(k,p):
            assert not np.isfinite(preds[k][te]).any();preds[k][te]=p[np.searchsorted(f['vi'],d.items[te])] if grain=='item' else p
        for k,(x,z) in ft.items():put(k,cat(a,x,f['yt']).predict(z))
        if grain=='row':
            x,z=cats(d.features(tr,te,a,grain,True))['F95_meta'];put('F95_meta_global',cat(a,x,f['yt']).predict(z))
            x,z=ft['F95_meta'];m=cat(a,x,f['yt']);keep=~williams(x,f['yt'],m.predict(x))
            if keep.sum()<max(12,x.shape[1]+2):keep[:]=True
            removed.append(int((~keep).sum()));put('F95_meta_trainfilter',cat(a,x[keep],f['yt'][keep]).predict(z))
        if not a.skip_krr:
            inner=[]
            for t,v in splits(g[tr],seed+1009*(fold+1),a.inner_folds):
                tt,vv=tr[t],tr[v];assert not set(tt)&set(te) and not set(vv)&set(te);assert mode=='random_spectrum' or not set(d.items[tt])&set(d.items[vv]);assert mode!='structure_group' or not set(d.rg[tt])&set(d.rg[vv]);fi=d.features(tt,vv,a,grain);inner.append((fi,geom(fi,a)))
            D=geom(f,a)
            for k,(key,gamma,al) in tune(a,inner).items():selected[k][f'{key}; gamma={gamma:g}; alpha={al:g}']+=1;put(k,kp(D[key],f['yt'],gamma,al))
        print(f'{mode}/{grain}, seed {seed}, fold {fold+1}/{a.folds}',flush=True)
    return {k:metrics(d.ry,p,d.items,d.rt) for k,p in preds.items()},{'mean_overlap_items':float(np.mean(over)),'mean_seen_test_row_fraction':float(np.mean(frac)),'removed_training_rows_total':sum(removed),'mean_pca95_dim':float(np.mean(dims)),'partition_hash':h.hexdigest()}

# Historical reconstruction: previous 2_spec_2b protocol, full data, no structure requirement.
def historic_features(source):
    meta=pd.read_csv(source/'data/bath1709/Dataset.csv');mp=pd.read_csv(source/'data/bath1709/graphs.csv',header=None,names=['sid','Item']);ids=sorted(mp.sid.unique());raw=[]
    for sid in ids:
        x=np.loadtxt(source/'sources/ftir_prior/data'/f'{int(sid)}.csv',delimiter=',',ndmin=2);x=x[np.argsort(x[:,0])];raw.append((x[:,0],x[:,1]))
    ii=np.arange(len(raw));x=resample(raw,ii,grid(raw,ii));p=PCA().fit(x);n=int(np.searchsorted(np.cumsum(p.explained_variance_ratio_),.95)+1);z=PCA(n_components=n,random_state=42).fit(x).transform(x);lookup={v:i for i,v in enumerate(ids)}
    m=mp.merge(meta,on='Item',how='left',validate='many_to_one');m['CO2']=pd.to_numeric(m['CO2'],errors='coerce');m=m.loc[np.isfinite(m.CO2)&(m.CO2>0)].sort_values('sid').reset_index(drop=True);extra=metadata(m)
    return np.c_[z[[lookup[i] for i in m.sid]],extra],np.log10(m.CO2.to_numpy(float)),m.Item.to_numpy(),{'all_spectra':len(ids),'positive_rows':len(m),'items':int(m.Item.nunique()),'pca_dim':n,'unrepresented_family_rows':int((extra[:,2:].sum(1)==0).sum())}
def hcv(a,x,y,i,seed):
    p=np.full(len(y),np.nan);rm=[];r2=[];ol=[]
    for t,v in KFold(a.folds,shuffle=True,random_state=seed).split(x):p[v]=cat(a,x[t],y[t]).predict(x[v]);ss=score(y[v],p[v]);rm.append(ss['RMSE']);r2.append(ss['R2']);ol.append(len(set(i[t])&set(i[v])))
    return p,{'mean_fold_R2':float(np.mean(r2)),'mean_fold_RMSE':float(np.mean(rm)),'mean_overlap_items':float(np.mean(ol)),**metrics(y,p,i,np.ones(len(y),bool))}
def historical(a,h):
    x,y,i,c=h;res={}
    for seed in a.seeds:
        p,b=hcv(a,x,y,i,seed);fit=cat(a,x,y);keep=~williams(x,y,fit.predict(x),b['mean_fold_RMSE'])
        if keep.sum()<max(12,a.folds+1):raise ValueError('Historical filter retained too few rows')
        _,after=hcv(a,x[keep],y[keep],i[keep],seed);res[str(seed)]={'before':b,'after_global_label_filter':after,'before_on_retained':metrics(y,p,i,keep),'retained_rows':int(keep.sum()),'retained_items':int(len(np.unique(i[keep])))}
    return {'coverage':c,'per_seed':res,'warning':'Global PCA and full-label Williams selection; diagnostic only, different test cohort.'}

def summarize(r):
    return {p:{k:{u:{m:sm([s[k][u][m] for s in ss]) for m in ('R2','MAE','RMSE')} for u in ('item','spectrum')} for k in ss[0]} for p,ss in r.items()}
def deltas(r):
    out={}
    def put(n,p,m,q,k):out[n]=sm([a[m]['item']['R2']-b[k]['item']['R2'] for a,b in zip(r[p],r[q])])
    for p,ss in r.items():
        for label,m,k in [('metadata','F95_meta','F95'),('category','F95_category','F95'),('family','F95_family','F95'),('structure','SF95','F95'),('structure_given_metadata','SF95_meta','F95_meta'),('pca95_minus_24','F95','F24')]:put(p+':'+label,p,m,p,k)
        if 'F95_meta_global' in ss[0]:
            put(p+':global_minus_local',p,'F95_meta_global',p,'F95_meta');put(p+':train_filter',p,'F95_meta_trainfilter',p,'F95_meta')
        if 'KRR_mixed' in ss[0]:
            put(p+':mixed_minus_concat',p,'KRR_mixed',p,'KRR_concat');put(p+':mixed_minus_catboost24',p,'KRR_mixed',p,'SF24');out[p+':mixed_minus_best_unimodal_retrospective']=sm([v['KRR_mixed']['item']['R2']-max(v['KRR_S']['item']['R2'],v['KRR_F']['item']['R2']) for v in ss])
    p='structure_group/row';q='structure_group/item'
    for k in r[p][0]:
        put('random_minus_strict:'+k,'random_spectrum/row',k,p,k)
        put('item_group_minus_structure_group:'+k,'item_group/row',k,p,k)
        if k in r[q][0]:put('item_training_minus_row:'+k,q,k,p,k)
    return out

def plot(r,a,path):
    M=r['metrics'];D=r['paired_delta_item_R2'];P=[s+'/row' for s,_ in PROTOCOLS[:3]];p=P[-1];q='structure_group/item';lbl=['Random rows','Item groups','Structure groups']
    plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':12,'axes.linewidth':1.3,'xtick.major.width':1.3,'ytick.major.width':1.3,'legend.fontsize':9})
    fig,AX=plt.subplots(3,3,figsize=(18,12),constrained_layout=True);ax=AX.ravel()
    def stat(p,k,u='item',m='R2'):return M[p][k][u][m]
    def bars(b,labels,vals,yl='Item OOF R²',colors=None):
        b.bar(range(len(labels)),[v['mean'] for v in vals],yerr=[v['sd'] for v in vals],capsize=3,color=colors or [COL[i%len(COL)] for i in range(len(labels))]);b.set_xticks(range(len(labels)),labels,rotation=27,ha='right');b.set_ylabel(yl);b.axhline(0,color='0.5',lw=.8)
    def grouped(b,keys,labels,protocols,unit='item'):
        for j,(k,l) in enumerate(zip(keys,labels)):
            v=[stat(s,k,unit) for s in protocols];width=.74/len(keys);x=np.arange(len(protocols))+(j-(len(keys)-1)/2)*width;b.bar(x,[t['mean'] for t in v],width*.94,yerr=[t['sd'] for t in v],capsize=2,color=COL[j],label=l)
        b.set_xticks(range(len(protocols)),lbl,rotation=20,ha='right');b.legend();b.set_ylabel('Item OOF R²');b.axhline(0,color='0.5',lw=.8)
    if 'historical' in r:
        vs=list(r['historical']['per_seed'].values());bars(ax[0],['Before filter','Full-label filter'],[sm([v[k]['spectrum']['R2'] for v in vs]) for k in ('before','after_global_label_filter')],'Spectrum OOF R²',[COL[0],COL[4]]);ax[0].text(.02,.02,'Diagnostic only; evaluation cohort changes',transform=ax[0].transAxes,fontsize=9)
    else:ax[0].text(.5,.5,'Historical branch skipped',ha='center',transform=ax[0].transAxes)
    grouped(ax[1],['F95','F95_meta','SF95_meta'],['FTIR','FTIR + metadata','Joint + metadata'],P)
    grouped(ax[2],['F95_meta','F95_meta_global'],['Fold-local PCA','Global PCA (diagnostic)'],P)
    ks=['F95','F95_category','F95_family','F95_meta','S','SF95','SF95_meta'];bars(ax[3],['F','F+category','F+family','F+meta','S','S+F','S+F+meta'],[stat(p,k) for k in ks])
    for j,u in enumerate(['spectrum','item']):
        v=[stat(s,'F95_meta',u) for s in P];ax[4].bar(np.arange(3)+(j-.5)*.34,[t['mean'] for t in v],.32,yerr=[t['sd'] for t in v],capsize=2,color=COL[j],label=u)
    ax[4].set_xticks(range(3),lbl,rotation=20,ha='right');ax[4].legend();ax[4].set_ylabel('OOF R²')
    bars(ax[5],['No filter','Train-only filter'],[stat(p,k) for k in ['F95_meta','F95_meta_trainfilter']])
    ks=['F95','F24','SF24']+([] if a.skip_krr else KM);bars(ax[6],['F95 Cat','F24 Cat','SF24 Cat']+([] if a.skip_krr else ['S KRR','F KRR','Concat KRR','Mixed KRR']),[stat(q,k) for k in ks])
    ks=['metadata','structure_given_metadata','pca95_minus_24','train_filter']+([] if a.skip_krr else ['mixed_minus_concat','mixed_minus_catboost24']);bars(ax[7],['Metadata','Structure | meta','PCA95−24','Train filter']+([] if a.skip_krr else ['Mixed−concat','Mixed−CatBoost']),[D[p+':'+k] for k in ks],'Paired ΔR²')
    bars(ax[8],lbl,[sm([v['mean_overlap_items'] for v in r['checks'][s]]) for s in P],'Shared Items per fold')
    titles=['Historical notebook reconstruction','Split sensitivity (matched)','PCA leakage diagnostic','Strict CatBoost input ablation','Evaluation unit','Strict Williams control','Item-trained strict baselines','Paired interventions (strict rows)','Train/test Item overlap']
    for i,b in enumerate(ax):b.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='medium');b.spines[['top','right']].set_visible(False);b.grid(axis='y',alpha=.15);b.set_axisbelow(True)
    fig.suptitle('4_latent_4b | CO2 | Paper benchmark reassessment\nMatched A+B test; fixed CatBoost; nested KRR; mean ± SD across seeds',fontsize=17,fontweight='bold');fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def synthetic(a):
    rng=np.random.default_rng(123);n=36;ids=np.arange(1,n+1);groups=ids.copy();groups[1]=1;grades=np.array(['A']*30+['B']*3+['C']*3);z=rng.normal(size=(n,8));y=z[:,0]+.4*z[:,1]**2+rng.normal(size=n)*.2;items=np.repeat(ids,3);g=np.linspace(500,4000,35);w=rng.normal(size=(8,35));raw=[(g,z[i]@w+rng.normal(size=35)*.15) for i in range(n) for _ in range(3)];meta=np.eye(18)[rng.integers(0,18,n)];d=Data(raw,items,ids,grades,y,z,groups,meta);h=(np.c_[np.array([v[1] for v in raw]),meta[d.idx]],d.ry,d.items,{'synthetic':True});return d,h

def read(a,root):
    import torch
    a1=load(root/'4_latent_1_information_audit.py','latent1_4b');a2=load(root/'4_latent_2_alignment_strength_sweep.py','latent2_4b');a2c=load(root/'4_latent_2c_corrected_structure_ablation.py','latent2c_4b');base=load(root/'2_spec_3_polymer_rep_fusion.py','legacy_4b')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';audit=json.loads(ap.read_text(encoding='utf-8-sig'))
    if audit['target']!=a.target:raise ValueError('Audit target mismatch')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(a.threads)
    rec,ids,grades,y,counts,pol,raw,items,emb,groups,src=a2c.read_inputs(root,a,audit,a1,a2,base,device);pop,allow,version=pol['D4_mask_D'];mask=pop&allow
    sids=np.array([int(s) for r in rec for s in r['spectrum_ids']]);expected=np.array([int(r['Item']) for r in rec for _ in r['spectrum_ids']]);assert np.array_equal(items,expected) and len(sids)==len(raw)
    pos=np.flatnonzero(np.isin(items,ids[mask]));pos=pos[np.argsort(sids[pos],kind='stable')];assert np.array_equal(ids,[int(r['Item']) for r in rec]);meta=metadata(pd.DataFrame([r['source_metadata'] for r in rec]))
    d=Data([raw[i] for i in pos],items[pos],ids[mask],grades[mask],y[mask],emb[version][mask],groups[mask],meta[mask]);source={'source':src['source'],'audit_sha256':a2c.sha(ap),'checkpoint':src['checkpoint'],'checkpoint_sha256':src['encoder']['corr']['checkpoint_sha256'],'full_items':len(ids),'full_spectra':len(raw),'masked_items':ids[~mask].tolist()};h=None if a.skip_historical else historic_features(Path(src['source']));return d,h,source

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_4b_self_test_outputs' if a.self_test else '4_latent_4b_outputs')
    if a.self_test:
        a.seeds=[40];a.folds=3;a.inner_folds=2;a.iterations=12;a.poly_dim=5;a.ftir_dim=5;a.alphas=[.1,1.];a.gammas=[.5,1.];a.betas=[.25,.75];a.dpi=100;a.threads=2
    with threadpool_limits(limits=a.threads):
        if a.self_test:d,h=synthetic(a);source={'synthetic':True}
        else:d,h,source=read(a,root)
        runs={};checks={};selection={}
        for mode,grain in PROTOCOLS:
            p=mode+'/'+grain;runs[p]=[];checks[p]=[];sel=defaultdict(Counter)
            for seed in a.seeds:
                rr,cc=evaluate(d,a,seed,mode,grain,sel);runs[p].append(rr);checks[p].append(cc)
            selection[p]={k:dict(v) for k,v in sel.items()}
        assert [v['partition_hash'] for v in checks['structure_group/row']]==[v['partition_hash'] for v in checks['structure_group/item']]
        r={'stage':STAGE,'target':'log10(CO2 Barrer)','config':vars(a),'source':source,'coverage':{'matched_items':len(d.ids),'matched_spectra':len(d.raw),'structure_groups':int(len(np.unique(d.groups))),'AB_items':int(d.trusted.sum()),'AB_spectra':int(d.rt.sum()),'unrepresented_family_items':int((d.meta[:,2:].sum(1)==0).sum())},'metrics':summarize(runs),'paired_delta_item_R2':deltas(runs),'checks':checks,'KRR_selected_parameters':selection,'protocol':{'historical':'Reconstructed 2_spec_2b public-style diagnostic; all-spectrum global PCA (random_state=42 for deterministic solver), random row folds and full-label Williams filtering. Not proof of exact published training procedure or unbiased prediction.','matched':'D4 structure-enabled Items only for all matched models; common A+B test; union groups from 2c. Random spectrum split intentionally permits identity overlap.','PCA':'Fold-local interpolation grid for all matched models; global PCA diagnostic uses same grid but fits all matched rows. PCA95 vs fixed 24; structure PCA fit on unique train Items. Item-grain FTIR PCA fit on centroids.','metadata':'18 fixed one-hot fields from 2_spec_2b (morphology and family); unknown categories encoded as all zero within block; no Tg/Tm.','CatBoost':'Fixed historical hyperparameters; no tuning. Row fits unweighted, Item fits one row per Item.','KRR':'Nested matching CV; independently tuned alpha/gamma/beta for fixed mixed geometry; inner Item-aggregated squared errors. Not a nested CatBoost comparison.','Williams':'Train-only filter never excludes test rows; full-data filter is separate historical diagnostic.','limits':'Repeated seeds dependent; no data ceiling claim. Matched cohorts omit D from both fits and preprocessing, unlike Stage4; exact R2 may differ. Row-level identity overlap remains even with Item-aggregated scoring. PCA and aggregation change together in Item-vs-row training.'}}
        if not a.skip_historical:r['historical']=historical(a,h)
    out.mkdir(parents=True,exist_ok=True);stem=f'4_latent_4b_{a.target.lower()}_paper_benchmark_reassessment';j=out/(stem+'.json');p=out/(stem+'.png');plot(r,a,p);j.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)\n{p}',flush=True)

if __name__=='__main__':main()
