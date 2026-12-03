#!/usr/bin/env python
"""9c | Chemistry-guided shared/private descriptors, frozen encoders.
Run next to 9a, 9b and their upstream scripts. One PNG and JSON.
Named directions are supervised estimates, not unique chemical factors.
All extraction, eligibility, preprocessing and downstream tuning inside CV.
"""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_9c_chemistry_guided_shared_private_descriptor_extraction'
EPS=1e-10
ALPHAS=(.1,1.,10.,100.)
# Fixed prior hypotheses from 9b, not tuned against 9c OOF results.
ANCHORS={'H':('carbonyl','ester','aliphatic_CH2','frac_O'),
         'PS':('ring_atom_frac','aromatic_atom_frac','conjugated_bond_frac','branch_atom_frac'),
         'PF':('carbonyl','ester','amide','hbd_per_heavy')}
COL=['#406D9B','#228577','#BE8844','#8D73AD','#9AA0A6']

def load(p,n):
    if not p.is_file():raise FileNotFoundError(p)
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def ridge(x,y,alpha):return Ridge(alpha=alpha).fit(x,y)
def params(m):return {'coef':m.coef_,'intercept':m.intercept_}
def scale(x,z):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>EPS,sd,1.);return (x-mu)/sd/np.sqrt(x.shape[1]),(z-mu)/sd/np.sqrt(x.shape[1])
def combo(*bs):return tuple(np.column_stack([b[i] for b in bs])/np.sqrt(len(bs)) for i in (0,1))
def corr(x,y):
    x=x-x.mean(0);y=y-y.mean(0);den=np.linalg.norm(x,axis=0)*np.linalg.norm(y,axis=0);return np.divide((x*y).sum(0),den,out=np.full(x.shape[1],np.nan),where=den>EPS)

def anchor_targets(C,ind,eligible):
    v=C[:,ind];mask=eligible[ind];mu=np.where(mask,v.mean(0),0.);sd=np.where(mask,np.maximum(v.std(0),EPS),1.);z=np.where(mask,(v-mu)/sd,0.);return z,mu,sd,mask

def extract(s,f,se,fe,ct,indices,eligible,a):
    """Shared supervised agreement + modality-local conditional residuals.
    Fixed alpha/penalty; local residualization never reads the opposite test view.
    Outputs in train-defined standardized chemical units, inactive anchors zero.
    """
    n=len(s);ds,df=s.shape[1],f.shape[1];lam=a.agreement;al=a.anchor_alpha
    Y,mu,sd,mask=anchor_targets(ct,indices['H'],eligible)
    # Solve coupled Ridge: ||S Ws-Y||²+||F Wf-Y||²+lambda||S Ws-F Wf||².
    # s,f centered by training PCA. Scaling alpha is identical in both blocks.
    sm,fm=s.mean(0),f.mean(0);sc,fc=s-sm,f-fm;yc=Y-Y.mean(0)
    A=np.block([[(1+lam)*sc.T@sc+al*np.eye(ds),-lam*sc.T@fc],[-lam*fc.T@sc,(1+lam)*fc.T@fc+al*np.eye(df)]])
    W=np.linalg.solve(A,np.vstack([sc.T@yc,fc.T@yc]));ws,wf=W[:ds],W[ds:]
    bs=Y.mean(0)-sm@ws;bf=Y.mean(0)-fm@wf
    ht=[s@ws+bs,f@wf+bf];he=[se@ws+bs,fe@wf+bf]
    out={'H':((ht[0]+ht[1])/2,(he[0]+he[1])/2),'HS':(ht[0],he[0]),'HF':(ht[1],he[1])}
    info={'shared':{'S_coef':ws,'F_coef':wf,'S_intercept':bs,'F_intercept':bf,'target_mean':mu,'target_sd':sd,'eligible':mask},'private':{}}
    residuals=[];independent=[];private_truth={}
    for i,(key,x,z) in enumerate((('PS',s,se),('PF',f,fe))):
        T,pm,ps,pmask=anchor_targets(ct,indices[key],eligible);h,j=ht[i],he[i]
        # Condition BOTH the representation and target on own shared scores.
        # Least-squares residualization with tiny fixed ridge stabilization.
        xreg=ridge(h,x,1e-6);yreg=ridge(h,T,1e-6);xr=x-xreg.predict(h);zr=z-xreg.predict(j);target=T-yreg.predict(h)
        pr=ridge(xr,target,al);pt,pte=pr.predict(xr),pr.predict(zr);out[key]=(pt,pte)
        private_truth[key]={'target_mean':pm,'target_sd':ps,'eligible':pmask,'target_condition':yreg,'test_shared':j}
        ind=ridge(x,T,al);independent.append((ind.predict(x),ind.predict(z)))
        local=np.column_stack([h,pt]);locale=np.column_stack([j,pte]);dec=ridge(local,x,1e-6);rr=x-dec.predict(local);re=z-dec.predict(locale)
        pc=PCA(n_components=a.residual_rank,svd_solver='full').fit(rr);residuals.append((pc.transform(rr),pc.transform(re)))
        # Linear coefficient mapping from reduced view to named private scores.
        w=ws if i==0 else wf;private_w=(np.eye(x.shape[1])-w@xreg.coef_.T)@pr.coef_.T
        info['private'][key]={'eligible':pmask,'target_mean':pm,'target_sd':ps,'x_condition':params(xreg),'y_condition':params(yreg),'probe':params(pr),'local_decoder':params(dec),'residual_PCA_mean':pc.mean_,'residual_PCA_components':pc.components_,'effective_coef':private_w}
    out['RS'],out['RF']=residuals
    out['Independent']=tuple(np.column_stack([out['H'][i],independent[0][i],independent[1][i]]) for i in (0,1))
    return out,info,private_truth

def build(up,b,S,F,C,t,e,indices,a,diagnostic=False):
    s,se,sp=up.pca_fit(S[t],S[e],a.poly_dim);f,fe,fp=up.pca_fit(F[t],F[e],a.ftir_dim)
    ct=C[t];elig=b.eligible(C,t,a.min_concept_support);raw,info,truth=extract(s,f,se,fe,ct,indices,elig,a)
    # Unsupervised matched controls use exact 9a JIVE implementation.
    jt,je,*_=up.decompose(s,f,se,fe,4,4,'JIVE')
    cv=np.isfinite(ct).all(0)&(ct.std(0)>EPS);cc=scale(ct[:,cv],np.where(np.isfinite(C[e][:,cv]),C[e][:,cv],ct[:,cv].mean(0)))
    ff={'C':cc,'S':scale(s,se),'F':scale(f,fe)};ff['S+F']=combo(ff['S'],ff['F'])
    k=12+2*a.residual_rank;j=np.column_stack([s,f]);je0=np.column_stack([se,fe])
    for dim in (12,k):
        pc=PCA(n_components=dim,svd_solver='full').fit(j);ff[f'PCA{dim}']=scale(pc.transform(j),pc.transform(je0))
    for key in ('H','HS','HF','PS','PF','RS','RF'):ff[key]=scale(*raw[key])
    ff['H+PS']=combo(ff['H'],ff['PS']);ff['H+PF']=combo(ff['H'],ff['PF']);ff['Guided12']=combo(ff['H'],ff['PS'],ff['PF']);ff['Residual']=combo(ff['RS'],ff['RF']);ff['Guided+R']=combo(ff['H'],ff['PS'],ff['PF'],ff['RS'],ff['RF']);ff['Independent12']=scale(*raw['Independent']);ff['JIVE12']=combo(*[scale(jt[q],je[q]) for q in ('H','PS','PF')])
    # Label-permuted extraction control, same rank and algorithm; true C/y used only by downstream probes.
    perm=np.random.default_rng(915+int(np.sum(t))).permutation(len(t));sh,*_=extract(s,f,se,fe,ct[perm],indices,elig,a);ff['Shuffle12']=combo(*[scale(*sh[q]) for q in ('H','PS','PF')]);no=copy.copy(a);no.agreement=0.;nr,*_=extract(s,f,se,fe,ct,indices,elig,no);ff['NoAgree12']=combo(*[scale(*nr[q]) for q in ('H','PS','PF')])
    for key in ['Guided12','Guided+R','Residual','Independent12','NoAgree12','JIVE12','PCA12',f'PCA{k}','F','S+F','Shuffle12']:ff['C+'+key]=combo(cc,ff[key])
    if not diagnostic:return ff
    return ff,raw,info,truth,{'S_preprocess':sp,'F_preprocess':fp,'C_valid':cv}

def run(up,b,S,F,C,y,groups,outer,names,indices,a):
    n,q,ns=len(y),C.shape[1],len(outer);base=np.full((ns,n),np.nan);cb=np.full((ns,n,q),np.nan);pred={};chem={};alphas={};direct={};directbase={};delta={};stability=[];geometry=[];folds_log=[];support=[];pkeys=None;ckeys=None
    def slot(d,k,shape):
        if k not in d:d[k]=np.full(shape,np.nan)
        return d[k]
    for si,(seed,folds) in enumerate(outer.items()):
        for fi,(t,e) in enumerate(folds):
            assert not set(t)&set(e);ff,raw,info,truth,_=build(up,b,S,F,C,t,e,indices,a,True)
            inn=[(t[i],t[j],build(up,b,S,F,C,t[i],t[j],indices,a)) for i,j in KFold(a.audit_inner_folds,shuffle=True,random_state=seed+137*(fi+1)).split(t)]
            base[si,e]=(y[e]-y[t].mean())**2;ix=np.flatnonzero(b.eligible(C,t,a.min_concept_support));cb[si,e[:,None],ix]=(C[e[:,None],ix]-C[t][:,ix].mean(0))**2
            pkeys=list(ff);ckeys=[k for k in ff if not k.startswith('C')]
            for k in pkeys:
                loss=[sum(np.sum((ridge(f[k][0],y[tt],al).predict(f[k][1])-y[ee])**2) for tt,ee,f in inn) for al in ALPHAS];al=ALPHAS[int(np.argmin(loss))];alphas.setdefault(k,Counter())[str(al)]+=1;slot(pred,k,(ns,n))[si,e]=ridge(ff[k][0],y[t],al).predict(ff[k][1])
            for k in ckeys:
                al=b.probe_alphas(inn,k,C,a.min_concept_support);pp=b.probe_predict(ff,k,C,t,e,ix,al);slot(chem,k,(ns,n,q))[si,e]=(pp-C[e])**2
            # Direct anchors: no second probe. Private targets are conditional on local shared estimate.
            for k in ('H','HS','HF','PS','PF'):
                hkey='H' if k in ('H','HS','HF') else k;ind=indices[hkey]
                if hkey=='H':
                    v=info['shared'];target=(C[e][:,ind]-v['target_mean'])/v['target_sd'];ok=v['eligible']
                else:
                    v=truth[k];target=(C[e][:,ind]-v['target_mean'])/v['target_sd']-v['target_condition'].predict(v['test_shared']);ok=v['eligible']
                # Target-mean baseline (zero for centered standardized shared/conditional residual).
                # Use original units for comparable errors across folds.
                err=(raw[k][1]-target)**2*v['target_sd']**2;bb=target**2*v['target_sd']**2
                err[:,~ok]=np.nan;bb[:,~ok]=np.nan;slot(direct,k,(ns,n,4))[si,e]=err;slot(directbase,k,(ns,n,4))[si,e]=bb
            geometry.append({'shared_CKA':up.cka(raw['HS'][1],raw['HF'][1]),'private_CKA':up.cka(raw['PS'][1],raw['PF'][1]),'shared_anchor_r':corr(raw['HS'][1],raw['HF'][1]),'private_local_shared_CKA':[up.cka(raw['PS'][1],raw['HS'][1]),up.cka(raw['PF'][1],raw['HF'][1])]})
            support.append({'seed':seed,'fold':fi+1,'H':info['shared']['eligible'],'PS':info['private']['PS']['eligible'],'PF':info['private']['PF']['eligible']})
            rng=np.random.default_rng(seed+1009*(fi+1))
            for rep in range(a.anchor_refits):
                tt=np.sort(rng.choice(t,max(21,int(.8*len(t))),replace=False));alt,ar,ai,_,_=build(up,b,S,F,C,tt,e,indices,a,True)
                block={}
                for k in ('H','HS','HF','PS','PF'):
                    hk='H' if k in ('H','HS','HF') else k;aa=info['shared' if hk=='H' else 'private'];ab=ai['shared' if hk=='H' else 'private'];ok=(aa['eligible']&ab['eligible']) if hk=='H' else (aa[hk]['eligible']&ab[hk]['eligible']);r=corr(raw[k][1],ar[k][1]);r[~ok]=np.nan;block[k]={'axis_signed_r':r,'CKA':up.cka(raw[k][1],ar[k][1])}
                stability.append(block)
            folds_log.append({'seed':seed,'fold':fi+1,'train':len(t),'test':len(e),'eligible':len(ix)});print(f'{seed} fold {fi+1}/{a.folds} | chemistry-guided descriptors done',flush=True)
    assert np.isfinite(base).all() and all(np.isfinite(v).all() for v in pred.values());draws=np.random.default_rng(809).multinomial(n,np.full(n,1/n),size=a.bootstrap).astype(float);errs={k:(v-y)**2 for k,v in pred.items()};den=np.sum((y-y.mean())**2)
    prop={k:{'R2':b.mean(1-v.sum(1)/max(den,EPS)),'MAE':b.mean(abs(pred[k]-y)),'skill':b.mean(b.skill(v,base)),'per_seed_R2':1-v.sum(1)/max(den,EPS),'OOF_prediction':pred[k],'selected_alpha':dict(alphas[k])} for k,v in errs.items()}
    k=12+2*a.residual_rank;comparisons=[('Guided12','PCA12'),('Guided12','JIVE12'),('Guided12','Independent12'),('Guided12','NoAgree12'),('Guided12','Shuffle12'),('Guided+R','Guided12'),('Guided+R',f'PCA{k}'),('C+Guided12','C'),('C+Guided12','C+PCA12'),('C+Guided12','C+JIVE12'),('C+Guided+R','C'),('C+Guided+R',f'C+PCA{k}'),('C+Residual','C'),('C+Guided+R','C+Guided12'),('C+F','C')];gains={x+' minus '+z:b.paired(errs[x],errs[z],base,draws) for x,z in comparisons}
    mask=np.isfinite(cb)&np.logical_and.reduce([np.isfinite(v) for v in chem.values()]);cb=np.where(mask,cb,np.nan);chem={k:np.where(mask,v,np.nan) for k,v in chem.items()};scores={};anchset=set(sum((list(v) for v in indices.values()),[]));anchor=[i for i in range(q) if i in anchset];other=[i for i in range(q) if i not in anchset]
    for key,v in chem.items():
        sc=b.skill(v,cb);m=b.mean(sc,0);scores[key]={'concept_skill':m,'macro':b.mean(sc),'median':b.med(m),'anchor_median':b.med(m[anchor]),'nonanchor_median':b.med(m[other]),'per_seed':sc,'support_per_seed':mask.sum(1)}
    cs={}
    for key in ('PS','PF'):
        x='H+'+key;cs[key]={names[j]:b.paired(chem[x][:,:,j],chem['H'][:,:,j],cb[:,:,j],draws) for j in range(q) if np.isfinite(cb[:,:,j]).any()}
    direct_scores={k:{'skill':b.mean(b.skill(v,directbase[k]),0),'per_seed':b.skill(v,directbase[k]),'support_per_seed':np.isfinite(v).sum(1)} for k,v in direct.items()}
    return {'property':prop,'paired_property_gain':gains,'chemical_probes':scores,'conditional_private_gain':cs,'direct_anchor_skill':direct_scores,'geometry':geometry,'stability':stability,'anchor_support':support,'folds':folds_log,'anchor_indices':indices,'anchor_names':ANCHORS,'concept_names':names,'group_ids':groups}

def full_export(up,b,S,F,C,groups,names,indices,a,grid):
    t=np.arange(len(S));ff,raw,info,_,pre=build(up,b,S,F,C,t,t,indices,a,True)
    out={'scope':'Full-data descriptive/deployment fit only; never used for OOF evaluation','groups':groups,'raw_scores':{k:v[0] for k,v in raw.items()},'preprocess':pre,'named_maps':info,'property_feature_scaling':{k:{'mean':raw[k][0].mean(0),'sd':np.where(raw[k][0].std(0)>EPS,raw[k][0].std(0),1.)} for k in ('H','HS','HF','PS','PF','RS','RF')}}
    if grid is not None:
        p=pre['F_preprocess'];mask=np.flatnonzero(p['finite_mask'])[p['variable_mask']];maps={}
        for key,w in [('HF',info['shared']['F_coef']),('PF',info['private']['PF']['effective_coef'])]:
            beta=np.full((len(grid),w.shape[1]),np.nan);beta[mask]=(p['components'].T / p['scale'])@w;maps[key]=beta
        out['spectral_sensitivity']={'grid':grid,'coefficients':maps,'scope':'Linear sensitivity on observed/imputed preprocessing coordinates, not vibrational peaks or OOF attribution'}
    return out

def plot(r,a,path):
    fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();names=r['concept_names'];p=r['property'];c=r['chemical_probes'];d=r['direct_anchor_skill'];g=r['paired_property_gain'];k=12+2*a.residual_rank
    def title(i,s):ax[i].set_title(f'{chr(97+i)}  {s}',loc='left',fontsize=11,fontweight='bold')
    def heat(i,x,rows,cols,s,vmin=-.3,vmax=1.):
        title(i,s);im=ax[i].imshow(np.asarray(x,float),aspect='auto',cmap='RdBu_r',vmin=vmin,vmax=vmax);ax[i].set_yticks(range(len(rows)),rows,fontsize=8);ax[i].set_xticks(range(len(cols)),cols,rotation=65,ha='right',fontsize=7);fig.colorbar(im,ax=ax[i],fraction=.046)
    def bars(i,keys,values,s):
        title(i,s);ax[i].barh(range(len(keys)),values,color=COL[0]);ax[i].set_yticks(range(len(keys)),keys,fontsize=8);ax[i].invert_yaxis();ax[i].axvline(0,color='.5',lw=.7)
    title(0,'Named descriptor blocks');keys=['H','PS','PF','Residual S','Residual F'];ax[0].bar(keys,[4,4,4,a.residual_rank,a.residual_rank],color=[COL[2],COL[0],COL[1],COL[3],COL[3]]);ax[0].tick_params(axis='x',rotation=30);ax[0].set_ylabel('Nominal dimension')
    heat(1,[d[q]['skill'] for q in ('HS','HF','H')],['HS','HF','H'],ANCHORS['H'],'Direct shared anchor skill')
    title(2,'Direct conditional private anchor skill');v=np.r_[d['PS']['skill'],d['PF']['skill']];lab=['PS:'+x for x in ANCHORS['PS']]+['PF:'+x for x in ANCHORS['PF']];ax[2].barh(range(8),v,color=[COL[0]]*4+[COL[1]]*4);ax[2].set_yticks(range(8),lab,fontsize=8);ax[2].invert_yaxis();ax[2].axvline(0,color='.5',lw=.7)
    title(3,'Named-axis refit stability');keys=['H','HS','HF','PS','PF'];vals=[np.nanmean([np.asarray(z[q]['axis_signed_r'],float) for z in r['stability']]) for q in keys];cka=[np.nanmean([z[q]['CKA'] for z in r['stability']]) for q in keys];xx=np.arange(len(keys));ax[3].bar(xx-.18,vals,.36,label='Signed r',color=COL[0]);ax[3].bar(xx+.18,cka,.36,label='CKA',color=COL[2]);ax[3].set_xticks(xx,keys);ax[3].legend(fontsize=8);ax[3].set_ylim(-1,1)
    keys=['S','F','PCA12','JIVE12','Independent12','NoAgree12','Shuffle12','Guided12','Guided+R',f'PCA{k}','Residual'];title(4,'Anchor vs non-anchor decoding');xx=np.arange(len(keys));ax[4].barh(xx-.17,[c[q]['anchor_median'] for q in keys],.34,label='Anchors',color=COL[0]);ax[4].barh(xx+.17,[c[q]['nonanchor_median'] for q in keys],.34,label='Non-anchors',color=COL[2]);ax[4].set_yticks(xx,keys,fontsize=8);ax[4].invert_yaxis();ax[4].legend(fontsize=7);ax[4].axvline(0,color='.5',lw=.7)
    focus=list(dict.fromkeys(sum((list(v) for v in ANCHORS.values()),[])));ix=[names.index(x) for x in focus];keys=['S','F','H','PS','PF','H+PS','H+PF','Guided12','JIVE12','PCA12','Guided+R'];heat(5,[np.asarray(c[q]['concept_skill'])[ix] for q in keys],keys,focus,'Chemical attribution | full block')
    heat(6,[[r['conditional_private_gain'][q].get(x,{}).get('mean',np.nan) for x in focus] for q in ('PS','PF')],['H+PS − H','H+PF − H'],focus,'Conditional chemical gains',-.4,.4)
    title(7,'Cross-modal shared / private geometry');keys=['Shared CKA','Private CKA','PS–HS CKA','PF–HF CKA'];vals=[np.nanmean([v['shared_CKA'] for v in r['geometry']]),np.nanmean([v['private_CKA'] for v in r['geometry']]),*np.nanmean([v['private_local_shared_CKA'] for v in r['geometry']],0)];ax[7].bar(keys,vals,color=COL[:4]);ax[7].tick_params(axis='x',rotation=30);ax[7].set_ylim(0,1)
    keys=['C','S','F','S+F','PCA12','JIVE12','Independent12','NoAgree12','Shuffle12','H','PS','PF','Guided12','Residual','Guided+R',f'PCA{k}'];bars(8,keys,[p[q]['R2'] for q in keys],'CO2 grouped OOF R²')
    keys=['C','C+F','C+S+F','C+PCA12','C+JIVE12','C+Independent12','C+Guided12','C+Residual','C+Guided+R',f'C+PCA{k}'];bars(9,keys,[p[q]['R2'] for q in keys],'Increment beyond explicit chemistry')
    title(10,'Paired property skill gains');keys=list(g)
    for i,q in enumerate(keys):v=g[q];ax[10].plot([v['lo95'],v['hi95']],[i,i],color=COL[1]);ax[10].plot(v['mean'],i,'o',color=COL[1],ms=3)
    ax[10].set_yticks(range(len(keys)),[q.replace(' minus ',' − ') for q in keys],fontsize=6.5);ax[10].invert_yaxis();ax[10].axvline(0,color='.5',lw=.7)
    title(11,'Checks & scope');ax[11].axis('off');ax[11].text(0,1,'\n'.join([f"Groups: {r['coverage']['common_groups']} | 9b: {r['reference_9b']}",f"Outer {len(a.seeds)} × {a.folds}; inner {a.audit_inner_folds}",f"Named ranks H/PS/PF: 4/4/4; residual each {a.residual_rank}",f"Fixed anchor alpha={a.anchor_alpha}; agreement={a.agreement}",'Anchors pre-specified from 9b hypotheses','Private scores modality-local, conditional on local H','No test chemical labels in descriptor extraction','Shuffle and equal-rank controls','Inactive anchors are zero; support logged','Non-anchor concepts not independent of anchors','Fixed OOF group bootstrap; exploratory CIs','Full-data maps / spectra descriptive only']),va='top',fontsize=8.5,linespacing=1.5)
    fig.suptitle('4_latent_9c | Chemistry-guided shared/private descriptor extraction'+(' | SYNTHETIC' if a.self_test else ''),fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;extra=argparse.ArgumentParser(add_help=False);extra.add_argument('--min-concept-support',type=int,default=5);extra.add_argument('--anchor-refits',type=int,default=2);extra.add_argument('--anchor-alpha',type=float,default=1.);extra.add_argument('--agreement',type=float,default=1.);extra.add_argument('--residual-rank',type=int,default=4);extra.add_argument('--audit-inner-folds',type=int,default=3);extra.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');extra.add_argument('--grid-step',type=float,default=5.);e,rest=extra.parse_known_args()
    if '--self-test' in rest:
        p=argparse.ArgumentParser(parents=[extra]);p.add_argument('--self-test',action='store_true');p.add_argument('--output-dir');p.add_argument('--root');p.add_argument('--target',default='CO2');p.add_argument('--device',default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=[40,42]);p.add_argument('--folds',type=int,default=3);p.add_argument('--bootstrap',type=int,default=100);p.add_argument('--threads',type=int,default=2);p.add_argument('--dpi',type=int,default=100);p.add_argument('--ftir-dim',type=int,default=12);p.add_argument('--poly-dim',type=int,default=12);a=p.parse_args();a.audit_inner_folds=2
    else:
        sys.argv=[sys.argv[0],*rest];u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a9a');a=u.parse();vars(a).update(vars(e))
    if min(a.min_concept_support,a.anchor_refits,a.residual_rank)<1 or a.anchor_alpha<=0 or a.agreement<0 or a.audit_inner_folds<2 or a.target!='CO2' or not 1<=a.grid_step<=10:raise ValueError('Invalid parameters')
    root=Path(a.root).resolve() if a.root else here;up=load(root/'4_latent_9a_shared_private_descriptor_extraction.py','up9a9c');bb=load(root/'4_latent_9b_chemical_descriptor_attribution_rank_audit.py','up9b9c');out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_9c_self_test_outputs' if a.self_test else '4_latent_9c_outputs');out.mkdir(parents=True,exist_ok=True);source={};hashes={};ref='not checked';refchecks={};grid=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(324);n=72;h,ps,pf=[rng.normal(size=(n,4)) for _ in range(3)];S=np.column_stack((h,ps))@rng.normal(size=(8,16))+.08*rng.normal(size=(n,16));F=np.column_stack((h,pf))@rng.normal(size=(8,20))+.08*rng.normal(size=(n,20));names=list(dict.fromkeys(sum((list(v) for v in ANCHORS.values()),[])))+['unseen_mix','rare_singleton'];C=np.column_stack([h[:,0],h[:,1],h[:,2],h[:,3],ps[:,0],ps[:,1],ps[:,2],ps[:,3],pf[:,0],pf[:,1],h[:,1]+ps[:,2]+pf[:,2],np.eye(n)[:,0]]);assert C.shape[1]==len(names);y=h[:,0]+ps[:,0]+pf[:,0]+.2*rng.normal(size=n);groups=np.arange(n);ids=groups.copy();cov={'common_groups':len(groups),'common_items':len(ids),'common_item_ids':ids.tolist()};outer={s:list(KFold(a.folds,shuffle=True,random_state=s).split(groups)) for s in a.seeds};source={'synthetic':True};grid=np.linspace(600,3600,F.shape[1])
        else:
            d8=load(root/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d9a');b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b9a');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a9a');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc
            ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rows=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rows];items=d.items[rows];raw=[d.raw[i] for i in rows];names=list(p.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.linspace(600,3600,int(round(3000/a.grid_step))+1);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);F=d8.group_items(M if a.spectral_view=='raw' else N,items,rg,groups)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rows],seed,a.folds):
                    H.update(np.asarray(rows[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=root/'4_latent_9b_outputs/4_latent_9b_chemical_descriptor_attribution_rank_audit.json';rp=rp if rp.is_file() else root/rp.name
            if rp.is_file():
                prev=json.loads(rp.read_text(encoding='utf-8'));ref='matched' if prev.get('partition_hashes')==hashes and prev.get('coverage',{}).get('common_item_ids')==ids.tolist() else 'MISMATCH';refchecks={k:prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')};refchecks['label_hash']=prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256');refchecks['preprocess_match']=all(prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim'));refchecks['concept_names_match']=prev.get('concept_names')==names
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted common groups')
        y=np.asarray(y,float).reshape(-1);C=np.asarray(C,float);assert len(names)==C.shape[1] and len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all()
        indices={k:np.array([names.index(x) for x in v]) for k,v in ANCHORS.items()}
        for foldlist in outer.values():
            for t,e in foldlist:
                nt=len(t)-int(np.ceil(len(t)/a.audit_inner_folds))
                if nt<=12+2*a.residual_rank or min(a.poly_dim,a.ftir_dim,nt-1)<max(8,a.residual_rank):raise ValueError('Insufficient inner training support for requested ranks')
        if ref=='MISMATCH' or any(v is False for v in refchecks.values()):raise ValueError(f'9b reference mismatch: {ref}, {refchecks}')
        r=run(up,bb,S,F,C,y,groups,outer,names,indices,a);r['full_data_descriptors']=full_export(up,bb,S,F,C,groups,names,indices,a,grid)
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,partition_hashes=hashes,reference_9b=ref,reference_checks=refchecks,protocol={'shared':'Fixed named chemical anchors; paired coupled Ridge with agreement penalty. H is paired consensus; HS/HF independently inferred.','private':'Residualize both local view and named chemical targets against own shared scores, then Ridge. Private means conditional, not mathematically unique chemistry.','residual':'PCA of each local view after decoding local H and P. Unexplained by the chosen maps, not proven independent of all chemistry.','controls':'9a JIVE12, equal-rank PCA, independent private targets without conditioning, no-agreement ablation, train-label permuted extraction. All fixed ranks; no test-set method selection.','evaluation':'Nested grouped Ridge for property and chemical probes; direct anchor scores in original units with train-standardized maps; private direct target residual computed using held-out chemistry for evaluation only. All groups isolated. Nonanchor chemistry may correlate with supervised anchors.','limits':'Anchors chosen from previous exploratory analyses of same cohort; not independent confirmation. Fixed OOF bootstrap CIs unadjusted and do not reflect refitting uncertainty. No sample-level properties, no causal or unique chemical interpretation.'})
        if a.self_test:
            assert np.isfinite(r['property']['Guided12']['R2']);assert r['full_data_descriptors']['spectral_sensitivity']['coefficients']['PF'].shape==(F.shape[1],4)
            t,e=next(iter(outer.values()))[0];s,se,_=up.pca_fit(S[t],S[e],a.poly_dim);f,fe,_=up.pca_fit(F[t],F[e],a.ftir_dim);eligible=bb.eligible(C,t,a.min_concept_support)
            x,_,_=extract(s,f,se,fe,C[t],indices,eligible,a);z,_,_=extract(s,f,se,fe[::-1],C[t],indices,eligible,a);w,_,_=extract(s,f,se[::-1],fe,C[t],indices,eligible,a)
            assert np.allclose(x['PS'][1],z['PS'][1]) and np.allclose(x['HS'][1],z['HS'][1]);assert np.allclose(x['PF'][1],w['PF'][1]) and np.allclose(x['HF'][1],w['HF'][1]);assert not eligible[-1]
            r['synthetic_checks']={'modality_local_private_and_shared':True,'rare_singleton_excluded':True,'spectral_backprojection_shape':True}
    js=out/(STAGE+'.json');png=out/(STAGE+'.png');tmp=js.with_suffix('.json.tmp');tmp.write_text(json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');tmp.replace(js);print(f'[saved results] {js}',flush=True);plot(r,a,png);print(f'[done] {png}',flush=True)
if __name__=='__main__':main()
