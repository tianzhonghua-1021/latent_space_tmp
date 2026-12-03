#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19f: focused kernel refinement. One log10 CO2 label per Item.
Train-fold preprocessing, inner-only selection, same 14f manifest.
Requires original 19a, 19b, 19c, 19d scripts and repaired 17e cache.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import importlib.util,sys
NAME='4_latent_19f_focused_kernel_refinement'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
W=[0,.01,.025,.05,.075,.1,.15,.3]
WW=[.025,.05,.1,.15]
SPEC={'Dual':(4,2),'8x2':(8,2),'8x4':(8,4),'16x2':(16,2),'16x4':(16,4),'4x4':(4,4)}
RATIOS=[0,.25,.5,.75,1]
SUB=['N3G','N3T','N5G','N5T']
PROFILES={'equal':(.25,.25,.25,.25),'geometry':(.5,0,.5,0),'topology':(0,.5,0,.5),'N5-heavy':(.1,.15,.3,.45),'N3-heavy':(.3,.45,.1,.15),'G-heavy':(.4,.1,.4,.1),'T-heavy':(.1,.4,.1,.4)}
def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--residual-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true')
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19c','reference-19e-json','checkpoint','embedding-npz','polymer-embeddings','out-dir'):p.add_argument('--'+k)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.residual_folds=2;a.bootstrap=100;a.dpi=a.dpi
    if min(a.outer_folds,a.inner_folds,a.residual_folds)<2 or min(a.threads,a.bootstrap,a.dpi)<1 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid CV settings')
    return a

def imp(p,name):
    p=Path(p).resolve();s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m,p

AL=[5,10,15,20,30,50,100]
CW=[.025,.05,.075,.1]
BETAS=[0,.25,.5,.75,1]
GAMMAS=[.25,.5,1,2,4]
KINDS={'L':0.,'M':.5,'R':1.}
ANCHOR='Linear/8x4/0.05/30'
MIXANCHOR='ChainMix/0.5/1/100'

def mixed(b,A,B,L,beta,gamma):
    if beta==0 or not A.shape[1]:return L
    aa=(A*A).sum(1);bb=(B*B).sum(1);D=np.maximum(aa[:,None]+aa[None,:]-2*A@A.T,0);E=np.maximum(bb[:,None]+aa[None,:]-2*B@A.T,0)
    v=D[np.triu_indices(len(A),1)];v=v[v>1e-12]
    if not len(v):return L
    K=np.exp(-gamma/np.median(v)*D);J=np.exp(-gamma/np.median(v)*E);c=K.mean(0);mu=c.mean();K=K-K.mean(1)[:,None]-c[None,:]+mu;J=J-J.mean(1)[:,None]-c[None,:]+mu
    if np.trace(K)<=1e-12:return L
    return b.plus(b.scale(L,1-beta),b.scale((K,J),beta*np.trace(L[0])/np.trace(K)))

def evaluate(m,b,c,d,X,tr,te,a):
    F,H,FM,FN,ix=m.prep(X['FTIR'],tr,te);g=d['grid'][ix];j=(g>=1120)&(g<=1200);k=(g>=3200)&(g<=3400)
    if not j.any() or not k.any():raise ValueError('Missing spectral windows')
    q0=b.gram(np.c_[F[:,~(j|k)],FM],np.c_[H[:,~(j|k)],FN]);q1=b.gram(F[:,j],H[:,j]);q2=b.gram(F[:,k],H[:,k]);K={s:b.plus(q0,b.scale(q1,u),b.scale(q2,v)) for s,(u,v) in SPEC.items()}
    A,Z,M,N,ix=m.prep(X['Chain'],tr,te);gs=m.groups();z=np.isin(ix,np.r_[gs['N3'],gs['N5']]);A,Z=A[:,z],Z[:,z];L=b.gram(A,Z);mask=b.gram(M,N);C={};FK={};y=d['y'][tr];P={};B={};M={};families={}
    def ck(beta,gamma):
        key=(beta,gamma)
        if key not in C:C[key]=b.plus(mixed(b,A,Z,L,beta,gamma),mask)
        return C[key]
    old=b.plus(c.mixed(A,Z,L),mask)
    if not all(np.allclose(x,v,atol=1e-8,rtol=1e-10) for x,v in zip(old,ck(.5,1))):raise ValueError('19e mixed kernel mismatch')
    def fk(s,beta,gamma):
        if not beta:return K[s]
        key=(s,beta,gamma)
        if key not in FK:
            u,v=SPEC[s];w=np.ones(F.shape[1]);w[j]=np.sqrt(u);w[k]=np.sqrt(v);G=b.gram(F*w,H*w);FK[key]=b.plus(mixed(b,F*w,H*w,G,beta,gamma),b.gram(FM,FN))
        return FK[key]
    def add(prefix,fam,s,w,bf,bc,gf,gc,alphas):
        f=fk(s,bf,gf);h=ck(bc,gc);fac=np.trace(f[0])/max(np.trace(h[0]),1e-12);q=b.plus(f,b.scale(h,w*fac));qm=b.plus(f,b.scale(mask,w*fac))
        pp=b.dual(*q,y,alphas);bb=b.dual(*f,y,alphas);mm=b.dual(*qm,y,alphas)
        for al in alphas:
            key=f'{prefix}/{al:g}'
            if key in P:raise ValueError('Duplicate '+key)
            P[key]=pp[al];B[key]=bb[al];M[key]=mm[al];families[key]=fam
    add('FTIR/Dual','FTIR','Dual',0,0,0,1,1,[100]);add('FTIR/8x4','FTIR','8x4',0,0,0,1,1,AL)
    for w in CW:add(f'Linear/8x4/{w:g}','Linear','8x4',w,0,0,1,1,AL)
    for s in ['Dual','8x2','16x4']:
        for w in [.05,.1]:add(f'Linear/{s}/{w:g}','Linear',s,w,0,0,1,1,[10,20,30,50])
    for be in BETAS:
        for ga in ([1] if be==0 else GAMMAS):add(f'ChainMix/{be:g}/{ga:g}','ChainMix','8x4',.1,0,be,1,ga,[100])
    for w in [.05,.075,.1]:
        for be in [.25,.5,.75]:
            for ga in [.5,1,2]:add(f'Joint/{be:g}/{ga:g}/{w:g}','Joint','8x4',w,0,be,1,ga,[10,30,50,100])
    for f,bf in KINDS.items():
        for h,bc in KINDS.items():
            for w in [.05,.1]:add(f'Independent/{f}{h}/{w:g}','Independent','8x4',w,bf,bc,1,1,[10,30,100])
    for s in ['Dual','8x2','8x4']:
        for w in [.05,.1]:add(f'LegacyMixed/{s}/{w:g}','LegacyMixed',s,w,0,.5,1,1,[100])
    return P,B,M,families

def run(m,b,c,folds,d,X,a):
    ids=np.asarray(d['ids'],str);y=d['y'];n=len(y);P={};B={};M={};rec=[];mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']} if d.get('manifest') else None
    def save(dst,key,si,te,v):
        z=dst.setdefault(key,np.full((len(a.seeds),n),np.nan))
        if np.isfinite(z[si,te]).any() or not np.isfinite(v).all():raise ValueError('Invalid OOF '+key)
        z[si,te]=v
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for f,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            tr=np.asarray(tr,int);te=np.asarray(te,int);b.checksplit(tr,te,np.arange(n));seen[te]+=1
            if mf is not None and mf.get((seed,f))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            print(f'[19f] seed={seed} fold={f+1}/{a.outer_folds}',flush=True);ins=seed*101+17*f+71;pos={int(g):i for i,g in enumerate(tr)};inner={}
            for it,iv in folds(d,ins,a.inner_folds,tr):
                b.checksplit(it,iv,tr);q,_,_,_=evaluate(m,b,c,d,X,it,iv,a);jj=[pos[int(g)] for g in iv]
                for k,p in q.items():
                    z=inner.setdefault(k,np.full(len(tr),np.nan))
                    if np.isfinite(z[jj]).any():raise ValueError('Duplicate inner OOF')
                    z[jj]=p
            if not all(np.isfinite(z).all() for z in inner.values()):raise ValueError('Incomplete inner OOF')
            q,bp,mp,fam=evaluate(m,b,c,d,X,tr,te,a)
            if set(q)!=set(inner):raise ValueError('Candidate mismatch')
            loss={k:float(np.mean((p-y[tr])**2)) for k,p in inner.items()};r={'seed':seed,'fold':f,'test_items':ids[te].tolist(),'train_items':ids[tr].tolist(),'chosen':{}}
            def select(label,keys):
                k=min(keys,key=loss.get);save(P,label,si,te,q[k]);r['chosen'][label]={'arm':k,'inner_MSE':loss[k]};save(B,label,si,te,bp.get(k,q[k]));save(M,label,si,te,mp.get(k,q[k]));return k
            for k in q:save(P,k,si,te,q[k])
            for k in [ANCHOR,MIXANCHOR]:save(B,k,si,te,bp[k]);save(M,k,si,te,mp[k])
            names=['FTIR','Linear','ChainMix','Joint','Independent','LegacyMixed']
            for name in names:select('Nested/'+name,[k for k in q if fam[k]==name])
            select('Nested/Focused',[k for k in q if fam[k] in ['Linear','ChainMix','Joint','Independent']])
            select('Nested/Compact',[k for k in q if fam[k] in ['Linear','Joint','Independent'] and k.endswith(('/30','/50','/100')) and (k.startswith('Linear/8x4/') or fam[k]!='Linear')])
            for label,ks in [('LegacyPair',[ANCHOR,MIXANCHOR]),('Linear+Joint',[r['chosen']['Nested/'+v]['arm'] for v in ['Linear','Joint']]),('MixedCommittee',[r['chosen']['Nested/'+v]['arm'] for v in ['ChainMix','Joint','Independent']]),('Anchored',[ANCHOR,MIXANCHOR]+[r['chosen']['Nested/'+v]['arm'] for v in ['Joint','Independent']])]:
                save(P,'Mean/'+label,si,te,np.mean([q[k] for k in ks],axis=0));save(B,'Mean/'+label,si,te,np.mean([bp[k] for k in ks],axis=0));save(M,'Mean/'+label,si,te,np.mean([mp[k] for k in ks],axis=0));r['chosen']['Mean/'+label]={'components':ks}
            rec.append(r)
        if not np.all(seen==1):raise ValueError('Incomplete outer coverage')
    if not all(np.isfinite(v).all() for z in [P,B,M] for v in z.values()):raise ValueError('Incomplete OOF')
    return P,B,M,rec

def references(m,d,a,root,P,rec,src,paths):
    if a.self_test:return {'status':'synthetic; no historical data comparison'}
    p=Path(a.reference_19e_json or root/'4_latent_19e_outputs'/'4_latent_19e_focused_multiple_kernel_optimization.json');j=json.loads(p.read_text(encoding='utf-8-sig'))
    if j['experiment']!='4_latent_19e_focused_multiple_kernel_optimization' or j['target']!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19e cohort mismatch')
    for k in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
        if j['source'][k]!=d['source'][k]:raise ValueError('19e source mismatch '+k)
    for k in ['seeds','outer_folds','inner_folds','preprocess']:
        if j['parameters'][k]!=getattr(a,k):raise ValueError('19e protocol mismatch '+k)
    if j['reference_18c_17e']['sha256']!=src['sha256']:raise ValueError('17e source mismatch')
    for tag,pth in paths.items():
        if j['reference_scripts'][tag]['sha256']!=m.sha(pth):raise ValueError(tag+' helper changed')
    old={(r['seed'],r['fold']):r for r in j['outer_folds']}
    for r in rec:
        if sorted(old[r['seed'],r['fold']]['test_items'])!=sorted(r['test_items']):raise ValueError('19e fold mismatch')
    errors={}
    for k,oldk in [('FTIR/Dual/100','FTIR/Dual'),(ANCHOR,'Alpha/8x4/0.05/30'),(MIXANCHOR,'Mixed/8x4/0.1'),('Nested/LegacyMixed','Nested/Mixed')]:
        diff=float(np.max(abs(P[k]-np.asarray(j['OOF_predictions'][oldk]))));errors[k]=diff
        if diff>1e-6:raise ValueError(f'19e reproduction mismatch {k}: {diff}')
    return {'status':'Four historical OOF arms independently reproduced','path':str(p),'sha256':m.sha(p),'max_abs_difference':errors}

def summarize(y,P,B,M,a,ids):
    den=np.var(y);idx=np.random.default_rng(1905).integers(0,len(y),size=(a.bootstrap,len(y)));dv=np.var(y[idx],axis=1);S={};D={};keep=np.asarray(ids,str)!='193'
    for k,p in P.items():
        E=(p-y)**2;r=1-E.mean(1)/den;S[k]={'mean_R2':float(r.mean()),'seed_R2':r,'RMSE':float(np.sqrt(E.mean())),'MAE':float(np.abs(p-y).mean()),'R2_excluding_193_metric_only':float(1-E[:,keep].mean()/np.var(y[keep]))}
        refs={'19e linear':P[ANCHOR],'19e mixed':P[MIXANCHOR],'19e nested mixed':P['Nested/LegacyMixed']}
        if k in B:refs.update({'matched FTIR':B[k],'matched mask':M[k]})
        for name,q in refs.items():
            e=(q-y)**2-E;v=e.mean(0);bt=v[idx].mean(1)/np.where(dv>1e-12,dv,np.nan);D[k+' vs '+name]={'delta_R2':float(v.mean()/den),'CI95':np.nanpercentile(bt,[2.5,97.5]),'positive_seeds':int((e.mean(1)>0).sum()),'improved_items':int((v>0).sum()),'reference_R2':float(1-np.mean((q-y)**2)/den)}
    return S,D

def plot(d,S,D,a,path):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(12.6,11.5),layout='constrained');ax=axs.ravel();R=lambda k:S[k]['mean_R2'];ref=R(ANCHOR)
    def lines(aa,xx,series,title,xlabel):
        for i,(label,ks) in enumerate(series):aa.plot(xx,[R(k) for k in ks],'-o',ms=3,lw=1.3,label=label,color=COL[i%len(COL)])
        aa.set(title=title,xlabel=xlabel,ylabel='Mean OOF R²');aa.axhline(ref,c=COL[3],ls=':',lw=.9);aa.legend(loc='best')
    def bar(aa,ks,ls,title,color):
        yy=np.arange(len(ks));aa.barh(yy,[R(k) for k in ks],color=color);aa.set(yticks=yy,yticklabels=ls,title=title,xlabel='Mean OOF R²');aa.invert_yaxis();aa.axvline(ref,c=COL[3],ls=':',lw=.9)
    def heat(aa,z,x,y,title,xlabel,ylabel):
        z=np.asarray(z);im=aa.imshow(z,aspect='auto',cmap='viridis');aa.set(xticks=range(len(x)),xticklabels=x,yticks=range(len(y)),yticklabels=y,title=title,xlabel=xlabel,ylabel=ylabel);fig.colorbar(im,ax=aa,shrink=.65,label='R²')
        for i,j in np.ndindex(z.shape):aa.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if z[i,j]<(z.min()+z.max())/2 else 'black')
    lines(ax[0],AL,[(f'w={w:g}',[f'Linear/8x4/{w:g}/{al:g}' for al in AL]) for w in CW],'a | Linear regularization','Ridge alpha');ax[0].set_xscale('log');ax[0].set_xticks(AL,labels=AL)
    heat(ax[1],[[R(f'ChainMix/{be:g}/{ga if be else 1:g}/100') for ga in GAMMAS] for be in BETAS],GAMMAS,BETAS,'b | Chain RBF sensitivity','Gamma multiplier','RBF fraction')
    lines(ax[2],[10,30,50,100],[(f'beta={be:g}',[f'Joint/{be:g}/1/0.1/{al:g}' for al in [10,30,50,100]]) for be in [.25,.5,.75]],'c | Joint alpha and RBF','Ridge alpha')
    heat(ax[3],[[R(f'Independent/{f}{h}/0.05/30') for h in KINDS] for f in KINDS],list(KINDS),list(KINDS),'d | Independent kernels (alpha=30)','Chain kernel','FTIR kernel')
    keys=[f'Linear/{s}/0.05/30' for s in ['Dual','8x2','8x4','16x4']];bar(ax[4],keys,['4x2','8x2','8x4','16x4'],'e | Spectral weighting',COL[0])
    keys=['Nested/'+k for k in ['FTIR','Linear','ChainMix','Joint','Independent','LegacyMixed','Compact','Focused']];bar(ax[5],keys,[k.split('/')[1] for k in keys],'f | Nested family comparison',COL[1])
    keys=[ANCHOR,MIXANCHOR,'Mean/LegacyPair','Mean/Linear+Joint','Mean/MixedCommittee','Mean/Anchored'];bar(ax[6],keys,['19e Linear','19e Mixed','Legacy pair','Linear + Joint','Mixed committee','Anchored'],'g | Compact consensus',COL[3])
    def delta(aa,ks,labels,reference,title):
        rr=[D[k+' vs '+reference] for k in ks];v=np.array([r['delta_R2'] for r in rr]);ci=np.array([r['CI95'] for r in rr]);yy=np.arange(len(v));aa.barh(yy,v,color=np.where(v>=0,COL[1],COL[2]));aa.hlines(yy,ci[:,0],ci[:,1],color='#263b49',lw=.9);aa.plot(ci[:,0],yy,'|',c='#263b49');aa.plot(ci[:,1],yy,'|',c='#263b49');aa.axvline(0,c='#777',lw=.8);aa.set(yticks=yy,yticklabels=labels,title=title,xlabel='ΔR² (paired 95% CI)');aa.invert_yaxis()
    ks=['Nested/Linear','Nested/Joint','Nested/Independent','Nested/Compact','Nested/Focused','Mean/Anchored'];labels=['Linear','Joint','Independent','Compact','Focused','Anchored'];delta(ax[7],ks,labels,'matched mask','h | Numeric gain beyond mask');delta(ax[8],ks,labels,'19e mixed','i | Gain vs 19e Mixed')
    for aa in ax:aa.set_box_aspect(1);aa.grid(alpha=.13,axis='y');aa.set_axisbelow(True)
    fig.suptitle('4_latent_19f | Focused kernel refinement'+(' [SYNTHETIC]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · {len(a.seeds)} × {a.outer_folds} outer folds · {a.inner_folds} inner folds',fontsize=14,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;t=time.time();m,mp=imp(a.reference_19a or root/'4_latent_19a_property_learnability_audit.py','stage19f_19a');b,bp=imp(a.reference_19b or root/'4_latent_19b_full_spectrum_conditional_learnability.py','stage19f_19b');c,cp=imp(a.reference_19c or root/'4_latent_19c_performance_first_optimization.py','stage19f_19c')
    with threadpool_limits(limits=a.threads):
        folds,d,src=m.load(a,root);X=m.blocks(d)
        if not a.self_test and (len(d['ids'])!=129 or len(d['X'])!=854 or {k:v.shape[1] for k,v in X.items()}!={'FTIR':714,'RDKit':10,'Polymer':128,'Chain':291}):raise ValueError('Unexpected cohort/dimensions')
        P,B,M,rec=run(m,b,c,folds,d,X,a);audit=references(m,d,a,root,P,rec,src,{'19a':mp,'19b':bp,'19c':cp});S,D=summarize(d['y'],P,B,M,a,d['ids'])
    rank=sorted(S,key=lambda k:S[k]['mean_R2'],reverse=True);report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'reference_scripts':{k:{'path':str(p),'sha256':m.sha(p)} for k,p in [('19a',mp),('19b',bp),('19c',cp)]},'reference_19e_audit':audit,'coverage':d['coverage'],'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_spectra':len(d['X'])},'raw_dims':{k:v.shape[1] for k,v in X.items()},'spectral_weights':SPEC,'chain_weights':CW,'alphas':AL,'rbf_fractions':BETAS,'rbf_gamma_multipliers':GAMMAS,'independent_kernels':KINDS,'summary':S,'paired_contrasts':D,'outer_folds':rec,'OOF_predictions':P,'matched_FTIR_OOF':B,'matched_mask_OOF':M,'exploratory_ranked_arms':rank,'elapsed_seconds':time.time()-t,'caveats':['Repeated historical manifest; rankings exploratory, not independent validation.','Train-only standardization, RBF bandwidth, centering and trace matching. Historical full Chain mask retained.','Matched controls saved for nested arms, committees and fixed anchors.','Bootstrap resamples Items, no retraining or multiplicity correction. Item193 exclusion metric-only.','No new descriptors or raw spectral distribution kernels. Gamma is relative to train-fold median squared distance.']}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19f_synthetic_outputs' if a.self_test else '4_latent_19f_outputs');out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';js=out/f'{NAME}.json';plot(d,S,D,a,png);data=json.dumps(m.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined PNG + JSON exceeds 10 MB')
    js.write_bytes(data)
    for k in rank[:15]:print(f'  {k}: R2={S[k]["mean_R2"]:.6f}',flush=True)
    print(f'[19f] saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19f] SELF-TEST PASSED (synthetic only)',flush=True)
if __name__=='__main__':main()
