#!/usr/bin/env python
"""6c | Bath CO2 cohort: independently learned structure-to-FTIR translator and chemical grounding.
One PNG + one JSON. Requires 4b, 5a and 6a scripts; 6b JSON checked if available.
No CO2 fitting. All learned mappings/coordinates train-fold-local. --self-test uses mock data.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_6c_cross_modal_spectral_grounding'
STEM='4_latent_6c_co2_cross_modal_spectral_grounding'
EPS=1e-10
COL=['#228577','#406D9B','#BE8844','#8D73AD','#B75C61','#637580','#a3a8ad']
# Broad, a priori illustrative assignments, not measured peak identifications.
# HBD and rotatable fraction deliberately have NO specific band (composite/nonlocal concepts).
ANCHORS={
 'carbonyl':('Carbonyl',[(1650,1800)],'primary'),
 'ester':('Ester',[(1735,1750),(1050,1300)],'primary'),
 'amide':('Amide',[(1600,1700),(1510,1580)],'primary / sparse'),
 'aliphatic_CH2':('CH2',[(2850,2865),(2915,2940),(1450,1475)],'secondary'),
 'aromatic_atom_frac':('Aromatic',[(1450,1600)],'secondary'),
 'aliphatic_CH3':('CH3',[(2860,2885),(2950,2980),(1365,1390)],'secondary'),
 'hbd_per_heavy':('HBD',[],'modality-selective / no specific window'),
 'ether':('Ether',[(1000,1300)],'weak semantic / overlapping window'),
 'backbone_rotatable_frac':('Rotatable',[],'nonlocal / no specific window'),
}
MODELS=['Mean','S','C','SC','C+Sres','ShuffleS','C+ShuffleRes','PCA oracle']
SHORT={'Mean':'Mean','S':'Polymer','C':'RDKit','SC':'S + C','C+Sres':'C + S res.','ShuffleS':'Shuffle S','C+ShuffleRes':'C + shuf. res.','PCA oracle':'PCA oracle'}

def load(path,name):
    if not path.exists():raise FileNotFoundError(f'Required upstream script: {path}')
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','checkpoint','audit-json','output-dir','reference-json'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--dims',nargs='+',type=int,default=[4,8,12])
    for k,v in {'folds':5,'inner-folds':4,'threads':4,'batch-size':64,'poly-dim':32,'ftir-dim':24,'min-positive':5,'dpi':600,'random-controls':3,'permutations':100,'bootstrap':2000,'curve-points':1000,'min-heldout-positive':2}.items():p.add_argument('--'+k,type=int,default=v)
    for k,v in {'probe-alpha':10.,'residual-alpha':10.,'translator-alpha':10.,'min-partial-ratio':.01}.items():p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--self-test',action='store_true');a=p.parse_args()
    a.skip_historical=True;a.skip_krr=False;a.iterations=400;a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge';a.strengths=[0.,.1,.25,.5,.75,1.];a.alphas=[.1,1,10];a.gammas=[.25,1,4];a.fg_weights=[.1,.25,.5];a.beta=.75;a.cca_dim=4;a.cca_reg=.25;a.control_alpha=10.;a.betas=[.25,.5,.75];a.f_weights=[.1,.25,.5];a.stability_repeats=4
    if a.folds<2 or min(a.threads,a.batch_size,a.poly_dim,a.ftir_dim,a.min_positive,a.dpi,a.random_controls,a.permutations,a.bootstrap,a.curve_points,a.min_heldout_positive)<1 or min(a.probe_alpha,a.translator_alpha,a.residual_alpha)<=0 or not 0<a.min_partial_ratio<1 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid parameters')
    return a

def fit(x,y,alpha):
    if x.shape[1]==0:return None
    return Ridge(alpha=alpha).fit(x,y)

def predict(model,x,mean):
    return model.predict(x) if model is not None else np.broadcast_to(mean,(len(x),*np.shape(mean))).copy()

def residualize(x,z,yt,ye,alpha):
    m=fit(x,yt,alpha);mu=yt.mean(0);return yt-predict(m,x,mu),ye-predict(m,z,mu),m

def slope(x,y):
    x=x-x.mean();y=y-y.mean(0);den=x@x
    return x@y/den if den>EPS else np.full(y.shape[1],np.nan)

def ratio(v,base):
    return float(1-v/base) if base>EPS else np.nan

def weights(grid):
    # Trapezoid quadrature on ascending physical wavenumber grid.
    z=np.diff(grid);return np.r_[z[0]/2,(z[:-1]+z[1:])/2,z[-1]/2]

def int2(x,w):return np.sum(np.asarray(x)**2*w,axis=-1)/w.sum()

def cos(x,y,w,absolute=False):
    if absolute:x,y=np.abs(x),np.abs(y)
    den=np.sqrt(np.sum(w*x*x)*np.sum(w*y*y));return float(np.sum(w*x*y)/den) if den>EPS else np.nan

def normcurve(x,w):
    n=np.sqrt(int2(x,w));return x/n if n>EPS and np.isfinite(n) else np.full_like(x,np.nan)

def band_mask(g,windows):
    # Fractional overlap of grid-centered quadrature cells with a union of bands.
    edges=np.r_[g[0],(g[:-1]+g[1:])/2,g[-1]];width=np.diff(edges);v=np.zeros(len(g));merged=[]
    for lo,hi in sorted(windows):
        if merged and lo<=merged[-1][1]:merged[-1][1]=max(hi,merged[-1][1])
        else:merged.append([lo,hi])
    for lo,hi in merged:v+=np.maximum(0,np.minimum(edges[1:],hi)-np.maximum(edges[:-1],lo))
    return np.clip(v/width,0,1)

def enrichment(x,w,mask):
    energy=np.sum(w*x*x);f=np.sum(w*mask)/w.sum()
    return float(np.sum(w*mask*x*x)/energy/f) if energy>EPS and f>EPS else np.nan

def band_eval(g,w,windows,curves,rng,nperm):
    if not windows:return {'status':'no specific chemical band'}
    mask=band_mask(g,windows);width=float(np.sum(w*mask));nominal=sum(hi-lo for lo,hi in windows)
    if width<=EPS:return {'status':'outside measured grid','coverage_fraction':0.}
    # Clip to measured support; preserve window count, widths and relative separations.
    clipped=[(max(lo,g[0]),min(hi,g[-1])) for lo,hi in windows if max(lo,g[0])<min(hi,g[-1])]
    lo=min(v[0] for v in clipped);hi=max(v[1] for v in clipped)
    shifts=rng.uniform(g[0]-lo,g[-1]-hi,size=nperm) if g[-1]-g[0]>hi-lo+EPS else np.zeros(nperm)
    masks=np.array([band_mask(g,[(x+s,y+s) for x,y in clipped]) for s in shifts]);frac=masks@w/w.sum()
    res={'status':'ok','coverage_fraction':width/nominal,'band_width_cm-1':width,'band_fraction_of_domain':width/w.sum(),'random_window_shifts':nperm,'paths':{}}
    for key,v in curves.items():
        ev=enrichment(v,w,mask);energy=np.sum(w*v*v)
        null=(masks@(w*v*v))/(energy*frac) if energy>EPS and np.all(frac>EPS) else np.full(nperm,np.nan)
        finite=null[np.isfinite(null)];res['paths'][key]={'enrichment':ev,'energy_fraction':ev*width/w.sum(),'shift_null_mean':float(finite.mean()) if len(finite) else np.nan,'shift_null95':float(np.quantile(finite,.95)) if len(finite) else np.nan,'shift_percentile_tail':float((1+np.sum(finite>=ev))/(1+len(finite))) if len(finite) and np.isfinite(ev) else np.nan}
    return res

def pca_contract(h,b,d,a,tr,te,f,xt,xe):
    grid=np.asarray(b.grid(d.raw,tr),float);order=np.argsort(grid);g=grid[order]
    if len(g)<3 or not np.all(np.diff(g)>0):raise ValueError('FTIR grid must be finite and unique')
    pc=b.pca(xt,a.ftir_dim);xp=pc.transform(xt);ep=pc.transform(xe);F=h.standard(f['v']);q=h.standard((xp,ep));sign=np.where(np.sum(q[0]*F[0],axis=0)<0,-1.,1.)
    for k in range(2):np.testing.assert_allclose(q[k]*sign,F[k],rtol=1e-5,atol=1e-7)
    sd=np.where(xp.std(0)>EPS,xp.std(0),1.);mu=xp.mean(0)
    # Invert the affine score transform through actual inverse_transform, so whitening if any is respected.
    zero=pc.inverse_transform(mu[None,:])[0];basis=pc.inverse_transform(mu[None,:]+np.diag(sign*sd))-zero
    for score,actual in [(F[0],xp),(F[1],ep)]:np.testing.assert_allclose(score@basis+zero,pc.inverse_transform(actual),atol=1e-7,rtol=1e-5)
    # Sensitivity of standard F scores to raw processed spectrum via transform Jacobian;
    # do not assume PCA unwhitened. sklearn PCA exposes components, but get correct transform scaling explicitly.
    z=pc.transform(pc.mean_[None,:])[0];jac=pc.transform(pc.mean_[None,:]+pc.components_)-z
    # rows of components are orthonormal; construct derivative in raw coordinates.
    deriv=pc.components_.T@jac@np.diag(sign/sd)
    np.testing.assert_allclose((xt-pc.mean_)@deriv+((z-mu)*sign/sd),F[0],rtol=1e-5,atol=1e-7)
    return g,order,zero[order],basis[:,order],deriv[order],F

def aggregate_groups(h,v,g):return h.centroids(np.asarray(v,float),g)

def anchor_analysis(h,a,n,j,ix,st,se,ft,fe,ct,ce,rt,re,raw_c_t,raw_c_e,translator,shuffled_models,grid,w,basis,deriv,direct_coef,rng,smart):
    """All slopes learned with train groups except the explicitly held-out contrast.
    For conditional paths use train nuisance fits on all other eligible descriptors;
    test contrast is descriptive, centered residual slope, not a causal effect.
    """
    label,windows,role=ANCHORS[n];res={'name':n,'role':role,'windows_cm-1':windows,'train_positive_groups':int((raw_c_t[:,j]>EPS).sum()),'train_nonpositive_groups':int((raw_c_t[:,j]<=EPS).sum()),'test_positive_groups':int((raw_c_e[:,j]>EPS).sum()),'test_nonpositive_groups':int((raw_c_e[:,j]<=EPS).sum())}
    if j not in ix or np.std(ct[:,j])<=EPS or res['train_positive_groups']<a.min_positive or (j<smart and res['train_nonpositive_groups']<a.min_positive):return {**res,'status':'insufficient train support'},{}
    A=deriv@direct_coef[j];out={};curve={};x=ct[:,j];q=ce[:,j];others=np.setdiff1d(ix,[j]);a_modes={}
    # A is a covector learned by the direct spectral decoder, not an intensity response.
    for mode in ('marginal','conditional'):
        c=ct[:,others] if mode=='conditional' else ct[:,:0];e=ce[:,others] if mode=='conditional' else ce[:,:0]
        u,v,_=residualize(c,e,x,q,a.residual_alpha);s,z,_=residualize(c,e,st,se,a.residual_alpha);r,t,_=residualize(c,e,rt,re,a.residual_alpha)
        frac=float(np.var(u)/max(EPS,np.var(x)));partial=float(np.var(v));info={'train_partial_variance_ratio':frac,'test_partial_variance':partial,'n_nuisance':c.shape[1],'nuisance_descriptors_indices':others.tolist() if mode=='conditional' else []}
        # Regularized nuisance residuals do not guarantee conditional independence; reject near-zero support.
        if frac<a.min_partial_ratio or np.var(u)<=EPS:out[mode]={**info,'status':'near-collinear train concept'};continue
        d=slope(u,s);df=d@translator.coef_.T;B=df@basis
        # Independent train-only translator, then map a train chemical displacement.
        # C is a held-out association in nuisance-residualized measured spectral data.
        valid_test=len(v)>=6 and np.var(v)>EPS and res['test_positive_groups']>=a.min_heldout_positive and (j>=smart or res['test_nonpositive_groups']>=a.min_heldout_positive)
        C=slope(v,t) if valid_test else np.full_like(B,np.nan)
        Cpred=slope(v,z)@translator.coef_.T@basis if valid_test else np.full_like(B,np.nan)
        if mode=='marginal':Ac=A
        else:
            # Conditional spectral decoder: residualize FTIR and target on same nuisance descriptors.
            ftr,_,_=residualize(c,e,ft,fe,a.residual_alpha);model=Ridge(alpha=a.probe_alpha).fit(ftr,u);Ac=deriv@model.coef_
        ac={'A':Ac,'B':B,'C':C,'B_test':Cpred};curve[mode]=ac
        null_s=np.array([d@m.coef_.T@basis for m in shuffled_models]);null_dir=[]
        for _ in range(a.permutations):
            dr=rng.normal(size=len(d));dr*=np.linalg.norm(d)/max(EPS,np.linalg.norm(dr));null_dir.append(dr@translator.coef_.T@basis)
        win=band_eval(grid,w,windows,ac,rng,a.permutations);mask=band_mask(grid,windows) if windows else None
        def summarize_null(rows):
            en=np.array([enrichment(y,w,mask) for y in rows]) if mask is not None else np.full(len(rows),np.nan);sim=np.array([cos(y,C,w) for y in rows]);
            def summ(v,obs):
                v=v[np.isfinite(v)];return {'mean':float(v.mean()) if len(v) else np.nan,'q95':float(np.quantile(v,.95)) if len(v) else np.nan,'tail':float((1+np.sum(v>=obs))/(1+len(v))) if len(v) and np.isfinite(obs) else np.nan,'n':len(v)}
            return {'enrichment':summ(en,enrichment(B,w,mask) if mask is not None else np.nan),'signed_cosine_with_C':summ(sim,cos(B,C,w))}
        out[mode]={**info,'status':'ok' if valid_test else 'train paths only; insufficient held-out contrast support','B_direction_norm':float(np.linalg.norm(d)),'B_response_rms':float(np.sqrt(int2(B,w))),'C_response_rms':float(np.sqrt(int2(C,w))),'A_B_abs_cosine':cos(Ac,B,w,True),'A_C_abs_cosine':cos(Ac,C,w,True),'B_C_signed_cosine':cos(B,C,w),'B_C_abs_cosine':cos(B,C,w,True),'Btest_C_signed_cosine':cos(Cpred,C,w),'band':win,'shuffle_translator':summarize_null(null_s),'random_direction':summarize_null(null_dir)}
    return {**res,'status':'ok','modes':out},curve

def run(h,b,p,d,X,a):
    names=list(p.NAMES);smart=len(p.SMARTS);trusted=np.asarray(d.trusted,bool);N,J=X.shape;groups,gi=np.unique(d.groups,return_inverse=True);G=len(groups);group_index={g:i for i,g in enumerate(groups)}
    anchors=[n for n in ANCHORS if n in names];hashes={};foldlog=[];losses=[];seed_probe=[];curves=[];examples=[]
    for seed in a.seeds:
        H=hashlib.sha256();seen=np.zeros(N,int);valid=np.zeros((N,J),bool);pred={k:np.full((N,J),np.nan) for k in ('S','F')};binary={k:np.full((N,smart),np.nan) for k in pred};loss={k:{m:np.full(G,np.nan) for m in ('latent_std','latent_native','spectrum')} for k in MODELS}
        for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
            assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);H.update(np.asarray(te,dtype='<i8').tobytes())
            f,it,ie,xt,xe,verified=h.fold_data(b,d,a,tr,te);seen[ie]+=1
            g,order,zero,basis,deriv,F=pca_contract(h,b,d,a,tr,te,f,xt,xe);w=weights(g)
            S=h.standard(f['s']);C=h.standard((X[it],X[ie]));eligible=h.eligible(X[it],smart,a);valid[ie]=eligible;ix=np.flatnonzero(eligible);m=trusted[ie]
            for k,pair in [('S',S),('F',F)]:pred[k][ie],binary[k][ie]=h.probe(pair,X[it],smart,a)
            gt=d.groups[it];ge=d.groups[ie][m];ng=len(np.unique(ge));inds=np.array([group_index[v] for v in np.unique(ge)],int)
            if ng<2:raise ValueError('Too few trusted held-out groups')
            st,ft,ct,rt,rawct=[aggregate_groups(h,v,gt) for v in (S[0],F[0],C[0],xt[:,order],X[it])]
            se,fe,ce,re,rawce=[aggregate_groups(h,v[m],ge) for v in (S[1],F[1],C[1],xe[:,order],X[ie])]
            # Fit all models with one equal-weight centroid per union group. Same train fold scaling as 6a.
            rng=np.random.default_rng(seed+1009*(fold+1));c,ce0=ct[:,ix],ce[:,ix];a0=a.translator_alpha
            ms=Ridge(alpha=a0).fit(st,ft);mc=fit(c,ft,a0);msc=Ridge(alpha=a0).fit(np.column_stack((st,c)),ft)
            mu=ft.mean(0);cf_tr=predict(mc,c,mu);cf_te=predict(mc,ce0,mu)
            # Conditional residual translator: nuisance models use training groups only;
            # no held-out chemistry used except C-containing reference models. S alone needs only S.
            ss,es,_=residualize(c,ce0,st,se,a.residual_alpha)
            # Match conditional baseline to same regularization, even if CLI overrides differ.
            # Main conditional C+Sres should use the SAME C prediction; choose residual target relative to mc.
            ff=ft-cf_tr;mr=Ridge(alpha=a0).fit(ss,ff)
            preds={'Mean':np.broadcast_to(mu,fe.shape),'S':ms.predict(se),'C':cf_te,'SC':msc.predict(np.column_stack((se,ce0))),'C+Sres':cf_te+mr.predict(es),'PCA oracle':fe}
            shuf=[];shufres=[];sh_models=[]
            for q in range(a.random_controls):
                z=Ridge(alpha=a0).fit(st[rng.permutation(len(st))],ft);sh_models.append(z);shuf.append(z.predict(se));z=Ridge(alpha=a0).fit(ss[rng.permutation(len(ss))],ff);shufres.append(cf_te+z.predict(es))
            # Average replicate losses, not ensemble predictions. Use actual PCA inverse in raw processed coordinates.
            def err(y):return {'latent_std':np.mean((y-fe)**2,axis=1),'latent_native':np.mean(((y-fe)*np.linalg.norm(basis,axis=1))**2,axis=1),'spectrum':int2(y@basis+zero-re,w)}
            escores={k:err(v) for k,v in preds.items()};escores['Mean']['spectrum']=int2(rt.mean(0)-re,w);escores['ShuffleS']={k:h.avg([err(v)[k] for v in shuf]) for k in escores['Mean']};escores['C+ShuffleRes']={k:h.avg([err(v)[k] for v in shufres]) for k in escores['Mean']}
            for k,dd in escores.items():
                for met,v in dd.items():loss[k][met][inds]=v
            # Reconstruction example selected without using model loss: nearest held-out group to train S centroid.
            if not examples:
                inds_example=np.argsort(np.linalg.norm(se-st.mean(0),axis=1))[:min(2,ng)]
                for i in inds_example:examples.append({'seed':seed,'fold':fold+1,'group':str(np.unique(ge)[i]),'grid_cm-1':g,'measured':re[i],'PCA oracle':fe[i]@basis+zero,'S':preds['S'][i]@basis+zero,'C':preds['C'][i]@basis+zero,'SC':preds['SC'][i]@basis+zero,'Mean':rt.mean(0)})
            direct=Ridge(alpha=a.probe_alpha).fit(F[0],X[it]);anchorlog={}
            for n in anchors:
                j=names.index(n);ar,cv=anchor_analysis(h,a,n,j,ix,st,se,ft,fe,ct,ce,rt,re,rawct,rawce,ms,sh_models,g,w,basis,deriv,direct.coef_,rng,smart);anchorlog[n]=ar
                for mo,dd in cv.items():curves.append({'seed':seed,'fold':fold+1,'concept':n,'mode':mo,'grid':g,'paths':{k:normcurve(v,w) for k,v in dd.items()}})
            foldlog.append({'seed':seed,'fold':fold+1,'train_items':len(it),'test_items':len(ie),'train_groups':len(st),'trusted_test_groups':ng,'trusted_test_items':int(m.sum()),'pca_basis_verified':verified,'eligible_concepts':[names[i] for i in ix],'grid_min':g[0],'grid_max':g[-1],'grid_size':len(g),'metric_sse':{k:{met:float(np.sum(v)) for met,v in dd.items()} for k,dd in escores.items()},'anchors':anchorlog})
            print(f'seed {seed} fold {fold+1}/{a.folds} | groups={ng} | spectral skill S={ratio(np.sum(escores["S"]["spectrum"]),np.sum(escores["Mean"]["spectrum"])):.3f} C={ratio(np.sum(escores["C"]["spectrum"]),np.sum(escores["Mean"]["spectrum"])):.3f} SC={ratio(np.sum(escores["SC"]["spectrum"]),np.sum(escores["Mean"]["spectrum"])):.3f}',flush=True)
        assert np.all(seen==1);hashes[str(seed)]=H.hexdigest();valid&=trusted[:,None]
        for k in pred:assert np.isfinite(pred[k][trusted]).all()
        seed_probe.append({k:h.scores(X,pred[k],binary[k],valid,smart,a)['R2'] for k in pred})
        for k in MODELS:
            for met,v in loss[k].items():assert np.array_equal(np.isfinite(v),np.isin(groups,d.groups[trusted]))
        losses.append(loss)
    metrics={k:{met:h.stat([ratio(np.nansum(v[k][met]),np.nansum(v['Mean'][met])) for v in losses]) for met in losses[0]['Mean']} for k in MODELS}
    # Group bootstrap of paired fixed OOF losses. All seeds reuse the same group draw; no refitting.
    rng=np.random.default_rng(673123);active=np.flatnonzero(np.isin(groups,d.groups[trusted]));boot=rng.multinomial(len(active),np.full(len(active),1/len(active)),size=a.bootstrap).astype(float)
    comparisons=[('S','C'),('S','ShuffleS'),('SC','C'),('SC','S'),('C+Sres','C'),('C+Sres','C+ShuffleRes')];delta={}
    for k,l in comparisons:
        delta[k+' minus '+l]={}
        for met in losses[0]['Mean']:
            vs=[];bs=[]
            for foldloss in losses:
                num=foldloss[l][met][active]-foldloss[k][met][active];den=foldloss['Mean'][met][active];vs.append(np.sum(num)/max(EPS,np.sum(den)));bn=boot@num;bd=boot@den;bs.append(np.divide(bn,bd,out=np.full(len(bd),np.nan),where=bd>EPS))
            z=h.avg(bs);vv=z[np.isfinite(z)];delta[k+' minus '+l][met]={**h.stat(vs),'positive_seeds':int(np.sum(np.array(vs)>0)),'bootstrap95':{'lo':float(np.quantile(vv,.025)) if len(vv) else np.nan,'hi':float(np.quantile(vv,.975)) if len(vv) else np.nan,'valid_draws':len(vv)}}
    conditional_skill={k:{met:h.stat([ratio(np.nansum(v[k][met]),np.nansum(v['C'][met])) for v in losses]) for met in losses[0]['Mean']} for k in ('C+Sres','C+ShuffleRes','SC')}
    # Equal-fold -> equal-seed summaries, explicit valid counts; same-fold comparisons only.
    def summarize(rows,fn):
        vals=[];n=0
        for seed in a.seeds:
            x=[fn(q) for q in rows if q['seed']==seed];n+=int(np.isfinite(x).sum());vals.append(h.avg(x) if x else np.nan)
        return {**h.stat(vals),'valid_folds':n}
    anchor_summary={};curve_summary={};allgrid=[q['grid'] for q in curves]
    # Common intersection only for display; metrics calculated on each fold's own native grid.
    if allgrid:
        glo=max(v[0] for v in allgrid);ghi=min(v[-1] for v in allgrid)
        if glo>=ghi:raise ValueError('No common FTIR grid intersection for summary visualization')
        display_grid=np.linspace(glo,ghi,a.curve_points)
    else:display_grid=np.linspace(400,4000,a.curve_points)
    for n in anchors:
        anchor_summary[n]={'role':ANCHORS[n][2],'windows_cm-1':ANCHORS[n][1],'modes':{}};curve_summary[n]={}
        for mo in ('marginal','conditional'):
            rows=[{'seed':q['seed'],**q['anchors'][n]['modes'][mo]} for q in foldlog if mo in q['anchors'][n].get('modes',{}) and q['anchors'][n]['modes'][mo]['status']!='near-collinear train concept']
            if not rows:continue
            keys=['train_partial_variance_ratio','test_partial_variance','B_direction_norm','B_response_rms','C_response_rms','A_B_abs_cosine','A_C_abs_cosine','B_C_signed_cosine','B_C_abs_cosine','Btest_C_signed_cosine']
            s={k:summarize(rows,lambda q,k=k:q.get(k,np.nan)) for k in keys};s['heldout_contrast_valid_folds']=sum(q['status']=='ok' for q in rows);s['train_valid_folds']=len(rows)
            s['band_coverage_fraction']=summarize(rows,lambda q:q.get('band',{}).get('coverage_fraction',np.nan));s['paths']={}
            for path in ('A','B','C','B_test'):
                s['paths'][path]={k:summarize(rows,lambda q,k=k,path=path:q.get('band',{}).get('paths',{}).get(path,{}).get(k,np.nan)) for k in ('enrichment','energy_fraction','shift_null_mean','shift_null95','shift_percentile_tail')}
                # Difference and exceedance evaluated on matching folds, not separate marginal averages.
                def win(q,path=path):return q.get('band',{}).get('paths',{}).get(path,{})
                s['paths'][path]['enrichment_minus_shift95']=summarize(rows,lambda q:win(q).get('enrichment',np.nan)-win(q).get('shift_null95',np.nan))
                s['paths'][path]['folds_above_shift95']=sum(win(q).get('enrichment',np.nan)>win(q).get('shift_null95',np.nan) for q in rows)
            s['controls']={}
            for k in ('shuffle_translator','random_direction'):
                s['controls'][k]={metric:{z:summarize(rows,lambda q,k=k,metric=metric,z=z:q[k][metric][z]) for z in ('mean','q95','tail')} for metric in ('enrichment','signed_cosine_with_C')}
                s['controls'][k]['paired_B_minus_null_mean_enrichment']=summarize(rows,lambda q:q.get('band',{}).get('paths',{}).get('B',{}).get('enrichment',np.nan)-q[k]['enrichment']['mean'])
                s['controls'][k]['paired_BC_minus_null_mean_cosine']=summarize(rows,lambda q:q['B_C_signed_cosine']-q[k]['signed_cosine_with_C']['mean'])
            anchor_summary[n]['modes'][mo]=s;curve_summary[n][mo]={}
            # Keep signed standardized curve, SD and absolute envelope separately.
            rr=[q for q in curves if q['concept']==n and q['mode']==mo]
            for path in ('A','B','C','B_test'):
                seedcur=[];seedabs=[]
                for seed in a.seeds:
                    zz=[np.interp(display_grid,q['grid'],q['paths'][path]) for q in rr if q['seed']==seed and np.isfinite(q['paths'][path]).all()]
                    if zz:seedcur.append(np.mean(zz,axis=0));seedabs.append(np.mean(np.abs(zz),axis=0))
                if seedcur:curve_summary[n][mo][path]={'signed_mean':np.mean(seedcur,axis=0),'signed_seed_sd':np.std(seedcur,axis=0,ddof=1) if len(seedcur)>1 else np.zeros(len(display_grid)),'absolute_envelope_mean':np.mean(seedabs,axis=0),'valid_seeds':len(seedcur)}
    for n in anchors:
        paired=[]
        for q in foldlog:
            mo=q['anchors'][n].get('modes',{});m0=mo.get('marginal',{}).get('B_C_signed_cosine',np.nan);m1=mo.get('conditional',{}).get('B_C_signed_cosine',np.nan)
            if np.isfinite(m0) and np.isfinite(m1):paired.append({'seed':q['seed'],'marginal':m0,'conditional':m1,'difference':m1-m0})
        anchor_summary[n]['paired_BC_cosine']={k:summarize(paired,lambda q,k=k:q[k]) for k in ('marginal','conditional','difference')}
    return {'translator_metrics':metrics,'paired_skill_deltas':delta,'skill_relative_to_RDKit_baseline':conditional_skill,'probe_R2':{k:{n:h.stat([v[k][j] for v in seed_probe]) for j,n in enumerate(names)} for k in ('S','F')},'anchor_summary':anchor_summary,'curve_summary':curve_summary,'display_grid_cm-1':display_grid,'reconstruction_examples':examples,'fold_log':foldlog,'checks':{'partition_hashes':hashes,'structure_overlap':0,'complete_item_oof':True,'spectral_basis_verified_folds':sum(q['pca_basis_verified'] for q in foldlog),'spectral_total_folds':len(foldlog)}}

def references(root,a,r):
    if a.self_test:return {'status':'synthetic mock; no real cohort reference'}
    paths=[('6b','4_latent_6b_outputs','4_latent_6b_co2_chemical_semantic_alignment.json'),('6a','4_latent_6a_outputs','4_latent_6a_co2_dual_modal_semantic_probe.json')];out={}
    for stage,folder,name in paths:
        path=Path(a.reference_json).resolve() if stage=='6b' and a.reference_json else root/folder/name
        if not path.exists() and not (stage=='6b' and a.reference_json):path=root/name
        if not path.exists():
            if stage=='6b' and a.reference_json:raise FileNotFoundError(path)
            out[stage]={'status':'not found','expected':str(path)};continue
        j=json.loads(path.read_text(encoding='utf-8-sig'));old=j['checks']['partition_hashes'];new=r['checks']['partition_hashes'];match={k:old[k]==v for k,v in new.items() if k in old};same=all(j['config'].get(k)==getattr(a,k) for k in ('folds','poly_dim','ftir_dim','attachment_mode','min_positive','probe_alpha','seeds'))
        if any(not z for z in match.values()):raise ValueError(f'{stage} partition mismatch: {match}')
        diffs=[];missing=[]
        for k in ('S','F'):
            oldp=j['probe_R2'][k] if stage=='6b' else j['metrics'][k]['R2']
            for n,v in r['probe_R2'][k].items():
                y=oldp.get(n,{}).get('mean');x=v['mean'];
                if y is not None and np.isfinite(x):diffs.append(abs(x-y))
                elif (y is None)!= (not np.isfinite(x)):missing.append(k+'/'+n)
        if same and len(match)==len(new) and (missing or max(diffs,default=0)>1e-7):raise ValueError(f'{stage} probe benchmark mismatch: {max(diffs,default=0)}, {missing}')
        out[stage]={'status':'matched' if same and len(match)==len(new) else 'partial / different config','path':str(path),'partition_matches':match,'same_probe_config':same,'max_abs_probe_R2_delta':max(diffs,default=np.nan),'eligibility_mismatch':missing}
    return out

def plot(r,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'figure.facecolor':'white','savefig.facecolor':'white'})
    fig,axs=plt.subplots(3,4,figsize=(23,15),layout='constrained');ax=axs.ravel();M=r['translator_metrics'];D=r['paired_skill_deltas'];A=r['anchor_summary'];CS=r['curve_summary'];g=r['display_grid_cm-1'];names=list(A)
    def bar(axis,keys,met):
        axis.bar(np.arange(len(keys)),[M[k][met]['mean'] for k in keys],yerr=np.nan_to_num([M[k][met]['sd'] for k in keys]),color=[COL[{'Mean':6,'S':1,'C':2,'SC':0,'C+Sres':3,'ShuffleS':6,'C+ShuffleRes':6,'PCA oracle':5}[k]] for k in keys],capsize=3);axis.set_xticks(range(len(keys)),[SHORT[k] for k in keys],rotation=35,ha='right');axis.axhline(0,color='.5',lw=.7);axis.set_ylabel('Skill vs train-mean baseline')
    bar(ax[0],['S','C','SC','C+Sres','ShuffleS','C+ShuffleRes'],'latent_std');ax[0].set_ylabel('OOF standardized PCA skill')
    ex=r['reconstruction_examples'][0];axis=ax[1];eg=ex['grid_cm-1'];
    for k,c,ls in [('measured','black','-'),('PCA oracle',COL[5],':'),('S',COL[1],'-'),('C',COL[2],'--'),('SC',COL[0],'-'),('Mean',COL[6],':')]:axis.plot(eg,ex[k],label=k,lw=1.2,color=c,ls=ls)
    axis.invert_xaxis();axis.set(xlabel='Wavenumber (cm⁻¹)',ylabel='Processed spectral intensity');axis.legend(ncol=2);axis.text(.02,.02,f"First fold, group {ex['group']}\nSelected by structure proximity, not error",transform=axis.transAxes,fontsize=7,va='bottom',bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
    bar(ax[2],MODELS,'spectrum');ax[2].set_ylabel('OOF processed-spectrum skill')
    axis=ax[3];keys=list(D);yy=np.arange(len(keys));
    for i,k in enumerate(keys):
        v=D[k]['spectrum'];ci=v['bootstrap95'];axis.plot([ci['lo'],ci['hi']],[i,i],color=COL[1]);axis.scatter(v['mean'],i,color=COL[1],s=28);axis.scatter(v['per_seed'],np.full(len(v['per_seed']),i)+.09,color=COL[6],s=10,alpha=.7)
    axis.set_yticks(yy,[k.replace(' minus ',' − ') for k in keys]);axis.invert_yaxis();axis.axvline(0,color='.5');axis.set_xlabel('Paired spectral Δskill | group bootstrap 95%')
    def get(n,mo='conditional'):return A.get(n,{}).get('modes',{}).get(mo,{})
    def attr(axis,n,mo='conditional'):
        if n not in A or not get(n,mo):axis.text(.5,.5,'No eligible concept',ha='center',va='center',transform=axis.transAxes);return
        for lo,hi in A[n]['windows_cm-1']:axis.axvspan(lo,hi,color=COL[2],alpha=.13)
        for i,(k,lab) in enumerate([('A','A: FTIR sensitivity'),('B','B: Polymer-derived'),('C','C: measured contrast')]):
            v=CS[n][mo].get(k); 
            if v is not None:axis.plot(g,v['signed_mean'],lw=1.25,color=COL[i],label=lab)
        axis.axhline(0,color='.6',lw=.5);axis.set_xlim(g[-1],g[0]);axis.set(xlabel='Wavenumber (cm⁻¹)',ylabel='Signed RMS-normalized curve');axis.legend(loc='best',fontsize=7);s=get(n,mo);bc=s['B_C_signed_cosine']['mean'];axis.text(.02,.02,f"B–C cosine {bc:.2f} | C valid {s['heldout_contrast_valid_folds']}/{s['train_valid_folds']} folds",transform=axis.transAxes,fontsize=8,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
    for i,n in enumerate(['carbonyl','ester','amide','aliphatic_CH2']):attr(ax[4+i],n)
    # Absolute envelopes, independently normalized per fold. Do not treat the heatmap as physical peak intensity.
    use=[n for n in names if 'B' in CS.get(n,{}).get('conditional',{})];axis=ax[8]
    if use:
        mat=np.array([CS[n]['conditional']['B']['absolute_envelope_mean'] for n in use]);im=axis.imshow(mat,aspect='auto',extent=[g[0],g[-1],len(use)-.5,-.5],cmap='YlOrRd',interpolation='nearest');axis.set_xlim(g[-1],g[0]);axis.set_yticks(range(len(use)),[ANCHORS[n][0] for n in use]);axis.set_xlabel('Wavenumber (cm⁻¹)');fig.colorbar(im,ax=axis,shrink=.72,label='Mean |RMS-normalized response|')
    else:axis.text(.5,.5,'No eligible curves',transform=axis.transAxes,ha='center')
    use=[n for n in names if A[n]['windows_cm-1'] and get(n)];axis=ax[9];xx=np.arange(len(use));keys=['B','C','Window 95%','Random direction','Shuffled translator'];width=.15
    def ev(n,k):
        q=get(n);v=q['paths'];c=q['controls'];return {'B':v['B']['enrichment']['mean'],'C':v['C']['enrichment']['mean'],'Window 95%':v['B']['shift_null95']['mean'],'Random direction':c['random_direction']['enrichment']['mean']['mean'],'Shuffled translator':c['shuffle_translator']['enrichment']['mean']['mean']}[k]
    for i,k in enumerate(keys):axis.bar(xx+(i-2)*width,[ev(n,k) for n in use],width,color=COL[[1,2,6,3,5][i]],label=k)
    axis.set_xticks(xx,[ANCHORS[n][0] for n in use],rotation=35,ha='right');axis.axhline(1,color='.5',lw=.7,ls='--');axis.set_ylabel('Target-band energy enrichment');axis.legend(fontsize=7,ncol=2)
    axis=ax[10];use=[n for n in names if get(n,'marginal') and get(n,'conditional')];yy=np.arange(len(use))
    for i,mo in enumerate(('marginal','conditional')):
        q=[A[n]['paired_BC_cosine'][mo] for n in use];axis.barh(yy+(i-.5)*.34,[v['mean'] for v in q],.34,xerr=np.nan_to_num([v['sd'] for v in q]),color=COL[1+i],capsize=2,label=mo)
    axis.set_yticks(yy,[ANCHORS[n][0] for n in use]);axis.invert_yaxis();axis.axvline(0,color='.5');axis.set_xlabel('B–C signed cosine | seed SD');axis.legend()
    axis=ax[11];axis.axis('off');ch=r['checks'];cov=r['coverage'];ref=r['reference_checks'];lines=[f"Items / groups: {cov['matched_items']} / {cov['groups']}",f"Trusted A+B items: {cov['AB_test_items']}",f"CV: {a.folds} folds × {len(a.seeds)} seeds",f"S / F dims: {a.poly_dim} / {a.ftir_dim}",f"Ridge α: translator {a.translator_alpha:g}; nuisance {a.residual_alpha:g}",f"PCA verified: {ch['spectral_basis_verified_folds']}/{ch['spectral_total_folds']}",f"6a / 6b: {ref.get('6a',{}).get('status','synthetic')} / {ref.get('6b',{}).get('status','synthetic')}",f"Random windows / directions: {a.permutations}",f"Shuffle fits: {a.random_controls}; bootstrap: {a.bootstrap}",'A is sensitivity; B/C are association slopes.','C uses held-out measured spectra; sparse folds skipped.','Band overlap ≠ unique vibrational assignment.','Conditional ≠ independent or causal.','No CO2 target fitting or encoder fine-tuning.'];axis.text(.02,.97,'\n'.join(lines),transform=axis.transAxes,va='top',fontsize=10,linespacing=1.5)
    titles=['Structure → FTIR latent prediction','Representative held-out spectrum','Processed spectrum prediction','Paired conditional spectral gain','Carbonyl: three-path grounding','Ester: three-path grounding','Amide: three-path grounding','CH2: three-path grounding','Cross-modal spectral response map','Band enrichment and controls','Marginal / conditional agreement','Audit checks and limits']
    for i,z in enumerate(ax):z.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='bold');z.spines[['top','right']].set_visible(False)
    if 'aliphatic_CH2' not in A and 'aromatic_atom_frac' in A:ax[7].clear();attr(ax[7],'aromatic_atom_frac');ax[7].set_title('h  Aromatic: three-path grounding',loc='left',fontweight='bold')
    fig.suptitle('4_latent_6c | CO2 cohort | Cross-modal spectroscopic grounding\nD4 matched | A+B evaluation | independent frozen-feature translator | grouped OOF'+(' | SYNTHETIC MOCK' if a.self_test else ''),fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','helper6a6c');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:a.seeds=[40,42];a.folds=3;a.poly_dim=a.ftir_dim=10;a.min_positive=3;a.random_controls=2;a.permutations=25;a.bootstrap=100;a.dpi=100;a.threads=2;a.curve_points=240
    print(f'[{STAGE}] v1.0',flush=True)
    with threadpool_limits(limits=a.threads):
        if a.self_test:b,p,d,X=h.synthetic(a);source={'synthetic':True,'note':'Mock upstream interfaces; no true chemistry or real FTIR band validation.'}
        else:b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','base4b6c');p=load(root/'4_latent_5a_chemical_latent_probing.py','probe5a6c');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all();r=run(h,b,p,d,X,a)
    r.update(stage=STAGE,revision='v1.0',target='Processed FTIR; CO2 cohort only',config=vars(a),source=source,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB_test_items':int(np.sum(d.trusted)),'AB_test_groups':len(np.unique(d.groups[d.trusted])),'descriptors':len(p.NAMES)},descriptor_names=list(p.NAMES),chemistry_checks=p.chemistry_tests(),protocol={
      'cohort':'Same 4b D4 union groups and outer seeds as 6a/6b; all eligible training items, trusted A+B test items only. Exact item-level S/F probes reproduced for reference. Translator and contrast fit on group centroids to avoid disproportionate replicate weight. Frozen upstream S; no CO2 labels used.',
      'PCA_contract':'Use upstream grid/resample/agg/PCA, verify both train and test coordinates against F used by 6a up to per-component sign/scale/offset. Actual inverse_transform and transform Jacobian account for affine transforms and whitening. Grid sorted for quadrature/plot only. Raw spectra means upstream processed/resampled spectra, not guaranteed original absorbance.',
      'translator':'Fixed alpha ridge on train-standardized S/F, paired train groups only. S never uses RDKit or CO2. C and SC use eligible standardized RDKit descriptors, SC concatenates standardized blocks without dimension balancing. C+Sres fits C-to-F baseline and adds prediction from S residualized against C, trained on F residual to same C baseline. ShuffleS / C+ShuffleRes permute training group rows only; metrics average replicate losses (not predictions). No outer-test hyperparameter selection.',
      'metrics':'Group OOF skill = 1 - pooled squared loss / pooled train-group-mean baseline loss; standardized PCA coordinates, native inverse-coordinate norm weighting, and quadrature-weighted processed-spectrum MSE (actual train-group raw spectrum mean for spectrum baseline, train-group PCA mean for latent baselines); per-seed ratios, equal seed mean/SD. PCA oracle uses held-out measured scores, not deployable. It is a reconstruction reference, not an absolute upper bound for quadrature-weighted error. Conditional group bootstrap reuses fixed fitted predictions and same group draws across seeds; not independent repetitions or retraining CI. Reconstruction example picked by S proximity to train centroid, not model error.',
      'paths':'A marginal = direct item-level spectral Ridge probe raw-input derivative; conditional = train-group Ridge probe of residualized standardized concept on nuisance-residualized F, then original F-to-spectrum derivative. A is a sensitivity covector, not predicted intensity. B = standardized concept-associated train-group S displacement (centered slope) times independent S-to-F ridge matrix and actual PCA inverse derivative. C = held-out group spectrum slope on same concept, with nuisance regressions fit only on train groups. B_test = slope of independently predicted spectra after train nuisance removal on held-out concept; diagnostic only. B/C compare signed cosine; A/B and A/C compare absolute envelope cosine, not causal equivalence. No label-based selection of test samples other than fixed support criteria.',
      'conditional':'For each concept nuisance columns are all other train-eligible descriptors; marginal uses none. Ridge residualization may not fully remove correlated concepts. Check train residual variance ratio; skip near-degenerate concepts; require held-out support for C and B_test. B and C are not causal contrasts, especially nested carbonyl/ester/amide labels. Report valid fold counts and effect magnitude. Marginal/conditional summary curves may have differing valid fold sets; panel k and paired_BC_cosine use only folds valid in both modes.',
      'windows':'Prespecified illustrative band windows, not fitted to spectra; no distinct bands assigned to HBD/rotatable fraction. Fractional grid-cell quadrature inside union of windows, report domain coverage. Enrichment = squared attribution energy fraction / band width fraction. Randomly shift the entire clipped band union within observed range, preserving widths and relative separations. Random direction control matches Euclidean norm in standardized S space, not covariance; shuffled translator uses random training pairing. Fold-wise tails and exceedances descriptive, not pooled significance tests; no multiple-comparison correction. Narrow/overlapping or uncovered windows cannot establish unique group identity.',
      'curves':'Plot signed fold RMS-normalized curves and mean absolute magnitude, interpolated to common grid intersection for visualization only; no use in fitting or fold metrics. Path A and B/C have different units and meanings; signs not compared for A. Mean may cancel variable sign; JSON includes absolute envelopes and seed SD. Curves are associations in processed spectral coordinates, not measured interventions.',
      'limits':'Exploratory anchors selected using same cohort 6a/6b results. No independent external cohort validation. Group labels and RDKit fidelity depend on upstream annotation; no pretraining-specific advantage without architecture-matched random encoder/Morgan control. No claim of causal effects, full chemical equivalence, unique spectral band attribution, or physical microstructure.'})
    r['reference_checks']=references(root,a,r);out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_6c_self_test_outputs' if a.self_test else '4_latent_6c_outputs');out.mkdir(parents=True,exist_ok=True);j=out/(STEM+'.json');im=out/(STEM+'.png');plot(r,a,im);j.write_text(json.dumps(h.clean(r),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)\n{im}',flush=True)
if __name__=='__main__':main()
