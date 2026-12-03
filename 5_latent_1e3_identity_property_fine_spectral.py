#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 1e2: fine spectral preferences of fixed Identity and Property directions (descriptive).
Primary: native spectra, per-Item medians, canonical-group-balanced correlations.
No new property fitting, no 4_latent files. One JSON and one 600 dpi PNG.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks, peak_widths
from scipy.stats import rankdata
from scipy.integrate import trapezoid
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

NAME='5_latent_1e3_identity_property_fine_spectral'; DPI=600
PALETTE={'deep_teal':'#458A74','green':'#018B38','gold':'#D9A421','orange':'#F5A216','lime':'#57AF37','cyan':'#41B9C1','teal':'#008B8B','slate':'#4E5689','cornflower':'#6A8EC9','violet':'#652884','taupe':'#8A7355','clay':'#CC5B45','gray':'#848484','red':'#F42320','mauve':'#B46DA9'}
MODES=['Standardized','Centered']; INK=PALETTE['slate']; WAVE=r'Wavenumber (cm$^{-1}$)'
BANDS=[(650,900),(900,1200),(1200,1500),(1500,1800),(1800,2200),(2200,2500),(2500,2800),(2800,3100),(3100,3600),(3600,4000)]
BN=[f'{a}-{b}' for a,b in BANDS]
FEATURES=['Area','Height','Centroid','RMS width','Asymmetry','Peak count','Peak position','FWHM','Left area fraction']
SHAPE=FEATURES[2:]; EPS=1e-12

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def med(x,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmedian(x,axis=axis)
def corrcols(A,b):
    A=A-A.mean(0);b=b-b.mean();d=np.linalg.norm(A,axis=0)*np.linalg.norm(b);return np.divide(A.T@b,d,out=np.full(A.shape[1],np.nan),where=d>EPS)
def ranked(X):return rankdata(X,axis=0)
def residual(X,C):return X-C@np.linalg.lstsq(C,X,rcond=None)[0]

def associations(S,F,min_n,partial=True):
    # Arrays [PC, band, feature]. Each comparison uses its own observed groups.
    d=S.shape[1];nb,nf=F.shape[1:];R=np.full((d,nb,nf),np.nan);P=R.copy();A=R.copy();N=np.zeros((nb,nf),int);PN=N.copy()
    for b in range(nb):
        for f in range(nf):
            y=F[:,b,f];ok=np.isfinite(y);N[b,f]=ok.sum()
            if ok.sum()>=min_n and np.ptp(y[ok])>EPS:R[:,b,f]=corrcols(ranked(S[ok]),ranked(y[ok]))
            if f>=2:
                ok &= np.isfinite(F[:,b,:2]).all(1);PN[b,f]=ok.sum()
                if ok.sum()<min_n or np.ptp(y[ok])<=EPS:continue
                Z=ranked(S[ok]);Y=ranked(y[ok]);amp=ranked(F[ok,b,:2]);ra=corrcols(Z,amp[:,0]);rh=corrcols(Z,amp[:,1]);A[:,b,f]=np.maximum(np.abs(ra),np.abs(rh));R[:,b,f]=corrcols(Z,Y) # identical support for shape/amplitude contrast
                if partial:
                    C=np.column_stack([np.ones(ok.sum()),amp]);P[:,b,f]=corrcols(residual(Z,C),residual(Y,C))
    return {'rho':R,'partial_rho':P,'matched_amplitude_abs_rho':A,'n_groups':N,'partial_n_groups':PN}

def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial unavailable; install Arial or use --allow-font-fallback for diagnostic only')
        font='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+font)
    plt.rcParams.update({'font.family':font,'font.sans-serif':[font],'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','mathtext.sf':font,'mathtext.default':'regular','axes.unicode_minus':False,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.titlecolor':INK,'font.size':10,'axes.titlesize':11,'legend.fontsize':8});return font


AXES=['Identity 1','Property']; AC=[PALETTE['deep_teal'],PALETTE['clay']]
def inputs(a):
    e,f=load(a.input_1e1),load(a.input_1e2)
    if e['experiment']!='5_latent_1e1_direction_overlap' or f['experiment']!='5_latent_1e2_fine_spectral_decomposition' or any(z['target']!=a.target for z in (e,f)):raise ValueError('Wrong experiment or target')
    if f['source']['1e1']['sha256']!=sha(a.input_1e1):raise ValueError('1e1 changed since 1e2; regenerate 1e2')
    if any(z['source'].get('historical_4_latent_outputs_read') for z in (e,f)):raise ValueError('Historical 4_latent output not allowed')
    if f['source']['mode']!='native_distinct_spectra':raise ValueError('Require 1e2 native spectra results')
    for k in ['1a','1c']:
        if e['source'][k]['sha256']!=f['source'][k]['sha256']:raise ValueError('Upstream hash mismatch '+k)
    c=f['cohort'];ids=np.array(c['item_ids']);g=np.array(c['canonical_groups']);ug=np.array(c['unique_groups'])
    if ids.tolist()!=e['cohort']['item_ids'] or ug.tolist()!=np.unique(g).tolist() or len(ids)!=len(g) or len(set(ids))!=len(ids):raise ValueError('Cohort mismatch')
    if f['features']!=FEATURES or f['bands_cm1']!=[list(b) for b in BANDS]:raise ValueError('Feature schema mismatch')
    F={k:np.array(f['group_features'][k],float) for k in ['endpoint','quantile10']};S={};T={}
    for k,v in F.items():
        if v.shape!=(len(ug),len(BANDS),len(FEATURES)):raise ValueError('Feature shape mismatch')
        m=np.array(f['item_features'][k],float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);check=np.stack([np.nanmean(m[g==q],axis=0) for q in ug])
        if not np.allclose(v,check,equal_nan=True):raise ValueError('Group feature alignment mismatch')
    for mode in MODES:
        z=e['spaces'][mode]['centroid_scores'];I=np.array(z['identity'],float);P=np.array(z['property'],float);V=np.array(z['variance'],float);pc=np.array(f['pc_scores_item'][mode],float)
        if I.shape[0]!=len(ids) or I.shape[1]<a.identity_k or P.shape!=(len(ids),) or not np.allclose(V[:,:pc.shape[1]],pc):raise ValueError('Direction alignment mismatch')
        X=np.column_stack([I[:,:a.identity_k],P]);
        if not np.isfinite(X).all():raise ValueError('Nonfinite scores')
        T[mode]=X;S[mode]=np.stack([X[g==q].mean(0) for q in ug])
    return e,f,c,F,S,T

def delta(x):return np.abs(x[1])-np.abs(x[0])
def shape_contrast(z):
    q=np.abs(z['rho'][:,:,2:])-z['matched_amplitude_abs_rho'][:,:,2:];return np.where(np.isfinite(q).all(0)[None,:,:],q,np.nan)
def interval(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanquantile(x,[.025,.975],axis=0)
def adj_r2(X,y,C):
    Z=residual(X,C);v=residual(y,C);ss=v@v;n=len(v);c=np.linalg.matrix_rank(C);k=np.linalg.matrix_rank(Z,tol=max(1.,np.linalg.norm(Z,ord=2))*1e-10)
    if ss<=EPS or k<1 or n-c-k<=0:return np.nan
    err=residual(v,Z);return 1-(err@err)/ss*(n-c)/(n-c-k)
def topk(F,S,min_n):
    R=np.full((2,len(BANDS),len(FEATURES)),np.nan)
    for b in range(len(BANDS)):
        for j in range(len(FEATURES)):
            y=F[:,b,j];ok=np.isfinite(y)
            if j>=2:ok &= np.isfinite(F[:,b,:2]).all(1)
            if ok.sum()<min_n or np.ptp(y[ok])<=EPS:continue
            Y=ranked(y[ok]);Z=ranked(S[ok]);C=np.ones((len(Y),1))
            if j>=2:C=np.column_stack([C,ranked(F[ok,b,:2])])
            R[:,b,j]=[adj_r2(Z[:,:-1],Y,C),adj_r2(Z[:,-1:],Y,C)]
    return R

def audit(a,e,f,c,F,S,T):
    n=c['n_canonical_groups'];min_n=int(f['parameters']['min_groups']);indices=np.random.default_rng(a.seed).integers(0,n,(a.bootstrap,n));panels={};results={}
    if not 8<=min_n<=n:raise ValueError('Invalid support threshold')
    for i,mode in enumerate(MODES):
        X=S[mode][:,[0,-1]];main=associations(X,F['endpoint'],min_n);alt=associations(X,F['quantile10'],min_n)
        raw=delta(main['rho']);partial=delta(main['partial_rho'][:,:,2:]);con=shape_contrast(main);br=[];bp=[];bc=[]
        for ix in indices:
            z=associations(X[ix],F['endpoint'][ix],8);d=delta(z['rho']);p=delta(z['partial_rho'][:,:,2:]);q=shape_contrast(z)
            d[~np.isfinite(raw)]=np.nan;p[~np.isfinite(partial)]=np.nan;q[~np.isfinite(con)]=np.nan
            br.append(med(d,0));bp.append(med(p,0));bc.append(med(q,1))
        br,bp,bc=map(np.array,[br,bp,bc]);lo,hi=interval(br);pl,ph=interval(bp);cl,ch=interval(bc);common={'mode':mode,'bands':BN,'features':FEATURES,'axes':AXES}
        panels['ab'[i]]={**common,'rho':main['rho'],'n_groups':main['n_groups']}
        panels['cd'[i]]={**common,'features':SHAPE,'partial_rho':main['partial_rho'][:,:,2:],'delta':partial,'n_groups':main['partial_n_groups'][:,2:]}
        panels['ef'[i]]={**common,'raw':med(raw,0),'raw_low':lo,'raw_high':hi,'partial':np.r_[np.nan,np.nan,med(partial,0)],'partial_low':np.r_[np.nan,np.nan,pl],'partial_high':np.r_[np.nan,np.nan,ph],'n_raw_bands':np.isfinite(raw).sum(0),'n_partial_bands':np.isfinite(partial).sum(0)}
        panels['gh'[i]]={**common,'features':SHAPE,'contrast':med(con,1),'low':cl,'high':ch,'n_bands':np.isfinite(con).sum(1)}
        x=np.r_[raw.ravel(),partial.ravel()];y=np.r_[delta(alt['rho']).ravel(),delta(alt['partial_rho'][:,:,2:]).ravel()];kind=np.r_[np.zeros(raw.size,int),np.ones(partial.size,int)];ok=np.isfinite(x)&np.isfinite(y)
        panels['ij'[i]]={**common,'x':x[ok],'y':y[ok],'kind':kind[ok],'flat_indices':np.flatnonzero(ok),'median_abs_change':float(np.median(abs(x[ok]-y[ok]))) if ok.any() else np.nan}
        ar=topk(F['endpoint'],S[mode],min_n);ar=np.where(np.isfinite(ar).all(0)[None,:,:],ar,np.nan)
        panels['kl'[i]]={**common,'identity_k':a.identity_k,'adjusted_r2':ar,'delta':ar[1]-ar[0],'n_groups':main['n_groups'],'partial_n_groups':main['partial_n_groups']}
        results[mode]={'primary':main,'alternative':alt,'bootstrap_raw_delta':br,'bootstrap_partial_delta':bp,'bootstrap_shape_contrast':bc,'raw_delta':raw,'partial_delta':partial,'shape_contrast':con}
        print(mode,': paired raw cells',np.isfinite(raw).sum(),'; partial cells',np.isfinite(partial).sum(),flush=True)
    return {'experiment':NAME,'target':a.target,'source':{'1e1':{'path':str(a.input_1e1.resolve()),'sha256':sha(a.input_1e1)},'1e2':{'path':str(a.input_1e2.resolve()),'sha256':sha(a.input_1e2)},'historical_4_latent_outputs_read':[],'mode':f['source']['mode'],'duplicate_affected_items':e['cohort']['duplicate_affected_items']},'cohort':c,'parameters':{'seed':a.seed,'bootstrap':a.bootstrap,'identity_k':a.identity_k,'min_groups':min_n,'dpi':DPI,'font_requested':'Arial'},'features':FEATURES,'bands_cm1':BANDS,'group_features':F,'scores_group':S,'scores_item':T,'bootstrap_indices':indices,'results':results,'panel_data':panels,'plot_style':{'palette':PALETTE,'font':'Arial','dpi':DPI,'figsize':[19,13],'wavenumber_label':WAVE},'methods':{'primary':'Compare first ordered identity basis score and Ridge property axis using absolute Spearman r on same observed canonical groups. Shape rows share support with Area/Height.','partial':'Rank residualization of both score and shape feature on Area and Height ranks.','contrast':'Property minus Identity absolute r. Shape preference: absolute shape r minus maximum absolute Area/Height r on identical groups; median across valid bands.','topk':'Adjusted rank-space R2 comparing top-k Identity and Property 1D; shape rows partial out Area and Height, adjusted by design degrees of freedom.','bootstrap':'Paired canonical-group resampling, fixed full-data axes and fixed original valid cells; percentile intervals conditional on axes.'},'limitations':['Descriptive analysis only; full-data axes, not external validation or property prediction.','Identity 1 is not the whole identity subspace; top-k sensitivity uses a different metric.','Partial rank correlation controls only linear rank effects; peak count depends on detection thresholds.','No multiple-testing correction; bootstrap intervals are not simultaneous and do not account for axis fitting.','Two duplicate-affected centroids in 1e1 vs deduplicated native spectra in 1e2.','No functional group attribution or causal claims.']}
def draw(r,path):
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();seq=LinearSegmentedColormap.from_list('sequential',['white',PALETTE['cyan'],INK]);div=LinearSegmentedColormap.from_list('difference',[AC[0],'white',AC[1]]);seq.set_bad('#E8E8E8');div.set_bad('#E8E8E8')
    titles=['Identity vs Property: raw association']*2+['Shape after amplitude adjustment']*2+['Property minus Identity by feature']*2+['Shape vs amplitude preference']*2+['Baseline sensitivity of preference']*2+['Top-k Identity sensitivity']*2
    for i,t in enumerate(titles):
        k=chr(97+i);aa=ax[i];aa.set_title(f'({k}) {t}\n{p[k]["mode"]}',loc='left',fontweight='bold');aa.spines[['top','right']].set_visible(False);aa.spines[['left','bottom']].set_color('#CCCCCC');aa.set_axisbelow(True)
    def heat(aa,M,z,labels,cmap,vmin,vmax,lab):
        im=aa.imshow(M,aspect='auto',interpolation='nearest',cmap=cmap,vmin=vmin,vmax=vmax);aa.set_xticks(range(len(z['bands'])),z['bands'],rotation=55,ha='right');aa.set_yticks(range(len(labels)),labels,fontsize=7);aa.set_xlabel(WAVE);fig.colorbar(im,ax=aa,shrink=.78,label=lab)
    def points(aa,x,v,lo,hi,col,lab):
        v,lo,hi=map(lambda q:np.array(q,float),[v,lo,hi]);aa.scatter(x,v,color=col,s=27,label=lab,zorder=3);aa.vlines(x,lo,hi,color=col,lw=1.25)
    for i in range(2):
        z=p['ab'[i]];aa=ax[i];v=np.abs(np.array(z['rho'],float));labels=[f'{q}: {f}' for q in AXES for f in z['features']];heat(aa,v.transpose(0,2,1).reshape(len(labels),-1),z,labels,seq,0,1,'Absolute Spearman r');aa.axhline(len(z['features'])-.5,color=INK,lw=1)
        z=p['cd'[i]];aa=ax[2+i];heat(aa,np.array(z['delta'],float).T,z,z['features'],div,-1,1,'Property - Identity |partial r|')
        z=p['ef'[i]];aa=ax[4+i];x=np.arange(len(z['features']));points(aa,x-.13,z['raw'],z['raw_low'],z['raw_high'],PALETTE['cornflower'],'Raw');points(aa,x+.13,z['partial'],z['partial_low'],z['partial_high'],PALETTE['violet'],'Amplitude adjusted');aa.set_xticks(x,z['features'],rotation=55,ha='right');aa.set(ylabel='Median difference in |r|',ylim=(-1,1));aa.axhline(0,color=PALETTE['gray'],ls='--',lw=.8);aa.legend(frameon=False);aa.grid(axis='y',alpha=.15)
        z=p['gh'[i]];aa=ax[6+i];x=np.arange(len(z['features']))
        for k in range(2):points(aa,x+(-.13 if k==0 else .13),z['contrast'][k],z['low'][k],z['high'][k],AC[k],AXES[k])
        aa.set_xticks(x,z['features'],rotation=55,ha='right');aa.set(ylabel='Median |shape r| - max |amplitude r|',ylim=(-1,1));aa.axhline(0,color=PALETTE['gray'],ls='--',lw=.8);aa.legend(frameon=False);aa.grid(axis='y',alpha=.15)
        z=p['ij'[i]];aa=ax[8+i];x=np.array(z['x'],float);y=np.array(z['y'],float);kinds=np.array(z['kind'])
        for k,col,lab in [(0,PALETTE['cornflower'],'Raw'),(1,PALETTE['violet'],'Amplitude adjusted')]:aa.scatter(x[kinds==k],y[kinds==k],s=19,color=col,alpha=.65,label=lab,edgecolors='none')
        aa.plot([-1,1],[-1,1],ls='--',lw=.8,color=PALETTE['gray']);aa.axhline(0,color=PALETTE['gray'],lw=.5);aa.axvline(0,color=PALETTE['gray'],lw=.5);aa.set(xlim=(-1,1),ylim=(-1,1),xlabel='Endpoint baseline difference',ylabel='10th percentile baseline difference');aa.legend(frameon=False,loc='lower right');d=z['median_abs_change'];aa.text(.04,.96,f'Median |change| = {d:.3f}' if d is not None else 'No valid pairs',transform=aa.transAxes,va='top',fontsize=8)
        z=p['kl'[i]];aa=ax[10+i];heat(aa,np.array(z['delta'],float).T,z,z['features'],div,-1,1,f'Property - Identity {z["identity_k"]}D adj. R$^2$');aa.set_xlabel(WAVE+'; shape rows adjusted')
    fig.suptitle(f"5_latent | Stage 1e3: Identity vs Property fine spectral information | {r['cohort']['n_items']} Items",fontsize=16,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,default=40);p.add_argument('--bootstrap',type=int,default=200);p.add_argument('--identity-k',type=int,default=10);p.add_argument('--input-1e1',type=Path,default=Path('5_latent_1e1_outputs/5_latent_1e1_direction_overlap.json'));p.add_argument('--input-1e2',type=Path,default=Path('5_latent_1e2_outputs/5_latent_1e2_fine_spectral_decomposition.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_1e3_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.bootstrap<1 or a.identity_k<1:p.error('Invalid parameters')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=load(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 1e3 JSON')
        draw(r,png);print(png);return
    with threadpool_limits(limits=a.threads):r=audit(a,*inputs(a))
    r['parameters']['font_actual']=font;r=clean(r);jp=a.out_dir/(NAME+'.json');jp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');draw(r,png);print(jp);print(png)
if __name__=='__main__':main()
