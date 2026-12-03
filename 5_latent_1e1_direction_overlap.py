#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 1e1: matched-cohort FTIR variance / identity / property direction overlap.
Inputs: freshly generated 5_latent 1a and 1c JSONs only. No 4_latent outputs.
Recompute centroid PCA and fixed Ridge on the 1c repeated-Item cohort in the
exact 1c feature coordinate system; compare with the saved Fisher nested spans.
Descriptive analysis, not a new held-out property prediction experiment.
One JSON (all panel_data) and one 600 dpi PNG; supports --replot-json.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
NAME='5_latent_1e1_direction_overlap'; DPI=600
PALETTE={'deep_teal':'#458A74','green':'#018B38','gold':'#D9A421','orange':'#F5A216','lime':'#57AF37','cyan':'#41B9C1','teal':'#008B8B','slate':'#4E5689','cornflower':'#6A8EC9','violet':'#652884','taupe':'#8A7355','clay':'#CC5B45','gray':'#848484','red':'#F42320','mauve':'#B46DA9'}
INK=PALETTE['slate']; GRAY=PALETTE['gray']; COLORS={'Variance':PALETTE['cyan'],'Identity':PALETTE['deep_teal'],'Property':PALETTE['clay']}
MODES=['Standardized','Centered']; KS=[1,3,5,10,20,32]; WAVE=r'Wavenumber (cm$^{-1}$)'
EDGES=[0,650,900,1200,1500,1800,2200,2500,2800,3100,3600,4000,np.inf]
BANDS=['<650','650-900','900-1200','1200-1500','1500-1800','1800-2200','2200-2500','2500-2800','2800-3100','3100-3600','3600-4000','>=4000']

def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.integer):return int(v)
    if isinstance(v,np.bool_):return bool(v)
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    return v

def read(p):
    b=p.read_bytes();return json.loads(b.decode('utf-8-sig')),hashlib.sha256(b).hexdigest()

def load(a):
    j,h=read(a.input_1a); c,hc=read(a.input_1c)
    if j['experiment']!='5_latent_1a_data_space_audit' or c['experiment']!='5_latent_1c_identity_direction' or j['target']!=a.target or c['target']!=a.target:raise ValueError('Wrong 1a/1c experiment or target')
    if j['source']['mode']!='fresh_from_original_sources' or j['source']['historical_result_files_read']!=[] or c['source']['historical_4_latent_outputs_read']!=[]:raise ValueError('Historical data dependency detected')
    if c['source']['sha256']!=h:raise ValueError('1c was generated from a different 1a JSON; use matching files')
    co=j['cohort']; ids=np.array(co['item_ids'],str); repeat=np.array(c['cohort']['repeat_item_ids'],str); common=set(co['common_item_ids']);lookup={v:i for i,v in enumerate(ids)}
    if len(lookup)!=len(ids) or len(set(repeat))!=len(repeat) or not set(repeat)<=common or len(repeat)!=c['cohort']['n_repeat_items']:raise ValueError('Invalid Item alignment')
    ix=np.array([lookup[k] for k in repeat]); X=np.asarray(j['reconstructed_Item_blocks']['FTIR'],float)[ix];y=np.asarray(co['actual_log10_barrer'],float)[ix];w=np.array(j['FTIR_grid_cm1'],float)
    if X.shape!=(len(repeat),len(w)) or not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(np.diff(w)<=0):raise ValueError('Invalid FTIR data')
    # 1c removes exact within-Item duplicate rows; 1a means retain them. Record affected Items.
    sid=np.asarray(j['source']['spectrum_ids'],int); inv=np.asarray(co['spectrum_to_Item_index'],int)
    if len(sid)!=len(inv) or len(set(sid))!=len(sid):raise ValueError('Invalid spectrum alignment')
    sidmap={int(s):ids[i] for s,i in zip(sid,inv)};affected=sorted({sidmap[int(s)] for s in c['cohort']['removed_spectrum_ids']} & set(repeat))
    # Ensure 1c plotted wave grid agrees with 1a.
    if not np.allclose(w,c['panel_data']['b']['wavenumber_cm1'],rtol=0,atol=1e-8):raise ValueError('1a/1c wave grid mismatch')
    return X,y,w,repeat,c['descriptive_fit'],affected,{'1a':{'path':str(a.input_1a.resolve()),'sha256':h},'1c':{'path':str(a.input_1c.resolve()),'sha256':hc},'historical_4_latent_outputs_read':[]}

def pca(Z):
    Z=Z-Z.mean(0);u,s,v=np.linalg.svd(Z,full_matrices=False);r=int(np.sum(s>s[0]*max(Z.shape)*np.finfo(float).eps))
    if r<2:raise ValueError('Degenerate centroid space')
    u,s,v=u[:,:r],s[:r],v[:r];sg=np.where(v[np.arange(r),np.argmax(np.abs(v),axis=1)]<0,-1.,1.);return u*sg,s,v*sg[:,None]

def ridge_axis(u,s,v,y,reg):
    beta=v.T@((s/(s*s+reg*s[0]**2))*(u.T@(y-y.mean())))
    n=np.linalg.norm(beta)
    if not np.isfinite(n) or n<=1e-12:raise ValueError('Degenerate property direction')
    return beta/n,beta

def overlap(A,B):return float(np.clip(np.sum((A@B.T)**2)/min(len(A),len(B)),0,1))

def score_basis(Z,V):
    S=Z@V.T;S-=S.mean(0);u,s,_=np.linalg.svd(S,full_matrices=False);r=np.sum(s>s[0]*max(S.shape)*np.finfo(float).eps) if len(s) and s[0]>0 else 0
    return u[:,:r].T

def projection(v,Q):return float(np.clip(np.sum((Q@v)**2),0,1))

def curves(Z,V,I,H,p):
    ks=[k for k in KS if k<=min(len(V),len(I))]; out={key:[] for key in ['VI','VI_parent_null','PV','PI','PV_null','PI_parent_null','VI_score','PV_score','PI_score']};sp=score_basis(Z,p[None,:]);parent_energy=projection(p,H)
    for k in ks:
        A,B=V[:k],I[:k];av,bv=score_basis(Z,A),score_basis(Z,B)
        out['VI'].append(overlap(A,B));out['VI_parent_null'].append(float(np.sum((A@H.T)**2)/len(H)))
        out['PV'].append(projection(p,A));out['PI'].append(projection(p,B));out['PV_null'].append(k/len(V));out['PI_parent_null'].append(parent_energy*k/len(H))
        for key,left,right in [('VI_score',av,bv),('PV_score',sp,av),('PI_score',sp,bv)]:out[key].append(overlap(left,right) if len(left) and len(right) else np.nan)
    return {'k':ks,**out,'identity_parent_property_energy':parent_energy}

def analyze(a,X,y,w,ids,identity,affected,source):
    spaces={};panels={};summary={};d=len(w); masks=[(w>=lo)&(w<hi) for lo,hi in zip(EDGES[:-1],EDGES[1:])]
    for mode in MODES:
        f=identity[mode];mu=np.array(f['mu']);scale=np.array(f['scale']);valid=np.array(f['valid'],bool); I=np.array(f['Q']);H=np.array(f['P']); F=np.array(f['directions'])
        if list(f['ids'])!=ids.tolist() or mu.shape!=(d,) or scale.shape!=(d,) or valid.shape!=(d,) or I.shape!=H.shape or I.shape[1]!=d or F.shape!=I.shape or np.any(scale<=0):raise ValueError('1c identity coordinate mismatch: '+mode)
        if not np.allclose(I@I.T,np.eye(len(I)),atol=1e-7) or not np.allclose(H@H.T,np.eye(len(H)),atol=1e-7) or not np.allclose((I@H.T)@(I@H.T).T,np.eye(len(I)),atol=1e-7):raise ValueError('Identity basis is not orthonormal or within PCA parent')
        Z=(X-mu)/scale;Z[:,~valid]=0;Z-=Z.mean(0);u,s,V=pca(Z);p,beta=ridge_axis(u,s,V,y,a.ridge_fraction);cv=curves(Z,V,I,H,p);k=min(a.band_k,len(V),len(I));
        energy={'Variance':np.mean(V[:k]**2,axis=0),'Identity':np.mean(I[:k]**2,axis=0),'Property':p**2}; frac=np.array([m.mean() for m in masks]);band={n:np.array([e[m].sum() for m in masks]) for n,e in energy.items()};enrich={n:np.divide(e,frac,out=np.full_like(e,np.nan),where=frac>0) for n,e in band.items()}
        q=min(10,len(V),len(I));matrix=(V[:q]@I[:q].T)**2
        # Sensitivity: omit the Items whose centroid includes removed duplicate spectra.
        # Identity basis remains frozen, so this is a centroid-weighting sensitivity only.
        keep=~np.isin(ids,affected);sens={'excluded_items':affected,'n_items':int(keep.sum())}
        if affected and keep.sum()>max(10,k):
            z=Z[keep];uu,ss,vv=pca(z);pp,_=ridge_axis(uu,ss,vv,y[keep],a.ridge_fraction);sens.update({'variance_overlap_at_k':overlap(V[:k],vv[:k]),'property_axis_abs_cosine':float(abs(p@pp)),'curves':curves(z,vv,I,H,pp)})
        spaces[mode]={'coordinate':{'mean_1c':mu,'scale_1c':scale,'valid':valid},'centroid_PCA_basis':V,'centroid_PCA_variance_ratio':s*s/np.sum(s*s),'identity_basis_ordered_orthonormal':I,'identity_fisher_directions':F,'identity_parent_PCA':H,'property_axis':p,'ridge_coefficients':beta,'ridge_alpha':a.ridge_fraction*s[0]**2,'centroid_scores':{'variance':Z@V.T,'identity':Z@I.T,'property':Z@p},'curves':cv,'wave_energy':energy,'band_energy':band,'band_enrichment':enrich,'duplicate_centroid_sensitivity':sens}
        i=MODES.index(mode)
        panels['ab'[i]]={'mode':mode,'k':cv['k'],'overlap':cv['VI'],'parent_random_expectation':cv['VI_parent_null']}
        panels['cd'[i]]={'mode':mode,'k':cv['k'],'Variance':cv['PV'],'Identity':cv['PI'],'variance_random_expectation':cv['PV_null'],'identity_parent_random_expectation':cv['PI_parent_null'],'identity_parent_ceiling':cv['identity_parent_property_energy']}
        panels['ef'[i]]={'mode':mode,'variance_indices':np.arange(1,q+1),'identity_indices':np.arange(1,q+1),'squared_cosine':matrix}
        panels['gh'[i]]={'mode':mode,'wavenumber_cm1':w,'energy':energy,'k':k}
        panels['ij'[i]]={'mode':mode,'bands':BANDS,'grid_fraction':frac,'band_energy':band,'enrichment':enrich,'k':k}
        panels['kl'[i]]={'mode':mode,'k':cv['k'],'Variance-Identity':cv['VI_score'],'Property-Variance':cv['PV_score'],'Property-Identity':cv['PI_score']}
        summary[mode]={'centroid_rank':len(V),'identity_rank':len(I),'k':k,'variance_identity_overlap':overlap(V[:k],I[:k]),'property_in_variance':projection(p,V[:k]),'property_in_identity':projection(p,I[:k]),'property_in_identity_parent':cv['identity_parent_property_energy']}
        print(mode,clean(summary[mode]),flush=True)
    return {'experiment':NAME,'target':a.target,'source':source,'parameters':{'ridge_fraction':a.ridge_fraction,'band_k':a.band_k,'dpi':DPI,'font_requested':'Arial','threads':a.threads},'cohort':{'n_items':len(ids),'item_ids':ids,'actual_log10_barrer':y,'duplicate_affected_items':affected},'FTIR_grid_cm1':w,'spaces':spaces,'summary':summary,'panel_data':panels,'plot_style':{'palette':PALETTE,'direction_colors':COLORS,'font':'Arial','dpi':DPI,'figsize':[19,13],'wavenumber_label':WAVE},'limitations':['All fits and comparisons are descriptive on the same 1c repeated-Item cohort. No new OOF R2 or evidence of property transfer is claimed.','Variance PCA is fitted to 1a Item means (between-Item variation); identity uses 1c regularized Fisher subspace in a total-covariance PCA parent. Identity top-k basis is ordered QR of Fisher directions, not individual Fisher eigenvectors.','Exact 1c scale is reused for both PCA and Ridge within each mode; standardized scale is based on 1c within+between variation, not the centroid-only scaling of 1b/1d. Results need not equal those stages.','1a centroid averages retain two exact duplicate spectra removed by 1c; affected Items are recorded and sensitivity refits omit them while keeping the saved identity basis.','Random baselines are analytic geometric expectations, not hypothesis-test p-values; identity parent ceiling is due to fixed 1c PCA cap.','Squared coefficient energy is not spectral variation or causal/property predictive importance; score overlap and coefficient overlap are different quantities.','Only FTIR has repeated spectra for the identity comparison. Other representations remain in the project and are not assigned artificial identity directions.']}

def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial unavailable; install Arial or use --allow-font-fallback for diagnostic only')
        font='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+font)
    plt.rcParams.update({'font.family':font,'font.sans-serif':[font],'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','mathtext.sf':font,'mathtext.default':'regular','axes.unicode_minus':False,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.titlecolor':INK,'font.size':10,'axes.titlesize':12,'legend.fontsize':8});return font

def draw(r,path):
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel(); cmap=LinearSegmentedColormap.from_list('overlap',['white',PALETTE['cyan'],PALETTE['slate']]); ecmap=LinearSegmentedColormap.from_list('enrichment',['white',PALETTE['gold'],PALETTE['clay']]);
    titles=['Variance vs identity','Variance vs identity','Property projection','Property projection','Pairwise direction overlap','Pairwise direction overlap','Wavenumber coefficient energy','Wavenumber coefficient energy','Band energy enrichment','Band energy enrichment','Item-score subspace overlap','Item-score subspace overlap']
    for i,t in enumerate(titles):
        key=chr(97+i);ax[i].set_title(f'({key}) {t}\n{p[key]["mode"]}',loc='left',fontweight='bold',fontsize=11);ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['left','bottom']].set_color('#CCCCCC');ax[i].grid(axis='y',alpha=.13,color=GRAY);ax[i].set_axisbelow(True)
    for i in range(2):
        z=p['ab'[i]];a=ax[i];a.plot(z['k'],z['overlap'],color=COLORS['Identity'],marker='o',label='Observed');a.plot(z['k'],z['parent_random_expectation'],color=GRAY,ls='--',label='Random in identity parent');a.set(xlabel='Top-k directions',ylabel='Mean squared cosine',ylim=(0,1.04));a.legend(frameon=False)
        z=p['cd'[i]];a=ax[2+i]
        for name,ref in [('Variance','variance_random_expectation'),('Identity','identity_parent_random_expectation')]:a.plot(z['k'],z[name],color=COLORS[name],marker='o',label=name);a.plot(z['k'],z[ref],color=COLORS[name],ls=':',alpha=.8,label=name+' random')
        a.axhline(z['identity_parent_ceiling'],color=GRAY,ls='--',label='Identity parent limit');a.set(xlabel='Top-k directions',ylabel='Property coefficient energy',ylim=(0,1.04));a.legend(frameon=False,fontsize=7)
        z=p['ef'[i]];a=ax[4+i];a.grid(False);im=a.imshow(z['squared_cosine'],cmap=cmap,vmin=0,vmax=1,aspect='auto',interpolation='nearest');a.set_xticks(np.arange(len(z['identity_indices'])),z['identity_indices']);a.set_yticks(np.arange(len(z['variance_indices'])),z['variance_indices']);a.set(xlabel='Ordered identity basis',ylabel='Centroid PC');fig.colorbar(im,ax=a,shrink=.8,label='Squared cosine')
        z=p['gh'[i]];a=ax[6+i]
        for name,col in COLORS.items():a.plot(z['wavenumber_cm1'],100*np.array(z['energy'][name]),color=col,lw=1.2,label=name)
        a.invert_xaxis();a.set(xlabel=WAVE,ylabel='Coefficient energy (%)');a.legend(frameon=False,title=f"V/I top {z['k']}")
        z=p['ij'[i]];a=ax[8+i];a.grid(False);M=np.array([z['enrichment'][k] for k in COLORS],float);vmax=max(1,float(np.nanmax(M)));im=a.imshow(M,cmap=ecmap,vmin=0,vmax=vmax,aspect='auto',interpolation='nearest');a.set_xticks(np.arange(len(z['bands'])),z['bands'],rotation=60,ha='right');a.set_yticks(np.arange(3),list(COLORS));fig.colorbar(im,ax=a,shrink=.8,label='Energy / grid fraction');
        for row in range(3):
            for col in range(len(z['bands'])):
                if np.isfinite(M[row,col]):a.text(col,row,f'{M[row,col]:.1f}',ha='center',va='center',fontsize=6,color='white' if M[row,col]>.68*vmax else INK)
        z=p['kl'[i]];a=ax[10+i]
        for name,col in [('Variance-Identity',COLORS['Identity']),('Property-Variance',COLORS['Variance']),('Property-Identity',COLORS['Property'])]:a.plot(z['k'],z[name],marker='o',color=col,label=name)
        a.set(xlabel='Top-k directions',ylabel='Score-space mean squared cosine',ylim=(0,1.04));a.legend(frameon=False,fontsize=7)
    fig.suptitle(f"5_latent | Stage 1e1: Direction overlap | {r['cohort']['n_items']} repeated Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--ridge-fraction',type=float,default=.1);p.add_argument('--band-k',type=int,default=10);p.add_argument('--input-1a',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--input-1c',type=Path,default=Path('5_latent_1c_outputs/5_latent_1c_identity_direction.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_1e1_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.band_k<1 or not np.isfinite(a.ridge_fraction) or a.ridge_fraction<=0:p.error('Invalid parameters')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r,_=read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r);payload=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'));draw(r,png);(a.out_dir/(NAME+'.json')).write_text(payload,encoding='utf-8');print('Saved:',a.out_dir.resolve(),flush=True)
if __name__=='__main__':main()
