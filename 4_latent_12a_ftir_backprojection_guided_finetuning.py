#!/usr/bin/env python3
"""12a | FTIR back-projection guided, fixed-axis LoRA adaptation.
Place beside the original 11d/11e scripts in polybench2026. Uses their actual
checkpoint, corrected PSMILES, 11c spectra and exact 11d endpoint-disjoint cells.
All teachers/axes fitted separately inside each inner/outer training split.
Requires no FTIR at structure-only inference. One PNG + one JSON (<10 MB).
"""
from pathlib import Path
import argparse, copy, json, sys, importlib.util
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_12a_ftir_backprojection_guided_finetuning'
PREV='4_latent_11e_polymer_task_specific_finetuning'
UP='4_latent_11d_matched_polymer_property_delta_learning'
METHODS=['A0_native','A1_PCA32','A2_LoRA_delta','A3_LoRA_full_FTIR','A4_LoRA_random_axis','A5_LoRA_CO2_axis']
SHORT=['Native','PCA32','LoRA Δy','Full FTIR','Random axis','CO₂ axis']
ALPHAS=(.01,.1,1.,10.)
EPS=1e-12


def load(p,n):
    if not p.is_file(): raise FileNotFoundError(f'Required existing script: {p}')
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','reference-11c','reference-11d','checkpoint','output-dir'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--threads',type=int,default=4);p.add_argument('--poly-dim',type=int,default=32);p.add_argument('--ftir-dim',type=int,default=24)
    p.add_argument('--rank',type=int,default=4);p.add_argument('--epochs',nargs='+',type=int,default=[10,25]);p.add_argument('--lr',type=float,default=.003);p.add_argument('--lora-lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=.01);p.add_argument('--delta-weight',type=float,default=1.);p.add_argument('--spectral-weight',type=float,default=1.);p.add_argument('--anchor-weight',type=float,default=.1)
    p.add_argument('--teacher-alpha',type=float,default=1.);p.add_argument('--axis-alpha',type=float,default=1.);p.add_argument('--axis-floor',type=float,default=.05,help='Floor for fixed-axis native edge RMS, relative to per-coordinate native edge RMS.')
    p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=300);p.add_argument('--self-test',action='store_true');p.add_argument('--max-cells',type=int,default=0)
    a=p.parse_args();a.epochs=sorted(set(a.epochs))
    if len(set(a.seeds))!=len(a.seeds) or min(a.epochs+[a.threads,a.poly_dim,a.ftir_dim,a.rank,a.bootstrap,a.dpi])<1 or min(a.lr,a.lora_lr,a.teacher_alpha,a.axis_alpha,a.axis_floor)<=0 or min(a.delta_weight,a.spectral_weight,a.anchor_weight,a.weight_decay)<0 or a.max_cells<0:p.error('Invalid training parameters')
    return a


def scalar_rms(x):return max(float(np.sqrt(np.mean(np.asarray(x)**2))),1e-10)


def spectral_teacher(d,t,v,tr,te,a,u,e,seed):
    """Signed training delta ridge: ΔFTIR -> Δlog10 P. The back-projected
    vector lives in the original measured spectral coordinates. Random control
    is isotropic in the same fold-local PCA space, orthogonal to its teacher.
    Test spectra are used only for retrospective diagnostics."""
    ft,fv,mp=u.fit_pca(d.F,t,v,a.ftir_dim,False)
    it=e.local_edges(d.E[tr],t);iv=e.local_edges(d.E[te],v)
    df=e.delta(ft,it);dv=e.delta(fv,iv);dy=e.delta(d.y[t],it)
    s=e.rms(df);w=u.linear_map(df/s,dy[:,None],a.teacher_alpha)[:,0]/s
    if np.linalg.norm(w)<1e-10 or len(w)<2:raise ValueError('Degenerate spectral teacher; need nonzero ridge direction and >=2 PCA dimensions.')
    q=w/np.linalg.norm(w)
    rng=np.random.default_rng(seed+91817);r=rng.normal(size=len(q));r-=q*(r@q)
    if np.linalg.norm(r)<1e-10:raise ValueError('Degenerate random axis')
    r/=np.linalg.norm(r)
    # For imputed active spectral coordinates: dFpc = dFraw @ B.
    # No inverse spectral reconstruction or causal peak interpretation.
    raw=np.zeros(d.F.shape[1]);raw[mp['cols']]=mp['B']@w
    raw_random=np.zeros_like(raw);raw_random[mp['cols']]=mp['B']@r
    result={'ft':ft,'fv':fv,'df':df,'dv':dv,'raw':raw,'raw_random':raw_random,'w':w,'directions':{},'teacher_pred':dv@w,'teacher_train':df@w}
    for k,b in [('property',q),('random',r)]:
        scale=scalar_rms(df@b);result['directions'][k]={'q':b,'train':df@b/scale,'test':dv@b/scale,'score_scale':scale}
    return result


def fixed_axis(d,t,tr,spec,a,u,e):
    """Establish a fixed native-coordinate direction by regressing training
    spectral scores on frozen Transformer deltas. The direction is not a head
    that can rotate during LoRA. Scale the native projection to unit edge RMS
    (with a floor), and retain the signed teacher orientation."""
    z0=d.native[t];mu=z0.mean(0);scale=max(e.rms(z0-mu)/np.sqrt(z0.shape[1]),1e-8)
    z=(z0-mu)/scale;it=e.local_edges(d.E[tr],t);dz=e.delta(z,it);norm=e.rms(dz)
    coeff=u.linear_map(dz/norm,spec['train'][:,None],a.axis_alpha)[:,0]
    if np.linalg.norm(coeff)<1e-10:raise ValueError('Degenerate structure-to-spectrum axis')
    direction=coeff/np.linalg.norm(coeff);native_proj=dz@direction
    denom=max(scalar_rms(native_proj),a.axis_floor*norm/np.sqrt(z.shape[1]),1e-8)
    return {'vector':direction,'scale':denom,'mu':mu,'zscale':scale,'native_alignment':e.rho(native_proj,spec['train']), 'native_mse':float(np.mean((native_proj/denom-spec['train'])**2))}


def adapt(d,t,v,tr,method,teacher,axes,a,u,e,seed):
    # A2/A3 deliberately reuse 11e training, A4/A5 differ only in fixed axis target.
    if method in (2,3):
        return e.learned(d,t,v,tr,4 if method==2 else 5,a,u,seed)
    torch.manual_seed(seed);m=copy.deepcopy(d.model).eval();targets=e.install_lora(m,a.rank)
    kind='random' if method==4 else 'property';ax=axes[kind];mu=e.as_t(ax['mu'],d);scale=ax['zscale'];zbase=e.as_t((d.native[t]-ax['mu'])/scale,d)
    vec=e.as_t(ax['vector']/ax['scale'],d);score=e.as_t(teacher['directions'][kind]['train'],d)
    dim=zbase.shape[1];head=nn.Linear(dim,1).to(d.device);ym=float(d.y[t].mean());ys=max(float(d.y[t].std()),1e-8);yy=e.as_t((d.y[t]-ym)/ys,d)
    it=torch.as_tensor(e.local_edges(d.E[tr],t),device=d.device);dy=e.delta(yy,it);dyden=dy.square().mean().clamp_min(1e-8)
    params=[p for p in m.parameters() if p.requires_grad];initial=[p.detach().clone() for p in params]
    opt=torch.optim.AdamW([{'params':params,'lr':a.lora_lr},{'params':head.parameters(),'lr':a.lr}],weight_decay=a.weight_decay)
    def enc(nodes):return (d.encode(m,nodes)-mu)/scale
    with torch.no_grad():torch.testing.assert_close(enc(t),zbase,atol=2e-5,rtol=2e-5)
    snaps={};grad=False;hist=[]
    for ep in range(1,max(a.epochs)+1):
        opt.zero_grad();z=enc(t);p=head(z).squeeze(-1);dz=e.delta(z,it)
        la=(p-yy).square().mean();ld=(e.delta(p,it)-dy).square().mean()/dyden;ls=(dz@vec-score).square().mean();anchor=(z-zbase).square().mean()
        loss=la+a.delta_weight*ld+a.spectral_weight*ls+a.anchor_weight*anchor
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite LoRA loss')
        loss.backward();grad |= any(p.grad is not None and p.grad.abs().max().item()>0 for p in params);torch.nn.utils.clip_grad_norm_(params+list(head.parameters()),1.);opt.step()
        hist.append([float(x.detach()) for x in (la,ld,ls,anchor)])
        if ep in a.epochs:
            with torch.no_grad():
                zt=enc(t);zv=enc(v);snaps[ep]={'t':zt.cpu().numpy(),'v':zv.cpu().numpy(),'head':(head(zv).squeeze(-1)*ys+ym).cpu().numpy(),'drift':float(torch.sqrt((zt-zbase).square().mean())),'loss':hist[-1]}
    if not grad or not any(not torch.equal(p.detach(),q) for p,q in zip(params,initial)):raise RuntimeError('No actual LoRA parameter update')
    return snaps,{'trainable_representation_parameters':sum(p.numel() for p in params),'trainable_head_parameters':sum(p.numel() for p in head.parameters()),'lora_targets':targets,'final_loss':hist[-1],'gradient_nonzero':grad,'fixed_axis':kind}


def features(d,tr,te,a,u,e,seed):
    t=np.unique(d.E[tr]);v=np.unique(d.E[te]);assert not np.intersect1d(t,v).size
    teacher=spectral_teacher(d,t,v,tr,te,a,u,e,seed)
    axes={k:fixed_axis(d,t,tr,s,a,u,e) for k,s in teacher['directions'].items()};out={};info={}
    for k,X,dim,standard in [(METHODS[0],d.native,None,False),(METHODS[1],d.native,a.poly_dim,False),('C',d.C,None,True),('F',d.F,a.ftir_dim,False)]:
        z,q,_=u.fit_pca(X,t,v,dim,standard);out[k]={0:{'t':z,'v':q,'drift':0.}}
    for i,k in enumerate(METHODS[2:],2):out[k],info[k]=adapt(d,t,v,tr,i,teacher,axes,a,u,e,seed+303)
    return t,v,out,info,teacher,axes


def augmented(d,t,tr,out,k,ep,e):
    z,q=out[k][ep]['t'],out[k][ep]['v'];c=out['C'][0];it=e.local_edges(d.E[tr],t)
    s=e.rms(e.delta(z,it));cs=e.rms(e.delta(c['t'],it));return np.c_[c['t']/cs,z/s],np.c_[c['v']/cs,q/s]


def run(d,grid,a,u,e):
    names=METHODS+['C','F'];keys=names+['CS_'+k for k in METHODS]+['FTIR_teacher'];shape=(len(a.seeds),len(d.E));pred={k:np.full(shape,np.nan) for k in keys};cover=np.zeros(shape,int)
    y=d.y[d.E[:,1]]-d.y[d.E[:,0]];cells=d.cells[:a.max_cells] if a.max_cells else d.cells;records=[];maps=[];drifts=defaultdict(list);transfer=defaultdict(list);alignment=defaultdict(list);geometry=defaultdict(list);fixed=defaultdict(list)
    for fi,cell in enumerate(cells):
        seed=int(cell['seed']);si=a.seeds.index(seed);tr=np.asarray(cell['train_pairs'],int);te=np.asarray(cell['test_pairs'],int)
        assert not np.intersect1d(d.E[tr],d.E[te]).size
        if 'held_out_blocks_group_ids' in cell:assert not np.isin(d.g[np.unique(d.E[tr])],cell['held_out_blocks_group_ids']).any()
        choices={k:[(ep,al) for ep in (a.epochs if k in METHODS[2:] else [0]) for al in ALPHAS] for k in names}
        loss={k:np.zeros(len(v)) for k,v in choices.items()};closs={k:np.zeros(len(choices[k])) for k in METHODS}
        if not cell['inner_pairs']:raise ValueError('No inner selection cells')
        for ii,inn in enumerate(cell['inner_pairs']):
            it=np.asarray(inn['train'],int);iv=np.asarray(inn['validation'],int)
            assert np.isin(it,tr).all() and np.isin(iv,tr).all() and not np.intersect1d(d.E[it],d.E[iv]).size
            t,v,out,_,_,_=features(d,it,iv,a,u,e,seed*10000+fi*31+ii)
            for k in names:
                for j,(ep,al) in enumerate(choices[k]):
                    z,q=out[k][ep]['t'],out[k][ep]['v'];p=e.readout(d,it,iv,t,v,z,q,al,u);loss[k][j]+=np.sum((p-y[iv])**2)
                    if k in METHODS:
                        zz,qq=augmented(d,t,it,out,k,ep,e);p=e.readout(d,it,iv,t,v,zz,qq,al,u);closs[k][j]+=np.sum((p-y[iv])**2)
        t,v,out,info,teacher,axes=features(d,tr,te,a,u,e,seed*10000+fi*31+19)
        it=e.local_edges(d.E[tr],t);iv=e.local_edges(d.E[te],v);rec={'seed':seed,'cell':cell['cell'],'n_train_edges':len(tr),'n_test_edges':len(te),'chosen':{},'adaptation':info,'native_axis_cosine':float(axes['property']['vector']@axes['random']['vector']),'axis_train':{k:{'rho':x['native_alignment'],'MSE':x['native_mse'],'projection_scale':x['scale']} for k,x in axes.items()}}
        df,dv=teacher['df'],teacher['dv'];maps.append((len(te),teacher['raw'],teacher['raw_random']));pred['FTIR_teacher'][si,te]=teacher['teacher_pred']
        for k in names:
            ep,al=choices[k][int(np.argmin(loss[k]))];z,q=out[k][ep]['t'],out[k][ep]['v'];rec['chosen'][k]={'epoch':ep,'alpha':al};pred[k][si,te]=e.readout(d,tr,te,t,v,z,q,al,u)
            if k not in METHODS:continue
            ce,ca=choices[k][int(np.argmin(closs[k]))];zz,qq=augmented(d,t,tr,out,k,ce,e);pred['CS_'+k][si,te]=e.readout(d,tr,te,t,v,zz,qq,ca,u);rec['chosen'][k].update(CS_epoch=ce,CS_alpha=ca)
            _,_,x,xe=e.prep(z,q,d.E[tr],d.E[te],t,v);w=u.linear_map(x,df,1.);p=xe@w;transfer[k].append((np.sum((p-dv)**2),np.sum(dv**2)))
            for kind,spec in teacher['directions'].items():
                w=u.linear_map(x,spec['train'][:,None],1.)[:,0];p=xe@w;alignment[(k,kind)].append((np.sum((p-spec['test'])**2),np.sum(spec['test']**2)))
            drifts[k].append(out[k][ep]['drift']);geometry[k].append((len(te),e.rho(abs(y[te]),np.linalg.norm(e.delta(q,iv),axis=1))))
            # Same fixed property axis across all native-dimensional LoRA models.
            # A0 is reconstituted directly from checkpoint; PCA is a different space.
            if k==METHODS[0] or k in METHODS[2:]:
                for kind,ax in axes.items():
                    zz=(d.native[v]-ax['mu'])/ax['zscale'] if k==METHODS[0] else q
                    pp=e.delta(zz,iv)@ax['vector']/ax['scale'];truth=teacher['directions'][kind]['test'];fixed[(k,kind)].append((np.sum((pp-truth)**2),np.sum(truth**2)))
        cover[si,te]+=1;records.append(rec)
        if (fi+1)%5==0 or fi+1==len(cells):print(f'[12a] {fi+1}/{len(cells)} cells complete',flush=True)
    mask=cover==1;complete=bool(mask.all());assert cover.max()<=1 and (complete or a.max_cells);assert all(np.isfinite(p[mask]).all() for p in pred.values())
    metrics={}
    for k,p in pred.items():
        ms=[u.metric(y[mask[i]],p[i,mask[i]]) for i in range(len(a.seeds)) if mask[i].sum()>=1];metrics[k]={'mean':{n:float(np.nanmean([m[n] for m in ms])) for n in ms[0]},'per_seed':ms}
    gain={}
    if complete:
        for k,q in [(METHODS[5],METHODS[1]),(METHODS[5],METHODS[2]),(METHODS[5],METHODS[3]),(METHODS[5],METHODS[4]),('CS_'+METHODS[5],'CS_'+METHODS[1]),('CS_'+METHODS[5],'C')]:gain[k+' vs '+q]=u.boot(y,pred[k],pred[q],d.E,a)
    def skill(v):
        m=np.sum(v,axis=0);return float(1-m[0]/max(m[1],EPS))
    def pool_map(i):
        W=np.stack([x[i] for x in maps]);W/=np.maximum(np.linalg.norm(W,axis=1,keepdims=True),EPS);weights=[x[0] for x in maps];return {'energy':np.average(W**2,axis=0,weights=weights),'signed_mean':np.average(W,axis=0,weights=weights),'sign_agreement':np.average(np.sign(W),axis=0,weights=weights),'top_wavenumbers':grid[np.argsort(np.average(W**2,axis=0,weights=weights))[-12:][::-1]]}
    return {'stage':STAGE,'revision':'v1.0','config':vars(a),'source':d.source,'groups':d.g,'pairs':d.E,'observed_delta':y,'OOF_predictions':pred,'coverage':cover,'metrics':metrics,'paired_gains':gain,'ftir_full_transfer':{k:skill(x) for k,x in transfer.items()},'spectral_score_transfer':{k:{s:skill(alignment[(k,s)]) for s in ['property','random']} for k in METHODS},'fixed_axis_transfer':{k:{s:skill(fixed[(k,s)]) for s in ['property','random']} for k in [METHODS[0]]+METHODS[2:]},'latent_drift':{k:float(np.mean(x)) for k,x in drifts.items()},'local_geometry':{k:float(np.nanmean([r for _,r in x])) for k,x in geometry.items()},'spectral_grid':grid,'backprojection':{'property':pool_map(1),'random':pool_map(2)},'cells':records,'checks':{'complete_every_pair_once_per_seed':complete,'endpoint_disjoint_outer_inner':True,'inner_subset_outer_train':True,'actual_lora_update_checked':True,'all_evaluated_predictions_finite':True,'teacher_axes_fit_on_train_only':True},'protocol':{'teacher':'FTIR PCA24 on train endpoints; signed ΔFTIR ridge to Δlog10 CO2; raw linear coefficient B @ w. Random axis orthogonal in same PCA space; scores normalized by training edge RMS. Teacher regularization fixed a priori.','axis':'Fit signed spectral-score ridge using native transformer train deltas; use normalized coefficient as FIXED latent projection. No learnable auxiliary head for A4/A5: LoRA itself must alter the projection. A4/A5 identical optimization, seeds, loss weight and parameter budget. Random spectral directions may map to correlated structure axes; their cosine recorded.','comparison':'A2 and A3 reuse 11e E4 and E5, respectively. A0/A1 frozen; C and F measured comparators. All downstream delta Ridge alpha and LoRA epoch chosen by nested endpoint-disjoint CV; C+S tunes independently. Full FTIR and scalar teachers differ in head capacity, hence A5 vs A4 is primary direction-specific contrast.','evaluation':'Primary: held-out delta zero-skill vs A4/A2; secondary MAE, direction accuracy, C+S fusion, global FTIR recovery, fixed projection and refitted spectral score probes. FTIR teacher predictions are measured-spectrum oracle/comparator, not available to structure-only inference. Fixed-axis skill can be negative.','limits':'Backprojection is a linear model sensitivity, not an inverse physical mechanism. Nominally paired groups; repeated matched edges and bootstrap dependent; no causal/external validation. Spectral target uses training CO2 labels, so gains are incremental inductive bias, not independent new labels. No generalization to unseen families asserted.'}}


def plot(r,path,dpi):
    fig,axs=plt.subplots(3,3,figsize=(16,12),layout='constrained');ax=axs.ravel();fig.suptitle('4_latent_12a | FTIR back-projection guided LoRA',fontsize=17,fontweight='bold');m=r['metrics'];colors=['#89939d','#527ba3','#7d8898','#6f9aab','#c49a55','#258a78'];x=np.arange(6)
    def title(i,t):ax[i].set_title(chr(97+i)+'  '+t,loc='left',fontweight='bold')
    def bars(i,metric):
        names=METHODS+['C','F'];ax[i].bar(range(8),[m[k]['mean'][metric] for k in names],color=colors+['#b68b51','#8b77a6']);ax[i].set_xticks(range(8),SHORT+['RDKit','FTIR'],rotation=35,ha='right');ax[i].axhline(0,color='.5',lw=.8)
    title(0,'FTIR → CO₂: train-only back-projection');g=r['spectral_grid'];b=r['backprojection'];ax[0].plot(g,b['property']['energy'],label='CO₂ direction');ax[0].plot(g,b['random']['energy'],label='Random control',alpha=.8);ax[0].invert_xaxis();ax[0].set(xlabel='Wavenumber (cm⁻¹)',ylabel='Normalized coefficient energy');ax[0].legend(fontsize=8)
    title(1,'Matched ΔCO₂ | held-out zero-skill');bars(1,'zero_skill');title(2,'Matched ΔCO₂ | MAE');bars(2,'MAE');ax[2].set_ylabel('log10 Barrer')
    title(3,'Paired gain | property axis vs controls');gain=r['paired_gains'];
    if gain:
        labels=['Frozen PCA','LoRA Δy','Full FTIR','Random axis','C+PCA','RDKit only'];
        for i,(k,v) in enumerate(gain.items()):lo,hi=v['CI95'];ax[3].plot([lo,hi],[i,i],color='#258a78');ax[3].plot(v['gain'],i,'o',color='#258a78')
        ax[3].set_yticks(range(6),labels);ax[3].invert_yaxis();ax[3].axvline(0,color='.5');ax[3].set_xlabel('Δ zero-skill (endpoint bootstrap)')
    else:ax[3].text(.5,.5,'Diagnostic subset: no bootstrap CI',ha='center',transform=ax[3].transAxes)
    title(4,'Held-out spectral score | refitted probe');v=r['spectral_score_transfer'];
    for j,k in enumerate(['property','random']):ax[4].bar(x+(j-.5)*.35,[v[n][k] for n in METHODS],.35,label=k)
    ax[4].set_xticks(x,SHORT,rotation=35,ha='right');ax[4].axhline(0,color='.5');ax[4].legend(fontsize=8);ax[4].set_ylabel('Zero-skill')
    title(5,'Fixed native axis | held-out spectral score');v=r['fixed_axis_transfer'];ks=[METHODS[0]]+METHODS[2:];xx=np.arange(len(ks))
    for j,k in enumerate(['property','random']):ax[5].bar(xx+(j-.5)*.35,[v[n][k] for n in ks],.35,label=k)
    ax[5].set_xticks(xx,[SHORT[0]]+SHORT[2:],rotation=35,ha='right');ax[5].axhline(0,color='.5');ax[5].legend(fontsize=8);ax[5].set_ylabel('Zero-skill')
    title(6,'RDKit + Transformer | held-out ΔCO₂');ax[6].bar(x,[m['CS_'+k]['mean']['zero_skill'] for k in METHODS],color=colors);ax[6].axhline(m['C']['mean']['zero_skill'],ls='--',color='#b68b51',label='RDKit');ax[6].set_xticks(x,SHORT,rotation=35,ha='right');ax[6].legend(fontsize=8)
    title(7,'Full FTIR recovery vs latent drift');v=r['ftir_full_transfer'];ax[7].bar(x,[v[k] for k in METHODS],color=colors);ax[7].axhline(0,color='.5');ax[7].set_xticks(x,SHORT,rotation=35,ha='right');ax[7].set_ylabel('Full FTIR delta zero-skill');t=ax[7].twinx();t.plot(x,[r['latent_drift'][k] for k in METHODS],'ko--',ms=4);t.set_ylabel('Training latent RMS drift')
    title(8,'Signed ΔCO₂ | OOF predictions');p=r['OOF_predictions'];y=r['observed_delta'];
    for k,c in [(METHODS[2],colors[2]),(METHODS[4],colors[4]),(METHODS[5],colors[5])]:
        pp=p[k];n=np.isfinite(pp).sum(0);avg=np.divide(np.nansum(pp,0),n,out=np.full(len(y),np.nan),where=n>0);ax[8].scatter(y,avg,s=16,alpha=.55,label=SHORT[METHODS.index(k)],color=c)
    lim=max(np.max(abs(y)),.1);ax[8].plot([-lim,lim],[-lim,lim],'k--',lw=.8);ax[8].set(xlabel='Observed Δlog10 P',ylabel='Mean OOF prediction');ax[8].legend(fontsize=8)
    fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig)


def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;e=load(root/(PREV+'.py'),'up11e12a');u=load(root/(UP+'.py'),'up11d12a');a.device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(a.threads);torch.backends.mha.set_fastpath_enabled(False)
    out=Path(a.output_dir) if a.output_dir else root/('4_latent_12a_self_test_outputs' if a.self_test else '4_latent_12a_diagnostic_outputs' if a.max_cells else '4_latent_12a_outputs');out.mkdir(parents=True,exist_ok=True)
    if a.self_test:a.seeds=a.seeds[:1];a.epochs=[2,4];a.poly_dim=8;a.ftir_dim=5;a.bootstrap=min(a.bootstrap,100);a.dpi=min(a.dpi,100)
    with threadpool_limits(limits=a.threads):
        if a.self_test:d=e.mock(a,u);grid=np.linspace(600,3600,d.F.shape[1])
        else:
            d=e.read_data(a,root,u);p=u.locate(root,a.reference_11c,'4_latent_11c_outputs',e.CSTAGE+'.json');grid=np.asarray(e.read_json(p)['spectral_grid'],float)
        if len(grid)!=d.F.shape[1] or not np.isfinite(grid).all():raise ValueError('Spectral grid mismatch')
        r=run(d,grid,a,u,e);blob=json.dumps(u.plain(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
        if len(blob)>10_000_000:raise RuntimeError(f'JSON limit exceeded: {len(blob)} bytes')
        p=out/(STAGE+'.json');tmp=p.with_suffix('.tmp');tmp.write_bytes(blob);tmp.replace(p);plot(r,out/(STAGE+'.png'),a.dpi);print(f'[12a] {p} | {len(blob)/1e6:.3f} MB',flush=True)

if __name__=='__main__':main()
