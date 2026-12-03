#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""15c: CO2 nonlinear virtual deformation. ORACLE diagnosis, not generalization.
Requires numpy, scipy, torch, matplotlib. Reads the 15b JSON directly.
"""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='4_latent_15c_nonlinear_virtual_deformation'
REF='4_latent_15b_minimum_virtual_deformation'
MODS=['FTIR','RDKit','Polymer']
COLORS=['#527da6','#b88e52','#258879']
def num(x): return np.round(np.asarray(x),6).tolist()
def r2(y,p): return float(1-np.mean((y-p)**2)/np.var(y))
def rms(x): return float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
def rho(x,y):
    x=rankdata(x); y=rankdata(y); x-=x.mean(); y-=y.mean(); den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/den) if den>1e-10 else None

def erank(x):
    v=np.linalg.svd(x-x.mean(0),compute_uv=False)**2
    if v.sum()<1e-12: return 0.,0
    p=v/v.sum(); q=p[p>1e-15]
    return float(np.exp(-np.sum(q*np.log(q)))),int(np.searchsorted(np.cumsum(p),.9)+1)
def neighbors(x,k):
    d=squareform(pdist(x)); np.fill_diagonal(d,np.inf); return np.argsort(d,axis=1)[:,:k]
def edges(x,k):
    n=neighbors(x,k); return np.unique(np.sort(np.c_[np.repeat(np.arange(len(x)),k),n.ravel()],axis=1),axis=0).T

def avg(xs):
    v=[x for x in xs if x is not None and np.isfinite(x)]; return float(np.mean(v)) if v else None
class Head(nn.Module):
    def __init__(self,d,h,kind):
        super().__init__(); self.lin=nn.Linear(d,1); self.net=nn.Sequential(nn.Linear(d,h),nn.Tanh() if kind=='tanh' else nn.Softplus(),nn.Linear(h,1))
    def forward(self,x): return (self.lin(x)+self.net(x)).flatten()
def fit(z,y,seed,kind,a):
    torch.manual_seed(seed); h=Head(z.shape[1],a.hidden,kind); opt=torch.optim.AdamW(h.parameters(),lr=.01,weight_decay=.05)
    for _ in range(a.head_steps):
        opt.zero_grad(); loss=(h(z)-y).square().mean(); loss.backward(); opt.step()
    h.eval()
    for p in h.parameters(): p.requires_grad_(False)
    return h

def gradient(h,z):
    q=z.detach().clone().requires_grad_(True); return torch.autograd.grad(h(q).sum(),q)[0].detach()
@torch.no_grad()
def ray_control(h,z,y,g,target):
    # First-order minimum norm correction. Actual nonlinear R2 is checked.
    r=y-h(z); ray=r[:,None]*g/(g.square().sum(1,keepdim=True)+1e-8); var=y.var(unbiased=False)
    def score(s): return float(1-(h(z+s*ray)-y).square().mean()/var)
    best=(score(0.),0.)
    if best[0]>=target: return torch.zeros_like(z),best[0],True
    for s in np.linspace(.025,4,160):
        s=float(s); v=score(s)
        if v>best[0]: best=(v,s)
        if v>=target:
            lo=s-.025; hi=s
            for _ in range(20):
                mid=(lo+hi)/2
                if score(mid)>=target: hi=mid
                else: lo=mid
            return hi*ray,score(hi),True
    return best[1]*ray,best[0],False

def solve(h,z,y,ij,beta,a,ray):
    i,j=ij; d0=(z[i]-z[j]).square().sum(1).sqrt().clamp_min(1e-6); var=y.var(unbiased=False)
    def loss(d):
        zz=z+d; e=(h(zz)-y).square().mean()/var; s=d.square().sum(1).mean()
        geom=(((zz[i]-zz[j]).square().sum(1).clamp_min(1e-12).sqrt()-d0)/d0).square().mean()
        return e,s,geom
    @torch.no_grad()
    def assess(d):
        e,s,g=loss(d); return float(1-e),float(s+beta*g),float(s),float(g)
    best=None; fallback=None; trace=[]
    def consider(d):
        nonlocal best,fallback
        v=assess(d)
        if fallback is None or v[0]>fallback[0][0]: fallback=(v,d.detach().clone())
        if v[0]>=a.target_r2-1e-7 and (best is None or v[1]<best[0][1]): best=(v,d.detach().clone())
        return v
    zero=torch.zeros_like(z)
    if consider(zero)[0]>=a.target_r2: return zero,True,trace
    for start_id,start in enumerate((zero,ray)):
        d=nn.Parameter(start.clone()); consider(d); opt=torch.optim.Adam([d],lr=.02)
        for pen in (10.,100.,1000.,10000.):
            for step in range(a.shift_steps):
                opt.zero_grad(); e,s,g=loss(d)
                obj=s+beta*g+pen*torch.relu(e-max(0.,1-a.target_r2-.0005)).square(); obj.backward(); opt.step()
                if step%5==0 or step==a.shift_steps-1: v=consider(d)
            trace.append({'start':start_id,'penalty':pen,'R2':v[0],'rms':float(np.sqrt(v[2])),'strain':v[3]})
    return (best or fallback)[1],best is not None,trace

def metrics(z,y,p,d,g,ij,k):
    zz=z+d; r=y-p; u=g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-10); signed=np.sum(d*u,axis=1); orth=d-signed[:,None]*u
    A=np.c_[np.ones(len(y)),y,r,np.abs(r)]; res=d-A@np.linalg.lstsq(A,d,rcond=None)[0]
    energy=np.sum(d*d); e0=np.linalg.norm(z[ij[0]]-z[ij[1]],axis=1); e1=np.linalg.norm(zz[ij[0]]-zz[ij[1]],axis=1)
    rank,rank90=erank(d); n0=neighbors(z,k); n1=neighbors(zz,k)
    out={'rms_shift':rms(d),'relative_shift':rms(d)/rms(z),'effective_rank':rank,'rank90':rank90,'RSA_original':rho(pdist(z),pdist(zz)),
         'knn_overlap':float(np.mean([len(set(x)&set(v))/k for x,v in zip(n0,n1)])), 'local_strain':float(np.mean(((e1-e0)/np.maximum(e0,1e-6))**2)),
         'covariance_change':float(np.linalg.norm(np.cov(zz,rowvar=False)-np.cov(z,rowvar=False))/np.linalg.norm(np.cov(z,rowvar=False))),
         'gradient_parallel_fraction':float(np.sum(signed*signed)/energy) if energy>1e-12 else None,'residual_conditioned_fraction':float(np.sum(res*res)/energy) if energy>1e-12 else None,
         'signed_residual_rho':rho(signed,r),'shift_abs_residual_rho':rho(np.linalg.norm(d,axis=1),np.abs(r)), 'mean_gradient_norm':float(np.mean(np.linalg.norm(g,axis=1))),
         'shift_by_Item':num(np.linalg.norm(d,axis=1)), 'signed_shift_by_Item':num(signed)}
    return out,res,orth

def load(a):
    if a.self_test:
        rng=np.random.default_rng(44); y=rng.normal(size=40); X={}
        for m in MODS:
            z=rng.normal(size=(40,8)); z[:,0]+=.7*y; z-=z.mean(0); X[m]=np.linalg.svd(z,full_matrices=False)[0]*np.sqrt(39)
        return list(map(str,range(40))),y,X,{}, {'synthetic':True}
    root=Path(__file__).resolve().parent; p=Path(a.reference_json) if a.reference_json else root/'4_latent_15b_outputs'/(REF+'.json')
    if not p.exists() and not a.reference_json: p=root/(REF+'.json')
    d=json.loads(p.read_text(encoding='utf-8')); assert d['experiment']==REF and d['oracle_only'] and d['parameters']['target']=='CO2'
    ids=list(map(str,d['cohort']['Item'])); y=np.array(d['cohort']['actual_log10']); m=d['analysis'][str(a.dim)]['modalities']; X={k:np.array(m[k]['Z_original']) for k in MODS}
    if len(set(ids))!=len(ids) or len(y)!=len(ids) or any(x.shape!=(len(ids),a.dim) or not np.isfinite(x).all() for x in X.values()): raise ValueError('Invalid matched cohort')
    linear={k:m[k]['thresholds'].get(str(a.target_r2),{}).get('covariance_preserving',{}).get('rms_shift') for k in MODS}
    return ids,y,X,linear,{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'15b_provenance':d.get('provenance',{})}

def consistency(cache):
    out={}
    for k,rs in cache.items():
        pairs=[]
        for a,b in itertools.combinations(rs,2):
            if not a['ok'] or not b['ok']: continue
            row={'a':a['id'],'b':b['id'],'cross_architecture':a['kind']!=b['kind']}
            for q in ('delta','conditioned','orthogonal','ray'):
                row[q+'_RSA']=rho(pdist(a[q]),pdist(b[q])) if rms(a[q])>1e-8 and rms(b[q])>1e-8 and (q!='ray' or (a['ray_ok'] and b['ray_ok'])) else None
            pairs.append(row)
        out[k]=pairs
    return out

def plot(rs,summary,linear,y,a,path):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
    fig,axes=plt.subplots(3,2,figsize=(11,14),layout='constrained'); axes=axes.ravel(); x=np.arange(3); beta=max(a.geometry_weights)
    def get(m,label='true',b=beta): return summary[f'{m}|{label}|{b:g}']
    def v(m,k,label='true',b=beta): return get(m,label,b)['metrics'][k]
    def bars(ax,series,title,ylabel):
        w=.8/len(series)
        for j,(lab,vs,c) in enumerate(series): ax.bar(x+(j-(len(series)-1)/2)*w,[np.nan if t is None else t for t in vs],w*.93,label=lab,color=c)
        ax.set_xticks(x,MODS); ax.set_title(title,loc='left'); ax.set_ylabel(ylabel); ax.legend(fontsize=8)
    bars(axes[0],[('Original MLP',[get(m)['base_R2'] for m in MODS],'#9ca3af'),('True optimized',[get(m)['final_R2'] for m in MODS],'#258879'),('Shuffled optimized',[get(m,'shuffled')['final_R2'] for m in MODS],'#b88e52')],'A | Target attainment (all runs)','Oracle R²'); axes[0].axhline(a.target_r2,c='k',ls='--',lw=.7)
    bars(axes[1],[('15b linear',[linear.get(m) for m in MODS],'#9ca3af')]+[(f'β={b:g}',[v(m,'rms_shift',b=b) for m in MODS],COLORS[j%3]) for j,b in enumerate(a.geometry_weights)]+[('Gradient ray',[get(m)['ray_rms_feasible'] for m in MODS],'#c59a9a')],'B | Shift cost (feasible runs)','RMS vector shift')
    bars(axes[2],[('True',[v(m,'effective_rank') for m in MODS],'#258879'),('Shuffled',[v(m,'effective_rank','shuffled') for m in MODS],'#b88e52')],'C | Effective rank of deformation','Effective rank'); axes[2].axhline(1,c='k',ls='--',lw=.7)
    bars(axes[3],[('Gradient-parallel',[v(m,'gradient_parallel_fraction') for m in MODS],'#527da6'),('Residual-conditioned',[v(m,'residual_conditioned_fraction') for m in MODS],'#258879'),('kNN retained',[v(m,'knn_overlap') for m in MODS],'#b88e52')],'D | Gradient and geometry controls','Fraction'); axes[3].set_ylim(0,1.05)
    bars(axes[4],[(lab,[get(m)['consistency'][q] for m in MODS],c) for lab,q,c in [('Raw','delta_RSA','#527da6'),('Conditioned','conditioned_RSA','#258879'),('Orthogonal','orthogonal_RSA','#b88e52'),('Gradient ray','ray_RSA','#9ca3af')]]+[('Shuffled conditioned',[get(m,'shuffled')['consistency']['conditioned_RSA'] for m in MODS],'#c59a9a')],'E | Cross-head consistency','Distance RSA'); axes[4].axhline(0,c='k',lw=.7)
    for m,c in zip(MODS,COLORS):
        ds=[r['metrics']['shift_by_Item'] for r in rs if r['modality']==m and r['label']=='true' and r['beta']==beta and r['feasible']]
        if ds: axes[5].scatter(y,np.mean(ds,axis=0),s=17,alpha=.65,c=c,label=m)
    axes[5].set(xlabel='Observed log10 CO2 permeability',ylabel='Mean shift norm',title='F | Polymer-level deformation'); axes[5].legend(fontsize=8)
    for ax in axes: ax.set_box_aspect(1)
    fig.suptitle(f'4_latent_15c | Nonlinear virtual deformation | CO2 | {len(y)} polymers\nORACLE ONLY: target-informed coordinates; β={beta:g} unless indicated',fontweight='bold',fontsize=14)
    fig.savefig(path,dpi=600,facecolor='white'); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--target',choices=['CO2'],default='CO2'); p.add_argument('--reference-json'); p.add_argument('--out-dir'); p.add_argument('--dim',type=int,default=24); p.add_argument('--target-r2',type=float,default=.95); p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026]); p.add_argument('--heads',nargs='+',choices=['tanh','softplus'],default=['tanh','softplus']); p.add_argument('--geometry-weights',type=float,nargs='+',default=[0.,5.]); p.add_argument('--hidden',type=int,default=12); p.add_argument('--head-steps',type=int,default=120); p.add_argument('--shift-steps',type=int,default=80,help='steps per penalty stage and start'); p.add_argument('--knn',type=int,default=5); p.add_argument('--threads',type=int,default=4); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: a.seeds=[40,42]; a.heads=['tanh']; a.head_steps=40; a.shift_steps=25
    if not 0<a.target_r2<1 or min(a.geometry_weights)<0 or min(a.head_steps,a.shift_steps,a.knn,a.threads)<1: p.error('invalid parameters')
    torch.set_num_threads(a.threads); ids,y,X,linear,prov=load(a); yz=(y-y.mean())/y.std(); n=len(y)
    if a.knn>=n or not np.isfinite(yz).all(): raise ValueError('invalid kNN or target')
    out=Path(a.out_dir or ('15c_synthetic_outputs' if a.self_test else '4_latent_15c_outputs')); out.mkdir(parents=True,exist_ok=True)
    # Same shuffled target across heads/seeds, so cross-head stability is comparable.
    fixed_perm=np.random.default_rng(7741).permutation(n).tolist(); perm={str(s):fixed_perm for s in a.seeds}; rs=[]; cache={}
    for m,Z in X.items():
        z=torch.tensor(Z,dtype=torch.float32); ei=edges(Z,a.knn); ij=tuple(torch.tensor(e) for e in ei)
        for seed,kind,label in itertools.product(a.seeds,a.heads,['true','shuffled']):
            ya=yz if label=='true' else yz[perm[str(seed)]]; yt=torch.tensor(ya,dtype=torch.float32); h=fit(z,yt,seed,kind,a); p0=h(z).detach().numpy().astype(float); gt=gradient(h,z); g=gt.numpy().astype(float); ray,rr,rok=ray_control(h,z,yt,gt,a.target_r2); R=ray.numpy().astype(float)
            for beta in a.geometry_weights:
                d,ok,trace=solve(h,z,yt,ij,beta,a,ray); D=d.numpy().astype(float); pred=h(z+d).detach().numpy().astype(float); met,res,orth=metrics(Z,ya,p0,D,g,ei,a.knn)
                rid=f'{m}/{label}/{kind}/{seed}/{beta:g}'; key=f'{m}|{label}|{beta:g}'
                rec={'id':rid,'modality':m,'label':label,'kind':kind,'seed':seed,'beta':beta,'base_R2':r2(ya,p0),'final_R2':r2(ya,pred),'feasible':bool(ok),'metrics':met,'ray':{'R2':rr,'feasible':bool(rok),'rms_shift':rms(R),'effective_rank':erank(R)[0]},'base_pred_standardized':num(p0),'final_pred_standardized':num(pred),'delta':num(D),'gradient_ray_delta':num(R),'head_state':{k:num(v.detach().numpy()) for k,v in h.state_dict().items()},'trace':trace}
                rs.append(rec); cache.setdefault(key,[]).append({'id':rid,'kind':kind,'ok':ok,'delta':D,'conditioned':res,'orthogonal':orth,'ray':R,'ray_ok':rok})
                print(f'{rid}: {rec["base_R2"]:.3f} -> {rec["final_R2"]:.3f}, feasible={ok}, rank={met["effective_rank"]:.2f}',flush=True)
    con=consistency(cache); summary={}; cross=[]
    for key in cache:
        q=[r for r in rs if f'{r["modality"]}|{r["label"]}|{r["beta"]:g}'==key]; f=[r for r in q if r['feasible']]
        summary[key]={'n':len(q),'n_feasible':len(f),'n_already_above_target':sum(r['base_R2']>=a.target_r2 for r in q),'base_R2':avg([r['base_R2'] for r in q]),'final_R2':avg([r['final_R2'] for r in q]),'n_ray_feasible':sum(r['ray']['feasible'] for r in q),'ray_rms_feasible':avg([r['ray']['rms_shift'] for r in q if r['ray']['feasible']]),'metrics':{k:avg([r['metrics'][k] for r in f]) for k in ('rms_shift','effective_rank','rank90','gradient_parallel_fraction','residual_conditioned_fraction','knn_overlap','RSA_original','local_strain','mean_gradient_norm','covariance_change')},'consistency':{k:avg([r[k] for r in con[key]]) for k in ('delta_RSA','conditioned_RSA','orthogonal_RSA','ray_RSA')}}
    for seed,kind,beta,label in itertools.product(a.seeds,a.heads,a.geometry_weights,['true','shuffled']):
        q=[r for r in rs if (r['seed'],r['kind'],r['beta'],r['label'])==(seed,kind,beta,label) and r['feasible']]
        for u,v in itertools.combinations(q,2): cross.append({'seed':seed,'kind':kind,'beta':beta,'label':label,'modalities':[u['modality'],v['modality']],'shift_norm_rho':rho(u['metrics']['shift_by_Item'],v['metrics']['shift_by_Item']),'signed_shift_rho':rho(u['metrics']['signed_shift_by_Item'],v['metrics']['signed_shift_by_Item'])})
    payload={'experiment':NAME,'oracle_only':True,'parameters':vars(a),'provenance':prov,'cohort':{'Item':ids,'actual_log10':num(y),'target_mean':float(y.mean()),'target_std':float(y.std())},'linear_reference':linear,'permutations':perm,'summary':summary,'runs':rs,'cross_head_pairwise':con,'cross_modal':cross,'limitations':['Both frozen head fit and deformation use entire cohort labels; not unseen-polymer performance.','Penalty search is approximate, not a proven global minimum.','Effective rank can be caused by gradients alone. Residual conditioning is linear, not an independence test.','One fixed shuffled target shared across seeds and heads for comparability; not a permutation significance test. Shuffled heads are refitted, so gradient scale and baseline fit can differ.','Linear and nonlinear shift costs depend on head scale.','No new physical information or inductive recoverability is established.']}
    raw=json.dumps(payload,separators=(',',':'),allow_nan=False); size=len(raw.encode());
    if size>10_000_000: raise RuntimeError(f'JSON exceeds 10 MB ({size} bytes); reduce seeds or beta values')
    (out/(NAME+'.json')).write_text(raw,encoding='utf-8'); plot(rs,summary,linear,y,a,out/(NAME+'.png')); print(f'Done: {out}; JSON {size:,} bytes; PNG 600 dpi')
if __name__=='__main__': main()
