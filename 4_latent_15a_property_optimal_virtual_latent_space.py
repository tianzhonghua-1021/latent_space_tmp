#!/usr/bin/env python
"""15a: label-informed ORACLE latent space construction, NOT unseen-polymer prediction.
Reads polymer-level log10 targets from 14f JSON (or explicit CSV). No actual modality
features are used. All target-aware diagnostics are descriptive, not independent validation.
Final coordinates for every run and threshold coordinates for the first initialization
of every configuration are stored as readable rounded arrays (or lossless compressed
float32 arrays, see encoding). All runs retain threshold metrics and trajectories.
"""
import argparse, base64, json, hashlib, zlib, time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='4_latent_15a_property_optimal_virtual_latent_space'
THRESHOLDS=[.3,.5,.7,.9,.95]
COL={'linear':'#4779a9','mlp':'#308e85','prediction':'#4779a9','geometry':'#308e85','random':'#969da5','label_only':'#c57d57','label_noise':'#8775a5','shuffled':'#a9a9a9'}

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default='CO2')
    p.add_argument('--reference-json',type=Path,default=None)
    p.add_argument('--targets-csv',type=Path,default=None,help='CSV with Item and target column; default expects log10 values')
    p.add_argument('--target-column',default='actual')
    p.add_argument('--target-scale',choices=['log10','raw'],default='log10',help='CSV only')
    p.add_argument('--dims',type=int,nargs='+',default=[24])
    p.add_argument('--heads',choices=['linear','mlp'],nargs='+',default=['linear','mlp'])
    p.add_argument('--regimes',choices=['prediction','geometry'],nargs='+',default=['prediction','geometry'])
    p.add_argument('--restarts',type=int,default=20)
    p.add_argument('--seed',type=int,default=40)
    p.add_argument('--max-steps',type=int,default=600)
    p.add_argument('--stop-r2',type=float,default=.95)
    p.add_argument('--lr',type=float,default=.02)
    p.add_argument('--geometry-weight',type=float,default=.25)
    p.add_argument('--variance-weight',type=float,default=.05)
    p.add_argument('--covariance-weight',type=float,default=.02)
    p.add_argument('--drift-weight',type=float,default=.001)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--out-dir',type=Path,default=None)
    p.add_argument('--self-test',action='store_true')
    return p.parse_args()

def load(a,root):
    if a.self_test:
        rng=np.random.default_rng(77); y=rng.normal(size=36); y[0]=-4
        return np.array([str(i) for i in range(len(y))]),y,{'synthetic':True}
    if a.targets_csv:
        import csv
        path=a.targets_csv.resolve()
        with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        items=[str(r['Item']).strip() for r in rows]; y=np.array([float(r[a.target_column]) for r in rows])
        if a.target_scale=='raw':
            if np.any(y<=0): raise ValueError('Raw permeability must be positive.')
            y=np.log10(y)
    else:
        path=a.reference_json or root/'4_latent_14f_outputs'/'4_latent_14f_residual_learnability_audit.json'
        if not path.exists() and not a.reference_json: path=root/'4_latent_14f_residual_learnability_audit.json'
        path=path.resolve()
        data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('target')!=a.target: raise ValueError('Reference target does not match --target.')
        rows=data['polymer_predictions']; items=[str(r['Item']).strip() for r in rows]; y=np.array([float(r['actual']) for r in rows])
        if data.get('cohort',{}).get('n_polymers',len(items))!=len(items): raise ValueError('Cohort size mismatch.')
    if len(set(items))!=len(items) or not all(items) or not np.isfinite(y).all() or np.std(y)<1e-12: raise ValueError('Need unique Item IDs and finite, nonconstant targets.')
    idx=np.argsort(items); return np.asarray(items)[idx],y[idx],{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':'CSV' if a.targets_csv else '14f polymer_predictions.actual (log10, rounded to six decimals)'}

def r2(y,p): return float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2))
def rho(a,b):
    if np.std(a)<1e-12 or np.std(b)<1e-12:return None
    v=float(spearmanr(a,b).statistic);return v if np.isfinite(v) else None

def encode(x):
    x=np.ascontiguousarray(x,dtype='<f4')
    return {'shape':list(x.shape),'encoding':'base64+zlib+float32-le-C-order','data':base64.b64encode(zlib.compress(x.tobytes(),6)).decode('ascii')}

def geometry(z,y):
    z=np.asarray(z,dtype=float);y=np.asarray(y,dtype=float); n,d=z.shape
    c=z-z.mean(0); ev=np.linalg.eigvalsh(c.T@c/max(n-1,1)).clip(0)[::-1]; e=ev/(ev.sum()+1e-15)
    dz=pdist(z); dy=pdist(y[:,None]); dist=squareform(dz); np.fill_diagonal(dist,np.inf)
    k=min(5,n-1); nei=np.argsort(dist,axis=1)[:,:k]; gap=np.abs(y[:,None]-y[nei]).mean()
    null=np.mean(dy)
    # descriptive, low-capacity linear readout (no held-out claim)
    p=np.column_stack([np.ones(n),z])@np.linalg.lstsq(np.column_stack([np.ones(n),z]),y,rcond=1e-8)[0]
    return {'distance_spearman':rho(dz,dy),'knn5_target_gap_ratio':float(gap/null),'effective_rank':float(np.exp(-np.sum(e[e>0]*np.log(e[e>0])))), 'participation_ratio':float(1/(np.sum(e*e)+1e-15)), 'pc1_variance_fraction':float(e[0]),'variance_fraction':e.tolist(),'mean_coordinate_variance':float(np.var(z,axis=0).mean()),'linear_readout_R2_in_sample':r2(y,p)}

def fit(a,dim,head,regime,seed,y,shuffled,keep_checkpoints=False):
    rng=np.random.default_rng(seed); z0=rng.normal(size=(len(y),dim)).astype('float32'); z0=(z0-z0.mean(0))/z0.std(0).clip(1e-6)
    assigned=y.copy(); perm=np.arange(len(y))
    if shuffled:
        perm=np.random.default_rng(seed+92017).permutation(len(y)); assigned=y[perm]
    torch.manual_seed(seed); z=nn.Parameter(torch.tensor(z0)); zinit=z.detach().clone(); target=torch.tensor(assigned,dtype=torch.float32)
    net=nn.Linear(dim,1) if head=='linear' else nn.Sequential(nn.Linear(dim,32),nn.Tanh(),nn.Linear(32,1))
    opt=torch.optim.Adam([z]+list(net.parameters()),lr=a.lr)
    ii,jj=torch.triu_indices(len(y),len(y),offset=1); dy=(target[ii]-target[jj]).abs(); dy=dy/(dy.square().mean().sqrt()+1e-8)
    eye=torch.eye(dim); thresholds=sorted(set([t for t in THRESHOLDS if t<=a.stop_r2]+[a.stop_r2])); checkpoints={}; trajectory=[]
    def inspect(step):
        with torch.no_grad():
            p=net(z).squeeze(-1).numpy().copy(); zz=z.numpy().copy() if not z.requires_grad else z.detach().numpy().copy()
        score=r2(assigned,p)
        for t in thresholds:
            key=f'{t:g}'
            if score>=t and key not in checkpoints:
                rec={'step':step,'assigned_R2':score,'geometry_assigned':geometry(zz,assigned),'geometry_true':geometry(zz,y)}
                if keep_checkpoints: rec['coordinates']=encode(zz)
                checkpoints[key]=rec
        if step%10==0 or step==a.max_steps or score>=a.stop_r2 or step==0: trajectory.append({'step':step,'assigned_R2':score})
        return score,p,zz
    initial=geometry(z0,assigned); actual_initial=geometry(z0,y)
    for step in range(a.max_steps+1):
        score,p,zz=inspect(step)
        if score>=a.stop_r2 or step==a.max_steps:break
        opt.zero_grad(); pred=net(z).squeeze(-1); loss=(pred-target).square().mean()
        centered=z-z.mean(0); cov=centered.T@centered/len(y); diag=cov.diag(); off=cov-torch.diag(diag)
        # No geometry loss for prediction regime. Both use same scale/drift constraints.
        loss=loss+a.variance_weight*((diag-1).square().mean()+z.mean(0).square().mean())+a.covariance_weight*off.square().sum()/max(dim*(dim-1),1)+a.drift_weight*(z-zinit).square().mean()
        if regime=='geometry':
            dz=(z[ii]-z[jj]).square().sum(1).add(1e-8).sqrt(); dz=dz/(dz.square().mean().sqrt()+1e-8)
            loss=loss+a.geometry_weight*(dz-dy).square().mean()
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite optimization loss.')
        loss.backward();opt.step()
    return {'dim':dim,'head':head,'regime':regime,'seed':seed,'label_type':'shuffled' if shuffled else 'true','permutation':perm.tolist() if shuffled else None,'initial_geometry_assigned':initial,'initial_geometry_true':actual_initial,'final_geometry_assigned':geometry(zz,assigned),'final_geometry_true':geometry(zz,y),'assigned_R2':score,'true_R2_of_assigned_head':r2(y,p),'steps':step,'reached_stop':bool(score>=a.stop_r2),'trajectory':trajectory,'checkpoints':checkpoints,'coordinates':encode(zz),'predictions_standardized':p.tolist(),'head_state':{k:v.detach().numpy().tolist() for k,v in net.state_dict().items()},'initial_coordinates':encode(z0) if keep_checkpoints else None},zz

def avg(vals):
    a=[v for v in vals if v is not None];return float(np.mean(a)) if a else None

def control(dim,y,seed):
    rng=np.random.default_rng(seed); noise=rng.normal(size=(len(y),dim)); noise=(noise-noise.mean(0))/noise.std(0)
    one=np.zeros_like(noise);one[:,0]=y*np.sqrt(dim) # match average coordinate variance, not rank
    mixed=noise.copy();mixed[:,0]=y
    return {k:geometry(v,y) for k,v in [('random',noise),('label_only',one),('label_noise',mixed)]}

def plot(a,report,representatives,y,path):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.13,'figure.dpi':150})
    d=24 if 24 in a.dims else a.dims[0]; groups=[s for s in report['summary'] if s['dim']==d]; names=[f"{s['regime']}\n{s['head']}" for s in groups]
    fig,ax=plt.subplots(3,2,figsize=(11.8,14),constrained_layout=True)
    fig.suptitle(f'4_latent_15a | Property-optimal virtual space | {a.target} | {len(y)} polymers\nORACLE: target-informed coordinates; not unseen-polymer prediction',fontweight='bold',fontsize=15)
    for s in groups:
        rr=representatives[(d,s['head'],s['regime'],'true')][0]; t=rr['trajectory']; ax[0,0].plot([v['step'] for v in t],[v['assigned_R2'] for v in t],label=f"{s['regime']}/{s['head']}",lw=1.6,ls='-' if s['head']=='linear' else '--',color=COL[s['regime']])
    for t in THRESHOLDS:ax[0,0].axhline(t,color='gray',lw=.5,alpha=.35)
    ax[0,0].set(title=f'A | Optimization traces ({d}D, first seed)',xlabel='Adam step',ylabel='In-sample assigned-target R²');ax[0,0].legend(fontsize=8)
    x=np.arange(len(groups)); w=.36
    ax[0,1].bar(x-w/2,[s['true']['mean_final_R2'] for s in groups],w,label='True target',color=COL['geometry']);ax[0,1].bar(x+w/2,[s['shuffled']['mean_final_R2'] for s in groups],w,label='Shuffled target',color=COL['shuffled']);ax[0,1].axhline(a.stop_r2,ls='--',color='gray');ax[0,1].set(xticks=x,xticklabels=names,ylabel='Assigned-target R²',title='B | Optimization success (not generalization)');ax[0,1].legend(fontsize=8)
    for s in groups:
        rr=representatives[(d,s['head'],s['regime'],'true')][0]; cp=rr['checkpoints']; xx=[rr['trajectory'][0]['assigned_R2']]+[v['assigned_R2'] for v in cp.values()]; yy=[rr['initial_geometry_true']['distance_spearman']]+[v['geometry_true']['distance_spearman'] for v in cp.values()];ax[1,0].plot(xx,yy,'o',ms=3,color=COL[s['regime']],ls='-' if s['head']=='linear' else '--',label=f"{s['regime']}/{s['head']}")
    ax[1,0].axhline(report['controls'][str(d)]['label_noise']['distance_spearman'],color=COL['label_noise'],ls=':',label='Label + noise');ax[1,0].set(title='C | Geometry as prediction improves',xlabel='Assigned-target R²',ylabel='Distance–property Spearman ρ');ax[1,0].legend(fontsize=7)
    for s in groups:
        ax[1,1].plot(np.arange(1,d+1),s['true']['mean_variance_fraction'],'o',ms=2,color=COL[s['regime']],ls='-' if s['head']=='linear' else '--',label=f"{s['regime']}/{s['head']}")
    for k in ('random','label_noise','label_only'):ax[1,1].plot(np.arange(1,d+1),report['controls'][str(d)][k]['variance_fraction'],ls=':',lw=1,label=k,color=COL[k])
    ax[1,1].set(title='D | Variance spectrum',xlabel='PC rank',ylabel='Fraction of variance');ax[1,1].legend(fontsize=7)
    s=next((s for s in groups if s['regime']=='geometry' and s['head']=='linear'),groups[0]); rr,z=representatives[(d,s['head'],s['regime'],'true')];u,sv,_=np.linalg.svd(z-z.mean(0),full_matrices=False);proj=u[:,:2]*sv[:2];sc=ax[2,0].scatter(proj[:,0],proj[:,1],c=y,cmap='coolwarm',s=25,alpha=.85);fig.colorbar(sc,ax=ax[2,0],shrink=.75,label='Standardized log10 P');ax[2,0].set(title=f"E | Example PCA: {s['regime']}/{s['head']}",xlabel='PC1',ylabel='PC2');ax[2,0].set_box_aspect(1)
    xt=np.arange(len(groups)+3); lab=names+['Random','Label only','Label+noise']; true=[s['true']['mean_distance_spearman_true'] for s in groups]+[report['controls'][str(d)][k]['distance_spearman'] for k in ('random','label_only','label_noise')]; sh=[s['shuffled']['mean_distance_spearman_true'] for s in groups]; ax[2,1].bar(xt[:len(groups)]-.16,true[:len(groups)],.32,color=COL['geometry'],label='True-label optimization');ax[2,1].bar(xt[:len(groups)]+.16,sh,.32,color=COL['shuffled'],label='Shuffled optimization vs true y');ax[2,1].bar(xt[len(groups):],true[len(groups):],.55,color=[COL[k] for k in ('random','label_only','label_noise')]);ax[2,1].set(xticks=xt,xticklabels=lab,title='F | Geometry versus true property',ylabel='Distance–property Spearman ρ');ax[2,1].tick_params(axis='x',labelsize=8,rotation=20);ax[2,1].legend(fontsize=7)
    for aa in ax.flat:aa.set_box_aspect(1)
    fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig)

def main():
    a=args();root=Path(__file__).resolve().parent
    if a.self_test:a.dims=[8];a.restarts=2;a.max_steps=100
    if not (0<a.stop_r2<1) or a.restarts<1 or a.max_steps<1 or min(a.dims)<2 or a.threads<1:raise ValueError('Invalid configuration')
    torch.set_num_threads(a.threads);ids,raw,source=load(a,root); y=(raw-raw.mean())/raw.std(); out=a.out_dir or root/('15a_synthetic_outputs' if a.self_test else '4_latent_15a_outputs');out.mkdir(parents=True,exist_ok=True)
    print(f'[15a] {len(ids)} polymers; ORACLE optimization (no unseen-polymer scores).',flush=True)
    report={'experiment':NAME,'target':a.target,'oracle_only':True,'source':source,'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'cohort':{'n_polymers':len(ids),'Item':ids.tolist(),'actual_log10':raw.tolist(),'target_mean':float(raw.mean()),'target_std':float(raw.std())},'controls':{},'runs':[],'summary':[], 'caveats':['All optimized coordinates use assigned labels, including every polymer; no GroupKFold prediction claim.','High R2 may simply encode a scalar label; a shuffled target may also be fitted.','Geometry loss explicitly imposes property geometry, not evidence of new physics.','Random rotations and equivalent latent configurations are not unique.','Comparisons are descriptive; restarts are not independent datasets.','Final coordinates use compressed float32 arrays. Checkpoint coordinates saved only for first restart per arm; metrics saved for all.']}
    reps={}; start=time.time()
    for d in dict.fromkeys(a.dims):
        report['controls'][str(d)]=control(d,y,a.seed)
        for h in dict.fromkeys(a.heads):
            for reg in dict.fromkeys(a.regimes):
                s={'dim':d,'head':h,'regime':reg}
                for sh in (False,True):
                    typ='shuffled' if sh else 'true'; records=[]; distances=[]
                    for k in range(a.restarts):
                        rr,z=fit(a,d,h,reg,a.seed+k,y,sh,k==0);records.append(rr);report['runs'].append(rr);distances.append(pdist(z))
                        if k==0:reps[(d,h,reg,typ)]=(rr,z)
                    pair=[rho(distances[i],distances[j]) for i in range(len(distances)) for j in range(i)]
                    s[typ]={'mean_final_R2':avg([r['assigned_R2'] for r in records]),'reached_stop_count':sum(r['reached_stop'] for r in records),'mean_steps':avg([r['steps'] for r in records]),'mean_distance_spearman_assigned':avg([r['final_geometry_assigned']['distance_spearman'] for r in records]),'mean_distance_spearman_true':avg([r['final_geometry_true']['distance_spearman'] for r in records]),'mean_effective_rank':avg([r['final_geometry_true']['effective_rank'] for r in records]),'mean_knn5_gap_ratio_true':avg([r['final_geometry_true']['knn5_target_gap_ratio'] for r in records]),'mean_linear_readout_R2_true':avg([r['final_geometry_true']['linear_readout_R2_in_sample'] for r in records]),'mean_pairwise_restart_RDM_spearman':avg(pair),'mean_variance_fraction':np.mean([r['final_geometry_true']['variance_fraction'] for r in records],axis=0).tolist(),'checkpoint_reach_counts':{f'{t:g}':sum(f'{t:g}' in r['checkpoints'] for r in records) for t in sorted(set([t for t in THRESHOLDS if t<=a.stop_r2]+[a.stop_r2]))}}
                    print(f"[15a] {d}D {h}/{reg} {typ}: R2={s[typ]['mean_final_R2']:.4f}, reached={s[typ]['reached_stop_count']}/{a.restarts}",flush=True)
                report['summary'].append(s)
    report['elapsed_seconds']=time.time()-start
    def serialized():return json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    blob=serialized()
    if len(blob)>=10_000_000:
        # Preserve all final coordinates. Remove redundant first-seed intermediate arrays only.
        for r in report['runs']:
            for cp in r['checkpoints'].values():cp.pop('coordinates',None)
        report['caveats'].append('Intermediate coordinate arrays omitted to respect 10 MB limit; all checkpoint metrics retained.');blob=serialized()
    if len(blob)>=10_000_000:raise RuntimeError('JSON exceeds 10 MB. Run fewer dimensions/restarts per invocation.')
    plot(a,report,reps,y,out/(NAME+'.png'));(out/(NAME+'.json')).write_bytes(blob)
    print(f'[15a] {out} | JSON {len(blob)/1e6:.2f} MB',flush=True)
    if a.self_test:print('[15a] SELF-TEST PASSED; synthetic only.')

if __name__=='__main__':main()
