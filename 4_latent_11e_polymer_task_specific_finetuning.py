#!/usr/bin/env python3
"""11e: endpoint-disjoint task-specific adaptation of the original polymer encoder.
Uses exact 11d outer/inner indices. E0 native, E1 PCA32, E2 residual adapter,
E3/E4/E5 last-attention LoRA with absolute/delta/spectral-delta supervision.
No new physical labels. One PNG and JSON (<10 MB). --self-test uses mock encoder.
"""
from pathlib import Path
import argparse, copy, json, importlib.util, sys
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
import torch
from torch import nn
from torch.nn.utils import parametrize
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_11e_polymer_task_specific_finetuning'
PREV='4_latent_11d_matched_polymer_property_delta_learning'
CSTAGE='4_latent_11c_matched_polymer_latent_change_audit'
METHODS=['E0_native','E1_PCA32','E2_adapter_abs','E3_LoRA_abs','E4_LoRA_abs_delta','E5_LoRA_abs_delta_FTIR']
ALPHAS=(.01,.1,1.,10.)
EPS=1e-12

def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('root','reference-11c','reference-11d','output-dir','checkpoint'):p.add_argument('--'+s)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--threads',type=int,default=4);p.add_argument('--poly-dim',type=int,default=32);p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--rank',type=int,default=4);p.add_argument('--adapter-dim',type=int,default=8);p.add_argument('--epochs',nargs='+',type=int,default=[10,25]);p.add_argument('--lr',type=float,default=0.003);p.add_argument('--lora-lr',type=float,default=0.001);p.add_argument('--weight-decay',type=float,default=.01);p.add_argument('--delta-weight',type=float,default=1.);p.add_argument('--spectral-weight',type=float,default=1.);p.add_argument('--anchor-weight',type=float,default=.1);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=300);p.add_argument('--self-test',action='store_true');p.add_argument('--max-cells',type=int,default=0,help='Diagnostic subset only, no full-coverage claim.');a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or min(a.epochs+[a.threads,a.rank,a.adapter_dim,a.poly_dim,a.ftir_dim,a.bootstrap,a.dpi])<1 or min(a.lr,a.lora_lr)<=0 or min(a.weight_decay,a.delta_weight,a.spectral_weight,a.anchor_weight)<0 or a.max_cells<0:p.error('Invalid parameters')
    a.epochs=sorted(set(a.epochs));return a

class LowRank(nn.Module):
    def __init__(self,w,r):
        super().__init__();r=min(r,*w.shape);self.A=nn.Parameter(torch.empty(r,w.shape[1],device=w.device,dtype=w.dtype));self.B=nn.Parameter(torch.zeros(w.shape[0],r,device=w.device,dtype=w.dtype));nn.init.kaiming_uniform_(self.A,a=5**.5);self.scale=1.0
    def forward(self,w):return w+self.scale*(self.B@self.A)

def install_lora(model,rank):
    # PyTorch MHA uses packed qkv and output projection in the native architecture.
    # Weight parametrization also handles direct weight use by functional attention.
    for p in model.parameters():p.requires_grad_(False)
    attn=[(n,m) for n,m in model.named_modules() if isinstance(m,nn.MultiheadAttention)]
    if not attn:raise RuntimeError('No nn.MultiheadAttention found in actual legacy encoder; inspect architecture, do not silently substitute adapter.')
    name,m=attn[-1];targets=[]
    for k in ('in_proj_weight','q_proj_weight','k_proj_weight','v_proj_weight'):
        w=getattr(m,k,None)
        if w is not None and w.ndim==2:
            parametrize.register_parametrization(m,k,LowRank(w,rank));targets.append(name+'.'+k)
    parametrize.register_parametrization(m.out_proj,'weight',LowRank(m.out_proj.weight,rank));targets.append(name+'.out_proj.weight')
    if len(targets)<2:raise RuntimeError('LoRA did not attach QKV weights')
    return targets

class Adapter(nn.Module):
    def __init__(self,d,k):
        super().__init__();self.net=nn.Sequential(nn.Linear(d,k),nn.GELU(),nn.Linear(k,d));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return x+self.net(x)

class MockEncoder(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(30,16,padding_idx=0);self.pos=nn.Parameter(torch.randn(1,12,16)*.1);self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(16,4,32,dropout=0,batch_first=True),2,enable_nested_tensor=False)
    def encode(self,x):return self.enc(self.emb(x)+self.pos[:,:x.shape[1]],src_key_padding_mask=x.eq(0))[:,0]

class Data:
    def __init__(self,model,tokens,item_group,C,F,y,g,E,chem,cells,source,device):
        self.model=model.to(device).eval();self.tokens=torch.as_tensor(tokens,dtype=torch.long,device=device);self.item_group=np.asarray(item_group);self.C=C;self.F=F;self.y=y;self.g=g;self.E=E;self.chem=chem;self.cells=cells;self.source=source;self.device=device
        for p in self.model.parameters():p.requires_grad_(False)
        with torch.no_grad():self.native=self.encode(self.model,np.arange(len(g))).cpu().numpy()
        if not np.isfinite(self.native).all():raise ValueError('Nonfinite native embeddings')
    def encode(self,model,nodes):
        # Group mean of the exact item encodings, not a representative SMILES.
        nodes=np.asarray(nodes);ix=np.flatnonzero(np.isin(self.item_group,nodes));loc=np.searchsorted(nodes,self.item_group[ix]);assert np.array_equal(nodes[loc],self.item_group[ix]);z=model.encode(self.tokens[ix]);
        if z.ndim!=2:raise ValueError('Legacy encode must return item x embedding')
        index=torch.as_tensor(loc,device=z.device);out=z.new_zeros((len(nodes),z.shape[1])).index_add(0,index,z);return out/torch.bincount(index,minlength=len(nodes)).to(z.dtype)[:,None]

def read_data(a,root,u):
    p=u.locate(root,a.reference_11c,'4_latent_11c_outputs',CSTAGE+'.json');q=u.locate(root,a.reference_11d,'4_latent_11d_outputs',PREV+'.json');j=read_json(p);r=read_json(q)
    if j['stage']!=CSTAGE or r['stage']!=PREV or j['checks']['synthetic_representations'] or r['source']['sha256']!=u.hashfile(p) or r['config']['target']!=a.target or r['source']['source_mode']!='native pretrained S reload':raise ValueError('Require matching REAL 11c and native 11d JSON files')
    g=np.asarray(j['group_ids']);y=np.asarray(j['CO2_log10_reference'],float);assert g.tolist()==r['group_ids'];E=np.array([[z['i'],z['j']] for z in r['pairs']],int);np.testing.assert_allclose(y[E[:,1]]-y[E[:,0]],r['observed_delta'],atol=3e-7,rtol=0)
    base=load(root/'2_spec_3_polymer_rep_fusion.py','legacy_base11e');tok=load(root/'4_latent_2_alignment_strength_sweep.py','token11e');legacy=base.load_legacy_model(root)
    ckpath=Path(a.checkpoint).resolve() if a.checkpoint else root/'weight/1r_a_polymer_encoder.pt';digest=u.hashfile(ckpath)
    if digest!=j['source']['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch with 11c')
    ck=torch.load(ckpath,map_location='cpu',weights_only=True);cfg=ck['model_config'];vocab=ck['vocab'];assert ck['sequence_mode']=='wpsmiles'
    m=legacy.PolymerTransformer(cfg['vocab_size'],cfg['d_model'],cfg['heads'],cfg['layers'],cfg['ffn'],cfg['dropout'],cfg['max_len'],cfg['n_targets']);m.load_state_dict(ck['model_state'],strict=True)
    tokens=[];groups=[];items=[]
    # 11c metadata is corrected PSMILES; verify native geometry against exact historical encodings.
    for i,gg in enumerate(j['group_metadata']):
        assert gg['group']==g[i]
        for item in gg['items']:
            t=tok.tokenize(item['psmiles'],legacy,vocab,cfg['max_len'],j['config']['attachment_mode'])
            if t['error'] or t['oov_tokens'] or t['truncated']:raise ValueError(f"Token mismatch: {item['item']}")
            tokens.append(t['token_ids']);groups.append(i);items.append(item['item'])
    assert sorted(items)==sorted(j['source']['coverage']['common_item_ids'])
    cells=[z for z in r['outer_cells'] if z['seed'] in a.seeds];assert set(a.seeds)==set(z['seed'] for z in cells)
    src={'11c_sha256':u.hashfile(p),'11d_sha256':u.hashfile(q),'checkpoint_sha256':digest,'checkpoint_config':cfg,'native_geometry_verified':True,'source_mode':'actual legacy checkpoint','historical_11d':{k:r['metrics'][k]['mean'] for k in ['Ridge|C','Ridge|S','Ridge|F','Ridge|CS']}}
    d=Data(m,tokens,groups,np.asarray(j['rdkit_raw_group_descriptors'],float),np.asarray(j['group_FTIR_measured'],float),y,g,E,np.asarray(j['distances']['chemical'],float),cells,src,a.device)
    np.testing.assert_allclose(cdist(d.native,d.native),j['alternate_distances']['S_full_native'],atol=2e-5,rtol=2e-5)
    return d

def mock(a,u):
    rng=np.random.default_rng(9);torch.manual_seed(9);n=48;m=MockEncoder();tokens=rng.integers(1,30,(n,12));tokens[:,0]=1;tokens[:,9:]=0;y=rng.normal(size=n);C=np.c_[y+rng.normal(size=n)*.2,rng.normal(size=(n,4))];F=y[:,None]*rng.normal(size=(1,61))+rng.normal(size=(n,61))*.5;E=np.array([(i,j) for i in range(n) for j in range(i+1,min(n,i+5))]);cells=[]
    for s in a.seeds:
        cs,blocks=u.split_edges(E,5,s)
        for fi,(tr,te,cell) in enumerate(cs):cells.append({'seed':s,'cell':cell,'train_pairs':tr,'test_pairs':te,'inner_pairs':[{'train':x,'validation':z} for x,z in u.inner_splits(E,tr,2,s*1000+fi)]})
    return Data(m,tokens,np.arange(n),C,F,y,np.arange(n),E,cdist(C,C),cells,{'source_mode':'synthetic mock encoder'},a.device)

def local_edges(E,nodes):return np.searchsorted(nodes,E)
def delta(z,e):return z[e[:,1]]-z[e[:,0]]
def rms(x):return max(float(np.sqrt(np.mean(np.sum(x*x,axis=1)))),EPS)
def as_t(x,d):return torch.as_tensor(x,dtype=torch.float32,device=d.device)

def learned(d,t,v,tr,method,a,u,seed):
    """One trajectory, snapshots at candidate epochs. All fitted quantities use t only."""
    torch.manual_seed(seed);m=copy.deepcopy(d.model).eval() if method>=3 else None;z0=d.native[t];v0=d.native[v];dim=z0.shape[1];mu=z0.mean(0);scale=max(rms(z0-mu)/np.sqrt(dim),1e-8);zbase=as_t((z0-mu)/scale,d);vbase=as_t((v0-mu)/scale,d);mu_t=as_t(mu,d);targets=[]
    adapter=Adapter(dim,a.adapter_dim).to(d.device) if method==2 else None
    if m is not None:targets=install_lora(m,a.rank)
    head=nn.Linear(dim,1).to(d.device);ft,_,_=u.fit_pca(d.F,t,v,a.ftir_dim,False);spec=nn.Linear(dim,ft.shape[1],bias=False).to(d.device) if method==5 else None
    ym=float(d.y[t].mean());ys=max(float(d.y[t].std()),1e-8);yy=as_t((d.y[t]-ym)/ys,d);ee=torch.as_tensor(local_edges(d.E[tr],t),device=d.device);dyy=delta(yy,ee);ff=as_t(ft,d);df=delta(ff,ee);dfden=df.square().sum(1).mean().clamp_min(1e-8);dyden=dyy.square().mean().clamp_min(1e-8)
    adapt_params=list(adapter.parameters()) if adapter is not None else [p for p in m.parameters() if p.requires_grad];assert adapt_params
    groups=[{'params':adapt_params,'lr':a.lr if adapter is not None else a.lora_lr},{'params':list(head.parameters())+([] if spec is None else list(spec.parameters())),'lr':a.lr}];optim=torch.optim.AdamW(groups,weight_decay=a.weight_decay)
    def encode(nodes,base):return adapter(base) if adapter is not None else (d.encode(m,nodes)-mu_t)/scale
    with torch.no_grad():torch.testing.assert_close(encode(t,zbase),zbase,atol=2e-5,rtol=2e-5)
    snapshots={};hist=[];grad_nonzero=False;adapt_initial=[p.detach().clone() for p in adapt_params]
    for ep in range(1,max(a.epochs)+1):
        optim.zero_grad();z=encode(t,zbase);pr=head(z).squeeze(-1);loss_abs=(pr-yy).square().mean();loss_delta=(delta(pr,ee)-dyy).square().mean()/dyden;loss_spec=(spec(delta(z,ee))-df).square().sum(1).mean()/dfden if spec is not None else z.new_zeros(());anchor=(z-zbase).square().mean();loss=loss_abs+(a.delta_weight*loss_delta if method>=4 else 0)+(a.spectral_weight*loss_spec if method==5 else 0)+a.anchor_weight*anchor
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite adaptation loss')
        loss.backward();grad_nonzero |= any(p.grad is not None and bool(p.grad.abs().max()>0) for p in adapt_params);torch.nn.utils.clip_grad_norm_(adapt_params+list(head.parameters())+([] if spec is None else list(spec.parameters())),1.);optim.step();hist.append([float(x.detach()) for x in (loss_abs,loss_delta,loss_spec,anchor)])
        if ep in a.epochs:
            with torch.no_grad():zt=encode(t,zbase);zv=encode(v,vbase);hp=(head(zv).squeeze(-1)*ys+ym).cpu().numpy();sp=spec(zv).cpu().numpy() if spec is not None else None
            snapshots[ep]={'t':zt.cpu().numpy(),'v':zv.cpu().numpy(),'head':hp,'spectral_head':sp,'loss':hist[-1],'drift':float(torch.sqrt((zt-zbase).square().mean()))}
    assert grad_nonzero and any(not torch.equal(p.detach(),q) for p,q in zip(adapt_params,adapt_initial)), 'Adaptation parameters failed to update; inspect legacy encode/autograd'
    return snapshots,{'trainable_representation_parameters':sum(p.numel() for p in adapt_params),'trainable_head_parameters':sum(p.numel() for p in groups[1]['params']),'lora_targets':targets,'final_loss':hist[-1],'gradient_nonzero':grad_nonzero}

def features(d,tr,te,a,u,seed):
    t=np.unique(d.E[tr]);v=np.unique(d.E[te]);assert not np.intersect1d(t,v).size
    out={};info={};
    for name,k in zip(METHODS[:2],[None,a.poly_dim]):
        x,z,_=u.fit_pca(d.native,t,v,k,False);out[name]={0:{'t':x,'v':z,'drift':0.}}
    for i,name in enumerate(METHODS[2:],2):out[name],info[name]=learned(d,t,v,tr,i,a,u,seed+(202 if i==2 else 303))
    for name,X,k,standard in [('C',d.C,None,True),('F',d.F,a.ftir_dim,False)]:
        x,z,_=u.fit_pca(X,t,v,k,standard);out[name]={0:{'t':x,'v':z,'drift':0.}}
    return t,v,out,info

def prep(z,q,Etr,Ete,t,v):
    mu=z.mean(0);z=z-mu;q=q-mu;s=rms(z);z=z/s;q=q/s;x=delta(z,local_edges(Etr,t));e=delta(q,local_edges(Ete,v));s=rms(x);return z,q,x/s,e/s

def readout(d,tr,te,t,v,z,q,alpha,u):
    z,q,x,e=prep(z,q,d.E[tr],d.E[te],t,v);dy=d.y[d.E[tr,1]]-d.y[d.E[tr,0]];w=u.linear_map(x,dy[:,None],alpha)[:,0];p=e@w;np.testing.assert_allclose((-e)@w,-p,atol=1e-10);return p

def abs_readout(d,t,v,z,q,alpha):
    mu=z.mean(0);s=rms(z-mu);model=Ridge(alpha=alpha).fit((z-mu)/s,d.y[t]);return model.predict((q-mu)/s)

def rho(a,b):return float(spearmanr(a,b).statistic) if len(a)>2 and np.std(a)>EPS and np.std(b)>EPS else np.nan

def geometry(d,z,q,tr,te,t,v):
    dt=np.linalg.norm(delta(z,local_edges(d.E[tr],t)),axis=1);dv=np.linalg.norm(delta(q,local_edges(d.E[te],v)),axis=1);return dv/max(float(np.median(dt)),EPS)

def run(d,a,u):
    names=METHODS+['C','F'];keys=names+['CS_'+k for k in METHODS]+['head_'+k for k in METHODS[2:]]+['absolute_'+k for k in names];n=len(d.E);y=d.y[d.E[:,1]]-d.y[d.E[:,0]];pred={k:np.full((len(a.seeds),n),np.nan) for k in keys};geom={k:np.full((len(a.seeds),n),np.nan) for k in names};transfer=defaultdict(list);spec_head=defaultdict(list);drift=defaultdict(list);details=[];coverage=np.zeros((len(a.seeds),n),int);abs_p=defaultdict(list);geom_rows=defaultdict(list);cells=d.cells[:a.max_cells] if a.max_cells else d.cells;mat_sum={k:np.zeros((len(d.g),len(d.g))) for k in METHODS};mat_count=np.zeros((len(d.g),len(d.g)),int)
    def augmented(out,k,ep,t,tr):
        rec=out[k][ep];c=out['C'][0];z=rec['t'];q=rec['v'];ee=local_edges(d.E[tr],t);sc=rms(delta(z,ee));cs=rms(delta(c['t'],ee));return np.c_[c['t']/cs,z/sc],np.c_[c['v']/cs,q/sc]
    for fi,cell in enumerate(cells):
        seed=int(cell['seed']);si=a.seeds.index(seed);tr=np.asarray(cell['train_pairs'],int);te=np.asarray(cell['test_pairs'],int);assert not np.intersect1d(d.E[tr],d.E[te]).size
        if 'held_out_blocks_group_ids' in cell:assert not np.isin(d.g[np.unique(d.E[tr])],cell['held_out_blocks_group_ids']).any()
        # Tune readout alpha and training checkpoint jointly on same 11d inner cells.
        # No outer test labels, spectra or structures used for training or selecting epochs.
        choices={k:[(ep,al) for ep in (a.epochs if k in METHODS[2:] else [0]) for al in ALPHAS] for k in names};loss={k:np.zeros(len(v)) for k,v in choices.items()};aloss={k:np.zeros(len(v)) for k,v in choices.items()};closs={k:np.zeros(len(choices[k])) for k in METHODS}
        for ii,inner in enumerate(cell['inner_pairs']):
            it=np.asarray(inner['train'],int);iv=np.asarray(inner['validation'],int);assert np.isin(it,tr).all() and np.isin(iv,tr).all() and not np.intersect1d(d.E[it],d.E[iv]).size
            t,v,out,_=features(d,it,iv,a,u,seed*10000+fi*31+ii)
            for k in names:
                for j,(ep,al) in enumerate(choices[k]):
                    z,q=out[k][ep]['t'],out[k][ep]['v'];p=readout(d,it,iv,t,v,z,q,al,u);loss[k][j]+=np.sum((p-y[iv])**2);pa=abs_readout(d,t,v,z,q,al);aloss[k][j]+=np.sum((delta(pa,local_edges(d.E[iv],v))-y[iv])**2)
                    if k in METHODS:
                        zz,qq=augmented(out,k,ep,t,it);pp=readout(d,it,iv,t,v,zz,qq,al,u);closs[k][j]+=np.sum((pp-y[iv])**2)
        t,v,out,info=features(d,tr,te,a,u,seed*10000+fi*31+19);rec={'seed':seed,'cell':cell['cell'],'train_pairs':tr,'test_pairs':te,'train_group_ids':d.g[t],'test_group_ids':d.g[v],'chosen':{},'adaptation':info}
        ft,fe,_,_=prep(out['F'][0]['t'],out['F'][0]['v'],d.E[tr],d.E[te],t,v);df=delta(ft,local_edges(d.E[tr],t));de=delta(fe,local_edges(d.E[te],v));den=float(np.sum(de**2));
        for k in names:
            ep,al=choices[k][int(np.argmin(loss[k]))];ep2,al2=choices[k][int(np.argmin(aloss[k]))];rec['chosen'][k]={'epoch':ep,'alpha':al,'absolute_epoch':ep2,'absolute_alpha':al2};z,q=out[k][ep]['t'],out[k][ep]['v'];pred[k][si,te]=readout(d,tr,te,t,v,z,q,al,u);geom[k][si,te]=geometry(d,z,q,tr,te,t,v);drift[k].append(out[k][ep].get('drift',0.));
            za,qa=out[k][ep2]['t'],out[k][ep2]['v'];pa=abs_readout(d,t,v,za,qa,al2);pred['absolute_'+k][si,te]=delta(pa,local_edges(d.E[te],v));abs_p[k].append((si,v.copy(),pa))
            if k in METHODS:
                ce,ca=choices[k][int(np.argmin(closs[k]))];zz,qq=augmented(out,k,ce,t,tr);pred['CS_'+k][si,te]=readout(d,tr,te,t,v,zz,qq,ca,u);rec['chosen'][k]['CS_epoch']=ce;rec['chosen'][k]['CS_alpha']=ca
            if k in METHODS[2:]:
                hp=out[k][ep]['head'];pred['head_'+k][si,te]=delta(hp,local_edges(d.E[te],v))
            if k in METHODS or k=='C':
                _,_,x,e=prep(z,q,d.E[tr],d.E[te],t,v);# same fixed translator for all learned geometries
                w=u.linear_map(x,df,1.);pr=e@w;transfer[k].append([float(np.sum((de-pr)**2)),den]);
                if k==METHODS[-1]:
                    sp=out[k][ep]['spectral_head'];# head trained in original normalized FTIR PCA units; ft already RMS=1
                    dspec=delta(sp,local_edges(d.E[te],v));spec_head[k].append([float(np.sum((de-dspec)**2)),den])
            if k in METHODS:
                dtrain=cdist(z,z);scale=max(float(np.median(dtrain[np.triu_indices(len(t),1)])),EPS);mat_sum[k][np.ix_(v,v)]+=cdist(q,q)/scale
            if len(v)>2:
                ix=np.triu_indices(len(v),1);DD=cdist(q,q)[ix];chem=d.chem[np.ix_(v,v)][ix];native=cdist(d.native[v],d.native[v])[ix];geom_rows[k].append({'n':len(DD),'chem_rho':rho(DD,chem),'native_rho':rho(DD,native)})
        mat_count[np.ix_(v,v)]+=1;coverage[si,te]+=1;details.append(rec)
        if (fi+1)%5==0 or fi+1==len(cells):print(f'[11e] {fi+1}/{len(cells)} cells completed',flush=True)
    mask=coverage==1;complete=bool(mask.all());assert np.max(coverage)<=1 and (complete or a.max_cells);assert all(np.isfinite(p[mask]).all() for p in pred.values())
    metrics={};gstats={};absolute={};gain={};
    for k,p in pred.items():
        ms=[u.metric(y[mask[i]],p[i,mask[i]]) for i in range(len(a.seeds)) if mask[i].sum()>2];metrics[k]={'mean':{n:float(np.nanmean([m[n] for m in ms])) for n in ms[0]},'per_seed':ms}
    for k,p in geom.items():gstats[k]={'edge_abs_delta_rho_per_seed':[rho(abs(y[mask[i]]),p[i,mask[i]]) for i in range(len(a.seeds)) if mask[i].sum()>2],'fold_pair_chem_rho':geom_rows[k],'native_drift_mean':float(np.mean(drift[k]))}
    for k,rows in abs_p.items():
        mat=np.full((len(a.seeds),len(d.g)),np.nan);count=np.zeros(mat.shape,int);sums=np.zeros(mat.shape)
        for si,v,p in rows:sums[si,v]+=p;count[si,v]+=1
        mat[count>0]=sums[count>0]/count[count>0];ms=[]
        for si in range(len(a.seeds)):
            ok=count[si]>0
            if ok.sum()>2:ms.append({'R2':u.metric(d.y[ok],mat[si,ok])['R2'],'MAE':float(np.mean(abs(d.y[ok]-mat[si,ok]))),'n':int(ok.sum())})
        absolute[k]={'per_seed':ms,'mean_R2':float(np.mean([z['R2'] for z in ms])),'mean_MAE':float(np.mean([z['MAE'] for z in ms])),'OOF_node_predictions':mat,'prediction_counts':count}
    if complete:
        for k in METHODS[1:]:gain[k+'-E0']=u.boot(y,pred[k],pred[METHODS[0]],d.E,a);gain[k+'-E1']=u.boot(y,pred[k],pred[METHODS[1]],d.E,a)
        for k in METHODS:gain['CS_'+k+'-C']=u.boot(y,pred['CS_'+k],pred['C'],d.E,a)
        gain['E5-E4']=u.boot(y,pred[METHODS[5]],pred[METHODS[4]],d.E,a)
    # Common chemistry ordering for held-out distance maps; NaN = never co-tested.
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
    nodes=np.unique(d.E);order=nodes[leaves_list(linkage(squareform(d.chem[np.ix_(nodes,nodes)],checks=False),method='average'))];support=mat_count[np.ix_(order,order)];heatmaps={k:np.divide(v[np.ix_(order,order)],support,out=np.full(support.shape,np.nan),where=support>0) for k,v in mat_sum.items()}
    return {'distance_heatmaps':{'order_group_ids':d.g[order],'co_test_counts':support,'matrices':heatmaps,'normalization':'Each cell distance divided by median all train-node distances; average over co-tested cells. Not a single global latent geometry.'},'stage':STAGE,'config':vars(a),'source':d.source,'group_ids':d.g,'pairs':d.E,'observed_delta':y,'observed_absolute':d.y,'methods':METHODS,'metrics':metrics,'absolute':absolute,'paired_gains':gain,'spectral_transfer':{k:1-np.sum(v,axis=0)[0]/max(np.sum(v,axis=0)[1],EPS) for k,v in transfer.items()},'spectral_head_direct':{k:1-np.sum(v,axis=0)[0]/max(np.sum(v,axis=0)[1],EPS) for k,v in spec_head.items()},'geometry':gstats,'edge_geometry':geom,'predictions':pred,'coverage':coverage,'cells':details,'checks':{'complete_every_pair_once_per_seed':complete,'endpoint_disjoint':True,'inner_subset_outer_train':True,'finite_on_evaluated_edges':True,'lora_and_adapter_updated':True,'antisymmetry_by_linear_delta_or_node_difference':True},'protocol':{'training':'Last registered torch MultiheadAttention QKV and output weight LoRA only; original encoder weights frozen; eval mode dropout off; adapter residual bottleneck on native embedding; one training trajectory per inner split and strategy. E2/E3 absolute MSE; E4 adds delta MSE; E5 adds FTIR delta reconstruction head. Node property targets standardized within each fit. Equal default loss weights, fixed learning rates and rank; epoch/linear-probe alpha chosen inside inner validation. Baseline E0/E1 nested Ridge; same downstream Ridge for adapted embedding, plus trained-head diagnostic. Absolute probe epoch selected by inner delta performance. No CO2 or FTIR needed at inference.','splits':'Exact 11d matched endpoint cells, unique train endpoints, no unmatched groups used for training. Absolute predictions averaged by test node within seed; not the historical 111-group absolute task. Repeated edges share endpoints.','geometry':'Per-cell held-out distance concordance and edge distances normalized by training edge median; no cross-fold coordinate pooling. Geometry descriptive; different scales/dimensions.','uncertainty':'Fixed OOF endpoint bootstrap inherited from 11d; exploratory, unadjusted.','limits':'Nominal identity not same specimen. LoRA restricted to last attention, not full fine-tuning. CatBoost not included to isolate latent representation under matched linear probes. E4 delta labels reuse absolute labels. E5 transfer evaluated with a new Ridge translator; fixed auxiliary head also recorded. No causal/external validation.'}}

def plot(r,path,dpi):
    fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();fig.suptitle('4_latent_11e | Polymer task-specific fine-tuning',fontsize=17,fontweight='bold');methods=r['methods'];short=['Native','PCA32','Adapter','LoRA abs','LoRA +Δy','LoRA +ΔF'];m=r['metrics'];colors=['#778797','#406d9b','#bd8842','#228577','#228577','#228577'];x=np.arange(len(methods));names=methods+['C','F'];short2=short+['RDKit','FTIR']
    def title(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold')
    def bar(i,ks,labels,metric):
        ax[i].bar(range(len(ks)),[m[k]['mean'][metric] for k in ks],color=colors+['#bd8842','#7b7296'] if len(ks)==8 else colors);ax[i].set_xticks(range(len(ks)),labels,rotation=35,ha='right');ax[i].axhline(0,color='.5',lw=.7)
    title(0,'Adaptation parameter budget');v=[0,0]+[r['cells'][0]['adaptation'][k]['trainable_representation_parameters'] for k in methods[2:]];ax[0].bar(x,v,color=colors);ax[0].set_xticks(x,short,rotation=35,ha='right');ax[0].set_ylabel('Trainable representation parameters')
    title(1,'Matched delta | Ridge zero-skill');bar(1,names,short2,'zero_skill');ax[1].set_ylabel('OOF zero-skill')
    title(2,'Matched delta | MAE');bar(2,names,short2,'MAE');ax[2].set_ylabel('log10 Barrer')
    title(3,'Direction accuracy');bar(3,names,short2,'direction_accuracy');ax[3].set_ylim(0,1);ax[3].axhline(.5,color='.5',ls=':')
    title(4,'Paired gains vs frozen PCA32');g=r['paired_gains'];
    if g:
        for i,k in enumerate(methods[2:]):
            t=g[k+'-E1'];l,h=t['CI95'];ax[4].plot([l,h],[i,i],color=colors[i+2]);ax[4].plot(t['gain'],i,'o',color=colors[i+2]);
        ax[4].set_yticks(range(4),short[2:]);ax[4].axvline(0,color='.4');ax[4].invert_yaxis();ax[4].set_xlabel('Δ zero-skill / endpoint bootstrap')
    else:ax[4].text(.5,.5,'Partial diagnostic: no CI',ha='center',transform=ax[4].transAxes)
    title(5,'Absolute node prediction');ax[5].bar(x,[r['absolute'][k]['mean_R2'] for k in methods],color=colors);ax[5].set_xticks(x,short,rotation=35,ha='right');ax[5].axhline(0,color='.5');ax[5].set_ylabel('R², matched endpoints only')
    title(6,'RDKit + adapted polymer');bar(6,['CS_'+k for k in methods],short,'zero_skill');ax[6].axhline(m['C']['mean']['zero_skill'],ls=':',color='#bd8842',label='RDKit');ax[6].legend(fontsize=8)
    title(7,'Delta spectral recovery');s=r['spectral_transfer'];ax[7].bar(np.arange(7),[s[k] for k in methods+['C']],color=colors+['#bd8842']);ax[7].set_xticks(np.arange(7),short+['RDKit'],rotation=35,ha='right');ax[7].axhline(0,color='.5');ax[7].set_ylabel('Held-out ΔFTIR zero-skill')
    maps=r['distance_heatmaps'];vmax=2.0;im=None
    for i,k in [(8,methods[1]),(9,methods[5])]:
        g=r['geometry'][k];pr=np.nanmean(g['edge_abs_delta_rho_per_seed']);cr=np.nanmean([z['chem_rho'] for z in g['fold_pair_chem_rho']]);title(i,('Frozen PCA32' if i==8 else 'LoRA +ΔFTIR')+f' | local ρ={pr:.2f}, chem ρ={cr:.2f}');im=ax[i].imshow(maps['matrices'][k],cmap='viridis',vmin=0,vmax=vmax,interpolation='nearest');ax[i].set(xlabel='Common chemical ordering',ylabel='Held-out endpoints')
    fig.colorbar(im,ax=[ax[8],ax[9]],fraction=.035,label='Distance / train median')
    title(10,'Direct probe vs trained head');
    for j,k2 in enumerate(['','head_']):ax[10].bar(np.arange(4)+(j-.5)*.36,[m[k2+k]['mean']['zero_skill'] for k in methods[2:]],.36,label='Ridge probe' if not j else 'Trained head')
    ax[10].set_xticks(range(4),short[2:],rotation=35,ha='right');ax[10].legend(fontsize=8);ax[10].axhline(0,color='.5')
    title(11,'Protocol / scope');ax[11].axis('off');a=r['config'];checks=r['checks'];ax[11].text(0,.98,'\n'.join([f"{len(r['pairs'])} pairs / {len(np.unique(r['pairs']))} endpoints",f"{len(r['cells'])} cells; all edges covered: {checks['complete_every_pair_once_per_seed']}",f"Source: {r['source']['source_mode']}",f"LoRA rank {a['rank']}; adapter {a['adapter_dim']}; epochs {a['epochs']}", 'Identical 11d cells in real mode','Inner selection: epoch + Ridge alpha','Original checkpoint reset every fit','FTIR supervision training edges only','Native coordinates not pooled across fits','Absolute node task: matched endpoints only','All deltas antisymmetric','Exploratory fixed-OOF endpoint bootstrap','No external validation or causal claim']),va='top',fontsize=9,transform=ax[11].transAxes)
    fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig)

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;u=load(root/(PREV+'.py'),'up11d11e');a.device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(a.threads);torch.backends.mha.set_fastpath_enabled(False)
    # Do not overwrite real outputs with a mock test.
    out=Path(a.output_dir) if a.output_dir else root/('4_latent_11e_self_test_outputs' if a.self_test else '4_latent_11e_diagnostic_outputs' if a.max_cells else '4_latent_11e_outputs');out.mkdir(parents=True,exist_ok=True)
    if a.self_test:a.seeds=a.seeds[:1];a.epochs=[2,4];a.poly_dim=8;a.ftir_dim=5;a.bootstrap=min(a.bootstrap,100);a.dpi=min(a.dpi,100)
    with threadpool_limits(limits=a.threads):
        d=mock(a,u) if a.self_test else read_data(a,root,u);r=run(d,a,u);r['revision']='v1.0';
        if not a.self_test and not a.max_cells and a.seeds==[40,42,123,2025,2026] and a.poly_dim==32 and a.ftir_dim==24:
            r['checks']['11d_baseline_zero_skill_differences']={k:float(r['metrics'][m]['mean']['zero_skill']-d.source['historical_11d'][k]['zero_skill']) for k,m in [('Ridge|S','E1_PCA32'),('Ridge|C','C'),('Ridge|F','F'),('Ridge|CS','CS_E1_PCA32')]}
        rr=u.plain(r);blob=json.dumps(rr,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');
        if len(blob)>10_000_000:raise RuntimeError(f'JSON limit exceeded ({len(blob)} bytes); reduce diagnostic details')
        p=out/(STAGE+'.json');tmp=p.with_suffix('.tmp');tmp.write_bytes(blob);tmp.replace(p);plot(r,out/(STAGE+'.png'),a.dpi);print(f'[11e] {p} | {len(blob)/1e6:.3f} MB',flush=True)

if __name__=='__main__':main()
