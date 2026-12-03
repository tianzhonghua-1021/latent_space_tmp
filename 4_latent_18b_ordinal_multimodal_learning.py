#!/usr/bin/env python3
"""18b revised: four-view ORDER-alpha (Li et al., Nature Communications 17,8785, Eqs.2–5).
Requires 16a loader, 18a helper, corrected 17e JSON. Cross-modal alignment and independent controls.
"""
import argparse,json,sys,importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
NAME='4_latent_18b_ordinal_multimodal_learning'
VIEWS=['RDKit','Polymer','FTIR','Chain']; ALL=VIEWS+['Fusion']; MODES=['Raw','Regression','ORDER','ORDER+Reg','Align','Align+ORDER','Align+ORDER+Reg','Align+ORDER+Raw']; JOINT=MODES[4:7]; COLORS=['#9a9fa5','#4779a9','#308e85','#c57d57','#927caf','#246c77','#c49a45','#6d8a55']; SHORT=['Raw','Reg','Ord','Ord+R','Align','A+O','A+O+R','A+O+Raw']; HIST='Historical FTIR ensemble'; PREV='17e Hist+GT'

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24,help='Legacy loader parameter only; full frozen embeddings used');p.add_argument('--latent-dim',type=int,default=16);p.add_argument('--hidden-dim',type=int,default=32);p.add_argument('--epochs',type=int,default=100);p.add_argument('--lr',type=float,default=.002);p.add_argument('--weight-decay',type=float,default=.01);p.add_argument('--temperature',type=float,default=.1);p.add_argument('--order-weight',type=float,default=.5);p.add_argument('--projector',choices=['linear','mlp'],default='mlp')
    p.add_argument('--alignment-alpha',type=float,default=.5);p.add_argument('--reg-weight',type=float,default=1.0);p.add_argument('--models',nargs='+',choices=['Ridge','GP','CatBoost'],default=['Ridge','GP','CatBoost']);p.add_argument('--ridge-alpha',type=float,default=10);p.add_argument('--iterations',type=int,default=400);p.add_argument('--depth',type=int,default=6);p.add_argument('--learning-rate',type=float,default=.05);p.add_argument('--l2',type=float,default=5);p.add_argument('--low-threshold',type=float,default=-2)
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--allow-no-manifest',action='store_true');p.add_argument('--self-test',action='store_true')
    for k in ['input-dir','reference-script','reference-14e','reference-14f','manifest','out-dir','checkpoint','reference-16a','reference-18a','reference-17e']:p.add_argument('--'+k)
    g=p.add_mutually_exclusive_group();g.add_argument('--embedding-npz');g.add_argument('--polymer-embeddings');a=p.parse_args()
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.epochs=5;a.iterations=5;a.bootstrap=100;a.ftir_dim=8
    if len(set(a.seeds))!=len(a.seeds) or min(a.outer_folds,a.inner_folds)<2 or min(a.threads,a.bootstrap,a.epochs,a.latent_dim,a.hidden_dim,a.ftir_dim,a.iterations)<1 or min(a.lr,a.temperature,a.order_weight,a.ridge_alpha)<=0:p.error('Invalid parameters')
    if not 0<a.alignment_alpha<1 or a.reg_weight<=0:p.error('Invalid joint loss weights')
    return a

def load(ref,a,root):
    d=ref.load(a,root);n=len(d['ids']);old=None
    if a.self_test:
        rng=np.random.default_rng(1802);G=d['C']@rng.normal(size=(d['C'].shape[1],81));T=rng.normal(size=(n,210));G[:4]=np.nan;T[:4]=np.nan;T[4:,0]=1e-18;T[-1,0]=1.;d['C'][1]=np.nan
    else:
        jp=Path(a.reference_17e) if a.reference_17e else root/'4_latent_17e_outputs'/'4_latent_17e_recovered_chain_benchmark.json';j=json.loads(jp.read_text(encoding='utf-8-sig'))
        if j.get('stability_revision')!='17e-scale-fix-v1':raise ValueError('Corrected 17e JSON required')
        if j['target']!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('17e cohort mismatch')
        for k in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
            if j['source'][k]!=d['source'][k]:raise ValueError('17e source mismatch: '+k)
        if j['parameters']['preprocess']!=a.preprocess:raise ValueError('17e preprocess mismatch')
        G=np.asarray(j['descriptor_values']['G-Multi'],float);T=np.asarray(j['descriptor_values']['T-Multi'],float)
        if G.shape!=(n,81) or T.shape!=(n,210):raise ValueError('Descriptor dimensions mismatch')
        old={'path':str(jp),'sha256':ref.hashfile(jp),'folds':{(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in j['outer_folds']},'pred':{}}
        ix=[j['parameters']['seeds'].index(s) for s in a.seeds]
        for name,key in [(HIST,HIST),(PREV,'Hist+GT')]:
            pred=np.asarray(j['OOF_predictions'][key],float)[ix];assert pred.shape==(len(a.seeds),n) and np.isfinite(pred).all();old['pred'][name]=pred
    if d['S'] is None:raise ValueError('Frozen Polymer embeddings required')
    d['chain']=np.c_[G,T];d['spectra']=ref.pool(d['X'],d['inv'],n)
    if not np.isfinite(d['spectra']).all() or not np.isfinite(d['y']).all():raise ValueError('Nonfinite spectra or labels')
    d['available']={'RDKit':np.isfinite(d['C']).any(1),'Polymer':np.isfinite(d['S']).all(1),'FTIR':np.ones(n,bool),'Chain':np.isfinite(G).any(1)&np.isfinite(T).any(1)}
    return d,old

def standard(A,B):
    A=np.asarray(A,float);B=np.asarray(B,float);keep=np.isfinite(A).any(0);A=A[:,keep];B=B[:,keep]
    if not A.shape[1]:return np.zeros((len(A),1)),np.zeros((len(B),1))
    ma=~np.isfinite(A);mb=~np.isfinite(B);med=np.nanmedian(np.where(ma,np.nan,A),0);A=np.where(ma,med,A);B=np.where(mb,med,B);mu=A.mean(0);sd=A.std(0);k=sd>1e-8*np.maximum(1,np.max(abs(A),0));U=np.clip((A[:,k]-mu[k])/sd[k],-50,50);V=np.clip((B[:,k]-mu[k])/sd[k],-50,50)
    return (U,V) if U.shape[1] else (np.zeros((len(A),1)),np.zeros((len(B),1)))

def features(d,tr,te,a,seed):
    out={};raw={'RDKit':d['C'],'Polymer':d['S'],'Chain':d['chain']};X=d['spectra'];p=PCA(n_components=min(a.ftir_dim,len(tr)-1,X.shape[1]),svd_solver='randomized',random_state=seed).fit(X[tr])
    for v in VIEWS:
        mt=d['available'][v][tr];mv=d['available'][v][te]
        if mt.sum()<3:raise ValueError('Too few available training samples: '+v)
        A,B=(p.transform(X[tr]),p.transform(X[te])) if v=='FTIR' else (raw[v][tr],raw[v][te]);U,V=standard(A[mt],B);AA=np.zeros((len(tr),U.shape[1]));AA[mt]=U;V[~mv]=0;out[v]=(AA,V,mt,mv)
    return out

class Projector(nn.Module):
    def __init__(self,p,a):
        super().__init__();self.enc=nn.Linear(p,a.latent_dim) if a.projector=='linear' else nn.Sequential(nn.Linear(p,a.hidden_dim),nn.GELU(),nn.Linear(a.hidden_dim,a.latent_dim));self.head=nn.Linear(a.latent_dim,1)
    def forward(self,x):return F.normalize(self.enc(x),p=2,dim=1,eps=1e-8)

def rank_indices(y):
    n=len(y);dist=(y[:,None]-y[None,:]).abs();m=~torch.eye(n,dtype=torch.bool);ix=torch.arange(n).expand(n,n)[m].reshape(n,n-1);sd,order=dist.gather(1,ix).sort(1);idx=ix.gather(1,order);start=torch.searchsorted(sd.contiguous(),sd.contiguous(),right=False);return idx,start

def order_loss(z,idx,start,tau):
    # Eq.4: denominator contains all k != i with d(i,k) >= d(i,j), including ties and j.
    logits=(z@z.T/tau).gather(1,idx);suffix=torch.logcumsumexp(logits.flip(1),dim=1).flip(1);return (suffix.gather(1,start)-logits).mean()

def test_order():
    y=torch.tensor([0.,0.,1.,2.,3.]);z=F.normalize(torch.randn(5,4),dim=1).requires_grad_();i,s=rank_indices(y);loss=order_loss(z,i,s,.1);d=(y[:,None]-y[None,:]).abs();log=z@z.T/.1;terms=[]
    for a in range(len(y)):
        for b in range(len(y)):
            if a!=b:
                m=(d[a]>=d[a,b]);m[a]=False;terms.append(torch.logsumexp(log[a,m],0)-log[a,b])
    assert torch.allclose(loss,torch.stack(terms).mean(),atol=1e-6);loss.backward();assert torch.isfinite(z.grad).all()

def learn(A,B,mt,mv,y,a,seed,mode):
    torch.manual_seed(seed);m=Projector(A.shape[1],a);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=a.weight_decay);x=torch.tensor(A[mt],dtype=torch.float32);yt=torch.tensor(y[mt],dtype=torch.float32);idx,start=rank_indices(torch.tensor(y[mt],dtype=torch.float64));yt=(yt-yt.mean())/yt.std(unbiased=False).clamp_min(1e-6);trace=[]
    for epoch in range(a.epochs):
        opt.zero_grad();z=m(x);reg=F.mse_loss(m.head(z).squeeze(1),yt);ordl=order_loss(z,idx,start,a.temperature);loss=reg if mode=='Regression' else ordl if mode=='ORDER' else reg+a.order_weight*ordl
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss: '+mode)
        loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step()
        if epoch in [0,a.epochs-1]:trace.append([float(reg.detach()),float(ordl.detach()),float(loss.detach())])
    m.eval()
    with torch.no_grad():U=m(torch.tensor(A,dtype=torch.float32)).numpy();V=m(torch.tensor(B,dtype=torch.float32)).numpy()
    if not np.isfinite(U).all() or not np.isfinite(V).all():raise FloatingPointError('Nonfinite embeddings')
    U[~mt]=0;V[~mv]=0;return U,V,trace

def alignment_loss(U,V,tau):
    # Symmetric positive-inclusive NT-Xent; both same-view and cross-view negatives.
    # Eq.2 as printed omits the positive from the denominator; here it is included.
    n=len(U);mask=torch.eye(n,dtype=torch.bool,device=U.device)
    cross=U@V.T/tau;pos=cross.diag()
    uu=(U@U.T/tau).masked_fill(mask,-torch.inf);vv=(V@V.T/tau).masked_fill(mask,-torch.inf)
    return .5*((torch.logsumexp(torch.cat([cross,uu],1),1)-pos).mean()+(torch.logsumexp(torch.cat([cross.T,vv],1),1)-pos).mean())

def test_alignment():
    u=F.normalize(torch.randn(5,4),dim=1).requires_grad_();v=F.normalize(torch.randn(5,4),dim=1).requires_grad_();l=alignment_loss(u,v,.1);terms=[]
    for x,z in [(u,v),(v,u)]:
        for i in range(len(x)):
            logits=torch.cat([(x[i]@z.T)/.1,(x[i]@x[torch.arange(len(x))!=i].T)/.1]);terms.append(torch.logsumexp(logits,0)-(x[i]@z[i])/.1)
    assert torch.allclose(l,torch.stack(terms).mean(),atol=1e-6) and l>=0
    assert torch.allclose(l,alignment_loss(v,u,.1),atol=1e-6)
    l.backward();assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()

def learn_joint(B,y,a,seed,mode):
    models=nn.ModuleDict();xs={};ms={};ys={};ranks={};trace=[]
    for vi,v in enumerate(VIEWS):
        A,_,mt,_=B[v];torch.manual_seed(seed+101*vi);models[v]=Projector(A.shape[1],a)
        xs[v]=torch.tensor(A,dtype=torch.float32);ms[v]=torch.tensor(mt,dtype=torch.bool)
        yt=torch.tensor(y[mt],dtype=torch.float32);ys[v]=(yt-yt.mean())/yt.std(unbiased=False).clamp_min(1e-6)
        ranks[v]=rank_indices(torch.tensor(y[mt],dtype=torch.float64))
    pairs=[(u,v,ms[u]&ms[v]) for i,u in enumerate(VIEWS) for v in VIEWS[i+1:] if int((ms[u]&ms[v]).sum())>=2]
    if not pairs:raise ValueError('No paired training samples')
    opt=torch.optim.AdamW(models.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    for epoch in range(a.epochs):
        opt.zero_grad();z={v:models[v](xs[v]) for v in VIEWS}
        align=torch.stack([alignment_loss(z[u][mask],z[v][mask],a.temperature) for u,v,mask in pairs]).mean()
        order=torch.stack([order_loss(z[v][ms[v]],*ranks[v],a.temperature) for v in VIEWS]).mean()
        reg=torch.stack([F.mse_loss(models[v].head(z[v][ms[v]]).squeeze(1),ys[v]) for v in VIEWS]).mean()
        loss=align if mode=='Align' else (1-a.alignment_alpha)*align+a.alignment_alpha*order
        if mode=='Align+ORDER+Reg':loss=loss+a.reg_weight*reg
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite joint loss: '+mode)
        loss.backward();nn.utils.clip_grad_norm_(models.parameters(),5.,error_if_nonfinite=True);opt.step()
        if epoch in [0,a.epochs-1]:trace.append({'align':float(align.detach()),'order':float(order.detach()),'reg':float(reg.detach()),'total':float(loss.detach())})
    models.eval();out={}
    with torch.no_grad():
        for v in VIEWS:
            A,C,mt,mv=B[v];U=models[v](xs[v]).numpy();V=models[v](torch.tensor(C,dtype=torch.float32)).numpy()
            if not np.isfinite(U).all() or not np.isfinite(V).all():raise FloatingPointError('Nonfinite joint embeddings')
            U[~mt]=0;V[~mv]=0;out[v]=(U,V)
    return out,trace

def retrieval_counts(Z,B):
    out={}
    for i,u in enumerate(VIEWS):
        for v in VIEWS[i+1:]:
            m=B[u][3]&B[v][3];n=int(m.sum());key=u+'|'+v
            if n<2:out[key]=[0.,0];continue
            s=Z[u][1][m]@Z[v][1][m].T;c=0.
            for t in [s,s.T]:
                winners=np.isclose(t,t.max(1,keepdims=True),rtol=0,atol=1e-7);c+=float(np.sum(winners.diagonal()/winners.sum(1)))
            out[key]=[c,2*n]
    return out

def head(ref,A,B,y,a,seed,kind):
    if kind=='Ridge':q=Ridge(alpha=a.ridge_alpha).fit(A,y).predict(B)
    elif kind=='GP':q=ref.gp(A,B,y)
    elif np.max(np.ptp(A,axis=0))<1e-12:q=np.full(len(B),y.mean())
    else:q=CatBoostRegressor(iterations=a.iterations,depth=a.depth,learning_rate=a.learning_rate,l2_leaf_reg=a.l2,thread_count=a.threads,random_seed=seed,verbose=False,allow_writing_files=False).fit(A,y).predict(B)
    if not np.isfinite(q).all() or np.max(abs(q))>max(100.,10*np.max(abs(y))+10):raise FloatingPointError('Abnormal prediction: '+kind)
    return q

def triple_acc(Z,y):
    if len(y)<3:return [0,0]
    d=abs(y[:,None]-y[None,:]);Z=Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-12);s=Z@Z.T;n=len(y);m=~np.eye(n,dtype=bool);valid=(d[:,:,None]+1e-10<d[:,None,:])&m[:,:,None]&m[:,None,:];g=(s[:,:,None]-s[:,None,:])[valid];return [float(np.sum(g>1e-10)+.5*np.sum(abs(g)<=1e-10)),int(len(g))]

def fold_predict(ref,d,tr,te,a,seed,diagnostics=False):
    B=features(d,tr,te,a,seed);y=d['y'][tr];Q={};diag={};traces={};retrieval={};joint_cache={}
    for mode in MODES:
        Z={};diag[mode]={};traces[mode]={}
        if mode in JOINT:
            joint_cache[mode],traces[mode]['joint']=learn_joint(B,y,a,seed,mode)
        elif mode=='Align+ORDER+Raw':traces[mode]['source']='Same Align+ORDER embeddings; no additional training'
        if diagnostics and mode in JOINT:retrieval[mode]=retrieval_counts(joint_cache[mode],B)
        for vi,v in enumerate(VIEWS):
            A,C,mt,mv=B[v]
            if mode=='Raw':U,V=A,C
            elif mode in JOINT:U,V=joint_cache[mode][v]
            elif mode=='Align+ORDER+Raw':U,V=joint_cache['Align+ORDER'][v]
            else:U,V,t=learn(A,C,mt,mv,y,a,seed+101*vi,mode);traces[mode][v]=t
            if diagnostics:diag[mode][v]=triple_acc(V[mv],d['y'][te][mv])
            U0,V0=standard(U[mt],V);U1=np.zeros((len(tr),U0.shape[1]));U1[mt]=U0;V0[~mv]=0
            if mode=='Align+ORDER+Raw':
                U1=np.c_[U1/np.sqrt(U1.shape[1]),A/np.sqrt(A.shape[1])];V0=np.c_[V0/np.sqrt(V0.shape[1]),C/np.sqrt(C.shape[1])]
            Z[v]=(U1,V0,mt,mv)
        fu=[];fv=[]
        for v in VIEWS:
            U,V,mt,mv=Z[v];fu.extend([U/(np.sqrt(2.) if mode=='Align+ORDER+Raw' else np.sqrt(U.shape[1])),mt[:,None].astype(float)]);fv.extend([V/(np.sqrt(2.) if mode=='Align+ORDER+Raw' else np.sqrt(V.shape[1])),mv[:,None].astype(float)])
        Z['Fusion']=(np.concatenate(fu,1),np.concatenate(fv,1),np.ones(len(tr),bool),np.ones(len(te),bool))
        for v,(U,V,mt,mv) in Z.items():
            for kind in a.models:
                p=head(ref,U[mt],V,y[mt],a,seed,kind);p[~mv]=y.mean();Q[(mode,v,kind)]=p
    return Q,diag,traces,retrieval

def run(ref,d,old,a):
    y=d['y'];n=len(y);S=len(a.seeds);P={};records=[];diag=[]
    def store(k,si,te,p):
        if k not in P:P[k]=np.full((S,n),np.nan)
        P[k][si,te]=p
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for f,(tr,te) in enumerate(ref.folds(d,seed,a.outer_folds)):
            assert not np.intersect1d(tr,te).size;seen[te]+=1
            if old and old['folds'][(seed,f)]!=sorted(d['ids'][te].tolist()):raise ValueError('17e fold mismatch')
            if d['manifest']:
                mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']}
                if mf[(seed,f)]!=sorted(d['ids'][te].tolist()):raise ValueError('14f fold mismatch')
            print(f'[18b] seed {seed} | fold {f+1}/{a.outer_folds}',flush=True);sse={};covered=np.zeros(n,int);fs=seed*101+f*17+71
            for j,(it,iv) in enumerate(ref.folds(d,fs,a.inner_folds,tr)):
                if np.intersect1d(it,iv).size or np.setdiff1d(np.r_[it,iv],tr).size:raise ValueError('Inner split leakage')
                covered[iv]+=1;q,_,_,_=fold_predict(ref,d,it,iv,a,fs+j)
                for k,p in q.items():sse[k]=sse.get(k,0.)+float(np.sum((y[iv]-p)**2))
            if not np.all(covered[tr]==1):raise ValueError('Inner OOF incomplete')
            q,dg,t,ret=fold_predict(ref,d,tr,te,a,fs+1000,True);selected={}
            for k,p in q.items():store('/'.join(k),si,te,p)
            for mode in MODES:
                for v in ALL+['Selected']:
                    cand=[k for k in sse if k[0]==mode and (v=='Selected' or k[1]==v)];k=min(cand,key=lambda k:sse[k]);name=f'{mode}/{v}/nested';store(name,si,te,q[k]);selected[name]='/'.join(k)
            records.append({'seed':seed,'fold':f,'train_items':d['ids'][tr].tolist(),'test_items':d['ids'][te].tolist(),'selected':selected,'inner_SSE':{'/'.join(k):v for k,v in sse.items()},'loss_first_last':t});diag.append({'seed':seed,'fold':f,'triple_accuracy_counts':dg,'retrieval_top1_counts':ret})
        if not np.all(seen==1):raise ValueError('Outer OOF incomplete')
    if old:
        P.update(old['pred'])
        for mode in MODES:
            for v in ['Fusion','Selected']:
                k=f'{mode}/{v}/nested';P['Hist+'+k]=.5*(P[HIST]+P[k])
    if not all(np.isfinite(p).all() for p in P.values()):raise ValueError('Nonfinite/incomplete OOF')
    return P,records,diag

def summarize(ref,d,P,a):
    y=d['y'];summary={k:{'mean_R2':float(np.mean([ref.metrics(y,p)['R2'] for p in z])),'per_seed':[ref.metrics(y,p) for p in z]} for k,z in P.items()};rng=np.random.default_rng(1802);idx=rng.integers(len(y),size=(a.bootstrap,len(y)));den=np.var(y[idx],axis=1);pairs={}
    def compare(base,new):
        gain=np.mean((P[base]-y)**2-(P[new]-y)**2,axis=0);b=gain[idx].mean(1)/np.maximum(den,1e-14);pairs[new+' vs '+base]={'delta_R2':float(gain.mean()/np.var(y)),'CI95':np.quantile(b,[.025,.975]).tolist(),'per_item_delta_MSE':gain.tolist()}
    for v in ALL+['Selected']:
        for mode in ['ORDER','ORDER+Reg']:compare(f'Regression/{v}/nested',f'{mode}/{v}/nested');compare(f'Raw/{v}/nested',f'{mode}/{v}/nested')
    for v in ALL+['Selected']:
        for mode in JOINT+['Align+ORDER+Raw']:
            for base in ['Raw','Regression','ORDER','Align']:
                if base!=mode:compare(f'{base}/{v}/nested',f'{mode}/{v}/nested')
        compare(f'Align+ORDER/{v}/nested',f'Align+ORDER+Raw/{v}/nested')
    if PREV in P:
        for mode in MODES:
            for v in ['Fusion','Selected']:
                k=f'Hist+{mode}/{v}/nested';compare(PREV,k);compare(HIST,k)
        for mode in ['ORDER','ORDER+Reg']+JOINT+['Align+ORDER+Raw']:
            for v in ['Fusion','Selected']:compare(f'Hist+Regression/{v}/nested',f'Hist+{mode}/{v}/nested')
    return summary,pairs

def plot(d,P,S,pairs,diag,records,a,path):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'axes.axisbelow':True});fig,ax=plt.subplots(3,3,figsize=(10.6,10.4),layout='constrained');ax=ax.ravel();y=d['y'];r=lambda k:S[k]['mean_R2'];x=np.arange(len(ALL));w=.10
    ax[0].bar(range(4),[d['available'][v].sum() for v in VIEWS],color=['#4779a9','#927caf','#308e85','#c57d57']);ax[0].set_xticks(range(4),VIEWS,rotation=20);ax[0].axhline(len(y),color='gray',ls='--');ax[0].set_title('a | Modality coverage');ax[0].set_ylabel('Polymer Items')
    for i,mode in enumerate(MODES):ax[1].bar(x+(i-(len(MODES)-1)/2)*w,[r(f'{mode}/{v}/nested') for v in ALL],w,label=SHORT[i],color=COLORS[i])
    ax[1].set_xticks(x,ALL,rotation=30);ax[1].legend(fontsize=6,ncol=2);ax[1].set_title('b | Nested same-view prediction');ax[1].set_ylabel('Mean OOF R²');ax[1].axhline(0,color='gray',lw=.6)
    keys=[f'{m}/Fusion/nested' for m in MODES];labels=SHORT.copy();cs=COLORS.copy()
    if PREV in P:
        keys=[HIST,PREV]+[f'Hist+{m}/Fusion/nested' for m in MODES];labels=['14g','17e']+['H+'+t for t in SHORT];cs=['#9a9fa5','#849bb1']+COLORS
    ax[2].bar(range(len(keys)),[r(k) for k in keys],color=cs);ax[2].set_xticks(range(len(keys)),labels,rotation=55,ha='right',fontsize=7);ax[2].axhline(.5,color='gray',ls='--');ax[2].set_title('c | Fusion / historical blends');ax[2].set_ylabel('Mean OOF R²')
    for i,m in enumerate(MODES):
        vals=[]
        for v in VIEWS:
            z=np.sum([e['triple_accuracy_counts'][m][v] for e in diag],axis=0);vals.append(z[0]/max(z[1],1))
        ax[3].bar(np.arange(4)+(i-(len(MODES)-1)/2)*w,vals,w,color=COLORS[i],label=SHORT[i])
    ax[3].axhline(.5,color='gray',ls='--');ax[3].set_xticks(range(4),VIEWS,rotation=20);ax[3].set_ylim(0,1);ax[3].set_title('d | Held-out distance-order accuracy');ax[3].legend(fontsize=6,ncol=2)
    for i,m in enumerate(['Align+ORDER','Align+ORDER+Reg','Align+ORDER+Raw']):
        for j,v in enumerate(ALL):
            t=pairs[f'{m}/{v}/nested vs Align/{v}/nested'];yy=j+(i-1)*.22;c=COLORS[MODES.index(m)];ax[4].hlines(yy,*t['CI95'],color=c);ax[4].scatter(t['delta_R2'],yy,color=c,s=18,label=SHORT[MODES.index(m)] if j==0 else None)
    ax[4].set_yticks(range(len(ALL)),ALL);ax[4].axvline(0,color='gray',ls='--');ax[4].set_title('e | ΔR² vs alignment only');ax[4].legend(fontsize=7)
    base=PREV if PREV in P else 'Regression/Fusion/nested';new='Hist+Align+ORDER/Fusion/nested' if PREV in P else 'Align+ORDER/Fusion/nested';lo=min(y.min(),P[new].mean(0).min(),P[base].mean(0).min());hi=max(y.max(),P[new].mean(0).max(),P[base].mean(0).max());ax[5].plot([lo,hi],[lo,hi],'--',color='gray',lw=.9)
    for k,c,l in [(base,'#9a9fa5','Reference'),(new,'#246c77','Align+ORDER')]:ax[5].scatter(y,P[k].mean(0),s=11,alpha=.65,color=c,label=l)
    ax[5].set_title('f | Unseen-polymer prediction');ax[5].set_xlabel('Measured log10 P');ax[5].set_ylabel('Mean OOF prediction');ax[5].legend(fontsize=7)
    gain=np.sort(np.mean((P[base]-y)**2-(P[new]-y)**2,axis=0));ax[6].bar(np.arange(len(y)),gain,color=np.where(gain>=0,'#308e85','#c57d57'),width=1);ax[6].axhline(0,color='gray');ax[6].set_title('g | Per-polymer prediction gain');ax[6].set_ylabel('Δ squared error');ax[6].set_xlabel('Items sorted by gain')
    low=y<a.low_threshold
    for i,(k,c,l) in enumerate([(base,'#9a9fa5','Reference'),(new,'#246c77','Align+ORDER')]):ax[7].bar(np.arange(2)+(i-.5)*.35,[np.mean((P[k][:,mask]-y[mask])**2) if mask.any() else np.nan for mask in [low,~low]],.35,color=c,label=l)
    ax[7].set_xticks(range(2),['Low P','Other']);ax[7].set_title('h | Low-permeability robustness');ax[7].set_ylabel('OOF MSE');ax[7].legend(fontsize=7)
    pairkeys=[u+'|'+v for i,u in enumerate(VIEWS) for v in VIEWS[i+1:]];mat=[]
    for m in JOINT:
        row=[]
        for k in pairkeys:
            z=np.sum([e['retrieval_top1_counts'][m][k] for e in diag],axis=0);row.append(z[0]/max(z[1],1))
        mat.append(row)
    im=ax[8].imshow(mat,vmin=0,vmax=1,cmap='viridis',aspect='auto');ax[8].grid(False);ax[8].set_xticks(range(6),[k.replace('RDKit','R').replace('Polymer','P').replace('FTIR','F').replace('Chain','C').replace('|','–') for k in pairkeys],fontsize=8);ax[8].set_yticks(range(3),['Align','A+O','A+O+R']);ax[8].set_title('i | Held-out cross-modal top-1');fig.colorbar(im,ax=ax[8],fraction=.047,pad=.03)
    for i,row in enumerate(mat):
        for j,v in enumerate(row):ax[8].text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if v<.55 else 'black')
    fig.suptitle(f'4_latent_18b | Cross-modal alignment + ORDER — CO2\n{len(y)} polymer Items · repeated nested grouped validation',fontsize=13,fontweight='bold');fig.savefig(path,dpi=600);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;path=Path(a.reference_18a) if a.reference_18a else root/'4_latent_18a_chain_ftir_backmapping.py';sp=importlib.util.spec_from_file_location('stage18b_18a',path);helper=importlib.util.module_from_spec(sp);sys.modules[sp.name]=helper;sp.loader.exec_module(helper)
    ref=helper.imp(Path(a.reference_16a) if a.reference_16a else root/'4_latent_16a_pairwise_difference_regression.py');torch.set_num_threads(a.threads);test_order();test_alignment();d,old=load(ref,a,root);print(f'[18b] {len(d["ids"])} Items / {len(d["X"])} spectra | coverage '+str({k:int(v.sum()) for k,v in d['available'].items()}),flush=True)
    with threadpool_limits(limits=a.threads):P,records,diag=run(ref,d,old,a);S,pairs=summarize(ref,d,P,a)
    out=Path(a.out_dir) if a.out_dir else root/'4_latent_18b_outputs';out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';plot(d,P,S,pairs,diag,records,a,png)
    report={'experiment':NAME,'revision':'18b-joint-order-alpha-v2','parameters':vars(a),'source':d['source'],'reference_17e':None if not old else {'path':old['path'],'sha256':old['sha256']},'cohort':{'Item':d['ids'].tolist(),'actual_log10':d['y'],'n_spectra':len(d['X']),'available':{k:v.astype(int) for k,v in d['available'].items()}},'summary':S,'paired_comparisons':pairs,'outer_folds':records,'ordinal_diagnostics':diag,'OOF_predictions':P,'caveats':['ORDER uses relative distances of log10 CO2 training labels, not scalar rank or direct pairwise difference regression. Joint modes average six bidirectional pair alignment losses and four within-view ORDER losses; missing pairs masked. Positive-inclusive NT-Xent denominator used (printed Eq.2 omits positive). Fixed alpha, not ORDER-dyn. Raw bypass reuses identical aligned embeddings.','Projector architecture, epochs, alpha and regression weights fixed in advance; head and feature-space selection use inner OOF SSE. Projectors refit on each outer training fold.','Polymer uses full frozen vectors, FTIR uses PCA of polymer means (not 16a spectral-statistics fusion).','Missing entire modalities excluded from corresponding projector/head training; single-view prediction falls back to training mean; fusion uses zeros and availability indicators. Full cohort retained.','Historical OOF predictions only used for fixed 50:50 outer-test blends, never training or tuning. Comparison to 17e is historical; repeated benchmark reuse makes gains exploratory.','Paired bootstrap conditional on fitted models; not retraining uncertainty. Same-structure different Items may span historical splits.']}
    raw=json.dumps(helper.clean(report),separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();jp=out/f'{NAME}.json'
    if len(raw)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined output exceeds 10 MB')
    jp.write_bytes(raw)
    for k in S:
        if k.endswith('/Selected/nested') or k in [HIST,PREV]:print(f'{k}: {S[k]["mean_R2"]:.5f}')
    print(f'[18b] Saved {png} and {jp}',flush=True)
if __name__=='__main__':main()
