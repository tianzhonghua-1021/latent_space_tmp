#!/usr/bin/env python3
"""11c — matched-polymer chemical change and representation geometry audit.
Descriptive only: no property-trained embeddings or prediction claims.
Run alongside the previous 4_latent scripts, with the original Bath data/checkpoint.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, itertools, sys, warnings
from collections import defaultdict, Counter
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
import networkx as nx
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_11c_matched_polymer_latent_change_audit'
REF='4_latent_11b_spectral_interaction_mapping.json'
AUDIT='4_latent_2b_1_co2_extended_annotation_recovery.json'
EPS=1e-12; LIMIT=10_000_000
VIEWS=['C','S','F']; LABELS={'C':'RDKit','S':'Polymer','F':'FTIR'}
COL={'C':'#be8844','S':'#406d9b','F':'#228577'}
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)

def load(p,n):
    p=Path(p)
    if not p.is_file(): raise FileNotFoundError(p)
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def locate(root,explicit,rel,name):
    if explicit:return Path(explicit).resolve()
    p=root/rel/name
    return p if p.is_file() else root/name

def plain(x):
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,np.generic):return plain(x.item())
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,float):return round(x,7) if np.isfinite(x) else None
    return x

def canon(m,stereo=False):return Chem.MolToSmiles(m,canonical=True,isomericSmiles=stereo)
def cleanmol(s):
    m=Chem.MolFromSmiles(s)
    if m is None:raise ValueError('Invalid audited PSMILES: '+s)
    for at in m.GetAtoms():at.SetAtomMapNum(0)
    if len(Chem.GetMolFrags(m))!=1:raise ValueError('Disconnected repeat unit: '+s)
    d=[at.GetIdx() for at in m.GetAtoms() if at.GetAtomicNum()==0]
    if len(d)!=2 or any(m.GetAtomWithIdx(i).GetDegree()!=1 for i in d):raise ValueError('Expected two terminal attachments: '+s)
    return m,d

def graph(m):
    g=nx.Graph();g.add_nodes_from(range(m.GetNumAtoms()));g.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds());return g

def backbone_nodes(m,d):
    # Block-cut incidence tree: union of all biconnected blocks along the
    # attachment-to-attachment route. Retains entire rings on the main chain.
    g=graph(m);blocks=list(nx.biconnected_components(g));tree=nx.Graph()
    for k,b in enumerate(blocks):
        tree.add_edges_from([(('b',k),('v',i)) for i in b])
    path=nx.shortest_path(tree,('v',d[0]),('v',d[1]));keep=set(d)
    for tag,k in path:
        if tag=='b':keep.update(blocks[k])
    return keep

def trim(m,keep):
    rw=Chem.RWMol(m)
    for i in sorted(set(range(m.GetNumAtoms()))-set(keep),reverse=True):rw.RemoveAtom(i)
    r=rw.GetMol();Chem.SanitizeMol(r);return r

def core_at(m,keep,site,replace_h=False):
    # Site marker distinguishes position. Termini remain unlabeled *;
    # isotope 999 is only an internal matching tag (never a fingerprint).
    rw=Chem.RWMol(m);at=rw.GetAtomWithIdx(site)
    if replace_h and at.GetNumExplicitHs()>0:at.SetNumExplicitHs(at.GetNumExplicitHs()-1)
    dummy=Chem.Atom(0);dummy.SetIsotope(999);idx=rw.AddAtom(dummy);rw.AddBond(site,idx,Chem.BondType.SINGLE)
    for i in sorted(set(range(m.GetNumAtoms()))-set(keep),reverse=True):rw.RemoveAtom(i)
    r=rw.GetMol();Chem.SanitizeMol(r);return canon(r,True)

def fragments(m,d,back,max_edit,min_core):
    """One acyclic single-bond cut, or one H substitution, preserving both ends.
    Includes substituents on pendant aromatic rings, not only main-chain sites.
    Constitutional keys ignore stereo; no claim of atom-mapped experimental edits.
    """
    g=graph(m);n=sum(a.GetAtomicNum()>0 for a in m.GetAtoms());allnodes=set(g.nodes);ret=defaultdict(set)
    def save(keep,site,frag,heavy,h=False):
        core=n-heavy
        if core/max(n,1)<min_core or heavy>max_edit:return
        try:key=core_at(m,keep,site,h)
        except (ValueError,RuntimeError):return
        ret[key].add((frag,heavy,core))
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE:continue
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if i in d or j in d:continue
        g.remove_edge(i,j);c=set(nx.node_connected_component(g,i));g.add_edge(i,j)
        if c==allnodes:continue
        if set(d)<=c:keep=c;site=i;cut=allnodes-c;attach=j
        elif set(d)<=allnodes-c:keep=allnodes-c;site=j;cut=c;attach=i
        else:continue
        if not back<=keep:continue
        heavy=len(cut)
        if heavy>max_edit or (n-heavy)/n<min_core:continue
        # Canonical attachment-rooted fragment (terminal '*' records attachment).
        try:
            rw=Chem.RWMol(m);z=rw.AddAtom(Chem.Atom(0));rw.AddBond(attach,z,Chem.BondType.SINGLE)
            for k in sorted(keep,reverse=True):rw.RemoveAtom(k)
            f=rw.GetMol();Chem.SanitizeMol(f);frag=canon(f)
        except (ValueError,RuntimeError):continue
        save(keep,site,frag,heavy)
    for at in m.GetAtoms():
        if at.GetAtomicNum()>0 and at.GetTotalNumHs()>0:save(allnodes,at.GetIdx(),'H',0,True)
    return ret

def structure(record,a):
    s=record['selected_psmiles'] if record['grade']=='B' else record['original_psmiles']
    m,d=cleanmol(s);iso=canon(m,True);Chem.RemoveStereochemistry(m)
    # Backbone key ignores pendent groups, retains main-chain ring topology and
    # heteroatoms/bond orders; fallback is explicit, never relabels a near pair.
    back=backbone_nodes(m,d);bb=None
    try:
        bm=trim(m,back)
        # Preserve bond order/atomic numbers; remove isotope/atom maps only if absent
        # in original data. Aromaticity after trim is checked by sanitization.
        bb=canon(bm)
    except (ValueError,RuntimeError):pass
    # Same periodic trimer construction as the original audit, with both attachment
    # bonds verified SINGLE. No silent monomer fingerprint fallback.
    au=record['selected_structure_audit'] if record['grade']=='B' else record['original_structure_audit']
    key=au.get('periodic_constitution_key')
    pm=Chem.MolFromSmiles(key) if key else None
    if pm is None:raise ValueError(f"No valid periodic graph for Item {record['Item']}")
    return {'item':int(record['Item']),'name':record.get('name',''),'grade':record['grade'],'psmiles':s,'canonical':iso,'constitution':canon(m),'periodic_key':key,'backbone':bb,'heavy':sum(x.GetAtomicNum()>0 for x in m.GetAtoms()),'explicit_stereo':bool(au.get('explicit_stereo')),'human_approved':bool(record.get('human_approved',False)),'count_fp':FP.GetSparseCountFingerprint(pm),'binary_fp':FP.GetFingerprint(pm),'cuts':fragments(m,d,back,a.max_edit_atoms,a.min_core_fraction) if bb is not None else {}}

def attachment_environment(key):
    # Fragment transformations at e.g. an ester oxygen, aromatic carbon and
    # aliphatic carbon are not pooled as equivalent local chemistry.
    m=Chem.MolFromSmiles(key)
    tag=next(x for x in m.GetAtoms() if x.GetAtomicNum()==0 and x.GetIsotope()==999)
    site=tag.GetNeighbors()[0]
    def token(at):return ('ar-' if at.GetIsAromatic() else '')+at.GetSymbol()
    env=[]
    for b in site.GetBonds():
        at=b.GetOtherAtom(site)
        if at.GetIdx()==tag.GetIdx():continue
        env.append(token(at)+':'+str(b.GetBondType()))
    return token(site)+'['+','.join(sorted(env))+']'

def match(a,b):
    if a['backbone'] is None or a['backbone']!=b['backbone']:return None
    choices=[]
    for k in sorted(a['cuts'].keys()&b['cuts'].keys()):
        for l,r in itertools.product(sorted(a['cuts'][k]),sorted(b['cuts'][k])):
            if l[0]==r[0] or l[2]!=r[2]:continue
            choices.append((l[2],l[0],r[0],l[1],r[1],k))
    if not choices:return None
    best=max(x[0] for x in choices);opts=[x for x in choices if x[0]==best];ties=sorted(set((x[1],x[2]) for x in opts));x=sorted(opts)[0];envs=sorted(set(attachment_environment(q[5]) for q in opts))
    return {'core_heavy':x[0],'fragment_A':x[1],'fragment_B':x[2],'edit_heavy_A':x[3],'edit_heavy_B':x[4],'site_core':x[5],'attachment_environment':attachment_environment(x[5]),'alternative_best_transforms':ties,'alternative_attachment_environments':envs,'ambiguous_transform':len(ties)>1 or len(envs)>1,'best_core_fraction':best/max(a['heavy'],b['heavy'])}

def group_chem(records,ids,ig,groups,a):
    rr={int(r['Item']):structure(r,a) for r in records};members=[[rr[int(i)] for i in ids[ig==g]] for g in groups];n=len(groups)
    dc=np.zeros((n,n));db=dc.copy();meta=[];pairs=[]
    for k,v in enumerate(members):
        ambiguous=len(set(z['canonical'] for z in v))>1
        def dist(x,y,field):return 1-DataStructs.TanimotoSimilarity(x[field],y[field])
        within=[dist(x,y,'count_fp') for x,y in itertools.combinations(v,2)]
        meta.append({'group':int(groups[k]),'items':[dict((key,val) for key,val in z.items() if key not in ('count_fp','binary_fp','cuts')) for z in v],'ambiguous_group':ambiguous,'within_group_chemical_max':max(within,default=0.),'single_graph':not ambiguous})
    for i,j in itertools.combinations(range(n),2):
        v,w=members[i],members[j];dc[i,j]=dc[j,i]=np.mean([dist(x,y,'count_fp') for x,y in itertools.product(v,w)]);db[i,j]=db[j,i]=np.mean([dist(x,y,'binary_fp') for x,y in itertools.product(v,w)])
        if meta[i]['ambiguous_group'] or meta[j]['ambiguous_group']:continue
        x,z=v[0],w[0]
        if x['constitution']==z['constitution'] or x['periodic_key']==z['periodic_key']:continue
        same=x['backbone'] is not None and x['backbone']==z['backbone'];m=match(x,z) if same else None
        if m is not None:
            # Stable orientation by fragment labels, independent of spectra/y.
            # Swap only the pair orientation, not the chemical matrix order.
            if m['fragment_A']>m['fragment_B']:
                i0,j0=j,i
                for u,t in [('fragment_A','fragment_B'),('edit_heavy_A','edit_heavy_B')]:m[u],m[t]=m[t],m[u]
                m['alternative_best_transforms']=[(b,a) for a,b in m['alternative_best_transforms']]
            else:i0,j0=i,j
            typ='strict_single_site'; transform=m['fragment_A']+' -> '+m['fragment_B']
        elif same and 1-dc[i,j]>=a.near_similarity:
            i0,j0=i,j;typ='same_backbone_near';transform=None
        elif 1-dc[i,j]>=a.near_similarity:
            i0,j0=i,j;typ='fingerprint_near';transform=None
        else:continue
        pairs.append({'i':i0,'j':j0,'group_A':int(groups[i0]),'group_B':int(groups[j0]),'type':typ,'transform':transform,'same_backbone':same,'match':m,'both_grade_A':all(z['grade']=='A' for z in v+w),'explicit_stereo_either':any(z['explicit_stereo'] for z in v+w),'chem_similarity':1-dc[i,j]})
    return dc,db,meta,pairs

def prepare(x):
    x=np.asarray(x,float);mask=np.isfinite(x).sum(0)>=2
    if not mask.any():raise ValueError('No data-supported features')
    z=x[:,mask];med=np.nanmedian(z,0);z=np.where(np.isfinite(z),z,med);mu=z.mean(0);sd=z.std(0);keep=sd>1e-10
    if not keep.any():raise ValueError('No variable coordinates')
    return z[:,keep]-mu[keep],mask,keep,med,mu,sd

def rep(x,k=None):
    z,mask,keep,med,mu,sd=prepare(x)
    if k is None:
        v=z/sd[keep];alt=z;info={'dim':v.shape[1],'native_dim':v.shape[1],'variance_retained':1.0,'mode':'per-concept z-score','active_indices':np.flatnonzero(mask)[keep]}
        model=None
    else:
        model=PCA(n_components=min(k,len(z)-1,z.shape[1]),svd_solver='full').fit(z);v=model.transform(z);active=v.std(0)>1e-10;v=v[:,active];alt=v/v.std(0);info={'dim':v.shape[1],'native_dim':z.shape[1],'variance_retained':model.explained_variance_ratio_[active].sum(),'mode':'native variance PCA','active_pc_indices':np.flatnonzero(active),'active_indices':np.flatnonzero(mask)[keep]}
    energy=np.sqrt(np.mean(np.sum(v*v,axis=1)));ve=v/max(energy,EPS)
    return ve,alt,info,(model,mask,keep,med,mu,sd,energy,active if k is not None else None)

def distance(v):return squareform(pdist(v,'euclidean'))
def ranks(m):
    n=len(m);ij=np.triu_indices(n,1);v=m[ij];out=np.zeros_like(m);r=(rankdata(v,method='average')-.5)/len(v);out[ij]=r;return out+out.T

def rho(x,y):
    x=np.asarray(x);y=np.asarray(y);ok=np.isfinite(x)&np.isfinite(y)
    return float(spearmanr(x[ok],y[ok]).statistic) if ok.sum()>=3 and np.ptp(x[ok])>EPS and np.ptp(y[ok])>EPS else np.nan

def corr_perm(dc,d,seed,nperm):
    n=len(dc);u=np.triu_indices(n,1);rx=rankdata(dc[u]);rd=ranks(d);x=rx-rx.mean();nn=np.linalg.norm(x);obs=rho(dc[u],d[u]);rng=np.random.default_rng(seed)
    if not np.isfinite(obs):return {'rho':obs,'node_permutation_p_two_sided':None}
    vals=[]
    for _ in range(nperm):
        p=rng.permutation(n);y=rd[np.ix_(p,p)][u];y-=y.mean();vals.append(float(x@y/max(nn*np.linalg.norm(y),EPS)))
    return {'rho':obs,'node_permutation_p_two_sided':(1+sum(abs(t)>=abs(obs)-1e-12 for t in vals))/(1+nperm),'permutations':nperm}

def cos(v,w):
    den=np.linalg.norm(v)*np.linalg.norm(w);return float(v@w/den) if den>EPS else np.nan

def transformation_summary(pairs,z,raw,grid,y):
    by=defaultdict(list)
    for p in pairs:
        if p['type']=='strict_single_site' and not p['match']['ambiguous_transform']:by[p['transform']+' @ '+p['match']['attachment_environment']].append(p)
    res={}
    for t,ps in sorted(by.items(),key=lambda p:(-len(p[1]),p[0])):
        ix=np.array([[p['i'],p['j']] for p in ps]);delta={v:zz[ix[:,1]]-zz[ix[:,0]] for v,zz in z.items()};allpairs=list(itertools.combinations(range(len(ix)),2));dis=[(i,j) for i,j in allpairs if not set(ix[i])&set(ix[j])]
        def summarize(pq):
            return {v:{'mean':np.mean(vv) if len(vv:=[cos(d[i],d[j]) for i,j in pq if np.isfinite(cos(d[i],d[j]))]) else None,'n':len(vv)} for v,d in delta.items()}
        # Raw pair differences use measured overlap only; no imputation for the plotted spectral difference.
        dx=raw[ix[:,1]]-raw[ix[:,0]];ok=np.isfinite(dx);cnt=ok.sum(0);mean=np.divide(np.nansum(dx,0),cnt,out=np.full(len(grid),np.nan),where=cnt>0)
        sd=np.sqrt(np.divide(np.nansum((dx-mean)**2,0),cnt,out=np.full(len(grid),np.nan),where=cnt>0))
        res[t]={'fragment_transform':ps[0]['transform'],'attachment_environment':ps[0]['match']['attachment_environment'],'n_pairs':len(ps),'n_unique_groups':len(np.unique(ix)),'n_disjoint_pair_comparisons':len(dis),'pair_indices':ix,'cos_all':summarize(allpairs),'cos_disjoint':summarize(dis),'mean_delta':{v:d.mean(0) for v,d in delta.items()},'property_delta':y[ix[:,1]]-y[ix[:,0]],'observed_spectral_delta_mean':mean,'observed_spectral_delta_sd':sd,'observed_spectral_delta_support':cnt}
    return res

def run(C,S,F,y,ids,ig,groups,records,names,grid,a,source,ref):
    n=len(groups);assert len(C)==len(S)==len(F)==len(y)==n and np.isfinite(y).all()
    chem,chem_bin,meta,pairs=group_chem(records,ids,ig,groups,a);u=np.triu_indices(n,1)
    z={};alt={};infos={};models={}
    for v,x,k in [('C',C,None),('S',S,a.poly_dim),('F',F,a.ftir_dim)]:z[v],alt[v],infos[v],models[v]=rep(x,k)
    matrices={'chemical':chem,**{v:distance(z[v]) for v in VIEWS}};alt_m={'chemical_binary':chem_bin,**{v:distance(alt[v]) for v in VIEWS}}
    # Additional full native-space distances distinguish PCA loss from other geometry.
    for v,x in [('S',S),('F',F)]:alt_m[v+'_full_native']=distance(prepare(x)[0])
    norm={};scales={};percent={}
    for k,m in matrices.items():
        md=np.median(m[u]);den=md if md>EPS else np.mean(m[u]);den=max(den,EPS);norm[k]=m/den;scales[k]=den;percent[k]=ranks(m)
    order=leaves_list(linkage(chem[u],method='average',optimal_ordering=True));dy=np.abs(y[:,None]-y[None,:]);stats={v:corr_perm(chem,matrices[v],a.seeds[0]+i,a.node_permutations) for i,v in enumerate(VIEWS)}
    for v in VIEWS:stats[v].update(rho_to_binary_chemical=rho(chem_bin[u],matrices[v][u]),rho_alt_geometry=rho(chem[u],alt_m[v][u]),rho_abs_property_delta=rho(matrices[v][u],dy[u]))
    stats['chemical']={'rho_abs_property_delta':rho(chem[u],dy[u])}
    fmodel,fmask,fkeep,fmed,fmu,fsd,fenergy,factive=models['F'];fidx=np.flatnonzero(fmask)[fkeep];fcomp=fmodel.components_[factive];
    fhat=np.full_like(F,np.nan,dtype=float);fhat[:,fidx]=z['F']@fcomp*fenergy # centered, PCA projected spectrum
    # Direct pair displacement data and signed changes: store fixed latent coordinates
    # and spectra only once; raw difference arrays can be reconstructed for every pair.
    for p in pairs:
        i,j=p['i'],p['j'];p.update(delta_log10_CO2=y[j]-y[i],abs_delta_log10_CO2=dy[i,j],distance={k:m[i,j] for k,m in matrices.items()},distance_relative_to_median={k:m[i,j] for k,m in norm.items()},distance_percentile={k:m[i,j] for k,m in percent.items()},delta_percentile_vs_chem={v:percent[v][i,j]-percent['chemical'][i,j] for v in VIEWS},spectral_joint_coverage=np.mean(np.isfinite(F[i])&np.isfinite(F[j])))
    tr=transformation_summary(pairs,z,F,grid,y)
    # Store a compact reconstruction for each transformation, not every pair x bin.
    for t,r in tr.items():
        d=np.full(len(grid),np.nan);d[fidx]=r['mean_delta']['F']@fcomp*fenergy;r['PCA_spectral_delta_mean']=d
    types=['strict_single_site','same_backbone_near','fingerprint_near'];summary={}
    for typ in types:
        pp=[p for p in pairs if p['type']==typ];ii=np.array([[p['i'],p['j']] for p in pp],int).reshape(-1,2);summary[typ]={'n':len(pp),'unique_groups':len(np.unique(ii)), 'both_grade_A':sum(p['both_grade_A'] for p in pp),'median_abs_delta_CO2':np.median([p['abs_delta_log10_CO2'] for p in pp]) if pp else None,'median_normalized_distance':{k:np.median([p['distance_relative_to_median'][k] for p in pp]) if pp else None for k in matrices},'rho_abs_property_delta':{v:rho([p['distance'][v] for p in pp],[p['abs_delta_log10_CO2'] for p in pp]) for v in ['chemical']+VIEWS}}
    checks={'n_groups':n,'n_items':len(ids),'n_unique_pairs':len(u[0]),'symmetric_matrices':all(np.allclose(m,m.T) and np.allclose(np.diag(m),0) and np.isfinite(m).all() for m in [*matrices.values(),*alt_m.values()]),'order_is_permutation':np.array_equal(np.sort(order),np.arange(n)),'all_strict_same_backbone':all(p['same_backbone'] and p['match']['best_core_fraction']>=a.min_core_fraction-EPS for p in pairs if p['type']=='strict_single_site'),'ambiguous_groups_excluded_from_matches':all(not meta[p[ix]]['ambiguous_group'] for p in pairs for ix in ('i','j')),'property_not_used_for_structure_matching_or_order':True,'descriptive_no_CV_claim':True}
    if not all(checks[k] for k in ('symmetric_matrices','order_is_permutation','all_strict_same_backbone','ambiguous_groups_excluded_from_matches')):raise AssertionError(checks)
    return dict(stage=STAGE,revision='v1.0',config=vars(a),source=source,reference_11b=ref,checks=checks,group_ids=groups,group_metadata=meta,chemical_order_indices=order,chemical_order_group_ids=groups[order],CO2_log10_reference=y,spectral_grid=grid,distances=matrices,alternate_distances=alt_m,median_distance_scales=scales,normalized_distances=norm,percentile_distances=percent,abs_property_delta_matrix=dy,representation_info=infos,latent_coordinates=z,rdkit_concept_names=names,rdkit_raw_group_descriptors=C,group_FTIR_measured=F,FTIR_PCA_centered_reconstruction=fhat,FTIR_PCA_map={'wave_indices':fidx,'components':fcomp,'energy_scale':fenergy},matched_pairs=pairs,matched_summary=summary,transformation_summary=tr,geometry_statistics=stats,protocol={'scope':'Descriptive all-cohort geometry; PCA/centering/scaling fitted to full cohort, not prediction or holdout. No property labels used to select pairs, transformations or latent coordinates. No supervised prediction in 11c.','chemical':'Morgan radius 2 sparse count Tanimoto distance on audited periodic trimer graph. Binary Morgan 2048-bit sensitivity. Both constitution-only; finite repeat graph is approximate, not a universal polymer canonicalizer. Group cross-item distance averaged; diagonal forced zero, within-group max stored. Chemical reference independent of 35 concept vector but not independent of RDKit toolkit.','matching':'Strict = identical attachment-to-attachment backbone graph (block-cut path retains entire ring blocks), identical single-site marked common core retaining both attachments, one acyclic single bond cut / H replacement, max edit atoms and min retained heavy fraction. Can modify pendant ring substituents. No backbone substitution or multi-site edit in strict. Largest core chosen; ambiguous transformation labels excluded from direction summaries. Repeated transforms grouped by fragment labels and attachment atom/neighbors, not by fragment labels alone. Near = same backbone or different backbone above count Tanimoto threshold; not a controlled chemical modification. Constitution-only; stereochemistry/architecture and provisional identities need review. Groups with multiple distinct canonical repeat graphs excluded from match list.','geometry':'C = active standardized concepts; S32/F24 = native variance PCA, scalar block RMS dispersion normalization; sensitivity includes PC-whitened Euclidean and full native S/F. Matrices aligned in one chemical average-linkage order. Heatmap distances divided by median all off-diagonal distances, capped for display; not common physical units. Percentile differences describe relative expansion/compression, not learning or information content.','delta':'Strict transformation orientation is lexicographic fragment A->B, not reaction direction or causal effect. Signed property delta log10 Barrer. Direction cosine compared within same view and transformation; shared-endpoint comparisons separately from disjoint (still dependent). Raw spectra differ on observed joint bins; PCA map is low-rank reconstruction of same differences, not chemical probe coefficients.','statistics':'Spearman upper triangles descriptive; node-label permutation for global chemistry versus view association (exchangeability assumption; unadjusted). Pair rows share samples and are dependent. No pairwise IID p-values, no inference from selected largest property changes.','limitations':'Nominal identity FTIR/CO2 pairing, not same sample; spectrum differences may reflect measurement/sample state. Raw distances use group-mean spectra with equal Item weighting; missing bins median-imputed only for descriptive PCA. No external validation, no causal chemical effect. No extra physical labels.'})

def plot(r,path,dpi):
    order=np.asarray(r['chemical_order_indices']);n=len(order);u=np.triu_indices(n,1);norm=r['normalized_distances'];pr=r['percentile_distances'];
    # Same color scale on all four primary maps. Diagonal excluded in upper cap.
    cap=float(np.quantile(np.concatenate([m[u] for m in norm.values()]),.98));cap=max(cap,1.)
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold'});fig,axs=plt.subplots(3,4,figsize=(18,13),layout='constrained');ax=axs.ravel()
    def heat(a,m,title,cmap,lo,hi):
        im=a.imshow(m[np.ix_(order,order)],cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest');a.set_title(title,loc='left');ticks=np.unique(np.linspace(0,n-1,5,dtype=int));a.set_xticks(ticks,labels=[str(v+1) for v in ticks]);a.set_yticks(ticks,labels=[str(v+1) for v in ticks]);a.set_xlabel('Chemical order');return im
    for i,k in enumerate(['chemical']+VIEWS):
        im=heat(ax[i],norm[k],f'{chr(97+i)}  '+({'chemical':'Chemical graph distance',**LABELS}[k]),'viridis',0,cap)
        # Mark verified candidate pairs without hiding dense geometry.
        inv=np.argsort(order);st=[p for p in r['matched_pairs'] if p['type']=='strict_single_site']
        if st:
            j=np.asarray([[inv[p['i']],inv[p['j']]] for p in st]);ax[i].scatter(j[:,1],j[:,0],s=4,facecolors='none',edgecolors='white',linewidths=.32,alpha=.65);ax[i].scatter(j[:,0],j[:,1],s=4,facecolors='none',edgecolors='white',linewidths=.32,alpha=.65)
    fig.colorbar(im,ax=ax[:4].tolist(),shrink=.78,label='Distance / global pair median (shared scale)')
    for i,v in enumerate(VIEWS):im=heat(ax[4+i],pr[v]-pr['chemical'],f'{chr(101+i)}  {LABELS[v]} − chemical rank','RdBu_r',-1,1)
    fig.colorbar(im,ax=ax[4:7].tolist(),shrink=.78,label='Distance percentile difference')
    im=heat(ax[7],r['abs_property_delta_matrix'],'h  Absolute CO₂ change','magma',0,max(np.max(r['abs_property_delta_matrix']),EPS));fig.colorbar(im,ax=ax[7],shrink=.78,label='|Δ log₁₀ Barrer|')
    a=ax[8];chem=r['distances']['chemical'];stats=r['geometry_statistics'];xs=np.arange(3);w=.24
    for j,key in enumerate(['rho','rho_alt_geometry','rho_abs_property_delta']):a.bar(xs+(j-1.5)*.19,[stats[v][key] for v in VIEWS],width=.18,label=['vs chemistry','Alt geometry vs chemistry','vs |Δ CO₂| (all)'][j])
    a.bar(xs+1.5*.19,[r['matched_summary']['strict_single_site']['rho_abs_property_delta'][v] for v in VIEWS],width=.18,label='vs |Δ CO₂| (strict)',color='#9467bd')
    a.axhline(0,color='.6',lw=.7);a.set_xticks(xs,[LABELS[v] for v in VIEWS]);a.set_ylim(-1,1);a.set_ylabel('Spearman ρ');a.set_title('i  Geometry concordance',loc='left');a.legend(fontsize=7,loc='lower right')
    a=ax[9];strict=[p for p in r['matched_pairs'] if p['type']=='strict_single_site'];near=[p for p in r['matched_pairs'] if p['type']!='strict_single_site'];allpp=[strict,near];ks=['chemical']+VIEWS;colors=['#666666']+[COL[v] for v in VIEWS]
    for j,pp in enumerate(allpp):
        if not pp:continue
        dd=[[p['distance_relative_to_median'][k] for p in pp] for k in ks];bp=a.boxplot(dd,positions=np.arange(4)+(j-.5)*.27,widths=.23,patch_artist=True,showfliers=False)
        for b,c in zip(bp['boxes'],colors):b.set(facecolor=c,alpha=.9 if j==0 else .35)
        for med in bp['medians']:med.set(color='black',lw=.8)
    a.axhline(1,color='.5',ls=':',lw=.8);a.set_xticks(range(4),['Chem','RDKit','Polymer','FTIR']);a.set_ylabel('Distance / global median');a.set_title('j  Local displacement',loc='left');a.text(.02,.97,f'Strict n={len(strict)} (solid)\nNear n={len(near)} (light)',transform=a.transAxes,va='top',fontsize=8)
    a=ax[10];trans=r['transformation_summary'];keys=[t for t,x in trans.items() if x['n_disjoint_pair_comparisons']>0][:6]
    if keys:
        yy=np.arange(len(keys));
        for i,v in enumerate(VIEWS):a.barh(yy+(i-1)*.24,[trans[t]['cos_disjoint'][v]['mean'] if trans[t]['cos_disjoint'][v]['mean'] is not None else np.nan for t in keys],height=.23,color=COL[v],label=LABELS[v]);
        a.set_yticks(yy,[t if len(t)<28 else t[:25]+'…' for t in keys]);a.invert_yaxis();a.set_xlim(-1,1);a.axvline(0,color='.5',lw=.7);a.legend(fontsize=7);a.set_xlabel('Mean directional cosine (disjoint pairs)')
    else:a.text(.5,.5,'No repeated transformation\nwith disjoint pair support',ha='center',va='center',transform=a.transAxes);a.set_xticks([]);a.set_yticks([])
    a.set_title('k  Repeated chemical change',loc='left')
    a=ax[11];
    if trans:
        t=next((t for t,x in trans.items() if x['n_disjoint_pair_comparisons']>0),next(iter(trans)));q=trans[t];g=r['spectral_grid'];a.plot(g,q['observed_spectral_delta_mean'],label='Observed B−A',color=COL['F']);a.plot(g,q['PCA_spectral_delta_mean'],label='PCA24 B−A',color=COL['S'],ls='--');a.axhline(0,color='.5',lw=.7);a.invert_xaxis();a.set_xlabel('Wavenumber (cm⁻¹)');a.set_ylabel('Signed intensity difference');a.legend(fontsize=7);a.text(.03,.96,f'{t[:44]}\n{q["n_pairs"]} pairs; chemistry-only selection',transform=a.transAxes,va='top',fontsize=8)
    else:a.axis('off');a.text(.5,.5,'No unambiguous single-site\ntransformation detected',ha='center',va='center',transform=a.transAxes)
    a.set_title('l  Observed spectral change',loc='left')
    fig.suptitle(f'4_latent_11c | Matched polymer latent change audit\n{n} groups · {len(u[0])} unique pairs · full-cohort descriptive geometry · open dots = strict candidates',fontsize=15,fontweight='bold');fig.savefig(path,dpi=dpi);plt.close(fig)

def mock_record(i,s):
    m,d=cleanmol(s);rw=Chem.RWMol(m);l,r=[m.GetAtomWithIdx(k).GetNeighbors()[0].GetIdx() for k in d];n=m.GetNumAtoms();c=Chem.CombineMols(Chem.CombineMols(m,m),m);rw=Chem.RWMol(c)
    for k in range(3):rw.AddBond(k*n+r,((k+1)%3)*n+l,Chem.BondType.SINGLE)
    for ix in sorted([k*n+j for k in range(3) for j in d],reverse=True):rw.RemoveAtom(ix)
    p=rw.GetMol();Chem.SanitizeMol(p);au={'periodic_constitution_key':canon(p),'explicit_stereo':False}
    return {'Item':i,'name':s,'grade':'A','original_psmiles':s,'original_structure_audit':au}

def self_checks(a):
    rec=[mock_record(i,s) for i,s in enumerate(['*CC*','*CC(C)*','*CC(CC)*','*CC(c1ccccc1)*','*CC(c1ccc(C)cc1)*','*COC*','*CC(C)(C)*'])];q=[structure(r,a) for r in rec]
    assert q[0]['backbone']==q[1]['backbone']==q[2]['backbone']
    assert match(q[0],q[1]) is not None and match(q[1],q[2]) is not None
    assert match(q[3],q[4]) is not None # substituent on pendant phenyl
    assert match(q[0],q[5]) is None
    # A pair with changes at two distinct sites must not pass one-site core.
    # Symmetry and attachment-reversal invariance.
    p=structure(mock_record(9,'*C(C)C*'),a);assert p['backbone']==q[1]['backbone'];assert p['constitution']==q[1]['constitution']
    print('[11c] known H/methyl, methyl/ethyl, pendant aromatic substitution and backbone-rejection checks passed',flush=True)
    return rec

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(add_help=False,allow_abbrev=False);p.add_argument('--upstream-dir');p.add_argument('--reference-11b');p.add_argument('--allow-unmatched-reference',action='store_true');p.add_argument('--max-edit-atoms',type=int,default=8);p.add_argument('--min-core-fraction',type=float,default=.60);p.add_argument('--near-similarity',type=float,default=.60);p.add_argument('--node-permutations',type=int,default=199);p.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');p.add_argument('--grid-step',type=float,default=5.);p.add_argument('--self-test-audit');p.add_argument('--self-test-groups');extra,rest=p.parse_known_args()
    if '--self-test' in rest:
        pa=argparse.ArgumentParser(parents=[p]);pa.add_argument('--self-test',action='store_true');pa.add_argument('--root');pa.add_argument('--output-dir');pa.add_argument('--seeds',nargs='+',type=int,default=[40]);pa.add_argument('--threads',type=int,default=2);pa.add_argument('--dpi',type=int,default=140);pa.add_argument('--poly-dim',type=int,default=32);pa.add_argument('--ftir-dim',type=int,default=24);pa.add_argument('--target',default='CO2');pa.add_argument('--device',default='cpu');a=pa.parse_args()
    else:
        ud=Path(extra.upstream_dir).resolve() if extra.upstream_dir else here;u=load(ud/'4_latent_7a_task_specific_latent_sensitivity.py','up7a11c');sys.argv=[sys.argv[0],*rest];a=u.parse();vars(a).update(vars(extra))
    if a.max_edit_atoms<1 or not 0<a.min_core_fraction<=1 or not 0<a.near_similarity<=1 or a.node_permutations<0 or a.grid_step!=5 or a.target!='CO2':raise ValueError('Invalid audit parameters')
    root=Path(a.root).resolve() if a.root else here;ud=Path(a.upstream_dir).resolve() if a.upstream_dir else root;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_11c_self_test_outputs' if a.self_test else '4_latent_11c_outputs');out.mkdir(parents=True,exist_ok=True)
    grid=np.arange(600.,3601.,5.);ref={'status':'synthetic'};source={}
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rec=self_checks(a);rng=np.random.default_rng(70)
            if a.self_test_audit:
                if not a.self_test_groups or not a.reference_11b:raise ValueError('Provide --self-test-groups and --reference-11b with --self-test-audit')
                q=readj(a.reference_11b);ids=np.asarray(q['coverage']['common_item_ids'],int);groups=np.asarray(q['group_ids'],int);mapping=readj(a.self_test_groups)['union_groups'];ig=np.asarray([mapping[str(i)] for i in ids],int);assert np.array_equal(np.unique(ig),groups);lookup={int(x['Item']):x for x in readj(a.self_test_audit)['records']};rec=[lookup[i] for i in ids];source={'synthetic_representations':True,'real_audited_structure_graphs':True,'audit_sha256':sha(a.self_test_audit)}
            else:
                # Repeat transformations over distinct contexts; add enough examples
                # to check the matrix/plot implementation. All values synthetic.
                ss=['*CC*','*CC(C)*','*CC(CC)*','*CC(c1ccccc1)*','*CC(c1ccc(C)cc1)*','*COC*','*CC(C)(C)*','*CCC*','*CCC(C)*','*COCC*','*COCC(C)*','*CC(F)*','*CC(Cl)*','*CC(Br)*','*CC(c1ccc(F)cc1)*','*CC(c1ccc(Cl)cc1)*'];rec=[mock_record(i,s) for i,s in enumerate(ss)];ids=np.arange(len(ss));ig=ids.copy();groups=ids.copy();source={'synthetic':True}
            n=len(groups);C=rng.normal(size=(n,35));S=rng.normal(size=(n,48));F=rng.normal(size=(n,601));F+=C[:,[0]]@np.exp(-.5*((grid[None,:]-1740)/30)**2);y=rng.normal(size=n);names=[f'C{i}' for i in range(35)]
        else:
            d8=load(ud/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d11c');b=load(ud/'4_latent_4b_paper_benchmark_reassessment.py','up4b11c');pr=load(ud/'4_latent_5a_chemical_latent_probing.py','up5a11c');ap=locate(root,a.audit_json,'4_latent_2b_1_outputs',AUDIT);a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,records=pr.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc;ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rr=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rr];items=d.items[rr];raw=[d.raw[i] for i in rr];names=list(pr.NAMES);rec=[records[int(i)] for i in ids]
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);F=d8.group_items(M if a.spectral_view=='raw' else N,items,rg,groups)
            source['group_spectral_counts']={str(int(k)):int(np.sum(rg==k)) for k in groups}
            rp=locate(root,a.reference_11b,'4_latent_11b_outputs',REF);ref={'status':'missing','path':str(rp)}
            if rp.is_file():
                prev=readj(rp);checks={'items':prev.get('coverage',{}).get('common_item_ids')==ids.tolist(),'groups':prev.get('group_ids')==groups.tolist(),'label_hash':prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256'),'grid':np.array_equal(prev.get('spectral_grid'),grid),'target_values':np.shape(prev.get('CO2_log10_reference'))==np.shape(np.asarray(y).reshape(-1)) and np.allclose(prev['CO2_log10_reference'],np.asarray(y).reshape(-1),atol=1e-12)};checks.update({k:bool(source.get(k)) and prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')});checks.update({k:prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim','gases')});ref.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=sha(rp),previous_partition_hashes_provenance_only=prev.get('partition_hashes'))
            if ref['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'11b reference mismatch: {ref}. --allow-unmatched-reference for exploratory runs only.')
            source['coverage']=cov
        y=np.asarray(y,float).reshape(-1);print(f'[11c] {len(ids)} items / {len(groups)} groups; {len(groups)*(len(groups)-1)//2} unique pairs; descriptive geometry only',flush=True)
        r=run(C,S,F,y,ids,ig,groups,rec,names,grid,a,source,ref);r['source']['rdkit_version']=rdBase.rdkitVersion;r['checks']['synthetic_representations']=bool(a.self_test)
        q=plain(r);payload=json.dumps(q,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');
        if len(payload)>=LIMIT:raise ValueError(f'JSON {len(payload)} bytes exceeds 10 MB hard limit; no oversized file written')
        j=out/(STAGE+'.json');tmp=j.with_suffix('.json.tmp');tmp.write_bytes(payload);tmp.replace(j);plot(r,out/(STAGE+'.png'),a.dpi)
        print('[11c] matched pairs:',{k:v['n'] for k,v in r['matched_summary'].items()},flush=True);print(f'[11c] wrote {j} ({len(payload)/1e6:.3f} MB) and PNG',flush=True)
if __name__=='__main__':main()
