#!/usr/bin/env python3
"""21b3: branching-isomer spectral robustness, no property fitting.
Requires 21b2, 21a, 21b helpers and the same 19a representation loader.
All comparisons are descriptive; no independent-replicate assumption.
"""
from pathlib import Path
import sys, json, itertools, importlib.util, time, types
ROOT=Path(__file__).resolve().parent
STEM='4_latent_21b3_branching_spectral_validation'
W='1120-1200'; METHODS=('ALS 1e4','ALS 1e5','Local endpoints')
SPACES=('RDKit','Polymer','Chain')
# Fixed before checking spectra. Last three are all remaining strict same-formula
# pendant branching edits in the 21b1 result (verified against the audit).
DESIGN=[('Butyl MA','136','145','n → iso'),('Butyl MA','136','156','n → tert'),('Butyl MA','145','156','iso → tert'),('Propyl MA','155','147','n → iso'),('Butyl acrylate','18','25','n → iso'),('Decyl MA','138','146','n → branched')]

def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def design(j):
    gs={str(i):g for g in j['structures'] for i in g['items']};es={frozenset(p['groups']):p for p in j['strict_pairs']};out=[]
    for fam,i,k,label in DESIGN:
        A,B=gs[i],gs[k];e=es[frozenset([A['group_id'],B['group_id']])]
        if A['formula']!=B['formula'] or not e['same_FG_counts'] or e['primary']['method']!='Pendant / H substitution':raise ValueError('Not a verified branching candidate '+i+'/'+k)
        out.append(dict(family=fam,anchors=[i,k],label=label,pair_id=e['pair_id'],groups=[A['group_id'],B['group_id']],items=[A['items'],B['items']],smiles=[A['canonical_smiles'],B['canonical_smiles']],formula=A['formula'],edit=e['primary']))
    return out

def imports():
    global np,plt,cdist,tqdm,threadpool_limits
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.spatial.distance import cdist
    from tqdm import tqdm
    from threadpoolctl import threadpool_limits

def als(x,y,lam):
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    h=np.diff(x)/np.median(np.diff(x));l,r=h[:-1],h[1:];n=len(x)
    d=diags([2/(l*(l+r)),-2/(l*r),2/(r*(l+r))],[0,1,2],shape=(n-2,n),format='csc');pen=lam*(d.T@d);w=np.ones(n)
    for _ in range(15):
        z=spsolve(diags(w,format='csc')+pen,w*y);new=np.where(y>z,.01,.99)
        if np.array_equal(new,w):return z,True
        w=new
    return z,False

def profiles(a,h,b,x,y,gg):
    # Same support/coverage and positive-area QC as 21b. Only baseline changes.
    out={};qc={}
    for meth in METHODS:
        if meth==METHODS[0]:helper=h
        elif meth==METHODS[1]:helper=types.SimpleNamespace(als=lambda x,y:als(x,y,1e5))
        else:
            def local(x,y):
                lo,hi=map(float,W.split('-'));yl,yh=np.interp([lo,hi],x,y)
                return yl+(yh-yl)*(x-lo)/(hi-lo),True
            helper=types.SimpleNamespace(als=local)
        p,why,gap,conv=b.raw_profiles(a,helper,x,y,gg)
        qc[meth]={'reason':why.get(W,why.get('ALS')),'gap_steps':gap.get(W),'converged':bool(conv)}
        if W in p:out[meth]=p[W]
    return out,qc

def load_spectra(a,h,b,j,de):
    data,gp=h.raw_paths(a,j['source']['graphs_sha256'])
    if h.sha(gp)!=j['source']['graphs_sha256']:raise ValueError('Graph hash mismatch')
    mp=h.read_graphs(gp);items={str(q['Item']):q for q in j['items']};wanted=sorted({str(i) for p in de for side in p['items'] for i in side},key=int);rows=[]
    for i in wanted:
        exp=set(map(str,items[i]['graph_ids']));actual={g for g,k in mp.items() if k==i}
        if exp!=actual:raise ValueError('Graph IDs differ for Item '+i)
        rows.extend((i,g) for g in sorted(exp,key=int))
    gg=b.grids(a);grid=gg[W];records=[]
    for i,g in tqdm(rows,desc='Branching-series raw FTIR',unit='spectrum'):
        row={'Item':i,'Graph':g,'profiles':{},'raw':None}
        try:
            p=data/(g+'.csv');x,y=h.read_spectrum(p,a.ordinate);row['sha256']=h.sha(p)
            if x[0]<=grid[0] and x[-1]>=grid[-1]:
                # Native points for plotting; boundaries interpolated only for comparison grid.
                sel=(x>=grid[0])&(x<=grid[-1]);row['raw_native']=[x[sel],y[sel]];row['raw']=np.interp(grid,x,y)
            row['profiles'],row['qc']=profiles(a,h,b,x,y,gg)
        except (OSError,ValueError,ArithmeticError) as e:row['error']=str(e)
        records.append(row)
    return grid,records

def metric(A,B,wt):return .5*cdist(A*wt,B*wt,'cityblock')
def within(A,wt):
    if len(A)<2:return np.nan
    return float(np.median(metric(A,A,wt)[np.triu_indices(len(A),1)]))
def calc(A,B,wt):
    if not len(A) or not len(B):return dict(between=np.nan,within_A=np.nan,within_B=np.nan,Q=np.nan,log2_Q=np.nan,delta=None)
    cross=float(np.median(metric(A,B,wt)));wa,wb=within(A,wt),within(B,wt);den=max(wa,wb) if np.isfinite([wa,wb]).all() else np.nan;q=cross/den if den>1e-14 else np.nan
    return dict(between=cross,within_A=wa,within_B=wb,Q=q,log2_Q=np.log2(q) if q>0 else np.nan,delta=B.mean(0)-A.mean(0))

def spectral(grid,records,de):
    dd=np.diff(grid);wt=np.r_[dd[0]/2,(dd[1:]+dd[:-1])/2,dd[-1]/2];out={};shape={}
    for meth in METHODS:
        # Primary comparisons use identical graph IDs across all three methods.
        sel=[r for r in records if all(m in r['profiles'] for m in METHODS)];by={};byid={}
        for r in sel:
            v=np.array(r['profiles'][meth]);area=v@wt
            if area<=0:raise ValueError('Nonpositive area after QC')
            by.setdefault(r['Item'],[]).append(v/area);byid.setdefault(r['Item'],[]).append(r['Graph'])
        shape[meth]={i:np.stack(v) for i,v in by.items()};out[meth]={}
        for p in de:
            # All selected groups have one Item. Do not pool different Items as replicates.
            if any(len(s)!=1 for s in p['items']):raise ValueError('Unexpected duplicate Items in branching design')
            i,k=[str(s[0]) for s in p['items']];A=shape[meth].get(i,np.empty((0,len(grid))));B=shape[meth].get(k,np.empty((0,len(grid))));d=calc(A,B,wt);d['n']=[len(A),len(B)];d['graphs']=[byid.get(i,[]),byid.get(k,[])];d['loo']=[]
            # Full leave-one-graph-out; ratios undefined if a side has fewer than 2 left.
            for side,V in enumerate((A,B)):
                for t in range(len(V)):
                    aa,bb=(np.delete(A,t,0),B) if side==0 else (A,np.delete(B,t,0));q=calc(aa,bb,wt);delta=q['delta'];ref=d['delta'];cos=np.nan
                    if delta is not None and ref is not None:
                        norm=np.linalg.norm(delta*wt**.5)*np.linalg.norm(ref*wt**.5)
                        if norm>1e-15:cos=float((delta*wt)@ref/norm)
                    d['loo'].append({'removed':d['graphs'][side][t],'Q':q['Q'],'log2_Q':q['log2_Q'],'direction_cosine':cos})
            vals=[q['log2_Q'] for q in d['loo'] if np.isfinite(q['log2_Q'])];d['loo_range']=[min(vals),max(vals)] if vals else None;d['loo_valid']=len(vals)
            # Keep method-specific counts as a selection diagnostic; no method-specific graphs mixed in primary Q.
            d['method_specific_n']=[sum(r['Item']==z and meth in r['profiles'] for r in records) for z in (i,k)]
            out[meth][p['pair_id']]=d
    # Historical 21b2 parity: ALS alone with all valid spectra, no intersection restriction.
    parity={}
    for p in de:
        mats=[]
        for side in p['items']:
            v=[np.asarray(r['profiles'][METHODS[0]]) for r in records if r['Item'] in side and METHODS[0] in r['profiles']];mats.append(np.stack([x/(x@wt) for x in v]) if v else np.empty((0,len(grid))))
        parity[p['pair_id']]=calc(*mats,wt)
    return out,shape,parity

def latent(a,h,m,b2,j,de):
    _,raw,cache=m.load(a,ROOT);source=raw['source'];ids=[h.idstr(x) for x in raw['ids']]
    if len(ids)!=len(set(ids)) or set(ids)!={str(x['Item']) for x in j['items']}:raise ValueError('Item cohort mismatch')
    for k in ('Dataset_sha256','graphs_sha256'):
        if source.get(k)!=j['source'][k]:raise ValueError('Source hash mismatch '+k)
    ds=Path(a.dataset or Path(source['Bath_root'])/'data'/'bath1709'/'Dataset.csv');by=dict(zip(ids,h.canonical(ds,ids)))
    for g in j['structures']:
        for i in g['items']:
            if by[str(i)]!=g['canonical_smiles']:raise ValueError('Canonical mismatch '+str(i))
    blocks=m.blocks(raw);cols=np.unique(np.r_[m.groups()['N3'],m.groups()['N5']]).astype(int);assert len(cols)==194
    X={'RDKit':blocks['RDKit'],'Polymer':blocks['Polymer'],'Chain':blocks['Chain'][:,cols]};loc={i:k for k,i in enumerate(ids)};out={}
    for s in SPACES:
        G=j['structures'];Z,keep=b2.standardize(np.stack([b2.finite_mean(X[s][[loc[str(i)] for i in g['items']]]) for g in G]));z=dict(zip([g['group_id'] for g in G],Z));distance=lambda g,k:b2.distance(z[g],z[k],a.min_coordinate_overlap)[0]
        edges=[p for p in j['strict_pairs'] if p['same_FG_counts']];ref=np.array([distance(*p['groups']) for p in edges]);ref=ref[np.isfinite(ref)];r={}
        for p in de:
            g,k=p['groups'];d=distance(g,k);ranks=[];ns=[]
            for x in (g,k):
                v=np.array([distance(*e['groups']) for e in edges if x in e['groups']]);v=v[np.isfinite(v)];ns.append(len(v));ranks.append(float(100*(np.sum(v<d)+.5*np.sum(v==d))/len(v)) if len(v) and np.isfinite(d) else np.nan)
            r[p['pair_id']]={'distance_RMS_z':d,'strict_same_FG_percentile':float(100*(np.sum(ref<d)+.5*np.sum(ref==d))/len(ref)) if len(ref) and np.isfinite(d) else np.nan,'endpoint_local_percentiles':ranks,'endpoint_neighbor_counts':ns}
        out[s]={'reference_pairs':len(ref),'retained_columns':keep,'contrasts':r}
    return out,source,cache

def draw(j,path,dpi):
    de=j['design'];grid=np.array(j['grid']);records=j['spectra'];sp=j['spectral'];sh=j['shapes'];lat=j.get('latent',{});labels=[p['family']+' | '+p['label']+' ('+'/'.join(p['anchors'])+')' for p in de];colors=['#4b83b5','#2c897f','#c78059'];width=grid[-1]-grid[0]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':10,'axes.linewidth':.8});fig,ax=plt.subplots(3,2,figsize=(13.5,11.5),layout='constrained');fig.suptitle('4_latent_21b3 | Side-chain branching spectral validation\n1120–1200 cm⁻¹ · identical spectra across baseline methods · no property fitting',fontsize=15,fontweight='bold')
    def decorate(a,title):a.set_title(title,loc='left',fontweight='semibold');a.grid(alpha=.12)
    for i,c,name in zip(('136','145','156'),colors,('n-butyl','iso-butyl','tert-butyl')):
        rr=[r for r in records if r['Item']==i and r['raw'] is not None];R=np.array([r['raw'] for r in rr]);a=ax[0,0]
        for r in rr:
            x,y=r['raw_native'];a.plot(x,y,color=c,alpha=.22,lw=.7)
        if len(R):
            a.fill_between(grid,*np.quantile(R,[.25,.75],axis=0),color=c,alpha=.13);a.plot(grid,R.mean(0),color=c,lw=2,label=f'{name} (n={len(R)})')
        a=ax[0,1];S=np.array(sh[METHODS[0]].get(i,[]))
        if len(S):
            for v in S:a.plot(grid,v*width,color=c,alpha=.23,lw=.7)
            a.fill_between(grid,*np.quantile(S*width,[.25,.75],axis=0),color=c,alpha=.13);a.plot(grid,S.mean(0)*width,color=c,lw=2,label=f'{name} (n={len(S)})')
    for a,title,y in [(ax[0,0],'a | Original spectra: all butyl MA graphs','Absorbance (input units)'),(ax[0,1],'b | Unit-area shape: matched graph set','Window width × shape')]:
        decorate(a,title);a.set_xlabel('Wavenumber (cm⁻¹)');a.set_ylabel(y);a.legend(frameon=False,fontsize=8);a.invert_xaxis()
    def hm(a,vals,cols,title,lo,hi,bar,cmap):
        V=np.array(vals,float);cm=plt.get_cmap(cmap).copy();cm.set_bad('#eeeeee');im=a.imshow(np.ma.masked_invalid(V),aspect='auto',vmin=lo,vmax=hi,cmap=cm);a.set_xticks(range(len(cols)),cols,fontsize=8);a.set_yticks(range(len(labels)),labels,fontsize=8);a.set_title(title,loc='left',fontweight='semibold');fig.colorbar(im,ax=a,shrink=.85,pad=.025,label=bar)
        for i,k in np.ndindex(V.shape):
            v=V[i,k];a.text(k,i,f'{v:.2f}' if np.isfinite(v) else '—',ha='center',va='center',fontsize=8,color='#222222' if not np.isfinite(v) or abs(v-(lo+hi)/2)<.35*(hi-lo) else 'white')
        a.axhline(2.5,color='white',lw=2)
    hm(ax[1,0],[[sp[m][p['pair_id']]['log2_Q'] for m in METHODS] for p in de],METHODS,'c | Shape contrast across baselines',-3,3,'log₂ Q','RdBu_r')
    a=ax[1,1];a.axvline(0,color='.5',lw=.8);offsets=[-.24,0,.24]
    for i,p in enumerate(de):
        for m,c,o in zip(METHODS,colors,offsets):
            q=sp[m][p['pair_id']];v=q['log2_Q'];r=q['loo_range'];y=i+o
            if v is not None:a.scatter(v,y,color=c,s=23,label=m if i==0 else None,zorder=3)
            if r is not None:a.plot(r,[y,y],color=c,lw=1.5)
    a.set_yticks(range(len(labels)),labels,fontsize=8);a.invert_yaxis();a.set_xlabel('log₂ Q (point: full; line: leave-one-graph-out range)');decorate(a,'d | Sensitivity to individual spectra');a.legend(frameon=False,fontsize=8)
    a=ax[2,0]
    for i,p in enumerate(de):
        d=sp[METHODS[0]][p['pair_id']]['delta'];q=sp[METHODS[0]][p['pair_id']];
        if d is not None:a.plot(grid,np.array(d)*width,lw=1.6,ls='-' if i<3 else '--',color=['#4b83b5','#2c897f','#c78059','#7a5195','#999999','#b39b48'][i],label=p['family']+' '+p['label']+(' *' if q['Q'] is None else ''))
    a.axhline(0,color='.5',lw=.8);a.invert_xaxis();a.set_xlabel('Wavenumber (cm⁻¹)');a.set_ylabel('Window width × Δ shape (B − A)');decorate(a,'e | Difference spectra across branching series');a.legend(frameon=False,fontsize=7,ncol=2)
    if lat:hm(ax[2,1],[[lat[s]['contrasts'][p['pair_id']]['strict_same_FG_percentile'] for s in SPACES] for p in de],SPACES,'f | Latent distance among matched chemical edits',0,100,'Percentile (%)','Blues')
    else:ax[2,1].text(.5,.5,'No latent data (--spectra-only / self-test)',ha='center',transform=ax[2,1].transAxes);ax[2,1].set_axis_off()
    fig.supxlabel('Q = median cross-Item shape distance / max median within-Item distance. * incomplete within-Item reference; — undefined. No inferential p-values.',fontsize=9)
    fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)

def save(j,dst,dpi,b2):
    dst.mkdir(parents=True,exist_ok=True);j=b2.clean(j);data=json.dumps(j,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(data)>10_000_000:raise ValueError('JSON exceeds 10 MB')
    (dst/(STEM+'.json')).write_bytes(data);draw(j,dst/(STEM+'.png'),dpi);print('PNG + JSON:',dst,flush=True)

def main():
    # 21b2 owns the native argument contract (all historical path overrides).
    # Pop only the new option before delegating.
    spectra_only='--spectra-only' in sys.argv
    if spectra_only:sys.argv.remove('--spectra-only')
    b2=module(ROOT/'4_latent_21b2_chemical_response_consistency_audit.py','stage21b3_21b2');a=b2.parse();imports();b2.imports();dst=Path(a.out_dir or ROOT/'4_latent_21b3_outputs');t=time.time()
    if a.plot_only is not None:
        j=b2.read(a.plot_only or dst/(STEM+'.json'));assert j['experiment']==STEM;dst.mkdir(parents=True,exist_ok=True);draw(j,dst/(STEM+'.png'),a.dpi);return
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            import tempfile
            rng=np.random.default_rng(3);grid=np.arange(1120.,1201.,5.);de=[dict(family=f,anchors=[i,k],label=l,pair_id=str(n),items=[[i],[k]]) for n,(f,i,k,l) in enumerate(DESIGN)];records=[]
            # Baseline code checked separately on a native synthetic grid.
            x=np.arange(900.,1400.,2.);y=.002*x+np.exp(-((x-1160)/12)**2);z,cv=als(x,y,1e5);assert np.isfinite(z).all()
            for i in sorted({q for _,i,k,_ in DESIGN for q in (i,k)}):
                for k in range(1 if i=='18' else 4):
                    v=np.exp(-((grid-(1145+(int(i)%6)*5+rng.normal(0,2)))/12)**2)+.01;records.append(dict(Item=i,Graph=i+'-'+str(k),raw=v,raw_native=[grid,v],profiles={m:v*(1+.1*j) for j,m in enumerate(METHODS)}))
            sp,sh,par=spectral(grid,records,de);assert sp[METHODS[0]]['4']['loo_valid']==0 and np.isnan(sp[METHODS[0]]['4']['Q']);assert all(np.isfinite(sp[m]['0']['Q']) for m in METHODS)
            lat={s:{'contrasts':{p['pair_id']:{'strict_same_FG_percentile':float(i*10)} for i,p in enumerate(de)}} for s in SPACES}
            with tempfile.TemporaryDirectory() as d:save(dict(experiment=STEM,design=de,grid=grid,spectra=records,spectral=sp,shapes=sh,latent=lat),Path(d),100,b2)
            print('SELF-TEST PASSED (synthetic only)');return
        j=b2.read(a.cohort_json);assert j['experiment']=='4_latent_21b1_controlled_chemical_pair_audit';de=design(j)
        h=module(a.reference_21a or ROOT/'4_latent_21a_calculated_ftir_descriptor_learnability.py','stage21b3_21a');h.imports();b=module(a.reference_21b or ROOT/'4_latent_21b_intensity_shape_substitution_audit.py','stage21b3_21b');b.imports();grid,records=load_spectra(a,h,b,j,de);sp,sh,par=spectral(grid,records,de)
        lat={};src=None;cache=None;hashes={'21b1_json':h.sha(a.cohort_json),'21a':h.sha(h.__file__),'21b':h.sha(b.__file__),'21b2':h.sha(b2.__file__)}
        if not (spectra_only or a.check_inputs):
            m=module(a.reference_19a or ROOT/'4_latent_19a_property_learnability_audit.py','stage21b3_19a');lat,src,cache=latent(a,h,m,b2,j,de);hashes['19a']=h.sha(m.__file__)
        for p in de:
            print(p['family'],p['anchors'],[(m,sp[m][p['pair_id']]['n'],round(sp[m][p['pair_id']]['Q'],3)) for m in METHODS],flush=True)
        report={'experiment':STEM,'revision':'v1.0','parameters':vars(a),'spectra_only':bool(spectra_only or a.check_inputs),'source_hashes':hashes,'representation_source':src,'representation_cache':cache,'design':de,'grid':grid,'spectra':records,'spectral':sp,'shapes':sh,'ALS_1e4_all_valid_parity':par,'latent':lat,'limitations':['Primary comparison uses intersection of valid graph IDs across baseline methods; ALS-only all-valid results are stored separately for 21b2 parity. Local baseline joins interpolated window endpoints and is not the exact historical local variant.','Native raw spectra in the target window are displayed; group means/IQR use 5 cm−1 common grid, not extra resolution. Corrected positive-area shape uses same QC as 21b. Large gaps audited, optional --max-gap-steps.','Q uses median all cross-spectrum total variation distances over the larger median within-Item distance. Undefined unless both sides have >=2 spectra and denominator positive. Leave-one-out ranges describe sensitivity to individual graph deletion, not confidence intervals.','Two contrasts share tert-butyl; not independent replications. Additional strict same-formula branching contrasts include two with only one spectrum on one side; no complete within-Item comparator there. Spectra may differ in preparation or instrument conditions.','Latent RMS standardized distances compared to all strict same-FG edits in 21b1; endpoint ranks are also saved and can be coarse with few neighbors. Distance rank does not establish information loss or added Chain value.','No CO2 labels or prediction model used beyond cohort selection. No claim of vibrational assignment or causal mechanism.'], 'elapsed_seconds':time.time()-t};save(report,dst,a.dpi,b2)
if __name__=='__main__':main()
