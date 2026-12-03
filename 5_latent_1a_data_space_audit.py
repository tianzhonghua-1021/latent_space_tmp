#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent_1a: descriptive audit of four polymer representation spaces.
Run from polybench2026. Fresh data, RDKit descriptors, frozen encoder inference
and oligomer conformers. Embeds reusable algorithm definitions directly; reads no
4_latent result JSON/NPZ/CSV, fold manifests, descriptors or predictions.
The original frozen pretrained checkpoint is required. No property regression.
Outputs one JSON and one multi-panel PNG. --self-test uses synthetic data only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap

rcParams['font.family'] = 'Arial'
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
rcParams['axes.unicode_minus'] = False
from scipy.spatial.distance import pdist, squareform, cdist
from sklearn.model_selection import KFold, GroupKFold
from threadpoolctl import threadpool_limits

NAME = '5_latent_1a_data_space_audit'
NAMES = ['FTIR', 'RDKit', 'Polymer', 'Chain']
PALETTE = {
    'deep_teal': '#458A74',
    'green': '#018B38',
    'gold': '#D9A421',
    'orange': '#F5A216',
    'lime': '#57AF37',
    'cyan': '#41B9C1',
    'teal': '#008B8B',
    'slate': '#4E5689',
    'cornflower': '#6A8EC9',
    'violet': '#652884',
    'taupe': '#8A7355',
    'clay': '#CC5B45',
    'gray': '#848484',
    'red': '#F42320',
    'mauve': '#B46DA9',
}
COLORS = [PALETTE['cyan'], PALETTE['lime'], PALETTE['violet'], PALETTE['orange']]
COVERAGE_COLORS = [PALETTE['cornflower'], PALETTE['deep_teal'], PALETTE['gold']]
SPLIT_COLORS = [PALETTE['clay'], PALETTE['teal']]
PROPERTY_CMAP = LinearSegmentedColormap.from_list('latent_property', [
    PALETTE['cornflower'], PALETTE['cyan'], PALETTE['lime'], PALETTE['gold'],
    PALETTE['orange'], PALETTE['clay'], PALETTE['violet']
])
DPI_FIXED = 600
EPS = 1e-12


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path.cwd(), help='Existing polybench2026 root')
    p.add_argument('--target', default='CO2', choices=['CO2'])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=40)
    p.add_argument('--seeds', nargs='+', type=int, default=[40,42,123,2025,2026])
    p.add_argument('--outer-folds', type=int, default=5)
    p.add_argument('--inner-folds', type=int, default=3)
    p.add_argument('--min-row-coverage', type=float, default=.8)
    p.add_argument('--min-column-coverage', type=float, default=.8)
    p.add_argument('--dpi', type=int, default=DPI_FIXED, help='Ignored: output DPI is fixed at 600 for all 5_latent figures')
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--input-dir', type=Path, help='Raw Bath data root')
    p.add_argument('--checkpoint', type=Path, help='Original frozen Stage1R-A checkpoint')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--preprocess', choices=['raw','spectrum_zscore'], default='raw')
    p.add_argument('--n-conformers', type=int, default=10)
    p.add_argument('--max-iters', type=int, default=2000)
    p.add_argument('--embed-attempts', type=int, default=100)
    p.add_argument('--embed-timeout', type=int, default=20)
    p.add_argument('--max-atoms', type=int, default=600)
    p.add_argument('--retry-rounds', type=int, default=2)
    p.add_argument('--coord-step', type=float, default=.01)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    a.dpi = DPI_FIXED
    if min(a.threads,a.batch_size,a.n_conformers,a.max_iters,a.embed_attempts,a.embed_timeout,a.max_atoms)<1 or a.retry_rounds<0 or a.outer_folds<2 or not 0<a.min_row_coverage<=1 or not 0<a.min_column_coverage<=1 or not 0<a.coord_step<=.05:
        p.error('Invalid configuration')
    return a


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


from types import SimpleNamespace

# Embedded algorithm definitions, not historical output data.
# Source hashes record the original implementation versions used for this standalone script.
EMBEDDED_ALGORITHM_SOURCES = {'4_latent_13b_identity_property_gap_audit.py': '1c034fce20486ee7db524a1c6a57d0bd5ca690afe39402fe7fd99fa1895e92f5', '4_latent_14e_virtual_descriptor_discovery.py': '66de42b254ed765a9d606733b80d9eadc1bb5a63b9b0b51027ca179c8cf79904', '2_spec_3_polymer_rep_fusion.py': '6f83c3d6b498ffde2e030ae6b9654855a796fc3b74d1c99e6813e7a62599d8a1', '1_3_transformer_pretraining.py': '73de19c23f1315f33f8827faed9ca668eea01e32a0f9a55d72a3ef258138c76e', '4_latent_17a_oligomer_conformer_generation.py': 'bcf8ab6d1825bf63cd42fea51129eb3e4e565a5d2aa62c21f6f27db04bf3a328', '4_latent_17b_chain_geometry_flexibility.py': '00cb2c8edf8c62098a48218de15a6e8c684748f6f179d7826b9ae9f87d61e868', '4_latent_17c_multiscale_topology.py': '3c5b565749caf25b0d0f52da58d4a227e39db3e62f01da668e6ff5ef01520331', '4_latent_17d_conformer_recovery.py': '67a0b42e3e512af3fef3fd8461505981e8ca74c5c01b32701f7379c509d78677'}


def _raw_helpers():
    import pandas as pd
    from scipy.interpolate import interp1d
    from tqdm.auto import tqdm

    TARGETS = {'CO2':'CO2', 'H2':'H2', 'He':'He (Barrer)', 'N2':'N2',
               'O2':'O2', 'CH4':'CH4'}

    def group_id_string(g):
        # DataFrame.iterrows() can coerce an integer Item to 101.0 when rows hold floats.
        if isinstance(g, (float, np.floating)) and np.isfinite(g) and float(g).is_integer():
            return str(int(g))
        return str(g)

    def locate_source(root, given):
        choices = ([Path(given).expanduser().resolve()] if given else
                   [root/'2_spec_stage1_reproduction', root/'2_spec_stage0_preparation', root])
        for base in choices:
            if ((base/'data/bath1709/Dataset.csv').is_file()
                    and (base/'data/bath1709/graphs.csv').is_file()
                    and (base/'sources/ftir_prior/data').is_dir()):
                return base
        raise FileNotFoundError('Bath FTIR data not found; use --input-dir with a root that contains '
            'data/bath1709/{Dataset.csv,graphs.csv} and sources/ftir_prior/data')

    def cohort(base, target):
        tab = pd.read_csv(base/'data/bath1709/Dataset.csv')
        link = pd.read_csv(base/'data/bath1709/graphs.csv', header=None, names=['sid','Item'])
        if 'Item' not in tab.columns or TARGETS[target] not in tab.columns:
            raise ValueError('Dataset.csv requires Item and target columns')
        if link.sid.isna().any() or link.Item.isna().any() or link.sid.duplicated().any():
            raise ValueError('Invalid spectrum ID / Item in graphs.csv')
        meta = link.merge(tab, on='Item', how='inner', validate='many_to_one')
        tc = TARGETS[target]
        meta[tc] = pd.to_numeric(meta[tc], errors='coerce')
        meta = meta.loc[np.isfinite(meta[tc]) & (meta[tc] > 0)].copy()
        meta = meta.sort_values('sid').reset_index(drop=True)
        if meta.Item.nunique() < 10:
            raise ValueError('Too few polymer groups')
        if meta.groupby('Item')[tc].nunique().max() != 1:
            raise AssertionError('Multiple target values per polymer; experiment assumptions violated')
        return meta, link, tab

    def read_spectra(base, link, meta):
        folder = base/'sources/ftir_prior/data'
        data = {}
        xmin,xmax,nmax = np.inf,-np.inf,0
        for sid in tqdm(link.sid.astype(int).unique(), desc='Load Bath FTIR', unit='file', leave=False):
            path=folder/f'{int(sid)}.csv'
            if not path.is_file():
                raise FileNotFoundError(path)
            a=np.loadtxt(path,delimiter=',')
            if a.ndim != 2 or a.shape[1]<2 or len(a)<3:
                raise ValueError(f'Bad spectral file: {path}')
            a=a[np.argsort(a[:,0])][:,:2]
            if not np.isfinite(a).all() or (np.diff(a[:,0])<=0).any():
                raise ValueError(f'Invalid FTIR wavenumber grid: {path}')
            data[int(sid)]=a
            xmin=min(xmin,float(a[0,0]));xmax=max(xmax,float(a[-1,0]));nmax=max(nmax,len(a))
        grid=np.linspace(xmin,xmax,nmax)
        X=np.stack([interp1d(data[int(sid)][:,0],data[int(sid)][:,1],kind='nearest',
                   bounds_error=False,fill_value='extrapolate')(grid)
                   for sid in tqdm(meta.sid.astype(int),desc='Interpolate cohort',unit='row',leave=False)])
        X=np.asarray(X,dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError('Nonfinite FTIR after interpolation')
        return X,grid

    def row_zscore(X):
        mu=X.mean(axis=1,keepdims=True)
        return (X-mu)/np.maximum(X.std(axis=1,keepdims=True),1e-8)

    return SimpleNamespace(TARGETS=TARGETS, group_id_string=group_id_string, locate_source=locate_source, cohort=cohort, read_spectra=read_spectra, row_zscore=row_zscore)


def _rdkit_helpers():


    def polymer_key(ref,item):
        return ref.group_id_string(item)

    def chem_features(ref,raw,groups,enabled):
        """Repeat-unit RDKit descriptors; wildcard atoms need cautious interpretation."""
        if not enabled:return {},{'status':'disabled'}
        if 'SMILES' not in raw.columns:return {},{'status':'SMILES missing'}
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem import Descriptors, rdMolDescriptors
            RDLogger.DisableLog('rdApp.error')
        except ImportError:
            return {},{'status':'RDKit unavailable'}
        fmap={}
        tab={polymer_key(ref,r.Item):str(r.SMILES) for r in raw.itertuples(index=False)}
        fields={
            'TPSA':lambda m:rdMolDescriptors.CalcTPSA(m),
            'MolWt_repeat':lambda m:Descriptors.MolWt(m),
            'HBA':lambda m:rdMolDescriptors.CalcNumHBA(m),
            'HBD':lambda m:rdMolDescriptors.CalcNumHBD(m),
            'AromaticRings':lambda m:rdMolDescriptors.CalcNumAromaticRings(m),
            'RotBonds':lambda m:rdMolDescriptors.CalcNumRotatableBonds(m),
            'FractionCSP3':lambda m:rdMolDescriptors.CalcFractionCSP3(m),
            'Heteroatoms':lambda m:rdMolDescriptors.CalcNumHeteroatoms(m),
            'RingCount':lambda m:rdMolDescriptors.CalcNumRings(m),
            'HeavyAtoms':lambda m:float(m.GetNumHeavyAtoms()),
        }
        uniq={str(g) for g in groups}
        vals={k:{} for k in fields};valid=0
        for g in sorted(uniq):
            mol=Chem.MolFromSmiles(tab[g]) if g in tab and tab[g] not in ('nan','None','') else None
            if mol is None:continue
            valid+=1
            for name,func in fields.items():
                try:vals[name][g]=float(func(mol))
                except Exception:pass
        for key,v in vals.items():
            fmap['rd_'+key]=np.array([v.get(str(g),np.nan) for g in groups],dtype=float)
        return fmap,{'status':'ok','valid_polymer_smiles':valid,'total_polymers':len(uniq),
                     'caution':'SMILES with polymer attachment wildcards give repeat-unit proxies, not whole-chain physical measurements'}

    return SimpleNamespace(chem_features=chem_features)


def _encoder_helpers():
    import re
    import pandas as pd
    import torch
    from torch import nn

    SMILES_REGEX = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Sn|Ag|Au|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]|[^\s]")

    def smiles_tokens(value):
        value = str(value).strip()
        tokens = SMILES_REGEX.findall(value)
        if "".join(tokens) != value:
            raise ValueError(f"SMILES failed token roundtrip: {value[:100]}")
        return tokens

    class PolymerTransformer(nn.Module):
        """Exact module names/shapes and encode(ids) interface of Stage 1.2."""
        def __init__(self, vocab_size, d_model, heads, layers, ffn, dropout, max_len, n_targets):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.position = nn.Embedding(max_len, d_model)
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads,
                                               dim_feedforward=ffn, dropout=dropout,
                                               activation="gelu", batch_first=True, norm_first=False)
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(d_model, n_targets)

        def encode(self, ids):
            keep = ids.ne(0)
            position = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            h = self.embedding(ids) + self.position(position)
            h = self.encoder(h, src_key_padding_mask=~keep)
            return self.norm(h[:, 0, :])

        def forward(self, ids):
            return self.head(self.dropout(self.encode(ids)))

    def tensor_embeddings(root: Path, merged: pd.DataFrame, checkpoint_path: Path,
                          device: str, batch_size: int, attachment_mode: str):
        legacy = SimpleNamespace(PolymerTransformer=PolymerTransformer, smiles_tokens=smiles_tokens)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        required = {"model_state", "model_config", "vocab", "sequence_mode"}
        if not required.issubset(checkpoint):
            raise ValueError(f"Checkpoint missing required keys: {sorted(required-set(checkpoint))}")
        if checkpoint["sequence_mode"] != "wpsmiles":
            raise ValueError(f"Expected Stage1R-A wpsmiles checkpoint, got {checkpoint['sequence_mode']}")
        cfg, vocab = checkpoint["model_config"], checkpoint["vocab"]
        model = legacy.PolymerTransformer(cfg["vocab_size"], cfg["d_model"], cfg["heads"],
                                          cfg["layers"], cfg["ffn"], cfg["dropout"],
                                          cfg["max_len"], cfg["n_targets"])
        model.load_state_dict(checkpoint["model_state"], strict=True)
        use_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        if use_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        model.to(use_device).eval()
        # One embedding per unique polymer ID, shared across its replicate FTIR spectra.
        polymers = merged.drop_duplicates("Item").sort_values("Item")[["Item", "Polymer", "SMILES"]].copy()
        ids = np.zeros((len(polymers), cfg["max_len"]), dtype=np.int64)
        oov, truncated, failed = {}, {}, {}
        raw_oov_total = 0
        mapped_wildcards = 0
        for row_idx, row in enumerate(polymers.itertuples(index=False)):
            sid, name, smiles = row
            if pd.isna(smiles) or not str(smiles).strip():
                failed[int(sid)] = "missing_smiles"
                pieces = ["[UNK]"]
            else:
                try:
                    pieces = legacy.smiles_tokens(str(smiles).strip())
                    raw_oov_total += sum(t not in vocab for t in pieces)
                    if attachment_mode == "indexed":
                        # This is an explicit *proxy* for WPSMILES syntax, not an
                        # exact recovery of the original architecture/monomer metadata.
                        seen = 0
                        adapted = []
                        for token in pieces:
                            if token == "*":
                                seen += 1
                                mapped = f"[*:{seen}]"
                                if mapped in vocab:
                                    token = mapped
                                    mapped_wildcards += 1
                            adapted.append(token)
                        pieces = adapted
                except Exception as exc:
                    failed[int(sid)] = f"tokenization_failed: {type(exc).__name__}"
                    pieces = ["[UNK]"]
            sequence = ["[CLS]"] + pieces + ["[SEP]"]
            if len(sequence) > cfg["max_len"]:
                truncated[int(sid)] = len(sequence)
                sequence = sequence[:cfg["max_len"] - 1] + ["[SEP]"]
            unknown = sum(token not in vocab for token in sequence)
            if unknown:
                oov[int(sid)] = unknown
            ids[row_idx, :len(sequence)] = [vocab.get(t, vocab["[UNK]"]) for t in sequence]
        blocks = []
        with torch.no_grad():
            for start in range(0, len(ids), batch_size):
                batch = torch.from_numpy(ids[start:start+batch_size]).to(use_device)
                blocks.append(model.encode(batch).cpu().numpy())
        embedding = np.concatenate(blocks)
        lookup = {int(p): embedding[i] for i, p in enumerate(polymers.Item)}
        Z = np.stack([lookup[int(g)] for g in merged.Item])
        digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        return Z, {"checkpoint_path": str(checkpoint_path), "checkpoint_sha256": digest,
                   "model_config": cfg, "sequence_mode": checkpoint["sequence_mode"],
                   "embedding_dim": int(Z.shape[1]), "n_polymers": int(len(polymers)),
                   "proxy_encoding": "Bath SMILES lexical tokens used as proxy for pretrained WPSMILES sequences",
                   "attachment_mode": attachment_mode,
                   "raw_oov_tokens_before_attachment_conversion": raw_oov_total,
                   "n_wildcards_converted": mapped_wildcards,
                   "n_missing_or_failed": len(failed), "failed_polymer_ids": failed,
                   "n_oov_polymers": len(oov), "oov_tokens_total": int(sum(oov.values())),
                   "n_truncated_polymers": len(truncated), "truncated_polymer_ids": truncated,
                   "device": use_device}

    return SimpleNamespace(tensor_embeddings=tensor_embeddings, PolymerTransformer=PolymerTransformer, smiles_tokens=smiles_tokens)


def _chain_generation_helpers():
    import base64, zlib, time
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors

    def audit(s):
        if not s:return None,'missing_smiles'
        try:m=Chem.MolFromSmiles(s)
        except Exception:return None,'invalid_smiles'
        if m is None:return None,'invalid_smiles'
        if len(Chem.GetMolFrags(m))!=1:return None,'disconnected_structure'
        d=[x for x in m.GetAtoms() if x.GetAtomicNum()==0]
        if len(d)!=2:return None,f'attachment_count_{len(d)}'
        if any(x.GetDegree()!=1 for x in d):return None,'attachment_degree_not_one'
        if any(x.GetNeighbors()[0].GetAtomicNum()==0 for x in d):return None,'dummy_neighbor_is_dummy'
        if any(x.GetBonds()[0].GetBondType()!=Chem.BondType.SINGLE for x in d):return None,'non_single_attachment_bond'
        for x in m.GetAtoms():
            x.SetAtomMapNum(0)
            if x.GetAtomicNum()==0:x.SetIsotope(0)
        return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True),'valid_two_single_attachments'

    def construct(key,n):
        m=Chem.MolFromSmiles(key);ds=sorted(x.GetIdx() for x in m.GetAtoms() if x.GetAtomicNum()==0);comb=None
        for i in range(n):
            x=Chem.Mol(m)
            for at in x.GetAtoms():at.SetIntProp('repeat_index',i);at.SetIntProp('unit_atom_index',at.GetIdx())
            for side,idx in enumerate(ds):
                at=x.GetAtomWithIdx(idx);nb=at.GetNeighbors()[0]
                if (i==0 and side==0) or (i==n-1 and side==1):
                    nb.SetProp('terminal_'+('left' if side==0 else 'right'),'1')
                    at.SetAtomicNum(1);at.SetNoImplicit(True);at.SetNumExplicitHs(0);at.SetAtomMapNum(0);at.SetIsotope(0);at.SetFormalCharge(0)
                else:at.SetAtomMapNum(i if side==0 else i+1)
            comb=x if comb is None else Chem.CombineMols(comb,x)
        z=Chem.molzip(comb) if n>1 else comb
        Chem.SanitizeMol(z);Chem.AssignStereochemistry(z,cleanIt=True,force=True)
        if len(Chem.GetMolFrags(z))!=1 or any(x.GetAtomicNum()==0 for x in z.GetAtoms()):raise ValueError('Invalid zip')
        z=Chem.AddHs(z)
        for at in z.GetAtoms():
            if not at.HasProp('repeat_index'):
                if at.GetAtomicNum()!=1 or at.GetDegree()!=1:raise ValueError('Missing repeat mapping')
                at.SetIntProp('repeat_index',at.GetNeighbors()[0].GetIntProp('repeat_index'));at.SetIntProp('unit_atom_index',-1)
        ends=[]
        for side in ['left','right']:
            ix=[x.GetIdx() for x in z.GetAtoms() if x.HasProp('terminal_'+side)]
            if len(ix)!=1:raise ValueError('Terminal mapping failed')
            ends.append(ix[0])
        junction=[]
        for b in z.GetBonds():
            u,v=b.GetBeginAtom(),b.GetEndAtom();d=abs(u.GetIntProp('repeat_index')-v.GetIntProp('repeat_index'))
            if d>1:raise ValueError('Nonadjacent repeat connection')
            if d==1:junction.append([u.GetIdx(),v.GetIdx()])
        if len(junction)!=n-1 or z.GetNumHeavyAtoms()!=n*m.GetNumHeavyAtoms():
            # RDKit GetNumHeavyAtoms counts dummy atoms inconsistently by release;
            # use explicit atomic-number test for the repeat unit.
            if len(junction)!=n-1 or z.GetNumHeavyAtoms()!=n*sum(x.GetAtomicNum()>1 for x in m.GetAtoms()):raise ValueError('Oligomer graph count mismatch')
        h=Chem.RemoveHs(z);Chem.AssignStereochemistry(h,cleanIt=True,force=True)
        unknown=sum(str(s.specified)=='Unspecified' for s in Chem.FindPotentialStereo(h))
        path=[ends[0]] if ends[0]==ends[1] else list(Chem.GetShortestPath(z,*ends))
        info={'oligomer_smiles':Chem.MolToSmiles(h,isomericSmiles=True),'n_atoms':z.GetNumAtoms(),'n_heavy_atoms':z.GetNumHeavyAtoms(),'unassigned_potential_stereo':int(unknown),'endpoint_atom_indices':ends,'junction_bonds':junction,'shortest_backbone_path':path,
              'atoms':{'atomic_number':[x.GetAtomicNum() for x in z.GetAtoms()],'formal_charge':[x.GetFormalCharge() for x in z.GetAtoms()],'isotope':[x.GetIsotope() for x in z.GetAtoms()],'repeat_index':[x.GetIntProp('repeat_index') for x in z.GetAtoms()],'unit_atom_index':[x.GetIntProp('unit_atom_index') for x in z.GetAtoms()],'chiral_tag':[str(x.GetChiralTag()) for x in z.GetAtoms()]},
              'bonds':[[b.GetBeginAtomIdx(),b.GetEndAtomIdx(),float(b.GetBondTypeAsDouble()),str(b.GetStereo()),list(b.GetStereoAtoms())] for b in z.GetBonds()]}
        return z,info

    def encode_coordinates(coords,step):
        q=np.rint(np.asarray(coords)/step)
        if not np.isfinite(q).all() or np.max(np.abs(q))>32767:raise ValueError('Coordinate range exceeds int16; increase coord step')
        q=np.ascontiguousarray(q,dtype='<i2')
        return {'encoding':'base64+zlib+int16-le-C-order','shape':list(q.shape),'step_A':step,'data':base64.b64encode(zlib.compress(q.tobytes(),9)).decode('ascii')}

    def decode_coordinates(record):
        d=record['coordinates'];return np.frombuffer(zlib.decompress(base64.b64decode(d['data'])),dtype='<i2').reshape(d['shape']).astype(float)*d['step_A']

    def calculate(key,n,a):
        start=time.monotonic();r={'N':n,'status':'failed','requested':a.n_conformers,'embedded':0,'finite':0,'converged':0,'force_field':None,'conformers':[]}
        try:
            z,info=construct(key,n);r.update(info)
            if z.GetNumAtoms()>a.max_atoms:r['status']='atom_limit';return r
            if AllChem.MMFFHasAllMoleculeParams(z):ff='MMFF94'
            elif AllChem.UFFHasAllMoleculeParams(z):ff='UFF'
            else:r['status']='forcefield_unsupported';return r
            r['force_field']=ff;p=AllChem.ETKDGv3();p.randomSeed=int.from_bytes(hashlib.sha256(f'{a.seed}|{n}|{key}'.encode()).digest()[:4],'little')%2147483646+1;p.numThreads=a.threads;p.maxIterations=a.embed_attempts;p.pruneRmsThresh=-1.;p.enforceChirality=True
            if hasattr(p,'timeout'):p.timeout=a.embed_timeout
            r['embedding_seed']=p.randomSeed;conf=list(AllChem.EmbedMultipleConfs(z,numConfs=a.n_conformers,params=p));r['embedded']=len(conf)
            if not conf:r['status']='embedding_failed';return r
            if ff=='MMFF94':opt=AllChem.MMFFOptimizeMoleculeConfs(z,numThreads=a.threads,maxIters=a.max_iters,mmffVariant='MMFF94')
            else:opt=AllChem.UFFOptimizeMoleculeConfs(z,numThreads=a.threads,maxIters=a.max_iters)
            if len(opt)!=len(conf):raise RuntimeError('Optimization count mismatch')
            heavy=np.asarray(r['atoms']['atomic_number'])>1;coords=[];recs=[]
            for cid,(code,e) in zip(conf,opt):
                if code<0 or not np.isfinite(e):continue
                x=np.asarray(z.GetConformer(int(cid)).GetPositions(),float)
                if not np.isfinite(x).all():continue
                x-=x[heavy].mean(0);rg=float(rdMolDescriptors.CalcRadiusOfGyration(z,confId=int(cid)));d=float(np.linalg.norm(x[r['endpoint_atom_indices'][0]]-x[r['endpoint_atom_indices'][1]]))
                if not np.isfinite([rg,d]).all():continue
                coords.append(x);recs.append({'id':int(cid),'optimization_code':int(code),'converged':int(code)==0,'energy_kcal_mol':round(float(e),6),'Rg_A':round(rg,6),'end_to_end_A':round(d,6)})
            if not coords:r['status']='optimization_failed';return r
            converged=[c['energy_kcal_mol'] for c in recs if c['converged']];emin=min(converged) if converged else None
            for c in recs:c['relative_energy_kcal_mol']=round(c['energy_kcal_mol']-emin,6) if c['converged'] else None
            cache=encode_coordinates(coords,a.coord_step)
            if not np.allclose(decode_coordinates({'coordinates':cache}),coords,rtol=0,atol=a.coord_step/2+1e-9):raise AssertionError('Coordinate roundtrip failed')
            r.update(coordinates=cache,conformers=recs,finite=len(recs),converged=len(converged));r['status']='ok' if r['converged']==a.n_conformers else 'partial' if r['converged'] else 'no_converged_conformers'
        except Exception as e:r['status']='error';r['error']=f'{type(e).__name__}: {e}'[:500]
        finally:r['elapsed_seconds']=round(time.monotonic()-start,4)
        return r

    return SimpleNamespace(audit=audit, construct=construct, encode_coordinates=encode_coordinates, decode_coordinates=decode_coordinates, calculate=calculate)


def _chain_geometry_helpers():
    import base64, zlib

    GEOM=('Rg_heavy_A','Rg_mass_A','end_to_end_A','extension_ratio','asphericity','NPR1','NPR2','backbone_Rg_A','backbone_turn_cos','backbone_torsion_cos','backbone_torsion_sin','inter_repeat_contact_fraction_4A')

    NAMES=[f'{x}_{stat}' for x in GEOM for stat in ('mean','sd')]+['energy_range_per_repeat','energy_sd_per_repeat','heavy_atom_RMSD_mean']

    def decode(r):
        c=r['coordinates'];assert c['encoding']=='base64+zlib+int16-le-C-order'
        x=np.frombuffer(zlib.decompress(base64.b64decode(c['data'],validate=True)),dtype='<i2').reshape(c['shape']).astype(float)*float(c['step_A'])
        assert x.shape==(len(r['conformers']),r['n_atoms'],3) and np.isfinite(x).all();return x

    def rg(x,w=None):
        c=x-np.average(x,axis=0,weights=w);return float(np.sqrt(np.average(np.sum(c*c,axis=1),weights=w)))

    def torsion(x):
        if len(x)<4:return np.nan,np.nan
        v=np.diff(x,axis=0);a=np.cross(v[:-2],v[1:-1]);b=np.cross(v[1:-1],v[2:]);n=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);ok=n>1e-10
        if not ok.any():return np.nan,np.nan
        c=np.sum(a*b,axis=1)[ok]/n[ok];s=np.sum(np.cross(a,b)*v[1:-1],axis=1)[ok]/(n[ok]*np.linalg.norm(v[1:-1],axis=1)[ok]);return float(c.mean()),float(s.mean())

    def rmsd(a,b):
        a=a-a.mean(0);b=b-b.mean(0);u,_,v=np.linalg.svd(a.T@b);u[:,-1]*=np.linalg.det(u@v);return float(np.sqrt(np.mean(np.sum((a@u@v-b)**2,axis=1))))

    def one(r,min_conf):
        if r.get('converged',0)<min_conf:return None
        x=decode(r);ix=[i for i,c in enumerate(r['conformers']) if c['converged'] and np.isfinite(c['energy_kcal_mol'])];assert len(ix)==r['converged']
        z=np.asarray(r['atoms']['atomic_number']);heavy=z>1;rep=np.asarray(r['atoms']['repeat_index']);path=np.asarray(r['shortest_backbone_path'],int);ends=r['endpoint_atom_indices']
        from rdkit import Chem
        pt=Chem.GetPeriodicTable();w=np.array([pt.GetAtomicWeight(int(i)) for i in z]);H=np.flatnonzero(heavy);i,j=np.triu_indices(len(H),1);ii,jj=H[i],H[j];cross=rep[ii]!=rep[jj];bond={tuple(sorted(b[:2])) for b in r['bonds']};valid=cross & np.array([tuple(sorted((i,j))) not in bond for i,j in zip(ii,jj)],dtype=bool)
        values=[]
        for t in ix:
            q=x[t];h=q[heavy];c=h-h.mean(0);ev=np.maximum(np.linalg.eigvalsh(c.T@c/len(h)),0);s=ev.sum();asph=1.5*np.sum((ev-s/3)**2)/s**2 if s>1e-12 else 0.
            inertia=s-ev;NPR1=inertia[2]/inertia[0] if inertia[0]>1e-12 else 0.;NPR2=inertia[1]/inertia[0] if inertia[0]>1e-12 else 0.
            bb=q[path];v=np.diff(bb,axis=0);norm=np.linalg.norm(v,axis=1);contour=norm.sum();end=np.linalg.norm(q[ends[0]]-q[ends[1]])
            turn=np.sum(v[:-1]*v[1:],axis=1)/(np.maximum(norm[:-1]*norm[1:],1e-12));tc,ts=torsion(bb)
            contact=np.mean(np.linalg.norm(q[ii[valid]]-q[jj[valid]],axis=1)<4.) if valid.any() else np.nan
            values.append([rg(h),rg(q,w),end,end/contour if contour>1e-12 else np.nan,asph,NPR1,NPR2,rg(bb),turn.mean() if len(turn) else np.nan,tc,ts,contact])
        V=np.asarray(values);feat=[]
        for c in V.T:
            c=c[np.isfinite(c)];feat.extend([float(c.mean()) if len(c) else np.nan,float(c.std(ddof=1)) if len(c)>=3 else np.nan])
        E=np.array([r['conformers'][t]['energy_kcal_mol'] for t in ix]);N=r['N'];feat.extend([np.ptp(E)/N if len(E)>=3 else np.nan,E.std(ddof=1)/N if len(E)>=3 else np.nan,np.mean([rmsd(x[i][heavy],x[j][heavy]) for k,i in enumerate(ix) for j in ix[k+1:]]) if len(ix)>=3 else np.nan]);return np.array(feat,float)

    return SimpleNamespace(NAMES=NAMES, decode=decode, one=one)


def _chain_topology_helpers():
    from scipy.sparse.csgraph import shortest_path

    RADII=(2.,2.5,3.,3.5,4.)

    METRICS=('edge_density','triangles_per_atom','beta0_per_atom','beta1_per_atom','nonlocal_contact_fraction','interrepeat_contact_fraction','interrepeat_triangle_fraction')

    NAMES=[f'r{r:.1f}A_{m}_{s}' for r in RADII for m in METRICS for s in ('mean','sd')]

    def topology(x,gd,rep,r):
        # VR 2-skeleton; exact H0/H1 over GF(2), not graph cycle rank alone.
        n=len(x);A=cdist(x,x)<=r;np.fill_diagonal(A,False);i,j=np.triu_indices(n,1);e=A[i,j];adj=[set(np.flatnonzero(row)) for row in A];parent=list(range(n))
        def find(v):
            while parent[v]!=v:parent[v]=parent[parent[v]];v=parent[v]
            return v
        ei={}
        for k,(u,v) in enumerate(zip(i[e],j[e])):
            u,v=int(u),int(v);ei[u,v]=k;parent[find(u)]=find(v)
        b0=len({find(v) for v in range(n)});piv={};tri=0;cross=0
        for u,v in ei:
            for w in adj[u]&adj[v]:
                if w<=v:continue
                tri+=1;cross+=int(not(rep[u]==rep[v]==rep[w]));bits=(1<<ei[u,v])^(1<<ei[u,w])^(1<<ei[v,w])
                while bits:
                    k=bits.bit_length()-1
                    if k in piv:bits^=piv[k]
                    else:piv[k]=bits;break
        b1=len(ei)-n+b0-len(piv);assert b1>=0
        nl=gd[i,j]>=3;ir=(rep[i]!=rep[j])&(gd[i,j]>1)
        return [e.mean() if len(e) else 0.,tri/n,b0/n,b1/n,e[nl].mean() if nl.any() else np.nan,e[ir].mean() if ir.any() else np.nan,(cross/tri if tri else 0.) if len(set(rep))>1 else np.nan]

    def one(b,r,relaxed,min_conf):
        if not r.get('finite',0) or 'coordinates' not in r:return None,0,False
        c=r['conformers'];ix=[i for i,v in enumerate(c) if v['converged'] and np.isfinite(v['energy_kcal_mol'])];fallback=False
        if not ix and relaxed:ix=[i for i,v in enumerate(c) if np.isfinite(v['energy_kcal_mol'])];fallback=bool(ix)
        if len(ix)<min_conf:return None,0,False
        x=b.decode(r);z=np.array(r['atoms']['atomic_number']);h=np.flatnonzero(z>1)
        if not len(h):return None,0,False
        rep=np.asarray(r['atoms']['repeat_index'])[h];g=np.zeros((len(z),len(z)),dtype=np.int8)
        for bond in r['bonds']:u,v=bond[:2];g[u,v]=g[v,u]=1
        gd=shortest_path(g,directed=False,unweighted=True)[np.ix_(h,h)]
        values=np.array([np.concatenate([topology(x[t,h],gd,rep,rad) for rad in RADII]) for t in ix]);f=[]
        for col in values.T:
            col=col[np.isfinite(col)];f.extend([col.mean() if len(col) else np.nan,col.std(ddof=1) if len(col)>=3 else np.nan])
        return np.array(f),len(ix),fallback

    return SimpleNamespace(NAMES=NAMES, one=one)


def _chain_recovery_helpers():
    import copy, time
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors

    def pairs(r,stage):
        cs=r.get('conformers',[])
        if len(cs)!=r['finite'] or sum(bool(c['converged']) for c in cs)!=r['converged']:raise ValueError('Inconsistent cached counts')
        if not cs:return []
        x=stage.decode_coordinates(r)
        if x.shape!=(len(cs),r['n_atoms'],3) or not np.isfinite(x).all():raise ValueError('Invalid cached coordinates')
        if len({c['id'] for c in cs})!=len(cs):raise ValueError('Duplicate conformer IDs')
        return list(zip(copy.deepcopy(cs),x))

    def minimize(m,x,ff,props,a,idx,origin,info):
        m.RemoveAllConformers();conf=Chem.Conformer(m.GetNumAtoms());conf.Set3D(True)
        for i,pt in enumerate(x):conf.SetAtomPosition(i,tuple(float(v) for v in pt))
        cid=m.AddConformer(conf,assignId=True)
        try:
            f=AllChem.MMFFGetMoleculeForceField(m,props,confId=cid) if ff=='MMFF94' else AllChem.UFFGetMoleculeForceField(m,confId=cid)
            if f is None:return None
            f.Initialize();code=int(f.Minimize(maxIts=a.max_iters));e=float(f.CalcEnergy());x=np.array(m.GetConformer(cid).GetPositions(),float)
            if code<0 or not np.isfinite(e) or not np.isfinite(x).all():return None
            h=np.array(info['atoms']['atomic_number'])>1;x-=x[h].mean(0);rg=float(rdMolDescriptors.CalcRadiusOfGyration(m,confId=cid));u,v=info['endpoint_atom_indices'];d=float(np.linalg.norm(x[u]-x[v]))
            if not np.isfinite([rg,d]).all():return None
            return {'id':idx,'optimization_code':code,'converged':code==0,'energy_kcal_mol':round(e,6),'Rg_A':round(rg,6),'end_to_end_A':round(d,6),'recovery_origin':origin},x
        except Exception:return None

    def embed(m,a,key,n,k,num,random):
        z=Chem.Mol(m);z.RemoveAllConformers();p=AllChem.ETKDGv3();p.randomSeed=int.from_bytes(hashlib.sha256(f'17d|{a.seed}|{key}|{n}|{k}'.encode()).digest()[:4],'little')%2147483646+1;p.numThreads=a.threads;p.maxIterations=a.embed_attempts;p.pruneRmsThresh=-1.;p.enforceChirality=True;p.useRandomCoords=random
        if hasattr(p,'timeout'):p.timeout=a.embed_timeout
        AllChem.EmbedMultipleConfs(z,numConfs=num,params=p)
        # Some RDKit timeout paths return IDs not present in the molecule.
        # Read actual conformers rather than trusting the returned IDs.
        return [np.array(c.GetPositions(),float) for c in z.GetConformers()]

    def empty(n,a):return {'N':n,'status':'not_run','requested':a.n_conformers,'embedded':0,'finite':0,'converged':0,'conformers':[],'force_field':None}

    def repair(key,n,old,a,stage):
        t=time.monotonic();orig=pairs(old,stage) if old else [];good=[(c,x) for c,x in orig if c['converged']];bad=[(c,x) for c,x in orig if not c['converged']];target=max(a.n_conformers,len(good));stat={'original_converged':len(good),'original_finite':len(orig),'preserved':len(good),'resume_attempts':0,'resume_recovered':0,'retry_requested':0,'retry_embedded':0,'retry_recovered':0,'errors':[]}
        if len(good)>=target:
            r=copy.deepcopy(old);r['recovery']={**stat,'elapsed_seconds':0.,'status':'already_complete'};return r
        try:
            m,info=stage.construct(key,n)
            # Refuse coordinate reuse if reconstructed atom/bond order differs.
            if old and 'atoms' in old and any(old.get(k)!=v for k,v in info.items()):raise ValueError('Atom/bond metadata differs from 17a')
            if m.GetNumAtoms()>a.max_atoms:raise ValueError('Atom limit')
            ff=old.get('force_field') if old else None
            if ff is None:ff='MMFF94' if AllChem.MMFFHasAllMoleculeParams(m) else 'UFF' if AllChem.UFFHasAllMoleculeParams(m) else None
            if ff not in ('MMFF94','UFF'):raise ValueError('Unsupported force field')
            if ff=='MMFF94' and not AllChem.MMFFHasAllMoleculeParams(m):raise ValueError('Original MMFF94 unsupported')
            if ff=='UFF' and not AllChem.UFFHasAllMoleculeParams(m):raise ValueError('Original UFF unsupported')
            props=AllChem.MMFFGetMoleculeProperties(m,mmffVariant='MMFF94') if ff=='MMFF94' else None
        except Exception as e:
            r=copy.deepcopy(old) if old else empty(n,a);r['recovery']={**stat,'status':'skipped','errors':[str(e)],'elapsed_seconds':round(time.monotonic()-t,4)};return r
        remain=[]
        for c,x in bad:
            if len(good)>=target:remain.append((c,x));continue
            stat['resume_attempts']+=1;v=minimize(m,x,ff,props,a,c['id'],'resume_17a',info)
            if v is not None and v[0]['converged']:good.append(v);stat['resume_recovered']+=1
            elif v is not None and v[0]['energy_kcal_mol']<=c['energy_kcal_mol']:remain.append(v)
            else:remain.append((c,x))
        nextid=max([c['id'] for c,x in orig],default=-1)+1
        modes=([False] if old is None else [])+[True]*a.retry_rounds
        for k,random in enumerate(modes):
            need=target-len(good)
            if need<=0:break
            stat['retry_requested']+=need
            try:xs=embed(m,a,key,n,k,need,random)
            except Exception as e:stat['errors'].append(str(e)[:200]);continue
            stat['retry_embedded']+=len(xs)
            for x in xs:
                v=minimize(m,x,ff,props,a,nextid,'etkdg_random' if random else 'etkdg_standard',info);nextid+=1
                if v is None:continue
                if v[0]['converged']:good.append(v);stat['retry_recovered']+=1
                else:remain.append(v)
        # Keep failed finite candidates only for diagnostic fallback; no deletion of converged coordinates.
        remain.sort(key=lambda v:v[0]['energy_kcal_mol']);selected=good+remain[:max(0,target-len(good))];cs=[];xs=[];emin=min((c['energy_kcal_mol'] for c,x in good),default=None)
        for c,x in selected:
            c=dict(c);c['relative_energy_kcal_mol']=round(c['energy_kcal_mol']-emin,6) if c['converged'] else None;cs.append(c);xs.append(x)
        step=float(old['coordinates']['step_A']) if old and 'coordinates' in old else a.coord_step
        r={'N':n,**info,'requested':target,'embedded':len(selected),'finite':len(selected),'converged':len(good),'force_field':ff,'conformers':cs,'status':'ok' if len(good)>=target else 'partial' if good else 'no_converged_conformers' if selected else 'embedding_failed','elapsed_seconds':round(time.monotonic()-t,4)}
        if xs:r['coordinates']=stage.encode_coordinates(xs,step)
        r['recovery']={**stat,'status':'repaired','elapsed_seconds':r['elapsed_seconds']}
        new={c['id']:(c,x) for c,x in pairs(r,stage)}
        for c,x in orig:
            if c['converged']:
                c2,x2=new[c['id']];assert c2['converged'] and c2['energy_kcal_mol']==c['energy_kcal_mol'] and np.array_equal(x,x2),'Original converged conformer modified'
        return r

    return SimpleNamespace(repair=repair)


def pool(A, inv, n):
    A=np.asarray(A,float)
    return np.stack([np.divide(np.where(np.isfinite(A[inv==i]),A[inv==i],0.).sum(0),
                                np.isfinite(A[inv==i]).sum(0),
                                out=np.full(A.shape[1],np.nan),where=np.isfinite(A[inv==i]).sum(0)>0)
                     for i in range(n)])


def fresh_chain(a, root, ids, smiles, modules):
    """Use existing 17a/b/c/d algorithm definitions on newly generated conformers only."""
    from rdkit import rdBase
    stage,b,c,recovery=modules
    lengths=(1,3,5)
    G=np.full((len(ids),len(lengths)*len(b.NAMES)),np.nan)
    T=np.full((len(ids),len(lengths)*len(c.NAMES)),np.nan)
    if G.shape[1]!=81 or T.shape[1]!=210:
        raise ValueError('Unexpected chain descriptor definitions; expected 81+210 columns')
    keys=[];status=[];groups={}
    for i,smi in enumerate(smiles):
        key,why=stage.audit(smi);keys.append(key);status.append(why)
        if key is not None:groups.setdefault(key,[]).append(i)
    records=[]
    for k,(key,ii) in enumerate(groups.items(),1):
        for j,n in enumerate(lengths):
            # The original 17a generation and 17d recovery are run in memory.
            # Neither source(), main(), nor any result-file reader is called.
            rec=stage.calculate(key,n,a)
            if rec.get('converged',0)<a.n_conformers and a.retry_rounds:
                rec=recovery.repair(key,n,rec,a,stage)
            g=b.one(rec,1);t,nt,_=c.one(b,rec,False,1)
            if g is not None:G[ii,j*len(b.NAMES):(j+1)*len(b.NAMES)]=g
            if t is not None:T[ii,j*len(c.NAMES):(j+1)*len(c.NAMES)]=t
            row={'canonical_psmiles':key,'Items':ids[ii].tolist(),'N':n,
                 'status':rec.get('status'),'force_field':rec.get('force_field'),
                 'requested':rec.get('requested',a.n_conformers),'embedded':rec.get('embedded',0),
                 'finite':rec.get('finite',0),'converged':rec.get('converged',0),
                 'topology_conformers':nt,'recovery':rec.get('recovery'),
                 'unassigned_potential_stereo':rec.get('unassigned_potential_stereo'),
                 'error':rec.get('error')}
            records.append(row)
            print(f"[Chain] {k}/{len(groups)} | Item {ids[ii[0]]} | N={n} | {row['converged']}/{a.n_conformers} converged",flush=True)
    info={'rdkit_version':rdBase.rdkitVersion,'lengths':lengths,'generation':'fresh ETKDGv3 + MMFF94/UFF; fresh in-memory retry',
          'strict_converged_only':True,'unique_valid_repeat_units':len(groups),'Item_audit':[
              {'Item':i,'canonical_psmiles':k,'status':v} for i,k,v in zip(ids,keys,status)],
          'duplicate_canonical_Item_groups':[ids[ii].tolist() for ii in groups.values() if len(ii)>1],
          'generation_records':records,'geometry_names':[f'N{n}_{v}' for n in lengths for v in b.NAMES],
          'topology_names':[f'N{n}_{v}' for n in lengths for v in c.NAMES]}
    return G,T,info


def load(a):
    root=a.root.resolve()
    ref,e,encoder=(_raw_helpers(),_rdkit_helpers(),_encoder_helpers())
    stage,b,c,recovery=(_chain_generation_helpers(),_chain_geometry_helpers(),
                        _chain_topology_helpers(),_chain_recovery_helpers())
    checkpoint=(a.checkpoint or root/'weight/1r_a_polymer_encoder.pt').resolve()
    if not checkpoint.is_file():raise FileNotFoundError(f'Original pretrained checkpoint required: {checkpoint}; use --checkpoint')
    base=ref.locate_source(root,a.input_dir)
    meta,link,raw=ref.cohort(base,a.target)
    X,grid=ref.read_spectra(base,link,meta);X=np.asarray(X,float)
    if a.preprocess=='spectrum_zscore':X=ref.row_zscore(X)
    groups=np.array([ref.group_id_string(g) for g in meta.Item]);ids,inv=np.unique(groups,return_inverse=True)
    n=len(ids);rowy=np.log10(meta[ref.TARGETS[a.target]].to_numpy(float));y=pool(rowy[:,None],inv,n)[:,0]
    if not np.isfinite(rowy).all() or not np.allclose(rowy,y[inv],rtol=0,atol=1e-9):raise ValueError('Invalid or inconsistent Item target labels')
    print(f'[FTIR] {n} Items | {len(X)} spectra | {X.shape[1]} wavenumbers',flush=True)
    rd,rdstat=e.chem_features(ref,raw,groups,True)
    if not rd:raise RuntimeError(f'RDKit generation failed: {rdstat}')
    C=pool(np.column_stack(list(rd.values())),inv,n)
    print(f'[RDKit] freshly computed {C.shape[1]} descriptors',flush=True)
    # Inference is done directly from the checkpoint, never from an old embedding file.
    import torch
    torch.set_num_threads(a.threads)
    Z,si=encoder.tensor_embeddings(root,meta,checkpoint,'cpu',a.batch_size,'indexed')
    Z=np.asarray(Z,float)
    if Z.ndim!=2 or len(Z)!=len(meta):raise ValueError('Encoder returned invalid spectrum-aligned embeddings')
    S=pool(Z,inv,n)
    if not np.allclose(Z,S[inv],equal_nan=True,atol=1e-6,rtol=1e-6):raise ValueError('Inconsistent embedding within Item')
    failed={ref.group_id_string(k) for k in si.get('failed_polymer_ids',{})}
    S[np.isin(ids,list(failed))]=np.nan
    print(f'[Polymer] freshly inferred {S.shape[1]} dimensions; {len(failed)} failed tokenization/missing SMILES',flush=True)
    tab={ref.group_id_string(r.Item):('' if not isinstance(r.SMILES,str) else r.SMILES.strip()) for r in raw.itertuples(index=False)}
    smiles=[tab.get(i,'') for i in ids]
    G,T,chaininfo=fresh_chain(a,root,ids,smiles,(stage,b,c,recovery))
    # Hash each original spectral file, including those used to define the grid.
    folder=base/'sources/ftir_prior/data'
    spectra_hashes={str(int(sid)):sha(folder/f'{int(sid)}.csv') for sid in link.sid.astype(int).unique()}
    src={'mode':'fresh_from_original_sources','historical_result_files_read':[],
         'Bath_root':str(base),'Dataset_sha256':sha(base/'data/bath1709/Dataset.csv'),
         'graphs_sha256':sha(base/'data/bath1709/graphs.csv'),'spectra_sha256':spectra_hashes,
         'embedded_algorithm_source_sha256':EMBEDDED_ALGORITHM_SOURCES,
         'RDKit_names':list(rd),'RDKit_status':rdstat,'Polymer':si,'chain':chaininfo,
         'spectrum_ids':meta.sid.to_numpy().tolist(),'FTIR_grid_method':'historical nearest interpolation on newly loaded raw spectra, union range incl. extrapolation'}
    return dict(ids=ids,inv=inv,y=y,X=X,grid=np.asarray(grid,float),C=C,S=S,G=G,T=T,Y=pool(X,inv,n)),src


def synthetic():
    rng = np.random.default_rng(42)
    n = 36; inv = np.repeat(np.arange(n), rng.integers(2, 7, n))
    latent = rng.normal(size=(n, 6))
    X = latent[inv] @ rng.normal(size=(6, 90)) + rng.normal(scale=.25, size=(len(inv),90))
    C = latent @ rng.normal(size=(6, 16)); S = latent @ rng.normal(size=(6, 32))
    G = latent @ rng.normal(size=(6, 81)); T = latent @ rng.normal(size=(6, 210))
    S[0] = np.nan; G[1] = np.nan; T[1] = np.nan; C[2, 0] = np.nan
    # Test exact duplicate, constant feature, partial coverage and spectrum grouping.
    X[1] = X[0]; C[:, -1] = 1; T[3, :5] = np.nan
    return dict(ids=np.array([f'Item{i}' for i in range(n)]), inv=inv, X=X,
                grid=np.linspace(400,4000,90), y=latent[:,0]+rng.normal(size=n),
                C=C,S=S,G=G,T=T, Y=np.stack([X[inv==i].mean(0) for i in range(n)])), {'synthetic': True}


def clean(x):
    if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple,np.ndarray)): return [clean(v) for v in x]
    if isinstance(x, Path): return str(x)
    if isinstance(x, (bool,np.bool_)): return bool(x)
    if isinstance(x, (int,np.integer)): return int(x)
    if isinstance(x, (float,np.floating)): return float(x) if np.isfinite(x) else None
    return x


def qstats(x):
    x=np.asarray(x,float).ravel(); x=x[np.isfinite(x)]
    return dict(n=len(x), min=np.min(x), q25=np.quantile(x,.25), median=np.median(x),
                q75=np.quantile(x,.75), max=np.max(x), mean=np.mean(x)) if len(x) else {'n':0}


def validate(d):
    ids=np.asarray(d['ids'],str); y=np.asarray(d['y'],float); inv=np.asarray(d['inv'])
    X=np.asarray(d['X'],float); grid=np.asarray(d['grid'],float); n=len(ids)
    if len(set(ids))!=n or y.shape!=(n,) or not np.isfinite(y).all():
        raise ValueError('Expected unique Item IDs and finite Item-level log10 property labels')
    if X.ndim!=2 or inv.shape!=(len(X),) or inv.dtype.kind not in 'iu' or np.any(inv<0) or np.any(inv>=n):
        raise ValueError('Invalid spectrum-to-Item index')
    if np.any(np.bincount(inv,minlength=n)==0): raise ValueError('Item without spectra in reconstructed cohort')
    if grid.shape!=(X.shape[1],) or not np.isfinite(grid).all() or not (np.all(np.diff(grid)>0) or np.all(np.diff(grid)<0)):
        raise ValueError('Invalid monotonic FTIR grid')
    F=np.stack([np.nanmean(np.where(np.isfinite(X[inv==i]),X[inv==i],np.nan),axis=0) for i in range(n)])
    if not np.allclose(F,d['Y'],equal_nan=True,rtol=1e-8,atol=1e-10): raise ValueError('Item mean spectrum mismatch')
    blocks={'FTIR':F,'RDKit':d['C'],'Polymer':d['S'],'Chain':np.c_[d['G'],d['T']]}
    for k,V in blocks.items():
        V=np.asarray(V,float)
        if V.ndim!=2 or V.shape[0]!=n or V.shape[1]==0: raise ValueError(f'{k}: invalid Item-aligned matrix')
        blocks[k]=np.where(np.isfinite(V),V,np.nan)
    return ids,y,inv,X,grid,blocks


def geometry(A, col_threshold, standardize=True):
    """Descriptive full-cohort geometry; no learned transforms reused for prediction."""
    keep=np.isfinite(A).mean(0)>=col_threshold
    if not keep.any(): raise ValueError('No columns meet coverage threshold')
    idx=np.flatnonzero(keep); B=A[:,keep]; med=np.nanmedian(B,axis=0)
    fill=~np.isfinite(B); B=np.where(fill,med,B)
    sd=B.std(0); tol=EPS*np.maximum(np.abs(B).max(0),1.)
    var=sd>tol
    if not var.any(): raise ValueError('All retained columns are constant')
    idx=idx[var]; B=B[:,var]; mean=B.mean(0); scale=sd[var] if standardize else np.ones(var.sum())
    Z=(B-mean)/scale
    U,s,Vt=np.linalg.svd(Z,full_matrices=False)
    if len(s)<2: raise ValueError('Too few samples for 2D geometry')
    eig=s*s; f=eig/eig.sum(); cum=np.cumsum(f)
    rank=int(np.sum(s>max(Z.shape)*np.finfo(float).eps*s[0])); fpos=f[f>0]
    score=U[:,:2]*s[:2]
    dist=pdist(Z)/np.sqrt(Z.shape[1]); D=squareform(dist); np.fill_diagonal(D,np.inf)
    nearest=np.argmin(D,axis=1)
    info=dict(input_dim=A.shape[1], retained_dim=Z.shape[1], coverage_removed=int((~keep).sum()),
              constant_removed=int((~var).sum()), kept_column_indices=idx,
              imputed_fraction_retained=float(fill[:,var].mean()), numerical_rank=rank,
              d50=int(np.searchsorted(cum,.5)+1),d90=int(np.searchsorted(cum,.9)+1),d95=int(np.searchsorted(cum,.95)+1),
              effective_rank=float(np.exp(-np.sum(fpos*np.log(fpos)))),
              participation_ratio=float(1/np.sum(f*f)), explained_variance_ratio=f[:rank],
              cumulative_variance=cum[:rank], score_PC1_PC2=score,
              pairwise_rms_distance=qstats(dist), nearest_rms_distance=qstats(D.min(1)),
              nearest_index=nearest, zero_distance_pairs=int((dist<=EPS).sum()),
              nearest_ties=int(np.sum(np.isclose(D,D.min(1)[:,None],rtol=1e-10,atol=EPS).sum(1)>1)))
    return info,dist,(idx,med[var],mean,scale)


def duplicate_audit(X,inv,ids):
    # Exact equality after the inherited grid preprocessing, not raw-file identity.
    groups={}
    for i,row in enumerate(X):
        if not np.isfinite(row).all(): continue
        normalized=np.where(row==0,0.,row).astype('<f8',copy=False)
        groups.setdefault(hashlib.sha256(normalized.tobytes()).hexdigest(),[]).append(i)
    clusters=[]
    for ix in groups.values():
        if len(ix)>1:
            g=np.unique(inv[ix]);clusters.append({'n_spectra':len(ix),'items':ids[g].tolist(),'row_indices':ix})
    cross=[g for g in clusters if len(g['items'])>1]
    return dict(finite_rows=int(np.isfinite(X).all(1).sum()), exact_duplicate_clusters=len(clusters),
                redundant_spectra=sum(c['n_spectra']-1 for c in clusters),
                cross_Item_clusters=len(cross), cross_Item_details=cross,
                definition='Exact equality of finite processed spectrum vectors; not raw-file duplicates.')


def spectral_distances(X,inv,ids,common,transform):
    idx,med,mean,scale=transform
    # Do not impute spectra for the within/between audit; use only finite retained coordinates.
    eligible=np.isin(inv,common)&np.isfinite(X[:,idx]).all(1)
    rows=np.flatnonzero(eligible); g=inv[rows]; Z=(X[rows][:,idx]-mean)/scale
    D=cdist(Z,Z)/np.sqrt(len(idx)); within=[]; between=[]; within_items=[]; per_item=[]
    for i in common:
        ii=np.flatnonzero(g==i)
        if len(ii)>=2:
            v=D[np.ix_(ii,ii)][np.triu_indices(len(ii),1)]; within.append(float(np.median(v)));within_items.append(ids[i])
        else: v=[]
        per_item.append(dict(Item=ids[i],eligible_spectra=len(ii),within_median=float(np.median(v)) if len(v) else None))
    # Equal weight per Item pair, not per spectrum pair.
    for j,i in enumerate(common):
        ii=np.flatnonzero(g==i)
        if not len(ii):continue
        for k in common[j+1:]:
            jj=np.flatnonzero(g==k)
            if len(jj):between.append(float(np.median(D[np.ix_(ii,jj)])))
    np.fill_diagonal(D,np.inf)
    repeated=np.array([np.sum(g==i)>1 for i in g],bool)
    # Exclude rows without another same-Item observation from identity diagnostic.
    if len(rows)>1 and repeated.any():
        mins=D.min(1); ties=np.isclose(D,mins[:,None],rtol=1e-10,atol=EPS)
        same=(g[:,None]==g[None,:]); frac=(ties&same).sum(1)/ties.sum(1)
        acc=float(frac[repeated].mean()); tie_count=int((ties.sum(1)[repeated]>1).sum())
        by_item=[float(frac[g==i].mean()) for i in np.unique(g[repeated])]
    else: acc=None; tie_count=0; by_item=[]
    return dict(eligible_spectra=len(rows), within_item=qstats(within),between_item_pairs=qstats(between),
                within_medians=within, between_medians=between, within_item_ids=within_items, per_item=per_item,
                nearest_spectrum_same_Item_fraction=acc, Item_balanced_nearest_same_Item_fraction=float(np.mean(by_item)) if by_item else None,
                nearest_eligible_repeated_rows=int(repeated.sum()), nearest_tied_rows=tie_count,
                note='Descriptive transductive diagnostic on common cohort; no held-out identity model. Ties receive fractional credit.'),within,between


def split_audit(inv,n,folds,seeds):
    k=min(folds,n); result={}
    for label in ['Random-spectrum','Grouped-Item']:
        stats=[]
        for seed in seeds if label=='Random-spectrum' else [None]:
            sp=KFold(k,shuffle=True,random_state=seed).split(inv) if seed is not None else GroupKFold(k).split(inv,groups=inv)
            for fi,(tr,te) in enumerate(sp):
                shared=np.intersect1d(inv[tr],inv[te]); t=np.unique(inv[te]); overlap=np.isin(inv[te],shared)
                stats.append(dict(seed=seed,fold=fi,n_train_spectra=len(tr),n_test_spectra=len(te),n_test_Items=len(t),n_shared_Items=len(shared),test_spectrum_fraction_seen_Item=float(overlap.mean()),test_Item_fraction_seen=float(len(shared)/len(t))))
        result[label]={'folds':stats,'mean_test_spectrum_fraction_seen_Item':float(np.mean([x['test_spectrum_fraction_seen_Item'] for x in stats]))}
    return result


def audit(d,source,a):
    ids,y,inv,X,grid,blocks=validate(d); n=len(ids); counts=np.bincount(inv,minlength=n)
    coverage={}; masks={}
    for k,A in blocks.items():
        f=np.isfinite(A).mean(1); mask=f>=a.min_row_coverage
        if k=='Chain':
            g=np.isfinite(d['G']).mean(1); t=np.isfinite(d['T']).mean(1)
            mask=(g>=a.min_row_coverage)&(t>=a.min_row_coverage)
        masks[k]=mask
        coverage[k]=dict(raw_dim=A.shape[1], any_observed_items=int((f>0).sum()), complete_items=int((f==1).sum()), eligible_items=int(mask.sum()),missing_cells_fraction=float(1-np.isfinite(A).mean()), row_coverage=f, column_coverage=np.isfinite(A).mean(0), eligible_item_ids=ids[mask])
        if k=='Chain':coverage[k]['subblocks']={'G-Multi':{'dim':d['G'].shape[1],'eligible_items':int((g>=a.min_row_coverage).sum())},'T-Multi':{'dim':d['T'].shape[1],'eligible_items':int((t>=a.min_row_coverage).sum())}}
    common=np.flatnonzero(np.logical_and.reduce(list(masks.values())))
    if len(common)<max(5,a.outer_folds):raise ValueError(f'Only {len(common)} matched eligible Items. Check coverage before comparing spaces.')
    geom={}; distances={}; transforms={}; sensitivity={}
    for k,A in blocks.items():
        geom[k],distances[k],transforms[k]=geometry(A[common],a.min_column_coverage,True)
        geom[k]['nearest_item_ids']=ids[common[geom[k]['nearest_index']]]
        # Complete retained rows only, recomputing geometry; sensitivity not matched across views.
        idx=transforms[k][0]; complete=np.isfinite(A[common][:,idx]).all(1)
        ss={'n_complete_retained_items':int(complete.sum())}
        if complete.sum()>=5:
            try:
                z,_,_=geometry(A[common[complete]][:,idx],1.,True)
                ss.update({key:z[key] for key in ['d90','d95','effective_rank','numerical_rank']})
            except ValueError as e:ss['unavailable_reason']=str(e)
        sensitivity[k]=ss
    rawF,_,_=geometry(blocks['FTIR'][common],a.min_column_coverage,False)
    spec,within,between=spectral_distances(X,inv,ids,common,transforms['FTIR'])
    dup=duplicate_audit(X,inv,ids); split=split_audit(inv,n,a.outer_folds,a.seeds)
    # No claim of independent chemical structures from distinct Item IDs alone.
    report=dict(experiment=NAME,revision='1a-v2-fresh',target=a.target,parameters=vars(a),source=source,
                cohort=dict(n_Items=n,n_spectra=len(X),item_ids=ids,actual_log10_barrer=y,spectra_per_Item=counts,
                            spectrum_to_Item_index=inv,n_repeated_Items=int((counts>1).sum()),spectra_per_Item_summary=qstats(counts),
                            n_common_eligible_Items=len(common),common_item_ids=ids[common],common_indices=common,
                            excluded_item_ids=ids[~np.isin(np.arange(n),common)],target_all=qstats(y),target_common=qstats(y[common])),
                FTIR_grid_cm1=grid,coverage=coverage,geometry=geom,complete_retained_row_sensitivity=sensitivity,
                reconstructed_Item_blocks={k:np.round(v,8) for k,v in blocks.items()},
                FTIR_center_only_sensitivity={k:rawF[k] for k in ['retained_dim','d50','d90','d95','effective_rank','numerical_rank','cumulative_variance']},
                FTIR_spectrum_geometry=spec,duplicates=dup,split_overlap=split,
                limitations=['CO2 cohort rebuilt from original tables; not a full audit of all source dataset records.',
                    'Item is the grouping unit; canonical duplicate valid repeat units are listed in source.chain, but family-level independence is not established.',
                    'Chain descriptors are regenerated from isolated H-capped oligomers N=1,3,5; not measured film morphology. Missing or nonconverged conformers are not silently replaced.',
                    'PCA/median/scale fitted on all eligible Items for descriptive geometry only; no predictive evaluation or transferable components are claimed. Refit inside training folds in later stages.',
                    'All primary space comparisons use the same eligible Items. Columns with low coverage and constant columns removed; residual missing entries median-filled without adding missingness indicators.',
                    'Standardized Euclidean geometry is a diagnostic choice, not a uniquely correct chemical metric; effective rank is not intrinsic or predictive dimension.',
                    'CO2 labels are used only for cohort selection, distribution and coloring; labels do not determine geometry.',
                    'Repeated spectra inherit one Item-level target; no within-Item property variation is identifiable from this cohort.',
                    'FTIR grid is rebuilt from raw files using historical nearest interpolation with extrapolation beyond individual spectrum support. Duplicate audit is exact at this representation, not acquisition provenance.',
                    'Nearest-spectrum identity and split overlap are descriptive, not predictive accuracy or proof of leakage in a specific prior model.'])
    return report,(ids,y,common,counts,distances,within,between)


def draw(r,plotdata,path,dpi):
    ids,y,common,counts,dist,within,between=plotdata; g=r['geometry']; cov=r['coverage']
    fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained')
    fig.patch.set_facecolor('white')
    ax=axs.ravel(); x=np.arange(4); w=.24
    def title(i,t):
        ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=12,color=PALETTE['slate'])
    title(0,'Representation coverage')
    for j,(key,lab,col) in enumerate(zip(['any_observed_items','eligible_items','complete_items'],['Any','Eligible','Complete'],COVERAGE_COLORS)):
        ax[0].bar(x+(j-1)*w,[cov[k][key] for k in NAMES],w,label=lab,color=col,edgecolor='white',linewidth=.6)
    ax[0].axhline(len(common),ls='--',color=PALETTE['gray'],lw=1,label=f'Matched: {len(common)}')
    ax[0].set_xticks(x,NAMES,rotation=15);ax[0].set_ylabel('Items');ax[0].legend(fontsize=8,frameon=False)
    title(1,'Spectra per Item')
    bins=np.arange(0.5,counts.max()+1.5)
    ax[1].hist(counts,bins=bins,color=PALETTE['deep_teal'],edgecolor='white',linewidth=.6)
    ax[1].set_xlabel('Spectra / Item');ax[1].set_ylabel('Items')
    ax[1].text(.97,.95,f'{len(counts)} Items\n{counts.sum()} spectra',transform=ax[1].transAxes,va='top',ha='right',fontsize=9,color=PALETTE['slate'])
    title(2,'CO2 target distribution')
    bins=np.histogram_bin_edges(y,bins='auto')
    ax[2].hist(y,bins=bins,histtype='step',lw=2,color=PALETTE['slate'],label=f'All: {len(y)}')
    ax[2].hist(y[common],bins=bins,alpha=.75,label=f'Matched: {len(common)}',color=PALETTE['cyan'],edgecolor='white',linewidth=.4)
    ax[2].set_xlabel('log10 permeability (Barrer)');ax[2].set_ylabel('Items');ax[2].legend(fontsize=8,frameon=False)
    title(3,'Split overlap (not prediction)')
    vals=[r['split_overlap'][k]['mean_test_spectrum_fraction_seen_Item']*100 for k in ['Random-spectrum','Grouped-Item']]
    ax[3].bar(['Random\nspectrum','Grouped\nItem'],vals,color=SPLIT_COLORS,edgecolor='white',linewidth=.6)
    ax[3].set_ylim(0,108);ax[3].set_ylabel('Test spectra with train Item (%)')
    for i,v in enumerate(vals):ax[3].text(i,v+2,f'{v:.1f}%',ha='center',fontsize=10,color=PALETTE['slate'])
    norm=plt.Normalize(y[common].min(),y[common].max() if np.ptp(y[common])>0 else y[common].min()+1)
    for j,k in enumerate(NAMES):
        i=4+j;title(i,f'{k}: PCA geometry');z=g[k]['score_PC1_PC2'];f=g[k]['explained_variance_ratio']
        sc=ax[i].scatter(z[:,0],z[:,1],c=y[common],norm=norm,cmap=PROPERTY_CMAP,s=30,alpha=.9,edgecolors='white',linewidths=.2)
        ax[i].set_xlabel(f'PC1 ({f[0]*100:.1f}%)');ax[i].set_ylabel(f'PC2 ({(f[1] if len(f)>1 else 0)*100:.1f}%)')
        ax[i].axhline(0,color='#E6E6E6',lw=.7);ax[i].axvline(0,color='#E6E6E6',lw=.7)
    cbar=fig.colorbar(sc,ax=list(ax[4:8]),label='CO2 log10 Barrer',shrink=.85,pad=.02)
    cbar.outline.set_edgecolor('#DDDDDD')
    title(8,'Cumulative variance')
    for k,c in zip(NAMES,COLORS):
        v=g[k]['cumulative_variance'];ax[8].plot(np.arange(1,len(v)+1),100*v,label=k,color=c,lw=2.0)
    ax[8].axhline(90,ls='--',color=PALETTE['gray'],lw=.9)
    ax[8].set_xlabel('Number of PCs');ax[8].set_ylabel('Explained variance (%)');ax[8].legend(fontsize=8,frameon=False)
    title(9,'Dimension audit')
    ax[9].bar(x-.18,[g[k]['d90'] for k in NAMES],.36,label='PCs for 90%',color=PALETTE['gold'],edgecolor='white',linewidth=.6)
    ax[9].bar(x+.18,[g[k]['effective_rank'] for k in NAMES],.36,label='Effective rank',color=PALETTE['violet'],edgecolor='white',linewidth=.6)
    ax[9].set_xticks(x,NAMES,rotation=15);ax[9].set_ylabel('Dimensions');ax[9].legend(fontsize=8,frameon=False)
    title(10,'Inter-Item space distances')
    bp=ax[10].boxplot([dist[k] for k in NAMES],showfliers=False,patch_artist=True)
    ax[10].set_xticks(np.arange(1,5),NAMES,rotation=15);ax[10].set_ylabel('Standardized RMS distance')
    for b,c in zip(bp['boxes'],COLORS):
        b.set_facecolor(c);b.set_alpha(.72);b.set_edgecolor('white');b.set_linewidth(.8)
    for key in ('whiskers','caps','medians'):
        for obj in bp[key]: obj.set_color(PALETTE['slate'])
    title(11,'FTIR: within vs between Items')
    if len(within) and len(between):
        bp2=ax[11].boxplot([within,between],showfliers=False,patch_artist=True)
        for b,c in zip(bp2['boxes'],[PALETTE['cyan'],PALETTE['clay']]):
            b.set_facecolor(c);b.set_alpha(.72);b.set_edgecolor('white');b.set_linewidth(.8)
        for key in ('whiskers','caps','medians'):
            for obj in bp2[key]: obj.set_color(PALETTE['slate'])
        ax[11].set_xticks([1,2],[f'Within\n(n={len(within)})',f'Between\n(n={len(between)})'])
        ax[11].set_ylabel('Median spectral RMS distance')
    else:
        ax[11].text(.5,.5,'Insufficient eligible spectra',ha='center',transform=ax[11].transAxes,color=PALETTE['slate'])
    sp=r['FTIR_spectrum_geometry'];a=sp['Item_balanced_nearest_same_Item_fraction'];txt='N/A' if a is None else f'{a*100:.1f}%'
    ax[11].text(.98,.98,f'Same-Item NN: {txt}\nCross-Item exact dup. clusters: {r["duplicates"]["cross_Item_clusters"]}',transform=ax[11].transAxes,ha='right',va='top',fontsize=8,color=PALETTE['slate'],bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
    for aa in ax:
        aa.spines[['top','right']].set_visible(False)
        aa.spines['left'].set_color('#DDDDDD'); aa.spines['bottom'].set_color('#DDDDDD')
        aa.tick_params(labelsize=9,colors=PALETTE['slate'])
        aa.yaxis.label.set_color(PALETTE['slate']); aa.xaxis.label.set_color(PALETTE['slate'])
        aa.grid(axis='y',alpha=.12,color=PALETTE['gray'])
        aa.set_axisbelow(True)
    fig.suptitle(f'5_latent | Stage 1a: Data & representation geometry audit | {len(common)} matched Items',fontsize=17,fontweight='bold',color=PALETTE['slate'])
    fig.savefig(path,dpi=DPI_FIXED,facecolor='white');plt.close(fig)


def main():
    a=parse()
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            d,src=synthetic();r,p=audit(d,src,a)
            with tempfile.TemporaryDirectory() as td:
                pth=Path(td)/'test.png';draw(r,p,pth,100);assert pth.stat().st_size>0
                json.dumps(clean(r),allow_nan=False)
                assert r['cohort']['n_common_eligible_Items']==34
                assert r['split_overlap']['Grouped-Item']['mean_test_spectrum_fraction_seen_Item']==0
                assert r['duplicates']['exact_duplicate_clusters']>=1
            print('SELF-TEST PASSED (synthetic only; no persistent scientific output).');return
        d,src=load(a);r,p=audit(d,src,a)
        out=a.out_dir or a.root/'5_latent_1a_outputs';out.mkdir(parents=True,exist_ok=True)
        png=out/f'{NAME}.png';jout=out/f'{NAME}.json'
        payload=json.dumps(clean(r),ensure_ascii=False,allow_nan=False,separators=(',',':'))
        draw(r,p,png,a.dpi);jout.write_text(payload,encoding='utf-8')
        print(f"Items={r['cohort']['n_Items']} | spectra={r['cohort']['n_spectra']} | matched={r['cohort']['n_common_eligible_Items']}")
        for k in NAMES:
            g=r['geometry'][k];print(f"{k}: raw={r['coverage'][k]['raw_dim']} retained={g['retained_dim']} eligible={r['coverage'][k]['eligible_items']} d90={g['d90']}")
        print(f'Saved: {jout}\nSaved: {png}')

if __name__=='__main__':main()
