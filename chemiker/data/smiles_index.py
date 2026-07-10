"""
Fast random-access index for large SMILES (.smi) corpora.

Building an index once turns resampling into O(1) uniform random access:
    * scan the file once, recording each line's byte offset (millions of lines/sec),
    * optionally validate (drop unparseable) and precompute properties (MW, logP,
      HBD, HBA, TPSA, rings) in a parallel RDKit pass,
    * store memmap-able numpy sidecars next to the .smi.

Then sampling is: pick random indices -> seek -> read line (no parsing, exactly
uniform — unlike byte-offset seeking which over-samples long lines). Offsets are
memmapped so it scales to ZINC22 without loading everything into RAM.

Sidecars (next to <corpus>.smi):
    <corpus>.smi.idx.npy    int64 byte offsets            (N,)
    <corpus>.smi.idx.json   metadata (staleness, columns, prop names)
    <corpus>.smi.props.npy  float32 properties (optional) (N, K)
"""

import json
import os
import re
from dataclasses import dataclass, asdict, field, fields as _dc_fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

# Properties available for the optional precompute pass (name -> rdkit fn).
_PROP_FUNCS = None


def _prop_funcs():
    global _PROP_FUNCS
    if _PROP_FUNCS is None:
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
        _PROP_FUNCS = {
            'molecular_weight': Descriptors.MolWt,
            'logp': Crippen.MolLogP,
            'hbd': Lipinski.NumHDonors,
            'hba': Lipinski.NumHAcceptors,
            'tpsa': rdMolDescriptors.CalcTPSA,
            'num_rings': rdMolDescriptors.CalcNumRings,
        }
    return _PROP_FUNCS


def _split(line: str, delimiter: Optional[str]):
    return line.split(delimiter) if delimiter else line.split()


# ---- worker for the parallel validate/properties pass (module-level for pickling) ----
def _scan_chunk(args):
    path, start, end, smiles_col, delimiter, validate, prop_names, fp_opts = args
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    funcs = _prop_funcs() if prop_names else {}
    # Optional packed-ECFP build in the SAME pass, so rows dropped as invalid stay
    # aligned with the offset/props arrays (a separate pass would desync them).
    fp_gen = None
    fps: List[np.ndarray] = []
    if fp_opts is not None:
        from chemiker.representations.packed_fp import _morgan_generator, pack_morgan
        fp_gen = _morgan_generator(
            fp_opts['radius'], fp_opts['n_bits'], fp_opts['chirality'],
        )
    offsets: List[int] = []
    props: List[List[float]] = []
    # When FPs are requested we must parse every molecule even if --validate is off,
    # so an invalid molecule still drops its row (keeping FP rows aligned).
    parse = validate or bool(prop_names) or fp_opts is not None
    with open(path, 'rb') as f:
        f.seek(start)
        if start != 0:
            f.readline()                      # skip partial line owned by previous chunk
        while True:
            off = f.tell()
            if off >= end:
                break
            raw = f.readline()
            if not raw:
                break
            parts = _split(raw.decode('utf-8', 'ignore').strip(), delimiter)
            if len(parts) <= smiles_col:
                continue
            smi = parts[smiles_col]
            if parse:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue                  # drop invalid
                if prop_names:
                    props.append([float(funcs[p](mol)) for p in prop_names])
                if fp_opts is not None:
                    from chemiker.representations.packed_fp import pack_morgan
                    fps.append(pack_morgan(
                        mol, generator=fp_gen, n_bits=fp_opts['n_bits'],
                    ))
            offsets.append(off)
    return offsets, props, fps


@dataclass
class IndexMeta:
    path: str
    size: int
    mtime_ns: int
    n: int
    smiles_col: int
    id_col: int
    delimiter: Optional[str]
    validated: bool
    prop_names: List[str]
    # ---- multi-file / metadata evolution (all defaulted; correction #4) ----
    # Every NEW field MUST have a default so OLD .idx.json files still hydrate,
    # and SmilesIndex.load FILTERS unknown keys so old code tolerates new ones.
    meta_cols: List[str] = field(default_factory=list)
    has_header: bool = False
    source_glob: Optional[str] = None
    n_files: int = 1
    source_files: Optional[List[str]] = None   # manifest: [{path,size,mtime_ns}]


class SmilesIndex:
    def __init__(self, smi_path, offsets, meta: IndexMeta, props=None):
        self.path = str(smi_path)
        self.offsets = offsets               # np.ndarray or memmap (int64)
        self.meta = meta
        self.props = props                   # np.ndarray|memmap (N,K) or None

    # ---- sidecar paths ----
    @staticmethod
    def paths(smi_path) -> Tuple[Path, Path, Path]:
        p = Path(smi_path)
        return (Path(str(p) + '.idx.npy'), Path(str(p) + '.idx.json'), Path(str(p) + '.props.npy'))

    def __len__(self):
        return int(self.meta.n)

    # ---- build ----
    @classmethod
    def build(cls, smi_path, smiles_col=0, id_col=1, delimiter=None,
              validate=False, properties: Optional[List[str]] = None,
              workers: Optional[int] = None,
              fingerprints: bool = False, fp_radius: int = 2, fp_n_bits: int = 2048,
              fp_features: bool = False, fp_chirality: bool = False) -> 'SmilesIndex':
        smi_path = str(smi_path)
        idx_npy, meta_json, props_npy = cls.paths(smi_path)
        st = os.stat(smi_path)
        prop_names = list(properties) if properties else []
        fp_opts = ({'radius': fp_radius, 'n_bits': fp_n_bits,
                    'features': fp_features, 'chirality': fp_chirality}
                   if fingerprints else None)

        if not validate and not prop_names and not fingerprints:
            # Fast path: pure offset scan, single pass (no parsing). Use a compact
            # array('q') (8 bytes/entry) rather than a Python list so the index
            # scales to billions of lines without exhausting RAM.
            import array as _array
            logger.info(f'Indexing {smi_path} (offsets only) ...')
            offs = _array.array('q')
            with open(smi_path, 'rb') as f:
                while True:
                    off = f.tell()
                    if not f.readline():
                        break
                    offs.append(off)
            offsets = np.frombuffer(offs, dtype=np.int64).copy()
            props_arr = None
            fps_arr = None
        else:
            # Parallel validate/properties/fingerprints pass over byte chunks.
            import multiprocessing as mp
            workers = workers or max(1, (os.cpu_count() or 2) - 1)
            size = st.st_size
            bounds = [(i * size // workers, (i + 1) * size // workers) for i in range(workers)]
            tasks = [(smi_path, s, e, smiles_col, delimiter, validate, prop_names, fp_opts)
                     for s, e in bounds]
            logger.info(f'Indexing {smi_path} (validate={validate}, props={prop_names}, '
                        f'fingerprints={fingerprints}, workers={workers}) ...')
            with mp.Pool(workers) as pool:
                results = pool.map(_scan_chunk, tasks)
            offs, prps, fps = [], [], []
            for o, p, fp in results:           # chunks already in ascending byte order
                offs.extend(o)
                prps.extend(p)
                fps.extend(fp)
            offsets = np.asarray(offs, dtype=np.int64)
            props_arr = np.asarray(prps, dtype=np.float32) if prop_names else None
            fps_arr = np.asarray(fps, dtype=np.uint8) if fingerprints and fps else None

        meta = IndexMeta(path=smi_path, size=st.st_size, mtime_ns=st.st_mtime_ns,
                         n=int(len(offsets)), smiles_col=smiles_col, id_col=id_col,
                         delimiter=delimiter, validated=bool(validate), prop_names=prop_names)
        np.save(idx_npy, offsets)
        if props_arr is not None:
            np.save(props_npy, props_arr)
        if fps_arr is not None:
            from chemiker.representations.packed_fp import save_packed_fps
            save_packed_fps(smi_path, fps_arr, radius=fp_radius, n_bits=fp_n_bits,
                            use_features=fp_features, use_chirality=fp_chirality)
            logger.info(f'Packed ECFP cache: {fps_arr.shape[0]:,} x {fps_arr.shape[1]} bytes/mol '
                        f'-> {Path(smi_path).name}.fp.npy')
        meta_json.write_text(json.dumps(asdict(meta)))
        logger.info(f'Indexed {meta.n:,} molecules -> {idx_npy.name}')
        return cls(smi_path, offsets, meta, props_arr)

    # ---- build from many files (dir/glob/file-list) ----
    @classmethod
    def build_multi(cls, source, out_smi, *, glob: Optional[str] = None,
                    file_list=None, smiles_col='smiles', id_col='zinc_id',
                    delimiter: Optional[str] = None, has_header: bool = False,
                    meta_cols=None,
                    fingerprints: bool = False, fp_radius: int = 2,
                    fp_n_bits: int = 2048, fp_features: bool = False,
                    fp_chirality: bool = False,
                    gzip_after: bool = False) -> 'SmilesIndex':
        """Consolidate a dir / glob / file-list into ONE ``out_smi`` + aligned
        sidecars (offsets, optional packed-FP, optional typed metadata columns).

        Serial single-writer streaming pass (see ``chemiker.data.multifile``):
        every accepted row appends its ``.smi`` line, offset, FP row and meta row
        together; invalid rows drop from all four atomically.

        ``gzip_after`` (opt-in) gzips each SOURCE file after it is read, in the
        background, to reclaim disk -- this MODIFIES the inputs (``X.txt`` ->
        ``X.txt.gz``).
        """
        from chemiker.data.multifile import (
            DEFAULT_GLOB, consolidate, resolve_sources,
        )
        glob = glob or DEFAULT_GLOB
        paths = resolve_sources(source, glob=glob, file_list=file_list)
        out_smi = str(out_smi)
        idx_npy, meta_json, _ = cls.paths(out_smi)

        result = consolidate(
            paths, out_smi, smiles_col=smiles_col, id_col=id_col,
            delimiter=delimiter, has_header=has_header, meta_cols=meta_cols,
            fingerprints=fingerprints, fp_radius=fp_radius, fp_n_bits=fp_n_bits,
            fp_features=fp_features, fp_chirality=fp_chirality,
            gzip_after=gzip_after,
        )
        offsets = result['offsets']
        # The consolidated .smi is always TAB-delimited (``SMILES\tID``), so the
        # loader parses it with delimiter='\t' regardless of the input delimiter.
        st = os.stat(out_smi)
        meta = IndexMeta(
            path=out_smi, size=st.st_size, mtime_ns=st.st_mtime_ns,
            n=int(len(offsets)), smiles_col=0, id_col=1, delimiter='\t',
            validated=True, prop_names=[],
            meta_cols=list(result['meta_cols']), has_header=has_header,
            source_glob=glob, n_files=len(paths),
            source_files=result['manifest'],
        )
        np.save(idx_npy, offsets)
        if result['fp'] is not None:
            from chemiker.representations.packed_fp import save_packed_fps
            save_packed_fps(out_smi, result['fp'], radius=fp_radius, n_bits=fp_n_bits,
                            use_features=fp_features, use_chirality=fp_chirality)
        meta_json.write_text(json.dumps(asdict(meta)))
        logger.info(f'Consolidated index: {meta.n:,} molecules from {len(paths)} '
                    f'file(s) -> {idx_npy.name}')
        return cls(out_smi, offsets, meta, None)

    # ---- load ----
    @classmethod
    def load(cls, smi_path) -> 'SmilesIndex':
        idx_npy, meta_json, props_npy = cls.paths(smi_path)
        raw = json.loads(meta_json.read_text())
        # Filter unknown json keys (correction #4) so OLD indices (missing the new
        # multi-file fields) AND indices written by NEWER code both hydrate.
        known = {f.name for f in _dc_fields(IndexMeta)}
        meta = IndexMeta(**{k: v for k, v in raw.items() if k in known})
        offsets = np.load(idx_npy, mmap_mode='r')
        props = np.load(props_npy, mmap_mode='r') if props_npy.exists() and meta.prop_names else None
        return cls(smi_path, offsets, meta, props)

    @classmethod
    def is_fresh(cls, smi_path) -> bool:
        idx_npy, meta_json, _ = cls.paths(smi_path)
        if not (idx_npy.exists() and meta_json.exists()):
            return False
        try:
            meta = json.loads(meta_json.read_text())
            st = os.stat(smi_path)
            return meta['size'] == st.st_size and meta['mtime_ns'] == st.st_mtime_ns
        except Exception:
            return False

    @classmethod
    def load_or_build(cls, smi_path, **build_kw) -> 'SmilesIndex':
        if cls.is_fresh(smi_path):
            try:
                return cls.load(smi_path)
            except Exception as e:
                logger.warning(f'Rebuilding stale/corrupt index: {e}')
        return cls.build(smi_path, **build_kw)

    # ---- properties ----
    def prop_column(self, name: str) -> Optional[np.ndarray]:
        if self.props is None or name not in self.meta.prop_names:
            return None
        return np.asarray(self.props[:, self.meta.prop_names.index(name)])

    def _parse(self, line: str) -> Tuple[str, Optional[str]]:
        parts = _split(line.strip(), self.meta.delimiter)
        smi = parts[self.meta.smiles_col] if len(parts) > self.meta.smiles_col else ''
        zid = parts[self.meta.id_col] if len(parts) > self.meta.id_col else None
        return smi, zid

    # ---- sample ----
    def sample(self, n: int, seed: int = 0,
               mask: Optional[np.ndarray] = None) -> List[Tuple[str, Optional[str]]]:
        """Uniform random sample of n (smiles, id). `mask` optionally restricts indices."""
        pool = np.nonzero(mask)[0] if mask is not None else np.arange(self.meta.n)
        if len(pool) == 0:
            return []
        rng = np.random.RandomState(seed)
        k = min(n, len(pool))
        chosen = pool[rng.choice(len(pool), size=k, replace=False)]
        chosen.sort()                          # sequential disk reads
        out = []
        with open(self.path, 'rb') as f:
            for i in chosen:
                f.seek(int(self.offsets[i]))
                line = f.readline().decode('utf-8', 'ignore')
                out.append(self._parse(line))
        return out
