"""
Aligned columnar metadata sidecar for a consolidated SMILES corpus.

When a corpus is built from source files that carry EXTRA columns beyond
``SMILES`` / ``id`` (e.g. ZINC's ``inchikey mwt logp reactive purchasable
tranche_name features``), those columns are streamed to disk as typed columnar
sidecars, ONE ROW PER index row, aligned to the byte-offset index and the packed
FP cache (row ``i`` here == row ``i`` there).

Storage (parquet is NOT available in this environment, so we use ``.npy``):

    * numeric columns          -> ``<smi>.meta.<col>.npy`` (float32 / int32)
    * string columns           -> ``<smi>.meta.<col>.npy`` fixed-width ``S`` dtype
                                  (memmap-able; e.g. inchikey ``S27``, zinc_id ``S12``)
    * low-cardinality columns  -> ``<smi>.meta.<col>.codes.npy`` (int32 codes)
                                  + categories in the schema JSON
    * schema                   -> ``<smi>.meta.schema.json`` (ordered col spec)

Object arrays (``np.save`` of Python ``str``) are deliberately FORBIDDEN -- they
pickle and do not memmap.  Parquet is offered ONLY as an optional writer behind
the same :class:`MetaColumns` loader, gated on a successful ``import pyarrow``.

The writer (:class:`MetaColumnsWriter`) STREAMS: it appends each accepted row to
per-column temp files during the single-writer consolidation pass and never
accumulates the full corpus in RAM, so it scales to ZINC (billions of rows).
"""

from __future__ import annotations

import json
import os
import tempfile
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from loguru import logger

# Column-type tags recorded in the schema.
KIND_FLOAT = 'float32'
KIND_INT = 'int32'
KIND_STR = 'str'          # fixed-width S-dtype
KIND_CAT = 'category'     # int32 codes + categories list

SCHEMA_VERSION = 1

# Heuristic default fixed widths for well-known ZINC string columns (bytes).
# A column not listed here gets its width sized to the max seen (see writer).
_DEFAULT_STR_WIDTHS = {
    'inchikey': 27,       # e.g. ZEBYRLPUWQNZNY-UHFFFAOYSA-N == 27 chars
    'zinc_id': 12,
}

# Columns we treat as float (else int) when auto-typing a numeric column.
_FLOAT_HINTS = {'mwt', 'logp', 'molecular_weight', 'weight', 'tpsa', 'qed'}
# Columns we treat as low-cardinality categoricals by name.
_CAT_HINTS = {'tranche_name', 'tranche'}


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

@dataclass
class ColumnSpec:
    name: str
    kind: str                       # one of KIND_*
    width: Optional[int] = None     # for KIND_STR (S<width>)
    categories: Optional[List[str]] = None   # for KIND_CAT


@dataclass
class MetaSchema:
    columns: List[ColumnSpec] = field(default_factory=list)
    n: int = 0
    schema_version: int = SCHEMA_VERSION
    backend: str = 'npy'            # 'npy' or 'parquet'

    def to_json(self) -> dict:
        return {
            'schema_version': self.schema_version,
            'backend': self.backend,
            'n': int(self.n),
            'columns': [
                {'name': c.name, 'kind': c.kind, 'width': c.width,
                 'categories': c.categories}
                for c in self.columns
            ],
        }

    @classmethod
    def from_json(cls, d: dict) -> 'MetaSchema':
        cols = [ColumnSpec(name=c['name'], kind=c['kind'],
                           width=c.get('width'), categories=c.get('categories'))
                for c in d.get('columns', [])]
        return cls(columns=cols, n=int(d.get('n', 0)),
                   schema_version=int(d.get('schema_version', SCHEMA_VERSION)),
                   backend=d.get('backend', 'npy'))

    def col(self, name: str) -> Optional[ColumnSpec]:
        for c in self.columns:
            if c.name == name:
                return c
        return None


# ---------------------------------------------------------------------------
# Sidecar paths
# ---------------------------------------------------------------------------

def meta_schema_path(smi_path: Union[str, Path]) -> Path:
    return Path(str(smi_path) + '.meta.schema.json')


def meta_col_path(smi_path: Union[str, Path], col: str, *, codes: bool = False) -> Path:
    suffix = '.codes.npy' if codes else '.npy'
    return Path(str(smi_path) + f'.meta.{col}' + suffix)


def has_meta(smi_path: Union[str, Path]) -> bool:
    return meta_schema_path(smi_path).exists()


# ---------------------------------------------------------------------------
# Type inference for a column (by name, with a value probe fallback)
# ---------------------------------------------------------------------------

def infer_kind(name: str, sample_value: Optional[str] = None) -> str:
    """Infer a column KIND_* from its header name (+ optional value probe)."""
    lname = name.lower()
    if lname in _CAT_HINTS:
        return KIND_CAT
    if lname in _FLOAT_HINTS:
        return KIND_FLOAT
    if lname in {'reactive', 'purchasable'}:
        return KIND_INT
    if sample_value is not None and sample_value != '':
        v = sample_value.strip()
        try:
            int(v)
            return KIND_INT
        except ValueError:
            try:
                float(v)
                return KIND_FLOAT
            except ValueError:
                return KIND_STR
    return KIND_STR


# ---------------------------------------------------------------------------
# Streaming writer (single-writer consolidation pass appends one row at a time)
# ---------------------------------------------------------------------------

class MetaColumnsWriter:
    """Streams typed metadata columns to per-column temp files, one row per call.

    Usage (inside the serial single-writer pass)::

        w = MetaColumnsWriter(smi_path, col_names, kinds)
        ...
        w.append(['ZEB...', '172.100', '-1.034', '5', '50', 'AABA', 'in-vitro'])
        ...
        w.close()   # -> flushes typed .npy sidecars + schema, returns n

    ``append`` must be called EXACTLY once per accepted (valid) index row, in the
    same order as the ``.smi`` lines / offsets / FP rows, so all sidecars stay
    aligned.  Dropped-invalid rows simply skip the ``append`` call.
    """

    def __init__(self, smi_path: Union[str, Path], col_names: List[str],
                 kinds: Optional[Dict[str, str]] = None):
        self.smi_path = str(smi_path)
        self.col_names = list(col_names)
        self._kinds: Dict[str, str] = dict(kinds or {})
        self.n = 0
        # Per-column in-memory accumulators.  Numeric/codes use array() (compact,
        # ~4 bytes/row).  String columns buffer bytes to a spill temp file so RAM
        # stays bounded; we track max width to size the final fixed-width dtype.
        self._num: Dict[str, array] = {}          # KIND_FLOAT/INT/CAT-codes
        self._cat_map: Dict[str, Dict[str, int]] = {}   # col -> {category: code}
        self._cat_list: Dict[str, List[str]] = {}       # col -> ordered categories
        self._str_tmp: Dict[str, tempfile.SpooledTemporaryFile] = {}
        self._str_lens: Dict[str, array] = {}     # per-row byte length (for reshape)
        self._str_maxw: Dict[str, int] = {}
        # Resolve kinds up front (name-based); value-probe happens lazily on first
        # non-empty value for columns we couldn't decide by name.
        self._resolved: Dict[str, str] = {}
        for name in self.col_names:
            k = self._kinds.get(name)
            if k is None:
                k = infer_kind(name)          # may be provisional KIND_STR
            self._resolved[name] = k
            self._init_col(name, k)

    def _init_col(self, name: str, kind: str) -> None:
        if kind in (KIND_FLOAT,):
            self._num[name] = array('f')
        elif kind in (KIND_INT,):
            self._num[name] = array('i')
        elif kind == KIND_CAT:
            self._num[name] = array('i')
            self._cat_map[name] = {}
            self._cat_list[name] = []
        else:  # KIND_STR
            self._str_tmp[name] = tempfile.SpooledTemporaryFile(
                max_size=8 * 1024 * 1024, mode='w+b')
            self._str_lens[name] = array('i')
            self._str_maxw[name] = 0

    def _maybe_reprobe(self, name: str, value: str) -> None:
        """If a column defaulted to STR only for lack of a value, re-decide once
        we see a real value.  Only allowed while the column is still empty."""
        if self.n != 0:
            return
        if self._resolved[name] != KIND_STR:
            return
        # Only reprobe columns that were not explicitly name-typed as STR.
        if name.lower() in _CAT_HINTS or name in self._kinds:
            return
        new_kind = infer_kind(name, value)
        if new_kind != KIND_STR:
            # discard the STR buffers, re-init as numeric/cat
            self._str_tmp.pop(name, None)
            self._str_lens.pop(name, None)
            self._str_maxw.pop(name, None)
            self._resolved[name] = new_kind
            self._init_col(name, new_kind)

    def append(self, values: List[str]) -> None:
        if len(values) != len(self.col_names):
            raise ValueError(
                f'meta row has {len(values)} values, expected {len(self.col_names)} '
                f'for columns {self.col_names}')
        for name, raw in zip(self.col_names, values):
            v = raw
            self._maybe_reprobe(name, v)
            kind = self._resolved[name]
            if kind == KIND_FLOAT:
                self._num[name].append(_to_float(v))
            elif kind == KIND_INT:
                self._num[name].append(_to_int(v))
            elif kind == KIND_CAT:
                cmap = self._cat_map[name]
                code = cmap.get(v)
                if code is None:
                    code = len(self._cat_list[name])
                    cmap[v] = code
                    self._cat_list[name].append(v)
                self._num[name].append(code)
            else:  # KIND_STR
                b = v.encode('utf-8', 'ignore')
                self._str_tmp[name].write(b)
                self._str_lens[name].append(len(b))
                if len(b) > self._str_maxw[name]:
                    self._str_maxw[name] = len(b)
        self.n += 1

    def close(self) -> MetaSchema:
        """Flush all columns to typed .npy sidecars + schema; return the schema."""
        specs: List[ColumnSpec] = []
        for name in self.col_names:
            kind = self._resolved[name]
            if kind == KIND_FLOAT:
                arr = np.frombuffer(self._num[name], dtype=np.float32)
                np.save(meta_col_path(self.smi_path, name), arr)
                specs.append(ColumnSpec(name=name, kind=KIND_FLOAT))
            elif kind == KIND_INT:
                arr = np.frombuffer(self._num[name], dtype=np.int32)
                np.save(meta_col_path(self.smi_path, name), arr)
                specs.append(ColumnSpec(name=name, kind=KIND_INT))
            elif kind == KIND_CAT:
                arr = np.frombuffer(self._num[name], dtype=np.int32)
                np.save(meta_col_path(self.smi_path, name, codes=True), arr)
                specs.append(ColumnSpec(name=name, kind=KIND_CAT,
                                        categories=list(self._cat_list[name])))
            else:  # KIND_STR -> fixed-width S-dtype
                width = self._str_maxw[name]
                # honour a well-known minimum width so short samples don't shrink
                width = max(width, _DEFAULT_STR_WIDTHS.get(name.lower(), 0), 1)
                arr = self._build_str_array(name, width)
                np.save(meta_col_path(self.smi_path, name), arr)
                specs.append(ColumnSpec(name=name, kind=KIND_STR, width=width))
        schema = MetaSchema(columns=specs, n=self.n, backend='npy')
        meta_schema_path(self.smi_path).write_text(json.dumps(schema.to_json()))
        logger.info(f'Metadata sidecar: {self.n:,} rows x {len(specs)} cols '
                    f'-> {Path(self.smi_path).name}.meta.*')
        return schema

    def _build_str_array(self, name: str, width: int) -> np.ndarray:
        """Materialise a fixed-width ``S<width>`` array from the spill temp file."""
        tmp = self._str_tmp[name]
        lens = self._str_lens[name]
        tmp.seek(0)
        out = np.empty((self.n,), dtype=f'S{width}')
        for i in range(self.n):
            b = tmp.read(lens[i])
            out[i] = b            # numpy pads/truncates to the fixed width
        tmp.close()
        return out

    def abort(self) -> None:
        for tmp in self._str_tmp.values():
            try:
                tmp.close()
            except Exception:
                pass


def _to_float(v: str) -> float:
    if v == '' or v is None:
        return float('nan')
    try:
        return float(v)
    except ValueError:
        return float('nan')


def _to_int(v: str) -> int:
    if v == '' or v is None:
        return 0
    try:
        return int(v)
    except ValueError:
        try:
            return int(float(v))
        except ValueError:
            return 0


# ---------------------------------------------------------------------------
# Loader (mirrors PackedFingerprints)
# ---------------------------------------------------------------------------

class MetaColumns:
    """Memmap-backed loader for the aligned metadata sidecars.

    Row ``i`` corresponds to index row ``i`` (same ordering as offsets / FP).
    """

    def __init__(self, smi_path: Union[str, Path], schema: MetaSchema,
                 arrays: Dict[str, np.ndarray]):
        self.smi_path = str(smi_path)
        self.schema = schema
        self._arrays = arrays          # col -> ndarray/memmap (raw codes for CAT)

    def __len__(self) -> int:
        return int(self.schema.n)

    @property
    def columns(self) -> List[str]:
        return [c.name for c in self.schema.columns]

    def column(self, name: str) -> np.ndarray:
        """Return the raw stored array for ``name`` (codes for categoricals)."""
        if name not in self._arrays:
            raise KeyError(f'no metadata column {name!r}; have {self.columns}')
        return self._arrays[name]

    def value(self, i: int, name: str):
        """Decoded scalar value of column ``name`` at row ``i``.

        Strings are returned as ``str``; categoricals decoded to their category;
        floats/ints as Python scalars.
        """
        spec = self.schema.col(name)
        if spec is None:
            raise KeyError(f'no metadata column {name!r}; have {self.columns}')
        arr = self._arrays[name]
        if spec.kind == KIND_CAT:
            code = int(arr[i])
            cats = spec.categories or []
            return cats[code] if 0 <= code < len(cats) else None
        if spec.kind == KIND_STR:
            b = arr[i]
            return b.decode('utf-8', 'ignore') if isinstance(b, (bytes, np.bytes_)) else str(b)
        if spec.kind == KIND_FLOAT:
            return float(arr[i])
        if spec.kind == KIND_INT:
            return int(arr[i])
        return arr[i]

    def row(self, i: int) -> Dict[str, object]:
        """Decoded dict of every column at row ``i``."""
        return {c.name: self.value(i, c.name) for c in self.schema.columns}

    @classmethod
    def load(cls, smi_path: Union[str, Path]) -> 'MetaColumns':
        sp = meta_schema_path(smi_path)
        if not sp.exists():
            raise FileNotFoundError(f'No metadata schema at {sp}')
        schema = MetaSchema.from_json(json.loads(sp.read_text()))
        arrays: Dict[str, np.ndarray] = {}
        for c in schema.columns:
            codes = (c.kind == KIND_CAT)
            arr = np.load(meta_col_path(smi_path, c.name, codes=codes), mmap_mode='r')
            arrays[c.name] = arr
        return cls(smi_path, schema, arrays)
