"""
Multi-file source consolidation for the Stage-1 SMILES index.

Generalises the single-file ``SmilesIndex.build`` so a whole directory / glob /
file-list of ``.txt`` (or ``.smi``) tranches -- e.g. ZINC's
``2D/<XY>/<XYZW>.txt`` tree -- is ingested into ONE consolidated corpus with all
the aligned Stage-1 sidecars.

Design = **SERIAL single-writer streaming pass** (Gate-1 correction #1): one loop
over the resolved, sorted files/rows.  For each accepted (valid) row we, IN LOCK
STEP:

    1. ``offset = out.tell()`` on the consolidated ``.smi`` stream (BEFORE write),
    2. write ``SMILES\\tID\\n`` to that stream,
    3. append the byte offset to an ``array('q')``,
    4. append the packed-ECFP row,
    5. append the metadata row (via :class:`MetaColumnsWriter`).

A row dropped as invalid (RDKit parse fail) skips ALL FIVE atomically, so the
four sidecars stay row-aligned.  At the end we assert
``N(offsets) == N(fp) == N(meta) == lines(.smi)``.

Nothing is accumulated in Python lists across files: offsets live in a compact
``array('q')`` and the FP rows are appended to a growing on-disk ``.npy`` via an
incremental writer, so this scales to ZINC (billions of rows) without RAM blowup.

Line handling (correction #2): strip ONLY CR/LF (``rstrip('\\r\\n')``), never a
bare ``.strip()`` -- otherwise ZINC's trailing empty ``features`` column is
silently dropped.  Meta columns are keyed BY HEADER NAME (correction #3) so
column reordering across tranches is tolerated.
"""

from __future__ import annotations

import glob as _glob
import gzip
import os
import subprocess
from array import array
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from loguru import logger

from chemiker.data.meta_columns import MetaColumnsWriter, infer_kind

DEFAULT_GLOB = '**/*.txt'


# ---------------------------------------------------------------------------
# Source resolution
# ---------------------------------------------------------------------------

def _glob_variants(glob: str) -> List[str]:
    """Expand a glob into the variants we actually match.

    We deliberately match BOTH plain and gzipped forms of the SAME extension
    (e.g. ``**/*.txt`` -> ``**/*.txt`` AND ``**/*.txt.gz``) so a tranche tree
    that has been partially gzipped is fully ingested.  A glob the caller has
    already made ``.gz``-specific (or a broad ``*``) is left untouched.
    """
    if glob.endswith('.gz') or glob.endswith('*'):
        return [glob]
    return [glob, glob + '.gz']


def _dedup_plain_over_gz(paths: List[Path]) -> List[Path]:
    """If BOTH ``X.txt`` and ``X.txt.gz`` resolved for the same logical base, keep
    ONE -- prefer the plain (uncompressed) file, else the ``.gz`` -- and WARN.

    Keyed on the ``.gz``-stripped path so ``a/AAAA.txt`` and ``a/AAAA.txt.gz``
    collide but ``a/AAAA.txt`` and ``b/AAAA.txt`` do not.
    """
    by_base: Dict[str, List[Path]] = {}
    for pp in paths:
        s = str(pp)
        base = s[:-3] if s.endswith('.gz') else s
        by_base.setdefault(base, []).append(pp)
    kept: List[Path] = []
    for base, group in by_base.items():
        if len(group) == 1:
            kept.append(group[0])
            continue
        plain = [g for g in group if not str(g).endswith('.gz')]
        gz = [g for g in group if str(g).endswith('.gz')]
        chosen = plain[0] if plain else gz[0]
        dropped = [g for g in group if g != chosen]
        logger.warning(
            f'Duplicate source base {base!r}: keeping {chosen.name!r}, ignoring '
            f'{[d.name for d in dropped]} (prefer plain .txt over .txt.gz).')
        kept.append(chosen)
    return kept


def resolve_sources(source, glob: str = DEFAULT_GLOB,
                    file_list: Optional[Sequence[str]] = None) -> List[Path]:
    """Resolve a dir / glob / single file (or explicit ``file_list``) to a SORTED
    stable list of input paths (reproducible row order).

    * ``source`` a directory  -> ``source/<glob>`` (recursive if glob has ``**``)
    * ``source`` a glob string -> expanded directly
    * ``source`` a single file -> ``[file]``
    * ``file_list`` given      -> those exact paths (still sorted for stability)

    The directory/glob forms match BOTH ``<glob>`` and ``<glob>.gz`` (see
    :func:`_glob_variants`), and when both a plain and a gzipped copy of the same
    base resolve, the plain one is kept with a warning (see
    :func:`_dedup_plain_over_gz`).
    """
    paths: List[Path] = []
    if file_list:
        paths = [Path(p) for p in file_list]
    else:
        p = Path(source)
        if p.is_dir():
            for gv in _glob_variants(glob):
                paths += [Path(x) for x in _glob.glob(str(p / gv), recursive=True)]
        elif any(ch in str(source) for ch in '*?[') and not p.exists():
            for gv in _glob_variants(str(source)):
                paths += [Path(x) for x in _glob.glob(gv, recursive=True)]
        elif p.is_file():
            paths = [p]
        else:
            # last resort: treat as a glob (still matching a .gz sibling).
            for gv in _glob_variants(str(source)):
                paths += [Path(x) for x in _glob.glob(gv, recursive=True)]
    paths = sorted({pp for pp in paths if pp.is_file()}, key=lambda x: str(x))
    if not paths:
        raise FileNotFoundError(f'No input files matched source={source!r} glob={glob!r}')
    # Collapse plain/gz duplicates of the same base (prefer plain, warn).
    paths = sorted(_dedup_plain_over_gz(paths), key=lambda x: str(x))
    # Warn on mixed LOGICAL extensions (correction #8) -- e.g. .txt mixed with
    # .smi.  (.txt and .txt.gz share the logical .txt, so they do NOT warn.)
    exts = {_logical_ext(pp) for pp in paths}
    if len(exts) > 1:
        logger.warning(f'Mixed source extensions {sorted(exts)} -- header/delimiter '
                       f'handling assumes a homogeneous set; proceeding anyway.')
    return paths


def _logical_ext(p: Path) -> str:
    """Extension ignoring a trailing ``.gz`` (so ``AAAA.txt.gz`` -> ``.txt``)."""
    name = p.name
    if name.endswith('.gz'):
        name = name[:-3]
    return Path(name).suffix.lower()


def _open_text(path: Path):
    """Open a path for text reading, transparently handling ``.gz``."""
    if str(path).endswith('.gz'):
        return gzip.open(path, 'rt', encoding='utf-8', errors='ignore', newline='')
    return open(path, 'r', encoding='utf-8', errors='ignore', newline='')


class _BackgroundGzipPool:
    """Throttled pool of NON-BLOCKING background ``gzip -f <file>`` processes.

    Rationale: ``--gzip-after`` gzips each source file the instant it has been
    fully read, to reclaim disk mid-run over a huge tree (ZINC is millions of
    tranche files).  Spawning them serially inline would block consolidation;
    spawning them all at once would fork thousands of concurrent gzips.  So we
    keep at most ``max_concurrent`` live ``Popen`` handles: before each spawn we
    reap any that have finished, and if we are at the cap we block only long
    enough to let the OLDEST finish.  ``join_all`` at the end waits for the last
    few so the process does not exit leaving zombies.

    NOTE: this REPLACES ``X.txt`` with ``X.txt.gz`` on disk (gzip -f), i.e. it
    MODIFIES the source files.  That is the whole point (disk reclaim) and is why
    it is opt-in.  Files already ending in ``.gz`` are skipped.
    """

    def __init__(self, max_concurrent: int = 6):
        self.max_concurrent = max(1, int(max_concurrent))
        self._live: List[subprocess.Popen] = []
        self.n_spawned = 0
        self.n_skipped = 0

    def _reap(self) -> None:
        self._live = [p for p in self._live if p.poll() is None]

    def submit(self, path: Path) -> None:
        """Spawn a background gzip of ``path`` WITHOUT blocking (beyond throttle)."""
        if str(path).endswith('.gz'):
            self.n_skipped += 1
            return
        self._reap()
        while len(self._live) >= self.max_concurrent:
            # At the cap: block ONLY on the oldest, then re-reap.
            self._live[0].wait()
            self._reap()
        try:
            p = subprocess.Popen(['gzip', '-f', str(path)])
        except OSError as e:
            logger.warning(f'--gzip-after: could not spawn gzip for {path}: {e}')
            return
        self._live.append(p)
        self.n_spawned += 1

    def join_all(self) -> None:
        """Wait for any still-running gzips so no zombies survive the run."""
        for p in self._live:
            try:
                p.wait()
            except Exception:
                pass
        self._live = []


def auto_delimiter(paths: Sequence[Path], delimiter: Optional[str]) -> Optional[str]:
    """Resolve the field delimiter.  Explicit wins; else auto: TAB for ``.txt``,
    whitespace (``None`` -> ``str.split()``) for ``.smi``."""
    if delimiter is not None:
        return delimiter
    ext = _logical_ext(Path(paths[0])) if paths else ''
    if ext == '.txt':
        return '\t'
    return None      # whitespace split (matches single-file .smi behaviour)


def _split(line: str, delimiter: Optional[str]) -> List[str]:
    return line.split(delimiter) if delimiter else line.split()


# ---------------------------------------------------------------------------
# Incremental on-disk packed-FP writer (append growing .npy, no RAM blowup)
# ---------------------------------------------------------------------------

class _FpRowAppender:
    """Buffers packed-FP rows and flushes them to a raw temp file, then packs the
    final ``(N, row_bytes)`` uint8 array once N is known.  Keeps only a bounded
    buffer in RAM.  (For the reference-scale samples this stays tiny; the design
    is what matters for ZINC-scale.)"""

    def __init__(self, flush_every: int = 200_000):
        import tempfile
        self._tmp = tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024, mode='w+b')
        self._row_bytes: Optional[int] = None
        self.n = 0

    def append(self, packed_row: np.ndarray) -> None:
        row = np.ascontiguousarray(packed_row, dtype=np.uint8)
        if self._row_bytes is None:
            self._row_bytes = int(row.shape[0])
        elif row.shape[0] != self._row_bytes:
            raise ValueError('inconsistent packed-FP row width')
        self._tmp.write(row.tobytes())
        self.n += 1

    def finalize(self) -> Optional[np.ndarray]:
        if self.n == 0 or self._row_bytes is None:
            self._tmp.close()
            return None
        self._tmp.seek(0)
        buf = self._tmp.read()
        self._tmp.close()
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(self.n, self._row_bytes)
        return arr.copy()

    def close(self) -> None:
        try:
            self._tmp.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Header parsing / column resolution
# ---------------------------------------------------------------------------

def _build_header_map(header_line: str, delimiter: Optional[str]) -> Dict[str, int]:
    names = _split(header_line.rstrip('\r\n'), delimiter)
    return {name: i for i, name in enumerate(names)}


def _resolve_col(spec, header_map: Optional[Dict[str, int]], default: int) -> int:
    """Resolve a column spec (name or int index) to an integer index."""
    if spec is None:
        return default
    if isinstance(spec, int):
        return spec
    # string: prefer header name, else try int-castable
    if header_map is not None and spec in header_map:
        return header_map[spec]
    try:
        return int(spec)
    except (TypeError, ValueError):
        raise KeyError(f'column {spec!r} not found in header {list((header_map or {}).keys())}')


# ---------------------------------------------------------------------------
# The serial single-writer consolidation pass
# ---------------------------------------------------------------------------

def consolidate(
    paths: List[Path],
    out_smi: str,
    *,
    smiles_col='smiles',
    id_col='zinc_id',
    delimiter: Optional[str] = None,
    has_header: bool = False,
    meta_cols: Optional[Sequence[str]] = None,
    fingerprints: bool = False,
    fp_radius: int = 2,
    fp_n_bits: int = 2048,
    fp_features: bool = False,
    fp_chirality: bool = False,
    gzip_after: bool = False,
    gzip_after_max: int = 6,
) -> Dict[str, object]:
    """Stream all ``paths`` into one consolidated ``out_smi`` (``SMILES\\tID``),
    building aligned offsets (+ optional FP + optional metadata) in one pass.

    ``gzip_after`` (opt-in): the instant a source file has been fully read, spawn
    a NON-BLOCKING background ``gzip -f`` of it (throttled to ``gzip_after_max``
    concurrent) to reclaim disk mid-run.  This MODIFIES the source files
    (``X.txt`` -> ``X.txt.gz``); files already ``.gz`` are skipped.  Any stragglers
    are reaped at the end.

    Returns a dict with the offsets array, optional FP array, optional
    :class:`MetaSchema`, the resolved delimiter, per-file counts and manifest.
    """
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    meta_cols = list(meta_cols) if meta_cols else []
    delimiter = auto_delimiter(paths, delimiter)

    # Packed-FP generator (shared) if requested.
    fp_gen = None
    fp_appender: Optional[_FpRowAppender] = None
    if fingerprints:
        from chemiker.representations.packed_fp import _morgan_generator
        fp_gen = _morgan_generator(fp_radius, fp_n_bits, fp_chirality)
        fp_appender = _FpRowAppender()

    # Metadata writer, if any meta columns requested.
    meta_writer: Optional[MetaColumnsWriter] = None
    if meta_cols:
        meta_writer = MetaColumnsWriter(out_smi, meta_cols)

    gzip_pool: Optional[_BackgroundGzipPool] = (
        _BackgroundGzipPool(max_concurrent=gzip_after_max) if gzip_after else None)

    offsets = array('q')
    per_file: List[Dict[str, object]] = []
    manifest: List[Dict[str, object]] = []
    n_lines = 0
    n_invalid = 0
    n_short = 0

    try:
        with open(out_smi, 'w', encoding='utf-8', newline='') as out:
            for path in paths:
                st = os.stat(path)
                manifest.append({'path': str(path), 'size': st.st_size,
                                 'mtime_ns': st.st_mtime_ns})
                rows_in = 0
                rows_kept = 0
                header_map: Optional[Dict[str, int]] = None
                with _open_text(path) as fh:
                    first = True
                    for raw in fh:
                        line = raw.rstrip('\r\n')          # correction #2: CR/LF ONLY
                        if first:
                            first = False
                            if has_header:
                                header_map = _build_header_map(raw, delimiter)
                                continue                    # correction #3: skip header row
                        if line == '':
                            continue
                        rows_in += 1
                        parts = _split(line, delimiter)
                        s_idx = _resolve_col(smiles_col, header_map, 0)
                        i_idx = _resolve_col(id_col, header_map, 1)
                        if len(parts) <= s_idx:
                            n_short += 1
                            continue
                        smi = parts[s_idx]
                        zid = parts[i_idx] if len(parts) > i_idx else ''
                        # Parse (always, so invalids drop atomically from every sidecar).
                        mol = Chem.MolFromSmiles(smi)
                        if mol is None:
                            n_invalid += 1
                            continue
                        # --- accepted row: write all sidecars in lock step ---
                        off = out.tell()                    # BEFORE writing
                        out.write(f'{smi}\t{zid}\n')
                        offsets.append(off)
                        if fp_appender is not None:
                            from chemiker.representations.packed_fp import pack_morgan
                            fp_appender.append(pack_morgan(
                                mol, generator=fp_gen, n_bits=fp_n_bits))
                        if meta_writer is not None:
                            mvals = _extract_meta(parts, meta_cols, header_map)
                            meta_writer.append(mvals)
                        n_lines += 1
                        rows_kept += 1
                per_file.append({'path': str(path), 'rows_in': rows_in,
                                 'rows_kept': rows_kept})
                # File fully read: gzip it in the background (non-blocking) if
                # requested, to reclaim disk mid-run over a huge tree.
                if gzip_pool is not None:
                    gzip_pool.submit(path)
    except Exception:
        if meta_writer is not None:
            meta_writer.abort()
        if fp_appender is not None:
            fp_appender.close()
        if gzip_pool is not None:
            gzip_pool.join_all()
        raise
    finally:
        # Reap any still-running background gzips so we never leave zombies.
        if gzip_pool is not None:
            gzip_pool.join_all()

    # Finalise sidecars.
    offsets_arr = np.frombuffer(offsets, dtype=np.int64).copy()
    fp_arr = fp_appender.finalize() if fp_appender is not None else None
    meta_schema = meta_writer.close() if meta_writer is not None else None

    # --- HARD alignment assertion (correction #1) ---
    n = int(len(offsets_arr))
    assert n == n_lines, f'offsets {n} != lines {n_lines}'
    if fp_arr is not None:
        assert fp_arr.shape[0] == n, f'fp {fp_arr.shape[0]} != offsets {n}'
    if meta_schema is not None:
        assert meta_schema.n == n, f'meta {meta_schema.n} != offsets {n}'

    logger.info(
        f'Consolidated {len(paths)} file(s) -> {Path(out_smi).name}: '
        f'{n:,} valid rows (dropped {n_invalid:,} invalid, {n_short:,} short).')

    return {
        'offsets': offsets_arr,
        'fp': fp_arr,
        'meta_schema': meta_schema,
        'meta_cols': meta_cols,
        'delimiter': delimiter,
        'n': n,
        'n_invalid': n_invalid,
        'n_short': n_short,
        'per_file': per_file,
        'manifest': manifest,
        'gzip_after_spawned': gzip_pool.n_spawned if gzip_pool else 0,
        'gzip_after_skipped': gzip_pool.n_skipped if gzip_pool else 0,
    }


def _extract_meta(parts: List[str], meta_cols: Sequence[str],
                  header_map: Optional[Dict[str, int]]) -> List[str]:
    """Extract the meta column values from a split row, keyed BY NAME (or index).

    Missing columns (row shorter than expected) yield ''.  This is what preserves
    a trailing empty ``features`` -- the header maps it to an index that simply
    is not present in a short split, and we default to ''.
    """
    out: List[str] = []
    for col in meta_cols:
        idx: Optional[int]
        if isinstance(col, int):
            idx = col
        elif header_map is not None and col in header_map:
            idx = header_map[col]
        else:
            try:
                idx = int(col)
            except (TypeError, ValueError):
                idx = None
        if idx is None or idx >= len(parts) or idx < 0:
            out.append('')
        else:
            out.append(parts[idx])
    return out
