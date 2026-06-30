#!/usr/bin/env python3
"""
Build a persistent corpus :class:`SeenSet` from a corpus of molecules.

The corpus may be a single flat ``.smi`` file, a single ``.sdf``/``.sdf.gz``
file, OR a whole directory / glob of such files (e.g. titan's ~30 ``.sdf.gz``
shards). Every file is streamed once via :func:`get_loader_for_file` (one
molecule at a time -- never loads a whole file) and each compound's identity
key (default InChIKey, after the project standardiser) is recorded into a
Bloom-backed ``SeenSet``. All inputs accumulate into ONE set, which is then
persisted to a ``.seen.pkl``.

The resulting set lets novelty of generated molecules be computed against the
WHOLE source corpus across runs (Phase-1 wired ``novelty_score`` /
``evaluate_generation`` to accept a ``SeenSet``).

This is the CODE; running it on the full ~10^8-mol PubChem dump is scheduled
separately (it is a multi-hour RDKit pass). Progress is logged every ~1M
molecules with running totals so a long run is observable / resumable-friendly.

Examples:
    # tiny test corpus (single flat .smi -- unchanged usage)
    python scripts/build_corpus_seen_set.py --file data/tiny.smi --out tiny.seen.pkl

    # a directory of .sdf.gz shards (titan's real corpus)
    python scripts/build_corpus_seen_set.py \
        --file data/downloads/chembl --glob '*.sdf.gz' \
        --out checkpoints/corpus.seen.pkl --expected-n 30000000

    # an explicit glob
    python scripts/build_corpus_seen_set.py \
        --file 'data/downloads/chembl/*.sdf.gz' \
        --out checkpoints/corpus.seen.pkl --expected-n 30000000

    # full PubChem .smi (give --expected-n so the Bloom filter is sized right)
    python scripts/build_corpus_seen_set.py \
        --file data/downloads/pubchem/pubchem_2026-05-18.smi \
        --out checkpoints/pubchem_corpus.seen.pkl --expected-n 120000000
"""

import argparse
import glob as _glob
import time
from pathlib import Path

from loguru import logger

from chemiker.data.loaders import get_loader_for_file
from chemiker.provenance import SeenSet


LOG_EVERY = 1_000_000

# Extensions whose loader (SmilesFileLoader) understands smiles_col / delimiter.
_SMI_SUFFIXES = ('.smi', '.smiles', '.txt')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--file',
                   help='Corpus input: a FILE, a DIRECTORY (scanned with '
                        '--glob), or a glob pattern. (Omit when using '
                        '--file-list or --merge.)')
    p.add_argument('--file-list',
                   help='Path to a text file of input paths (one per line; '
                        'blank lines and #-comments ignored). Lets a worker '
                        'process an arbitrary SUBSET of the corpus. Mutually '
                        'exclusive with --file.')
    p.add_argument('--glob', default='*.sdf.gz',
                   help='Glob applied when --file is a directory (default: '
                        '*.sdf.gz)')
    p.add_argument('--merge', action='store_true',
                   help='MERGE MODE: instead of building, load the shard '
                        '.seen.pkl paths given as positional arguments and '
                        'OR/union-merge them into --out. All shards must share '
                        '(backend, key, std_kwargs) and, for bloom, (m, k).')
    p.add_argument('shards', nargs='*',
                   help='In --merge mode, the shard .seen.pkl paths to merge.')
    p.add_argument('--out', required=True, help='Output .seen.pkl path')
    p.add_argument('--smiles-col', type=int, default=0,
                   help='SMILES column index for .smi inputs')
    p.add_argument('--delimiter', default=None,
                   help='Column separator for .smi inputs (default: whitespace)')
    p.add_argument('--key', default='inchikey', choices=['inchikey', 'canonical_smiles'])
    p.add_argument('--backend', default='bloom', choices=['bloom', 'exact'],
                   help='Membership backend (default bloom for corpus scale)')
    p.add_argument('--limit', type=int, default=None,
                   help='Global cap on molecules read across ALL files '
                        '(testing / partial builds)')
    p.add_argument('--expected-n', type=int, default=None,
                   help='Expected molecule count (sizes the Bloom filter). '
                        'Defaults to --limit, else a 10M placeholder; pass the real '
                        'count for full-corpus runs.')
    p.add_argument('--save-every', type=int, default=0,
                   help='Periodically persist after this many molecules '
                        '(0 = only at end)')
    return p.parse_args()


def _resolve_files(path: str, glob_pat: str):
    """Resolve --file (a file, directory, or glob) to a SORTED list of files."""
    p = Path(path)
    if p.is_dir():
        files = sorted(str(f) for f in p.glob(glob_pat) if f.is_file())
    elif p.is_file():
        files = [str(p)]
    else:
        # Treat as a glob pattern (also covers a non-existent literal path,
        # which yields an empty list -> clear error below).
        files = sorted(f for f in _glob.glob(path) if Path(f).is_file())
    return files


def _read_file_list(path):
    """Read input file paths from a text file (one per line).

    Blank lines and lines whose first non-space char is ``#`` are ignored.
    Returns the paths in the order given (de-duplicated, order-preserving).
    """
    seen = set()
    files = []
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line not in seen:
                seen.add(line)
                files.append(line)
    return files


def _do_merge(shard_paths, out):
    """Load and merge shard ``.seen.pkl`` files into one SeenSet saved to ``out``.

    Verifies every shard agrees on (backend, key, std_kwargs) and -- for the
    bloom backend -- on the filter parameters (m, k); :meth:`SeenSet.merge_from`
    raises a clear error otherwise.
    """
    if not shard_paths:
        raise SystemExit('--merge requires one or more shard .seen.pkl paths.')

    logger.info(f'Merging {len(shard_paths)} shard(s) -> {out}')
    merged = None
    for i, sp in enumerate(shard_paths):
        if not Path(sp).is_file():
            raise SystemExit(f'Shard not found: {sp}')
        shard = SeenSet.load(sp)
        if merged is None:
            merged = shard
            bloom = merged.meta.get('bloom')
            logger.info(f'  base shard {i}: {sp} | backend={merged.backend} '
                        f'key={merged.key} len={len(merged):,}'
                        + (f' m={bloom["m"]} k={bloom["k"]}' if bloom else ''))
        else:
            merged.merge_from(shard)
            logger.info(f'  merged shard {i}: {sp} | cumulative len={len(merged):,}')

    out = Path(out)
    merged.save(out)
    logger.info(f'Done merging {len(shard_paths)} shard(s) | '
                f'len={len(merged):,} skipped={merged.n_skipped:,} -> {out}')
    return merged


def _iter_smiles(path, smiles_col, delimiter, limit):
    """Yield SMILES strings from a flat ``.smi`` file, one line at a time.

    Retained for backward compatibility (callers/tests use this directly).
    """
    n = 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(delimiter) if delimiter else line.split()
            if len(parts) <= smiles_col:
                continue
            yield parts[smiles_col]
            n += 1
            if limit is not None and n >= limit:
                break


def _iter_file_smiles(path, smiles_col, delimiter, remaining):
    """Yield up to ``remaining`` SMILES from one file via ``get_loader_for_file``.

    The loader is configured to do NO standardisation / validation / property
    work -- it just hands back raw SMILES, since the ``SeenSet`` re-parses and
    standardises each one itself for keying. ``smiles_col`` / ``delimiter`` are
    only meaningful for flat SMILES inputs (the SDF loader ignores them).
    """
    name = str(path).lower()
    kwargs = dict(standardize=False, validate=False, calculate_properties=False)
    if name.endswith(_SMI_SUFFIXES):
        kwargs.update(smiles_col=smiles_col, delimiter=delimiter)

    loader = get_loader_for_file(path, **kwargs)
    n = 0
    for mol in loader.load():
        smi = getattr(mol, 'smiles', None)
        if not smi:
            continue
        yield smi
        n += 1
        if remaining is not None and n >= remaining:
            break


def main():
    args = parse_args()

    # ---- merge mode (load shard pkls, OR/union-merge, save) ---------------
    if args.merge:
        if args.file or args.file_list:
            raise SystemExit('--merge cannot be combined with --file / --file-list.')
        _do_merge(args.shards, args.out)
        return

    if args.shards:
        raise SystemExit(
            'Positional shard paths are only valid with --merge: '
            f'got {args.shards!r}.'
        )

    # ---- build mode ------------------------------------------------------
    expected_n = args.expected_n or args.limit or 10_000_000

    if args.file and args.file_list:
        raise SystemExit('--file and --file-list are mutually exclusive.')
    if args.file_list:
        files = _read_file_list(args.file_list)
        if not files:
            raise SystemExit(
                f'No input files read from --file-list={args.file_list!r} '
                '(empty after dropping blanks/comments).'
            )
    elif args.file:
        files = _resolve_files(args.file, args.glob)
    else:
        raise SystemExit('One of --file, --file-list or --merge is required.')

    if not files:
        raise SystemExit(
            f'No input files resolved from --file={args.file!r} '
            f'(glob={args.glob!r}). Pass a file, a directory containing '
            f'matching files, or a glob pattern.'
        )

    logger.info('Building corpus SeenSet')
    logger.info(f'  inputs={len(files)} file(s) key={args.key} '
                f'backend={args.backend} expected_n={expected_n:,}')
    for f in files:
        logger.info(f'    - {f}')

    seen = SeenSet(backend=args.backend, key=args.key, expected_n=expected_n)

    out = Path(args.out)
    t0 = time.time()
    n_total = 0          # molecules read across all files
    files_done = 0
    next_log = LOG_EVERY
    next_save = args.save_every if args.save_every else None

    for path in files:
        remaining = None if args.limit is None else max(0, args.limit - n_total)
        if remaining == 0:
            break
        for smi in _iter_file_smiles(path, args.smiles_col, args.delimiter, remaining):
            seen.add(smi)
            n_total += 1
            if n_total >= next_log:
                next_log += LOG_EVERY
                dt = time.time() - t0
                rate = n_total / dt if dt else 0
                logger.info(f'  {n_total:,} mols | added={len(seen):,} '
                            f'skipped={seen.n_skipped:,} | files_done={files_done} '
                            f'| {rate:,.0f} mols/s')
            if next_save is not None and n_total >= next_save:
                next_save += args.save_every
                seen.save(out)
                logger.info(f'  checkpoint -> {out} ({n_total:,} mols)')
        files_done += 1

    seen.save(out)
    dt = time.time() - t0
    logger.info(f'Done: {n_total:,} mols across {files_done}/{len(files)} file(s) '
                f'| unique/added={len(seen):,} | skipped={seen.n_skipped:,} '
                f'| {dt:.1f}s -> {out}')


if __name__ == '__main__':
    main()
