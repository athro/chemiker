#!/usr/bin/env python3
"""
Build a persistent corpus :class:`SeenSet` from a flat ``.smi`` file.

Streams the corpus once (one line at a time -- never loads the whole file) and
records each compound's identity key (default InChIKey, after the project
standardiser) into a Bloom-backed ``SeenSet``, then persists it to a ``.seen.pkl``.
The resulting set lets novelty of generated molecules be computed against the
WHOLE source corpus across runs (Phase-1 wired ``novelty_score`` /
``evaluate_generation`` to accept a ``SeenSet``).

This is the CODE; running it on the full ~10^8-mol PubChem dump is scheduled
separately (it is a multi-hour RDKit pass). Progress is logged every ~1M lines
so a long run is observable / resumable-friendly.

Examples:
    # tiny test corpus
    python scripts/build_corpus_seen_set.py --file data/tiny.smi --out tiny.seen.pkl

    # full PubChem (give --expected-n so the Bloom filter is sized correctly)
    python scripts/build_corpus_seen_set.py \
        --file data/downloads/pubchem/pubchem_2026-05-18.smi \
        --out checkpoints/pubchem_corpus.seen.pkl --expected-n 120000000
"""

import argparse
import time
from pathlib import Path

from loguru import logger

from chemiker.provenance import SeenSet


LOG_EVERY = 1_000_000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--file', required=True, help='Path to the .smi corpus')
    p.add_argument('--out', required=True, help='Output .seen.pkl path')
    p.add_argument('--smiles-col', type=int, default=0)
    p.add_argument('--delimiter', default=None,
                   help='Column separator (default: any whitespace)')
    p.add_argument('--key', default='inchikey', choices=['inchikey', 'canonical_smiles'])
    p.add_argument('--backend', default='bloom', choices=['bloom', 'exact'],
                   help='Membership backend (default bloom for corpus scale)')
    p.add_argument('--limit', type=int, default=None,
                   help='Stop after this many lines (testing / partial builds)')
    p.add_argument('--expected-n', type=int, default=None,
                   help='Expected molecule count (sizes the Bloom filter). '
                        'Defaults to --limit, else a 10M placeholder; pass the real '
                        'count for full-corpus runs.')
    p.add_argument('--save-every', type=int, default=0,
                   help='Periodically persist after this many lines (0 = only at end)')
    return p.parse_args()


def _iter_smiles(path, smiles_col, delimiter, limit):
    """Yield SMILES strings from a .smi file, one line at a time."""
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


def main():
    args = parse_args()
    expected_n = args.expected_n or args.limit or 10_000_000

    logger.info('Building corpus SeenSet')
    logger.info(f'  file={args.file} key={args.key} backend={args.backend} '
                f'expected_n={expected_n:,}')

    seen = SeenSet(backend=args.backend, key=args.key, expected_n=expected_n)

    out = Path(args.out)
    t0 = time.time()
    n_lines = 0
    for smi in _iter_smiles(args.file, args.smiles_col, args.delimiter, args.limit):
        seen.add(smi)
        n_lines += 1
        if n_lines % LOG_EVERY == 0:
            dt = time.time() - t0
            rate = n_lines / dt if dt else 0
            logger.info(f'  {n_lines:,} lines | added={len(seen):,} '
                        f'skipped={seen.n_skipped:,} | {rate:,.0f} lines/s')
        if args.save_every and n_lines % args.save_every == 0:
            seen.save(out)
            logger.info(f'  checkpoint -> {out} ({n_lines:,} lines)')

    seen.save(out)
    dt = time.time() - t0
    logger.info(f'Done: {n_lines:,} lines | unique/added={len(seen):,} | '
                f'skipped={seen.n_skipped:,} | {dt:.1f}s -> {out}')


if __name__ == '__main__':
    main()
