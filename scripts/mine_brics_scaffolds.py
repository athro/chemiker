#!/usr/bin/env python3
"""
Mine a FROZEN BRICS target-fragment set T from a molecule set (Stage-3 scaffold steering).

Reuses the anti-gaming BRICS engine (chemiker.rag.scaffolds.BricsScaffoldSet, validated
2026-06-29): fragments keep their numbered BRICS dummy labels, so a fragment only scores when
it appears with its BRICS bond context INSIDE a larger molecule, never as a standalone capped
molecule (single-fragment gaming = 0). Deterministic ranking (by descending count then SMILES)
+ top-k, so the output is reproducible and SHA-pinnable.

The mined T is written one BRICS fragment (with dummy labels) per line; the launcher supplies it
via --scaffolds and the reward builds a BricsScaffoldSet.from_scaffolds(T). Mine ONLY from the
Stage-3 TRAINING reference (never the held-out eval set) to keep the held-out disjoint.

Usage:
  python scripts/mine_brics_scaffolds.py --ref data/RAG/uv/uv_high.smi \
      --out data/RAG/uv/uv_brics_scaffolds.smi
"""

import argparse
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger

from chemiker.rag.scaffolds import BricsScaffoldSet

RDLogger.DisableLog('rdApp.*')

# ---- FROZEN mining parameters (reproducible; recorded in the header) ----
TOP_K = 50
MIN_COUNT = 2
MIN_FRAG_ATOMS = 4


def _read_smiles(path: Path):
    out = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith('#'):
            out.append(ln.split('\t')[0].split()[0])
    return out


def mine(ref: Path, out: Path) -> int:
    mols = [Chem.MolFromSmiles(s) for s in _read_smiles(ref)]
    mols = [m for m in mols if m is not None]
    bss = BricsScaffoldSet(mols=mols, mode='overlap', top_k=TOP_K,
                           min_count=MIN_COUNT, min_frag_atoms=MIN_FRAG_ATOMS)
    header = (f'# FROZEN BRICS target fragments T mined from {ref} ({len(mols)} mols)\n'
              f'# params: top_k={TOP_K} min_count={MIN_COUNT} min_frag_atoms={MIN_FRAG_ATOMS} '
              f'mode=overlap (anti-gaming: numbered BRICS dummy labels kept)\n')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + '\n'.join(bss.fragments) + '\n')
    return len(bss.fragments)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref', required=True, help='TRAINING reference .smi to mine from (never the held-out set)')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    n = mine(Path(args.ref), Path(args.out))
    print(f'mined {n} BRICS fragments -> {args.out}')


if __name__ == '__main__':
    main()
