#!/usr/bin/env python3
"""
Build BEE-SAFE / BEE-TOXIC reference sets from ApisTox, for use as Stage-3 RAG /
scaffold reference stores — an ECOTOXICITY example on agrochemicals (pesticides,
insecticides, herbicides, fungicides), i.e. general non-drug chemistry.

ApisTox (Adamczyk, Poziemski & Siedlecki, Sci. Data 2024): 1,035 agrochemicals with a
binary honey-bee (Apis mellifera) toxicity label (739 non-toxic / 296 toxic). Openly
downloadable (CC-BY-NC-4.0) from GitHub / Zenodo:

    mkdir -p data/RAG/apistox
    curl -sL -A chemiker/1.0 \
      "https://raw.githubusercontent.com/j-adamczyk/ApisTox_dataset/master/outputs/dataset_final.csv" \
      -o data/RAG/apistox/apistox.csv

Ecotox-aware framing: home toward BEE-SAFE agrochemistry. So:
  HIGH = bee-safe  (label == 0)   -> the reference to home onto
  LOW  = bee-toxic (label == 1)   -> contrast set (e.g. scaffolds to avoid)

Use --insecticides-only to restrict to insecticides (the "anti-insect" subset).
SMILES are RDKit-validated, canonicalized, de-duplicated. Output: SMILES<TAB>InChIKey.
"""

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv', default='data/RAG/apistox/apistox.csv')
    p.add_argument('--outdir', default='data/RAG/apistox')
    p.add_argument('--smiles-col', default='SMILES')
    p.add_argument('--label-col', default='label', help='1 = toxic to bees, 0 = non-toxic')
    p.add_argument('--insecticides-only', action='store_true',
                   help='restrict to rows with insecticide==1 (the anti-insect subset)')
    return p.parse_args()


def canonical_unique(df, smiles_col):
    """Yield (canonical_smiles, inchikey) de-duplicated by canonical SMILES."""
    seen = set()
    for smi in df[smiles_col]:
        if not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol)
        if can in seen:
            continue
        seen.add(can)
        yield can, Chem.MolToInchiKey(mol)


def write_smi(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for can, key in rows:
            f.write(f'{can}\t{key}\n')
    return path


def main():
    args = parse_args()
    df = pd.read_csv(args.csv)
    if args.insecticides_only and 'insecticide' in df.columns:
        df = df[df['insecticide'] == 1]

    label = pd.to_numeric(df[args.label_col], errors='coerce')
    safe = df[label == 0]
    toxic = df[label == 1]

    safe_rows = list(canonical_unique(safe, args.smiles_col))
    toxic_rows = list(canonical_unique(toxic, args.smiles_col))

    sp = write_smi(Path(args.outdir) / 'bee_safe.smi', safe_rows)
    tp = write_smi(Path(args.outdir) / 'bee_toxic.smi', toxic_rows)

    print(f'Dataset rows: {len(df)}'
          + (' (insecticides only)' if args.insecticides_only else ''))
    print(f'BEE-SAFE  (label 0): {len(safe_rows)} unique -> {sp}')
    print(f'BEE-TOXIC (label 1): {len(toxic_rows)} unique -> {tp}')
    print('\nBEE-SAFE examples:')
    for can, _ in safe_rows[:8]:
        print(f'  {can}')


if __name__ == '__main__':
    main()
