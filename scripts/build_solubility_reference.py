#!/usr/bin/env python3
"""
Build HIGH / LOW aqueous-solubility reference sets from AqSolDB, for use as Stage-3
RAG reference stores — a second real-world example on GENERAL (non-drug) chemistry
(pesticides, agrochemicals, industrial compounds, ...), analogous to the UV example.

AqSolDB (Sorkun, Khetan & Er, Sci. Data 2019): 9,982 unique compounds with curated
experimental aqueous solubility as LogS (log10 mol/L). Openly downloadable from
Harvard Dataverse (doi:10.7910/DVN/OVHAW8); the file is TAB-separated despite the
.csv extension. Download:

    mkdir -p data/RAG/solubility
    curl -sL -A chemiker/1.0 \
      "https://dataverse.harvard.edu/api/access/datafile/3407241" \
      -o data/RAG/solubility/aqsoldb.csv

Solubility classes (per the paper): highly soluble LogS>=0, soluble -2..0,
slightly soluble -4..-2, insoluble <-4. We split:

  HIGH = LogS >= --high-logs   (default 0.0  -> highly water-soluble)
  LOW  = LogS <= --low-logs    (default -4.0 -> poorly soluble / insoluble)

SMILES are RDKit-validated, canonicalized, de-duplicated. Output: SMILES<TAB>InChIKey,
ready for SmilesFileLoader / RAG (`finetune_rl.py --reference ...`).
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
    p.add_argument('--csv', default='data/RAG/solubility/aqsoldb.csv',
                   help='AqSolDB file (TAB-separated; auto-detected)')
    p.add_argument('--outdir', default='data/RAG/solubility')
    p.add_argument('--high-logs', type=float, default=0.0, help='HIGH: min LogS (highly soluble)')
    p.add_argument('--low-logs', type=float, default=-4.0, help='LOW: max LogS (poorly soluble)')
    p.add_argument('--smiles-col', default='SMILES')
    p.add_argument('--logs-col', default='Solubility')
    p.add_argument('--key-col', default='InChIKey')
    return p.parse_args()


def canonical_unique(df, smiles_col, key_col):
    """Yield (canonical_smiles, inchikey) de-duplicated by canonical SMILES."""
    seen = set()
    keys = df[key_col] if key_col in df.columns else [None] * len(df)
    for smi, key in zip(df[smiles_col], keys):
        if not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol)
        if can in seen:
            continue
        seen.add(can)
        yield can, (key if isinstance(key, str) else '')


def write_smi(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for can, key in rows:
            f.write(f'{can}\t{key}\n')
    return path


def main():
    args = parse_args()
    # AqSolDB ships TAB-separated (despite .csv); sniff tab vs comma from the header.
    with open(args.csv) as fh:
        sep = '\t' if fh.readline().count('\t') >= 1 else ','
    df = pd.read_csv(args.csv, sep=sep)
    logs = pd.to_numeric(df[args.logs_col], errors='coerce')

    high = df[logs >= args.high_logs]
    low = df[logs <= args.low_logs]

    high_rows = list(canonical_unique(high, args.smiles_col, args.key_col))
    low_rows = list(canonical_unique(low, args.smiles_col, args.key_col))

    hp = write_smi(Path(args.outdir) / 'sol_high.smi', high_rows)
    lp = write_smi(Path(args.outdir) / 'sol_low.smi', low_rows)

    print(f'Dataset rows: {len(df)}')
    print(f'HIGH solubility (LogS >= {args.high_logs}): {len(high_rows)} unique -> {hp}')
    print(f'LOW  solubility (LogS <= {args.low_logs}): {len(low_rows)} unique -> {lp}')
    print('\nHIGH examples:')
    for can, _ in high_rows[:8]:
        print(f'  {can}')


if __name__ == '__main__':
    main()
