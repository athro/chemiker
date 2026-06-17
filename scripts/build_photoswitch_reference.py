#!/usr/bin/env python3
"""
Build HIGH / LOW reference sets from The Photoswitch Dataset, for use as Stage-3 RAG
reference stores — a third real-world example on materials / optoelectronic chemistry
(molecular photoswitches), analogous to the other Stage-3 examples.

The Photoswitch Dataset (Griffiths, Thawani et al., Chem. Sci. 2022): 405 azobenzene-
derived molecular photoswitches with experimentally measured absorption wavelengths.
Openly downloadable from GitHub:

    mkdir -p data/RAG/photoswitch
    curl -sL -A chemiker/1.0 \
      "https://raw.githubusercontent.com/Ryan-Rhys/The-Photoswitch-Dataset/master/dataset/photoswitches.csv" \
      -o data/RAG/photoswitch/photoswitches.csv

We split on the E-isomer pi->pi* absorption wavelength (the property closest to the UV
example). Red-shifted, visible-light-addressable photoswitches are the sought-after class
(UV light is damaging and poorly tissue-penetrating), so:

  HIGH = lambda >= --high-nm   (default 400 -> visible-light-absorbing, red-shifted)
  LOW  = lambda <= --low-nm    (default 340 -> UV-absorbing)

SMILES are RDKit-validated, canonicalized, de-duplicated. Output: SMILES<TAB>InChIKey,
ready for SmilesFileLoader / RAG (`finetune_rl.py --reference ...`).
"""

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

WL_COL = 'E isomer pi-pi* wavelength in nm'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv', default='data/RAG/photoswitch/photoswitches.csv')
    p.add_argument('--outdir', default='data/RAG/photoswitch')
    p.add_argument('--high-nm', type=float, default=400.0, help='HIGH: min E pi-pi* wavelength (nm)')
    p.add_argument('--low-nm', type=float, default=340.0, help='LOW: max E pi-pi* wavelength (nm)')
    p.add_argument('--smiles-col', default='SMILES')
    p.add_argument('--wl-col', default=WL_COL)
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
    wl = pd.to_numeric(df[args.wl_col], errors='coerce')

    high = df[wl >= args.high_nm]
    low = df[wl <= args.low_nm]

    high_rows = list(canonical_unique(high, args.smiles_col))
    low_rows = list(canonical_unique(low, args.smiles_col))

    hp = write_smi(Path(args.outdir) / 'switch_high.smi', high_rows)
    lp = write_smi(Path(args.outdir) / 'switch_low.smi', low_rows)

    print(f'Dataset rows: {len(df)}')
    print(f'HIGH red-shifted (E pi-pi* >= {args.high_nm:.0f} nm): {len(high_rows)} unique -> {hp}')
    print(f'LOW  UV-absorbing (E pi-pi* <= {args.low_nm:.0f} nm): {len(low_rows)} unique -> {lp}')
    print('\nHIGH examples:')
    for can, _ in high_rows[:8]:
        print(f'  {can}')


if __name__ == '__main__':
    main()
