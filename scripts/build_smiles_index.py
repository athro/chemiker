#!/usr/bin/env python3
"""
Build a fast random-access index for a large .smi corpus (offsets + optional
validity/properties), so repeated resampling during training is O(1) and uniform.

Examples:
    # offsets only (fast; assumes a pre-cleaned corpus)
    python scripts/build_smiles_index.py data/downloads/zinc20/zinc20.smi

    # validate (drop invalid) and precompute properties for sample-time filtering
    python scripts/build_smiles_index.py data/downloads/zinc20/zinc20.smi \
        --validate --properties molecular_weight logp hba hbd tpsa num_rings --workers 8
"""

import argparse
import time

from chemiker.data.smiles_index import SmilesIndex


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('file', help='Path to the .smi corpus')
    p.add_argument('--smiles-col', type=int, default=0)
    p.add_argument('--id-col', type=int, default=1)
    p.add_argument('--validate', action='store_true', help='RDKit validity pass (drop invalid)')
    p.add_argument('--properties', nargs='*', default=None,
                   help='Properties to precompute (molecular_weight logp hbd hba tpsa num_rings)')
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--force', action='store_true', help='Rebuild even if a fresh index exists')
    return p.parse_args()


def main():
    args = parse_args()
    if not args.force and SmilesIndex.is_fresh(args.file) and not (args.validate or args.properties):
        print('Fresh index already exists (use --force to rebuild).')
        idx = SmilesIndex.load(args.file)
        print(f'  {len(idx):,} molecules indexed.')
        return
    t = time.time()
    idx = SmilesIndex.build(
        args.file, smiles_col=args.smiles_col, id_col=args.id_col,
        validate=args.validate, properties=args.properties, workers=args.workers,
    )
    dt = time.time() - t
    rate = len(idx) / dt if dt else 0
    print(f'Indexed {len(idx):,} molecules in {dt:.1f}s ({rate:,.0f}/s)')
    if idx.meta.prop_names:
        print(f'Properties: {idx.meta.prop_names}')


if __name__ == '__main__':
    main()
