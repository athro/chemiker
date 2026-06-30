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
    p.add_argument('--fingerprints', action='store_true',
                   help='Also build a PACKED-bit ECFP4 cache (Morgan r=2, 2048-bit, '
                        '256 B/mol) aligned to the index row order (.fp.npy + '
                        '.fp.meta.json). Built in the SAME validate pass so dropped '
                        'rows stay aligned. Tanimoto is the canonical similarity.')
    p.add_argument('--fp-radius', type=int, default=2, help='Morgan radius (default 2 = ECFP4)')
    p.add_argument('--fp-nbits', type=int, default=2048, help='Fingerprint bit length')
    p.add_argument('--fp-chirality', action='store_true', help='Include chirality in the ECFP')
    p.add_argument('--force', action='store_true', help='Rebuild even if a fresh index exists')
    return p.parse_args()


def main():
    args = parse_args()
    if (not args.force and SmilesIndex.is_fresh(args.file)
            and not (args.validate or args.properties or args.fingerprints)):
        print('Fresh index already exists (use --force to rebuild).')
        idx = SmilesIndex.load(args.file)
        print(f'  {len(idx):,} molecules indexed.')
        return
    t = time.time()
    idx = SmilesIndex.build(
        args.file, smiles_col=args.smiles_col, id_col=args.id_col,
        validate=args.validate, properties=args.properties, workers=args.workers,
        fingerprints=args.fingerprints, fp_radius=args.fp_radius,
        fp_n_bits=args.fp_nbits, fp_chirality=args.fp_chirality,
    )
    dt = time.time() - t
    rate = len(idx) / dt if dt else 0
    print(f'Indexed {len(idx):,} molecules in {dt:.1f}s ({rate:,.0f}/s)')
    if idx.meta.prop_names:
        print(f'Properties: {idx.meta.prop_names}')
    if args.fingerprints:
        from chemiker.representations.packed_fp import fp_paths
        fp_npy, _ = fp_paths(args.file)
        print(f'Packed ECFP cache: {fp_npy.name}')


if __name__ == '__main__':
    main()
