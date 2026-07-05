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

    # MULTI-FILE: consolidate a whole ZINC 2D tree into one corpus + aligned
    # offsets + packed-ECFP + typed metadata sidecar (extra columns kept BY NAME)
    python scripts/build_smiles_index.py /data/chemiker/data/zinc/files.docking.org/2D \
        --out data/zinc/zinc2d.smi --glob '**/*.txt' --has-header \
        --smiles-col smiles --id-col zinc_id --fingerprints \
        --meta-cols inchikey mwt logp reactive purchasable tranche_name features
"""

import argparse
import textwrap
import time

from chemiker.data.smiles_index import SmilesIndex

EPILOG = textwrap.dedent("""\
    Multi-file (ZINC) example
    -------------------------
    Consolidate a whole ZINC 2D tranche tree (.txt AND/OR .txt.gz -- both are
    matched, and each source is read transparently) into ONE corpus with aligned
    offsets + packed-ECFP + a typed metadata sidecar, gzipping each source file
    after it is read to reclaim disk:

        python scripts/build_smiles_index.py data/zinc/files.docking.org/2D \\
            --glob '**/*.txt' --has-header \\
            --meta-cols inchikey mwt logp reactive purchasable tranche_name features \\
            --fingerprints --gzip-after --out data/zinc/zinc_all.smi

    Outputs (all aligned, same row order):
        data/zinc/zinc_all.smi        consolidated SMILES<TAB>zinc_id corpus
        data/zinc/zinc_all.idx.npy    byte-offset index (O(1) uniform sampling)
        data/zinc/zinc_all.fp.npy     packed-bit ECFP4 cache (--fingerprints)
        data/zinc/zinc_all.meta.*     typed metadata columns (--meta-cols)

    NOTE: --gzip-after MODIFIES the source files (replaces X.txt with X.txt.gz).
    It is opt-in for exactly that reason; omit it to leave the inputs untouched.
""")


def _col_arg(v):
    """A column spec is an int index if it parses as int, else a header name."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return v


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('file', help='Path to a .smi corpus, OR a directory / glob of '
                                 '.txt/.smi tranche files (multi-file mode).')
    p.add_argument('--out', default=None,
                   help='Consolidated output .smi path (multi-file mode); the '
                        'aligned sidecars (.idx.npy / .fp.npy / .meta.*) are '
                        'written alongside it. If the input is a dir/glob and '
                        '--out is omitted it defaults to <dir>/consolidated.smi.')
    p.add_argument('--smiles-col', type=_col_arg, default=0,
                   help='SMILES column: int index (single-file) or header NAME '
                        '(multi-file --has-header). Default 0 / "smiles".')
    p.add_argument('--id-col', type=_col_arg, default=1,
                   help='ID column: int index or header NAME. Default 1 / "zinc_id".')
    p.add_argument('--glob', default='**/*.txt',
                   help="Glob for a directory source (default '**/*.txt'). BOTH the "
                        "plain and gzipped forms are matched -- '**/*.txt' also "
                        "picks up '**/*.txt.gz' -- and each source is read "
                        "transparently. If a plain X.txt and X.txt.gz both exist, "
                        "the plain one is used (the .gz is skipped with a warning). "
                        "The default deliberately avoids .smi so header-carrying "
                        ".smi are not double-ingested.")
    p.add_argument('--has-header', action='store_true',
                   help='Skip the first line of each file and key --meta-cols / '
                        '--smiles-col / --id-col by header NAME (ZINC = yes). '
                        'Header names are matched per-file, so column reordering '
                        'across tranches is tolerated.')
    p.add_argument('--delimiter', default=None,
                   help="Field delimiter. Default: auto (TAB for .txt, whitespace "
                        "for .smi). Use e.g. $'\\t' to force TAB.")
    p.add_argument('--meta-cols', nargs='*', default=None,
                   help='Extra columns (NAMES with --has-header, else indices) to '
                        'keep in an aligned, typed, memmap-able metadata sidecar '
                        '(.meta.*), row-aligned to the index. ZINC example: '
                        'inchikey mwt logp reactive purchasable tranche_name features')
    p.add_argument('--gzip-after', action='store_true',
                   help='(multi-file, opt-in) After each SOURCE file is read, gzip '
                        'it in the BACKGROUND (non-blocking, throttled to a few '
                        'concurrent) to reclaim disk mid-run. WARNING: this '
                        'MODIFIES the inputs -- it replaces X.txt with X.txt.gz '
                        '(gzip -f). Files already .gz are skipped. Off by default.')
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


def _is_multifile(args) -> bool:
    """Route to multi-file consolidation when the input is a dir / glob, or any
    multi-file-only flag is set. A single existing file with no multi-file flags
    keeps the byte-identical single-file path."""
    import os
    if args.out or args.meta_cols is not None or args.has_header:
        return True
    if os.path.isdir(args.file):
        return True
    if not os.path.exists(args.file) and any(c in args.file for c in '*?['):
        return True
    return False


def main():
    args = parse_args()

    if _is_multifile(args):
        import os
        out = args.out
        if out is None:
            base = args.file if os.path.isdir(args.file) else os.path.dirname(args.file) or '.'
            out = os.path.join(base, 'consolidated.smi')
        t = time.time()
        idx = SmilesIndex.build_multi(
            args.file, out, glob=args.glob, smiles_col=args.smiles_col,
            id_col=args.id_col, delimiter=args.delimiter, has_header=args.has_header,
            meta_cols=args.meta_cols, fingerprints=args.fingerprints,
            fp_radius=args.fp_radius, fp_n_bits=args.fp_nbits,
            fp_chirality=args.fp_chirality, gzip_after=args.gzip_after,
        )
        dt = time.time() - t
        rate = len(idx) / dt if dt else 0
        print(f'Consolidated {idx.meta.n_files} file(s) -> {out}')
        print(f'Indexed {len(idx):,} molecules in {dt:.1f}s ({rate:,.0f}/s)')
        if idx.meta.meta_cols:
            print(f'Metadata columns: {idx.meta.meta_cols}')
        if args.fingerprints:
            from chemiker.representations.packed_fp import fp_paths
            fp_npy, _ = fp_paths(out)
            print(f'Packed ECFP cache: {fp_npy.name}')
        return

    # ---- single-file path (unchanged / byte-identical) ----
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
