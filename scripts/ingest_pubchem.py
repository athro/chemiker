#!/usr/bin/env python3
"""
Ingest a (PubChem or ChEMBL) SDF / SDF.gz dump into a chemiker RAG store.

Streams molecules from a compressed SDF, standardises/validates them, embeds
them with a fingerprint embedder, and saves a MoleculeStore that can be queried
for similar molecules.

Example:
    python scripts/ingest_pubchem.py \
        --file data/downloads/chembl/Compound_000000001_000500000.sdf.gz \
        --limit 5000 \
        --output data/processed/pubchem_store
"""

import argparse
from pathlib import Path

from chemiker.data.loaders import SDFDataLoader
from chemiker.embeddings import get_embedder
from chemiker.rag import MoleculeStore, Retriever


# PubChem SDF tag names (harmless if absent, e.g. for non-PubChem SDFs).
PUBCHEM_TAGS = dict(
    id_property='PUBCHEM_COMPOUND_CID',
    name_property='PUBCHEM_IUPAC_NAME',
    smiles_property='PUBCHEM_SMILES',
    property_names=[
        'PUBCHEM_MOLECULAR_WEIGHT',
        'PUBCHEM_XLOGP3',
        'PUBCHEM_CACTVS_TPSA',
    ],
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file', required=True, help='Path to .sdf or .sdf.gz')
    p.add_argument('--limit', type=int, default=5000,
                   help='Max valid molecules to ingest (default 5000)')
    p.add_argument('--output', default='data/processed/pubchem_store',
                   help='Output store path (writes .npz + .json)')
    p.add_argument('--n-bits', type=int, default=2048)
    p.add_argument('--radius', type=int, default=2)
    p.add_argument('--metric', default='tanimoto',
                   choices=['tanimoto', 'cosine', 'euclidean'])
    p.add_argument('--query', default=None,
                   help='Optional SMILES to query after building the store')
    p.add_argument('--no-properties', action='store_true',
                   help='Skip our PropertyCalculator (faster; PubChem tags still kept)')
    return p.parse_args()


def main():
    args = parse_args()

    print('=' * 60)
    print('  Chemiker SDF -> RAG store ingestion')
    print('=' * 60)
    print(f'  Source : {args.file}')
    print(f'  Limit  : {args.limit}')
    print(f'  Output : {args.output}')

    loader = SDFDataLoader(
        filepath=args.file,
        limit=args.limit,
        standardize=True,
        validate=True,
        calculate_properties=not args.no_properties,
        **PUBCHEM_TAGS,
    )

    print('\n--- Streaming & processing molecules ---')
    molecules = list(loader.load())
    print(f'  Loaded {len(molecules)} valid molecules')
    if not molecules:
        print('  No molecules ingested; aborting.')
        return

    print('\n--- Embedding & indexing ---')
    embedder = get_embedder('morgan', n_bits=args.n_bits, radius=args.radius)
    store = MoleculeStore(embedder, metric=args.metric)
    store.add_molecules(molecules, show_progress=True)

    out = Path(args.output)
    store.save(out)
    print(f'  Saved store with {len(store)} molecules -> {out}.{{npz,json}}')

    # Sample retrieval
    query = args.query or molecules[0].smiles
    print(f'\n--- Sample retrieval (query: {query}) ---')
    hits = Retriever(store).retrieve(query, k=5)
    for h in hits:
        label = h.molecule.name or h.molecule.mol_id or '?'
        label = (label[:40] + '...') if len(label) > 43 else label
        print(f'    sim={h.score:.3f}  {h.molecule.smiles[:45]:45s}  {label}')

    print('\n' + '=' * 60)
    print('  Ingestion complete!')
    print('=' * 60)


if __name__ == '__main__':
    main()
