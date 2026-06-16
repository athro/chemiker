#!/usr/bin/env python3
"""
Chemiker RAG demo (Task 2: Embedding & Retrieval).

Demonstrates:
1. Embedding molecules with a fingerprint embedder
2. Building a MoleculeStore vector index
3. Retrieving similar molecules for a query
4. Formatting retrieved molecules as RAG context
5. Save / load round-trip of the store
"""

import tempfile
from pathlib import Path

from chemiker.data.loaders import MoleculeData
from chemiker.embeddings import get_embedder
from chemiker.rag import MoleculeStore, Retriever


# A small, diverse "database" of drug-like molecules.
DATABASE = [
    ('CC(=O)Oc1ccccc1C(=O)O', 'Aspirin'),
    ('CC(C)Cc1ccc(cc1)C(C)C(O)=O', 'Ibuprofen'),
    ('CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'Ibuprofen-variant'),
    ('CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'Caffeine'),
    ('CN1C=NC2=C1C(=O)N(C(=O)N2)C', 'Theobromine'),
    ('c1ccccc1', 'Benzene'),
    ('c1ccc(cc1)O', 'Phenol'),
    ('CCO', 'Ethanol'),
    ('OC(=O)c1ccccc1O', 'Salicylic acid'),
    ('CC(=O)Nc1ccc(O)cc1', 'Paracetamol'),
]


def main():
    print('=' * 60)
    print('  Chemiker RAG Demo (Task 2)')
    print('=' * 60)

    molecules = [
        MoleculeData(smiles=smi, mol_id=str(i), name=name)
        for i, (smi, name) in enumerate(DATABASE)
    ]

    # --- 1. Embedder ---
    print('\n--- 1. Embedder ---')
    embedder = get_embedder('morgan', n_bits=2048, radius=2)
    print(f'  Embedder: morgan, dim={embedder.dim}, binary={embedder.is_binary}')

    # --- 2. Build the store ---
    print('\n--- 2. Build vector store ---')
    store = MoleculeStore(embedder, metric='tanimoto')
    store.add_molecules(molecules)
    print(f'  Indexed {len(store)} molecules')

    # --- 3 & 4. Retrieve + format context ---
    retriever = Retriever(store)
    for query, qname in [('CC(=O)Oc1ccccc1C(=O)O', 'Aspirin'),
                         ('CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'Caffeine')]:
        print(f'\n--- Query: {qname} ({query}) ---')
        hits = retriever.retrieve(query, k=4)
        print(retriever.format_context(hits, include_properties=False))

    # --- 5. Save / load round-trip ---
    print('\n--- 5. Save / load round-trip ---')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'mol_store'
        store.save(path)
        reloaded = MoleculeStore.load(path, embedder)
        hits = Retriever(reloaded).retrieve('CCO', k=3)
        print(f'  Reloaded store ({len(reloaded)} molecules); query=Ethanol ->')
        for h in hits:
            print(f'    {h.molecule.name:20s} sim={h.score:.3f}')

    print('\n' + '=' * 60)
    print('  RAG demo complete!')
    print('=' * 60)


if __name__ == '__main__':
    main()
