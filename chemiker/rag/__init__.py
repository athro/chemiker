"""
Retrieval-Augmented Generation (RAG) for molecular design.

Index molecules as vectors (MoleculeStore), retrieve nearest neighbours, and
format them as context for conditioned generation.

    from chemiker.rag import Retriever
    retriever = Retriever.from_molecules(molecules)
    hits = retriever.retrieve('CCO', k=5)
    print(retriever.format_context(hits))
"""

from chemiker.rag.store import MoleculeStore, RetrievalResult
from chemiker.rag.retriever import Retriever
from chemiker.rag.scaffolds import (
    ScaffoldSet, BricsScaffoldSet, CombinedScaffoldSet, murcko_scaffold,
)

__all__ = [
    'MoleculeStore',
    'RetrievalResult',
    'Retriever',
    'ScaffoldSet',
    'BricsScaffoldSet',
    'CombinedScaffoldSet',
    'murcko_scaffold',
]
