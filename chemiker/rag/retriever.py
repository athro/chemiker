"""
Retriever: the query-side of the RAG system.

Wraps a MoleculeStore and turns retrieved neighbours into context that can
condition generation (Task 3) or be inspected directly.
"""

from typing import List, Optional, Union

from rdkit import Chem
from loguru import logger

from chemiker.data.loaders import MoleculeData
from chemiker.embeddings.base import BaseEmbedder
from chemiker.embeddings.fingerprint import FingerprintEmbedder
from chemiker.rag.store import MoleculeStore, RetrievalResult


class Retriever:
    """
    Retrieve molecules similar to a query and format them as RAG context.

    Args:
        store: a populated MoleculeStore
    """

    def __init__(self, store: MoleculeStore):
        self.store = store

    @classmethod
    def from_molecules(
        cls,
        molecules: List[MoleculeData],
        embedder: Optional[BaseEmbedder] = None,
        metric: str = 'tanimoto',
        backend: str = 'numpy',
        show_progress: bool = False,
    ) -> 'Retriever':
        """Build a retriever directly from a list of molecules."""
        embedder = embedder or FingerprintEmbedder()
        store = MoleculeStore(embedder, metric=metric, backend=backend)
        store.add_molecules(molecules, show_progress=show_progress)
        return cls(store)

    def retrieve(
        self, query: Union[str, Chem.Mol], k: int = 5
    ) -> List[RetrievalResult]:
        """Return the top-k molecules most similar to the query."""
        return self.store.search(query, k=k)

    def format_context(
        self,
        results: List[RetrievalResult],
        include_properties: bool = True,
    ) -> str:
        """
        Render retrieved molecules as a text block usable as RAG context /
        a prompt prefix for conditioned generation.
        """
        if not results:
            return 'No similar molecules retrieved.'

        lines = ['Retrieved similar molecules:']
        for r in results:
            mol = r.molecule
            label = mol.name or mol.mol_id or f'mol_{r.rank}'
            line = f'  [{r.rank + 1}] {mol.smiles}  (similarity={r.score:.3f}, {label})'
            if include_properties and mol.properties:
                props = ', '.join(
                    f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}'
                    for k, v in mol.properties.items()
                    if v is not None
                )
                if props:
                    line += f'\n      props: {props}'
            lines.append(line)
        return '\n'.join(lines)

    def __len__(self) -> int:
        return len(self.store)
