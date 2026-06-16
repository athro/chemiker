"""
Molecule vector store for RAG retrieval.

Holds an (N, dim) embedding matrix plus per-molecule metadata, and supports
nearest-neighbour search by Tanimoto (binary vectors), cosine, or euclidean.

Backends:
    - 'numpy'  : brute-force search (default, no extra deps)
    - 'faiss'  : optional, for cosine/euclidean on large stores (pip install chemiker[rag])
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from rdkit import Chem
from loguru import logger

from chemiker.data.loaders import MoleculeData
from chemiker.embeddings.base import BaseEmbedder


@dataclass
class RetrievalResult:
    """A single retrieved molecule with its similarity score."""
    molecule: MoleculeData
    score: float
    rank: int


class MoleculeStore:
    """
    In-memory vector store over molecules.

    Args:
        embedder: produces query/document vectors
        metric: 'tanimoto' (requires binary embedder), 'cosine', or 'euclidean'
        backend: 'numpy' or 'faiss'
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        metric: str = 'tanimoto',
        backend: str = 'numpy',
    ):
        if metric not in ('tanimoto', 'cosine', 'euclidean'):
            raise ValueError(f'Unknown metric: {metric}')
        if metric == 'tanimoto' and not embedder.is_binary:
            raise ValueError(
                "metric='tanimoto' requires a binary embedder "
                "(e.g. FingerprintEmbedder); use 'cosine' or 'euclidean' instead."
            )

        self.embedder = embedder
        self.metric = metric
        self.backend = backend
        self.embeddings: Optional[np.ndarray] = None      # (N, dim) float32
        self.metadata: List[MoleculeData] = []
        self._faiss_index = None

    # ------------------------------------------------------------------ build

    def add_molecules(
        self, molecules: List[MoleculeData], show_progress: bool = False
    ) -> None:
        """Embed and add a list of MoleculeData to the store."""
        if not molecules:
            return
        smiles = [m.smiles for m in molecules]
        vectors = self.embedder.embed_batch(smiles, show_progress=show_progress)

        if self.embeddings is None:
            self.embeddings = vectors
        else:
            self.embeddings = np.vstack([self.embeddings, vectors])
        self.metadata.extend(molecules)
        self._faiss_index = None  # invalidate
        logger.info(f'Store now holds {len(self.metadata)} molecules (dim={self.embedder.dim})')

    # ----------------------------------------------------------------- search

    def search(
        self, query: Union[str, Chem.Mol], k: int = 5
    ) -> List[RetrievalResult]:
        """Return the top-k most similar stored molecules to the query."""
        if self.embeddings is None or len(self.metadata) == 0:
            logger.warning('Search on empty store')
            return []

        q = self.embedder.embed(query).vector.astype(np.float32)
        k = min(k, len(self.metadata))

        if self.backend == 'faiss' and self.metric in ('cosine', 'euclidean'):
            order, scores = self._search_faiss(q, k)
        else:
            scores_all = self._scores(q)               # higher = more similar
            order = np.argsort(-scores_all)[:k]
            scores = scores_all[order]

        return [
            RetrievalResult(molecule=self.metadata[idx], score=float(s), rank=rank)
            for rank, (idx, s) in enumerate(zip(order, scores))
        ]

    def topk_similarity(self, query: Union[str, Chem.Mol], k: int = 10,
                        agg: str = 'mean') -> float:
        """Aggregated (mean/max) similarity of a query to its top-k nearest neighbours."""
        if self.embeddings is None or len(self.metadata) == 0:
            return 0.0
        q = self.embedder.embed(query).vector.astype(np.float32)
        scores = self._scores(q)
        k = min(k, len(scores))
        if k <= 0:
            return 0.0
        top = np.partition(scores, -k)[-k:]
        return float(top.max() if agg == 'max' else top.mean())

    def batch_topk_similarity(self, queries, k: int = 10, agg: str = 'mean') -> List[float]:
        """top-k similarity for many queries (e.g. an RL batch). Invalid -> 0.0."""
        return [self.topk_similarity(s, k=k, agg=agg) for s in queries]

    def _scores(self, q: np.ndarray) -> np.ndarray:
        """Similarity of query against all stored embeddings (higher = closer)."""
        targets = self.embeddings
        if self.metric == 'tanimoto':
            qi = q.astype(np.int8)
            ti = targets.astype(np.int8)
            inter = np.sum(qi & ti, axis=1)
            union = np.sum(qi | ti, axis=1)
            return np.divide(
                inter, union, where=union != 0,
                out=np.zeros(len(targets), dtype=float),
            )
        elif self.metric == 'cosine':
            qn = q / (np.linalg.norm(q) + 1e-12)
            tn = targets / (np.linalg.norm(targets, axis=1, keepdims=True) + 1e-12)
            return tn @ qn
        else:  # euclidean -> negative distance so that higher = closer
            return -np.linalg.norm(targets - q, axis=1)

    def _search_faiss(self, q: np.ndarray, k: int):
        index = self._get_faiss_index()
        D, I = index.search(q.reshape(1, -1), k)
        idx = I[0]
        # faiss returns inner-product (cosine) or -L2; map to "higher=closer"
        scores = D[0] if self.metric == 'cosine' else -D[0]
        return idx, scores

    def _get_faiss_index(self):
        if self._faiss_index is not None:
            return self._faiss_index
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "backend='faiss' requires faiss. Install with: pip install chemiker[rag]"
            )
        vecs = self.embeddings.astype(np.float32).copy()
        if self.metric == 'cosine':
            faiss.normalize_L2(vecs)
            index = faiss.IndexFlatIP(self.embedder.dim)
        else:
            index = faiss.IndexFlatL2(self.embedder.dim)
        index.add(vecs)
        self._faiss_index = index
        return index

    # ----------------------------------------------------------- persistence

    def save(self, path: Union[str, Path]) -> None:
        """Save embeddings (.npz) and metadata (.json) next to `path`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix('.npz'), embeddings=self.embeddings)
        meta = {
            'metric': self.metric,
            'dim': self.embedder.dim,
            'molecules': [asdict(m) for m in self.metadata],
        }
        with open(path.with_suffix('.json'), 'w') as f:
            json.dump(meta, f)
        logger.info(f'Saved store ({len(self.metadata)} molecules) to {path}.{{npz,json}}')

    @classmethod
    def load(
        cls, path: Union[str, Path], embedder: BaseEmbedder, backend: str = 'numpy'
    ) -> 'MoleculeStore':
        """Load a store saved with save()."""
        path = Path(path)
        with open(path.with_suffix('.json')) as f:
            meta = json.load(f)
        store = cls(embedder, metric=meta['metric'], backend=backend)
        store.embeddings = np.load(path.with_suffix('.npz'))['embeddings']
        store.metadata = [MoleculeData(**m) for m in meta['molecules']]
        logger.info(f'Loaded store ({len(store.metadata)} molecules) from {path}')
        return store

    def __len__(self) -> int:
        return len(self.metadata)
