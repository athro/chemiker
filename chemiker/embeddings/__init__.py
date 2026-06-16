"""
Molecule embeddings: map molecules to fixed-length vectors for retrieval.

Current embedders:
    - FingerprintEmbedder ('morgan' / 'fingerprint', 'maccs', ...) — bit-vectors

Future (deferred, see docs/FUTURE_GRAPH_GNN.md):
    - GNNEmbedder ('gnn') — learned graph embeddings
"""

from chemiker.embeddings.base import (
    BaseEmbedder,
    EmbeddingResult,
    EmbedderRegistry,
)
from chemiker.embeddings.fingerprint import FingerprintEmbedder


def get_embedder(name: str = 'morgan', **kwargs) -> BaseEmbedder:
    """Convenience factory for registered embedders."""
    return EmbedderRegistry.create(name, **kwargs)


__all__ = [
    'BaseEmbedder',
    'EmbeddingResult',
    'EmbedderRegistry',
    'FingerprintEmbedder',
    'get_embedder',
]
