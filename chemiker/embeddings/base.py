"""
Base molecule embedder interface and registry.

An embedder maps a molecule (SMILES string or RDKit Mol) to a fixed-length
numeric vector, used for similarity search and RAG retrieval.

All embedders subclass BaseEmbedder and implement embed_mol() and `dim`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Type, Union

import numpy as np
from rdkit import Chem
from loguru import logger

from chemiker.utils.molecule import smiles_to_mol


@dataclass
class EmbeddingResult:
    """Container for a single embedding."""
    vector: np.ndarray
    dim: int
    is_valid: bool = True
    error_message: Optional[str] = None


class BaseEmbedder(ABC):
    """
    Abstract base class for molecule embedders.

    Subclasses must implement:
        embed_mol(mol) -> EmbeddingResult
        dim (property) -> int

    # GNN-INTEGRATION POINT
    # A learned graph embedder (GNNEmbedder) would subclass BaseEmbedder and
    # register itself with EmbedderRegistry, becoming a drop-in replacement for
    # FingerprintEmbedder in the RAG retriever. See docs/FUTURE_GRAPH_GNN.md.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of the produced vectors."""
        ...

    @property
    def is_binary(self) -> bool:
        """Whether vectors are binary (enables Tanimoto). Override if not."""
        return False

    @abstractmethod
    def embed_mol(self, mol: Chem.Mol) -> EmbeddingResult:
        """Embed a single RDKit Mol."""
        ...

    def embed(self, molecule: Union[str, Chem.Mol]) -> EmbeddingResult:
        """Embed a SMILES string or RDKit Mol."""
        if isinstance(molecule, str):
            mol = smiles_to_mol(molecule)
            if mol is None:
                return EmbeddingResult(
                    vector=np.zeros(self.dim, dtype=np.float32),
                    dim=self.dim, is_valid=False,
                    error_message=f'Failed to parse SMILES: {molecule}',
                )
        else:
            mol = molecule
        return self.embed_mol(mol)

    def embed_batch(
        self, molecules: List[Union[str, Chem.Mol]], show_progress: bool = False
    ) -> np.ndarray:
        """
        Embed many molecules into a (N, dim) matrix.

        Invalid molecules yield zero vectors (and are logged).
        """
        iterator = molecules
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(molecules, desc='Embedding')

        vectors = np.zeros((len(molecules), self.dim), dtype=np.float32)
        n_invalid = 0
        for i, m in enumerate(iterator):
            result = self.embed(m)
            vectors[i] = result.vector
            if not result.is_valid:
                n_invalid += 1
        if n_invalid:
            logger.warning(f'{n_invalid}/{len(molecules)} molecules failed to embed')
        return vectors


# ============================================================================
# Embedder Registry
# ============================================================================

class EmbedderRegistry:
    """
    Central registry for embedder classes.

    Usage::

        @EmbedderRegistry.register('morgan')
        class FingerprintEmbedder(BaseEmbedder):
            ...

        embedder = EmbedderRegistry.create('morgan', n_bits=2048)
    """

    _registry: Dict[str, Type[BaseEmbedder]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register an embedder class."""
        def decorator(embedder_cls: Type[BaseEmbedder]):
            cls._registry[name] = embedder_cls
            return embedder_cls
        return decorator

    @classmethod
    def create(cls, name: str, **kwargs) -> BaseEmbedder:
        """Instantiate a registered embedder by name."""
        if name not in cls._registry:
            available = ', '.join(cls._registry.keys()) or '(none)'
            raise ValueError(f'Unknown embedder \'{name}\'. Available: {available}')
        return cls._registry[name](**kwargs)

    @classmethod
    def list_available(cls) -> List[str]:
        return list(cls._registry.keys())
