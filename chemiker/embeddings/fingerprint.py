"""
Fingerprint-based molecule embedders.

A dependency-light embedding: wrap the existing FingerprintGenerator so that
Morgan / MACCS / RDKit fingerprints can be used as retrieval vectors. Binary
vectors enable Tanimoto similarity in the RAG store.
"""

import numpy as np
from rdkit import Chem
from loguru import logger

from chemiker.embeddings.base import BaseEmbedder, EmbeddingResult, EmbedderRegistry
from chemiker.representations.fingerprints import FingerprintGenerator


@EmbedderRegistry.register('morgan')
@EmbedderRegistry.register('fingerprint')
class FingerprintEmbedder(BaseEmbedder):
    """
    Embeds molecules as fingerprint bit-vectors.

    Args:
        fingerprint_type: one of 'morgan', 'maccs', 'rdkit', 'atom_pair',
                          'topological_torsion'
        n_bits: vector length (ignored for MACCS, which is fixed at 167 by RDKit)
        radius: Morgan radius
    """

    def __init__(
        self,
        fingerprint_type: str = 'morgan',
        n_bits: int = 2048,
        radius: int = 2,
        use_features: bool = False,
        use_chirality: bool = False,
    ):
        self.fingerprint_type = fingerprint_type
        self.radius = radius
        self.use_features = use_features
        self.use_chirality = use_chirality
        self._generator = FingerprintGenerator()

        # MACCS has a fixed length: RDKit emits a 167-bit vector (bit 0 unused).
        self._dim = 167 if fingerprint_type == 'maccs' else n_bits
        logger.info(
            f'FingerprintEmbedder: type={fingerprint_type}, dim={self._dim}'
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_binary(self) -> bool:
        return True

    def embed_mol(self, mol: Chem.Mol) -> EmbeddingResult:
        if mol is None:
            return EmbeddingResult(
                vector=np.zeros(self._dim, dtype=np.float32),
                dim=self._dim, is_valid=False, error_message='Mol is None',
            )

        if self.fingerprint_type == 'morgan':
            result = self._generator.generate_morgan(
                mol, radius=self.radius, n_bits=self._dim,
                use_features=self.use_features, use_chirality=self.use_chirality,
            )
        elif self.fingerprint_type == 'maccs':
            result = self._generator.generate_maccs(mol)
        elif self.fingerprint_type == 'rdkit':
            result = self._generator.generate_rdkit(mol, n_bits=self._dim)
        elif self.fingerprint_type == 'atom_pair':
            result = self._generator.generate_atom_pair(mol, n_bits=self._dim)
        elif self.fingerprint_type == 'topological_torsion':
            result = self._generator.generate_topological_torsion(mol, n_bits=self._dim)
        else:
            raise ValueError(f'Unsupported fingerprint type: {self.fingerprint_type}')

        return EmbeddingResult(
            vector=result.fingerprint.astype(np.float32),
            dim=self._dim,
            is_valid=result.is_valid,
            error_message=result.error_message,
        )
