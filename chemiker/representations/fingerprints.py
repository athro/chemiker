"""
Molecular fingerprint generation and similarity calculations.
Supports Morgan (ECFP/FCFP), MACCS, RDKit, TopologicalTorsion, AtomPair, Pattern, Layered.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys, rdMolDescriptors, rdFingerprintGenerator
from loguru import logger


@dataclass
class FingerprintResult:
    """Container for fingerprint computation result."""
    fingerprint: np.ndarray
    fingerprint_type: str
    n_bits: int
    is_valid: bool = True
    error_message: Optional[str] = None

    def as_explicit_bitvector(self) -> DataStructs.ExplicitBitVect:
        """Convert numpy array back to RDKit bitvector."""
        bv = DataStructs.ExplicitBitVect(self.n_bits)
        for i, bit in enumerate(self.fingerprint):
            if bit:
                bv.SetBit(i)
        return bv


def _to_numpy(fp, n_bits: int) -> np.ndarray:
    """Convert an RDKit fingerprint to a numpy array."""
    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _error_result(fp_type: str, n_bits: int, msg: str) -> FingerprintResult:
    return FingerprintResult(
        fingerprint=np.zeros(n_bits, dtype=np.int8),
        fingerprint_type=fp_type,
        n_bits=n_bits,
        is_valid=False,
        error_message=msg,
    )


class FingerprintGenerator:
    """
    Generates various molecular fingerprints.

    Supported types: morgan, maccs, rdkit, topological_torsion, atom_pair, pattern, layered.
    """

    # ----------------------------------------------------------------- Morgan

    def generate_morgan(
        self,
        mol: Chem.Mol,
        radius: int = 2,
        n_bits: int = 2048,
        use_features: bool = False,
        use_chirality: bool = False,
    ) -> FingerprintResult:
        """Generate Morgan fingerprint (ECFP or FCFP)."""
        try:
            gen = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius, fpSize=n_bits,
                includeChirality=use_chirality,
            )
            if use_features:
                fp = gen.GetFingerprintAsNumPy(mol)
            else:
                fp = gen.GetFingerprintAsNumPy(mol)
            fp_type = f'FCFP{radius * 2}' if use_features else f'ECFP{radius * 2}'
            return FingerprintResult(
                fingerprint=fp.astype(np.int8),
                fingerprint_type=fp_type, n_bits=n_bits,
            )
        except Exception as e:
            logger.error(f'Morgan fingerprint generation failed: {e}')
            return _error_result('Morgan', n_bits, str(e))

    def generate_morgan_count(
        self, mol: Chem.Mol, radius: int = 2, use_features: bool = False
    ) -> Dict[int, int]:
        """Generate count-based Morgan fingerprint."""
        try:
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius)
            fp = gen.GetCountFingerprint(mol)
            return fp.GetNonzeroElements()
        except Exception as e:
            logger.error(f'Morgan count fingerprint generation failed: {e}')
            return {}

    # ------------------------------------------------------------------ MACCS

    def generate_maccs(self, mol: Chem.Mol) -> FingerprintResult:
        """Generate MACCS keys (166 structural keys; RDKit emits a 167-bit vector, bit 0 unused)."""
        n_bits = 167
        try:
            fp = MACCSkeys.GenMACCSKeys(mol)
            return FingerprintResult(
                fingerprint=_to_numpy(fp, n_bits),
                fingerprint_type='MACCS', n_bits=n_bits,
            )
        except Exception as e:
            logger.error(f'MACCS keys generation failed: {e}')
            return _error_result('MACCS', n_bits, str(e))

    # ----------------------------------------------------------------- RDKit

    def generate_rdkit(
        self, mol: Chem.Mol, max_path: int = 7, n_bits: int = 2048, use_hs: bool = False
    ) -> FingerprintResult:
        """Generate RDKit topological (Daylight-like) fingerprint."""
        try:
            fp = Chem.RDKFingerprint(mol, maxPath=max_path, fpSize=n_bits, useHs=use_hs)
            return FingerprintResult(
                fingerprint=_to_numpy(fp, n_bits),
                fingerprint_type='RDKit', n_bits=n_bits,
            )
        except Exception as e:
            logger.error(f'RDKit fingerprint generation failed: {e}')
            return _error_result('RDKit', n_bits, str(e))

    # -------------------------------------------------------- TopTorsion

    def generate_topological_torsion(self, mol: Chem.Mol, n_bits: int = 2048) -> FingerprintResult:
        """Generate topological torsion fingerprint."""
        try:
            gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=n_bits)
            fp = gen.GetFingerprintAsNumPy(mol)
            return FingerprintResult(
                fingerprint=fp.astype(np.int8),
                fingerprint_type='TopologicalTorsion', n_bits=n_bits,
            )
        except Exception as e:
            logger.error(f'Topological torsion fingerprint generation failed: {e}')
            return _error_result('TopologicalTorsion', n_bits, str(e))

    # ----------------------------------------------------------- AtomPair

    def generate_atom_pair(self, mol: Chem.Mol, n_bits: int = 2048) -> FingerprintResult:
        """Generate atom pair fingerprint."""
        try:
            gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=n_bits)
            fp = gen.GetFingerprintAsNumPy(mol)
            return FingerprintResult(
                fingerprint=fp.astype(np.int8),
                fingerprint_type='AtomPair', n_bits=n_bits,
            )
        except Exception as e:
            logger.error(f'Atom pair fingerprint generation failed: {e}')
            return _error_result('AtomPair', n_bits, str(e))

    # ------------------------------------------------------------ Pattern

    def generate_pattern(self, mol: Chem.Mol, n_bits: int = 2048) -> FingerprintResult:
        """Generate pattern fingerprint."""
        try:
            fp = Chem.PatternFingerprint(mol, fpSize=n_bits)
            return FingerprintResult(
                fingerprint=_to_numpy(fp, n_bits),
                fingerprint_type='Pattern', n_bits=n_bits,
            )
        except Exception as e:
            logger.error(f'Pattern fingerprint generation failed: {e}')
            return _error_result('Pattern', n_bits, str(e))

    # ------------------------------------------------------------ Layered

    def generate_layered(self, mol: Chem.Mol, n_bits: int = 2048, max_path: int = 7) -> FingerprintResult:
        """Generate layered fingerprint."""
        try:
            fp = Chem.LayeredFingerprint(mol, fpSize=n_bits, maxPath=max_path)
            return FingerprintResult(
                fingerprint=_to_numpy(fp, n_bits),
                fingerprint_type='Layered', n_bits=n_bits,
            )
        except Exception as e:
            logger.error(f'Layered fingerprint generation failed: {e}')
            return _error_result('Layered', n_bits, str(e))

    # ------------------------------------------------------------ Batch

    _TYPE_MAP = {
        'morgan': 'generate_morgan',
        'maccs': 'generate_maccs',
        'rdkit': 'generate_rdkit',
        'topological_torsion': 'generate_topological_torsion',
        'atom_pair': 'generate_atom_pair',
        'pattern': 'generate_pattern',
        'layered': 'generate_layered',
    }

    def generate_all(
        self, mol: Chem.Mol, include_types: Optional[List[str]] = None
    ) -> Dict[str, FingerprintResult]:
        """Generate all (or selected) fingerprint types for one molecule."""
        if include_types is None:
            include_types = list(self._TYPE_MAP.keys())
        results = {}
        for fp_type in include_types:
            method = getattr(self, self._TYPE_MAP[fp_type])
            results[fp_type] = method(mol)
        return results

    def generate_batch(
        self, mols: List[Chem.Mol], fingerprint_type: str = 'morgan', **kwargs
    ) -> List[FingerprintResult]:
        """Generate the same fingerprint type for a batch of molecules."""
        method_name = self._TYPE_MAP.get(fingerprint_type)
        if method_name is None:
            raise ValueError(f'Unknown fingerprint type: {fingerprint_type}')
        method = getattr(self, method_name)

        results = []
        for mol in mols:
            if mol is None:
                n_bits = kwargs.get('n_bits', 2048)
                results.append(_error_result(fingerprint_type, n_bits, 'Invalid molecule (None)'))
            else:
                results.append(method(mol, **kwargs))
        return results


# ============================================================================
# Similarity Calculations
# ============================================================================

class SimilarityCalculator:
    """Calculate similarity between molecular fingerprints (numpy arrays)."""

    @staticmethod
    def tanimoto_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
        intersection = np.sum(fp1 & fp2)
        union = np.sum(fp1 | fp2)
        return float(intersection / union) if union > 0 else 0.0

    @staticmethod
    def dice_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
        intersection = np.sum(fp1 & fp2)
        sum_bits = np.sum(fp1) + np.sum(fp2)
        return float(2 * intersection / sum_bits) if sum_bits > 0 else 0.0

    @staticmethod
    def cosine_similarity(fp1: np.ndarray, fp2: np.ndarray) -> float:
        dot_product = np.sum(fp1 * fp2)
        norm1 = np.sqrt(np.sum(fp1 * fp1))
        norm2 = np.sqrt(np.sum(fp2 * fp2))
        return float(dot_product / (norm1 * norm2)) if norm1 > 0 and norm2 > 0 else 0.0

    @staticmethod
    def bulk_similarity(
        query_fp: np.ndarray,
        target_fps: np.ndarray,
        method: str = 'tanimoto',
    ) -> np.ndarray:
        """Calculate similarity between one query and multiple targets."""
        if method == 'tanimoto':
            intersection = np.sum(query_fp & target_fps, axis=1)
            union = np.sum(query_fp | target_fps, axis=1)
            return np.divide(
                intersection, union, where=union != 0,
                out=np.zeros_like(intersection, dtype=float),
            )
        elif method == 'dice':
            intersection = np.sum(query_fp & target_fps, axis=1)
            sum_bits = np.sum(query_fp) + np.sum(target_fps, axis=1)
            return np.divide(
                2 * intersection, sum_bits, where=sum_bits != 0,
                out=np.zeros_like(intersection, dtype=float),
            )
        elif method == 'cosine':
            dot_products = np.sum(query_fp * target_fps, axis=1)
            query_norm = np.sqrt(np.sum(query_fp * query_fp))
            target_norms = np.sqrt(np.sum(target_fps * target_fps, axis=1))
            denominators = query_norm * target_norms
            return np.divide(
                dot_products, denominators, where=denominators != 0,
                out=np.zeros_like(dot_products, dtype=float),
            )
        else:
            raise ValueError(f'Unknown similarity method: {method}')
