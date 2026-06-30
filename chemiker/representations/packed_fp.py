"""
Packed-bit ECFP cache for a SMILES corpus, aligned to a :class:`SmilesIndex`.

Stores ECFP4 (Morgan radius 2, 2048-bit) fingerprints with the bits PACKED via
:func:`numpy.packbits` to ``uint8`` -- 256 bytes per molecule (2048 bits / 8),
8x smaller than the int8-per-bit representation in
``chemiker/representations/fingerprints.py`` and 32x smaller than float32.

Layout (sidecars next to ``<corpus>.smi``, opt-in via ``build_smiles_index.py
--fingerprints``):

    <corpus>.smi.fp.npy        uint8 packed bits, shape (N, nBits/8)
    <corpus>.smi.fp.meta.json  {rdkit_version, radius, n_bits, features,
                                chirality, format_version}

Row ``i`` of the ``.fp.npy`` aligns to row ``i`` of the index's offset array, so
the fingerprint of the molecule at index row ``i`` is ``get_fp(i)``.

Similarity guard: **Tanimoto / Jaccard is the canonical similarity** for these
binary fingerprints (see :func:`tanimoto`). A FAISS ANN backend (in
``chemiker/rag/store.py``) does Hamming / cosine, NOT Tanimoto -- the Tanimoto
path there is an exact numpy brute-force and is already fenced off from FAISS
(``rag/store.py``). Prefer the exact Tanimoto helpers here for true similarity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

# Defaults for the ingest cache: ECFP4 == Morgan radius 2, 2048 bits.
DEFAULT_RADIUS = 2
DEFAULT_N_BITS = 2048
FORMAT_VERSION = 1


# ---------------------------------------------------------------------------
# Sidecar paths
# ---------------------------------------------------------------------------

def fp_paths(smi_path: Union[str, Path]) -> Tuple[Path, Path]:
    """Return (packed .fp.npy path, .fp.meta.json path) for a corpus file."""
    p = Path(smi_path)
    return Path(str(p) + '.fp.npy'), Path(str(p) + '.fp.meta.json')


# ---------------------------------------------------------------------------
# Single-molecule packed FP (used by the parallel build workers)
# ---------------------------------------------------------------------------

def _morgan_generator(radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS,
                      use_chirality: bool = False):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=use_chirality,
    )


def pack_morgan(mol: Chem.Mol, generator=None, radius: int = DEFAULT_RADIUS,
                n_bits: int = DEFAULT_N_BITS, use_chirality: bool = False) -> np.ndarray:
    """Compute the ECFP for ``mol`` and return its PACKED bits as ``uint8`` (nBits/8,).

    Bit order matches :func:`numpy.packbits` default (big-endian within each
    byte), so :func:`unpack_fp` is its exact inverse.
    """
    gen = generator or _morgan_generator(radius, n_bits, use_chirality)
    bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)   # (n_bits,) of 0/1
    return np.packbits(bits)


def unpack_fp(packed_row: np.ndarray, n_bits: int = DEFAULT_N_BITS) -> np.ndarray:
    """Inverse of :func:`numpy.packbits`: packed uint8 row -> int8 0/1 bit array."""
    return np.unpackbits(np.asarray(packed_row, dtype=np.uint8))[:n_bits].astype(np.int8)


def packed_to_bitvect(packed_row: np.ndarray,
                      n_bits: int = DEFAULT_N_BITS) -> DataStructs.ExplicitBitVect:
    """Convert a packed uint8 row to an RDKit :class:`ExplicitBitVect`."""
    bits = unpack_fp(packed_row, n_bits)
    bv = DataStructs.ExplicitBitVect(n_bits)
    on = np.nonzero(bits)[0]
    bv.SetBitsFromList([int(i) for i in on])
    return bv


# ---------------------------------------------------------------------------
# Tanimoto on packed rows (canonical similarity)
# ---------------------------------------------------------------------------

def tanimoto(packed_a: np.ndarray, packed_b: np.ndarray) -> float:
    """Tanimoto / Jaccard similarity between two packed uint8 FP rows.

    Operates directly on the packed bytes via popcount, so it never unpacks.
    """
    a = np.asarray(packed_a, dtype=np.uint8)
    b = np.asarray(packed_b, dtype=np.uint8)
    inter = int(np.unpackbits(a & b).sum())
    union = int(np.unpackbits(a | b).sum())
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Store / loader aligned to the index row order
# ---------------------------------------------------------------------------

def save_packed_fps(path: Union[str, Path], packed: np.ndarray, *,
                    radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS,
                    use_features: bool = False, use_chirality: bool = False) -> Tuple[Path, Path]:
    """Persist a (N, nBits/8) uint8 packed-FP array + its meta sidecar."""
    fp_npy, fp_meta = fp_paths(path)
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    np.save(fp_npy, packed)
    meta = {
        'rdkit_version': rdkit.__version__,
        'radius': int(radius),
        'n_bits': int(n_bits),
        'features': bool(use_features),
        'chirality': bool(use_chirality),
        'n': int(packed.shape[0]),
        'format_version': FORMAT_VERSION,
    }
    fp_meta.write_text(json.dumps(meta))
    return fp_npy, fp_meta


class PackedFingerprints:
    """Memmap-backed loader for packed ECFP rows aligned to the index row order."""

    def __init__(self, packed: np.ndarray, meta: dict):
        self.packed = packed                 # (N, nBits/8) uint8 (ndarray or memmap)
        self.meta = meta
        self.n_bits = int(meta.get('n_bits', DEFAULT_N_BITS))
        self.radius = int(meta.get('radius', DEFAULT_RADIUS))

    def __len__(self) -> int:
        return int(self.packed.shape[0])

    def get_packed(self, i: int) -> np.ndarray:
        return np.asarray(self.packed[i], dtype=np.uint8)

    def get_fp(self, i: int) -> DataStructs.ExplicitBitVect:
        """Return row ``i`` as an RDKit :class:`ExplicitBitVect`."""
        return packed_to_bitvect(self.packed[i], self.n_bits)

    def tanimoto(self, i: int, j: int) -> float:
        """Tanimoto similarity between cached rows ``i`` and ``j``."""
        return tanimoto(self.packed[i], self.packed[j])

    @classmethod
    def load(cls, smi_path: Union[str, Path]) -> 'PackedFingerprints':
        fp_npy, fp_meta = fp_paths(smi_path)
        if not fp_npy.exists():
            raise FileNotFoundError(f'No packed-FP cache at {fp_npy}')
        meta = json.loads(fp_meta.read_text()) if fp_meta.exists() else {}
        packed = np.load(fp_npy, mmap_mode='r')
        return cls(packed, meta)


def load_packed_fps(smi_path: Union[str, Path]) -> PackedFingerprints:
    """Load the packed-FP cache for a corpus file (memmapped)."""
    return PackedFingerprints.load(smi_path)
