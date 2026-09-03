"""
Persistent seen-set membership for data-provenance & novelty.

A ``SeenSet`` records the identity keys of molecules that have already been
"seen" (e.g. a source corpus, the compounds actually sampled during training,
or a Stage-3 reference set) so that novelty of generated molecules can be
computed against it -- and, crucially, *persisted across runs*.

Two backends:

* ``exact`` -- a plain Python ``set`` of canonical keys. Exact membership,
  for sets up to a few million molecules.
* ``bloom`` -- a self-contained FNV-1a-hashed Bloom filter, for corpus /
  sampled scale (10^7+) where an exact set would OOM or hash hot. A Bloom
  filter can only ever produce **false positives** (report "seen" when a
  molecule was not seen) and never false negatives. Therefore novelty
  computed against a Bloom-backed ``SeenSet`` can only be *under*-counted
  (a generated molecule may be wrongly judged "not novel"), which is the
  safe direction -- novelty is never over-reported.

Identity key (default ``inchikey``) is computed from the molecule AFTER the
same project standardiser path the trainer uses
(``MoleculeStandardizer(canonicalize_tautomer=False)``), so granularity
matches the streaming trainer (``train_pubchem_streaming.py``). The RDKit
version and standardiser kwargs are recorded in ``.meta`` because canonical
keys are version-specific.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Union

import rdkit
from rdkit import Chem
from loguru import logger

from chemiker.utils.molecule import MoleculeStandardizer, mol_to_smiles

# Trainer-matched standardiser kwargs (train_pubchem_streaming.py:232).
# Tautomer enumeration dominates load time, so the trainer disables it; we
# mirror that so the seen-set granularity matches the sampled compounds.
DEFAULT_STD_KWARGS: Dict[str, bool] = {'canonicalize_tautomer': False}

# Auto-select the Bloom backend above this expected_n (exact set OOM / hot-path).
BLOOM_AUTO_THRESHOLD = 5_000_000

VALID_KEYS = ('inchikey', 'canonical_smiles')


# ---------------------------------------------------------------------------
# FNV-1a Bloom filter (self-contained; molbloom is not installed)
# ---------------------------------------------------------------------------

# 64-bit FNV-1a constants.
_FNV_OFFSET_BASIS = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = (1 << 64) - 1


def _fnv1a_64(data: bytes, seed: int = 0) -> int:
    """64-bit FNV-1a hash of ``data``, mixed with ``seed`` for k independent hashes."""
    h = (_FNV_OFFSET_BASIS ^ (seed & _MASK64)) & _MASK64
    for byte in data:
        h ^= byte
        h = (h * _FNV_PRIME) & _MASK64
    return h


def _optimal_bloom_params(expected_n: int, fp_rate: float) -> tuple:
    """Return (m_bits, k_hashes) for an expected_n / target fp_rate Bloom filter."""
    expected_n = max(int(expected_n), 1)
    fp_rate = min(max(float(fp_rate), 1e-12), 0.5)
    # m = -n ln(p) / (ln 2)^2 ; k = (m/n) ln 2
    m = math.ceil(-expected_n * math.log(fp_rate) / (math.log(2) ** 2))
    m = max(m, 8)
    k = max(1, round((m / expected_n) * math.log(2)))
    return int(m), int(k)


class _BloomFilter:
    """Minimal FNV-1a Bloom filter. False positives only, never false negatives."""

    def __init__(self, m_bits: int, k_hashes: int, fp_rate: float, expected_n: int):
        self.m_bits = int(m_bits)
        self.k_hashes = int(k_hashes)
        self.fp_rate = float(fp_rate)
        self.expected_n = int(expected_n)
        self.n_added = 0
        n_bytes = (self.m_bits + 7) // 8
        self._bits = bytearray(n_bytes)

    def _positions(self, key: str):
        data = key.encode('utf-8')
        # Double hashing (Kirsch-Mitzenmacher): g_i = h1 + i*h2 mod m.
        h1 = _fnv1a_64(data, seed=0)
        h2 = _fnv1a_64(data, seed=0x9E3779B97F4A7C15) | 1  # ensure odd / non-zero
        for i in range(self.k_hashes):
            yield (h1 + i * h2) % self.m_bits

    def add(self, key: str) -> None:
        for pos in self._positions(key):
            self._bits[pos >> 3] |= (1 << (pos & 7))
        self.n_added += 1

    def __contains__(self, key: str) -> bool:
        for pos in self._positions(key):
            if not (self._bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def __len__(self) -> int:
        # Number of items added (exact additions count; may exceed unique due to FP).
        return self.n_added

    def to_state(self) -> dict:
        return {
            'm_bits': self.m_bits,
            'k_hashes': self.k_hashes,
            'fp_rate': self.fp_rate,
            'expected_n': self.expected_n,
            'n_added': self.n_added,
            'bits': bytes(self._bits),
        }

    @classmethod
    def from_state(cls, state: dict) -> '_BloomFilter':
        bf = cls(state['m_bits'], state['k_hashes'], state['fp_rate'],
                 state['expected_n'])
        bf.n_added = state.get('n_added', 0)
        bf._bits = bytearray(state['bits'])
        return bf

    def merge_inplace(self, other: '_BloomFilter') -> '_BloomFilter':
        """OR-merge ``other`` into this filter, in place.

        Bloom filters with identical ``(m_bits, k_hashes)`` produced over
        disjoint or overlapping item streams can be merged *exactly* by ORing
        their bit arrays: the result is bit-for-bit equal to a single filter
        (same m, k) built over the union of both streams. This is what lets a
        sharded, multi-core corpus pass be recombined without loss.

        Raises:
            ValueError: if ``other`` has a different ``m_bits`` or ``k_hashes``
                (OR-merge is only exact for matched parameters).
        """
        if not isinstance(other, _BloomFilter):
            raise ValueError(
                f'merge_inplace expects a _BloomFilter, got {type(other).__name__}'
            )
        if self.m_bits != other.m_bits or self.k_hashes != other.k_hashes:
            raise ValueError(
                'Cannot OR-merge Bloom filters with different parameters: '
                f'self (m={self.m_bits}, k={self.k_hashes}) vs '
                f'other (m={other.m_bits}, k={other.k_hashes}). '
                'Both shards must be sized for the same expected_n.'
            )
        a, b = self._bits, other._bits
        for i in range(len(a)):
            a[i] |= b[i]
        self.n_added += other.n_added
        return self


# ---------------------------------------------------------------------------
# SeenSet
# ---------------------------------------------------------------------------

class SeenSet:
    """Persistent membership set of standardised molecular identity keys.

    Args:
        backend: ``'exact'`` | ``'bloom'`` | ``None`` (auto-select from
            ``expected_n``: bloom when ``expected_n > 5_000_000``).
        key: ``'inchikey'`` (default; ``Chem.MolToInchiKey``) or
            ``'canonical_smiles'`` (via :func:`mol_to_smiles`).
        expected_n: expected number of molecules (drives backend auto-select
            and Bloom sizing).
        fp_rate: target Bloom false-positive rate (default 0.01).
        standardize: apply the project standardiser before keying (default
            True). When True, ``std_kwargs`` defaults to the trainer's
            ``{'canonicalize_tautomer': False}``.
        std_kwargs: override standardiser kwargs.
    """

    def __init__(
        self,
        backend: Optional[str] = None,
        key: str = 'inchikey',
        expected_n: int = 0,
        fp_rate: float = 0.01,
        standardize: bool = True,
        std_kwargs: Optional[Dict] = None,
    ):
        if key not in VALID_KEYS:
            raise ValueError(f'key must be one of {VALID_KEYS}, got {key!r}')

        if backend is None:
            backend = 'bloom' if expected_n > BLOOM_AUTO_THRESHOLD else 'exact'
        if backend not in ('exact', 'bloom'):
            raise ValueError(f"backend must be 'exact' or 'bloom', got {backend!r}")

        self.key = key
        self.backend = backend
        self.expected_n = int(expected_n)
        self.fp_rate = float(fp_rate)
        self.standardize = bool(standardize)
        self.std_kwargs = dict(DEFAULT_STD_KWARGS if std_kwargs is None else std_kwargs)

        self.n_skipped = 0

        self._standardizer = (
            MoleculeStandardizer(**self.std_kwargs) if self.standardize else None
        )

        self._exact: Optional[Set[str]] = None
        self._bloom: Optional[_BloomFilter] = None
        if backend == 'exact':
            self._exact = set()
        else:
            m, k = _optimal_bloom_params(max(self.expected_n, 1), self.fp_rate)
            self._bloom = _BloomFilter(m, k, self.fp_rate, max(self.expected_n, 1))

        self.meta: Dict = self._build_meta()

    # -- meta ---------------------------------------------------------------

    def _build_meta(self) -> Dict:
        meta = {
            'rdkit_version': rdkit.__version__,
            'key': self.key,
            'backend': self.backend,
            'standardize': self.standardize,
            'std_kwargs': dict(self.std_kwargs),
            'expected_n': self.expected_n,
            'format_version': 1,
        }
        if self.backend == 'bloom' and self._bloom is not None:
            meta['bloom'] = {
                'm': self._bloom.m_bits,
                'k': self._bloom.k_hashes,
                'fp_rate': self._bloom.fp_rate,
            }
        return meta

    # -- keying -------------------------------------------------------------

    def _compute_key(self, smiles: str) -> Optional[str]:
        """Parse + standardise ``smiles`` and return its identity key, or None."""
        if not smiles or not isinstance(smiles, str):
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        if self._standardizer is not None:
            mol = self._standardizer.standardize(mol)
            if mol is None:
                return None
        try:
            if self.key == 'inchikey':
                return Chem.MolToInchiKey(mol)
            return mol_to_smiles(mol)  # canonical_smiles
        except Exception:
            return None

    # -- mutation -----------------------------------------------------------

    def add(self, smiles: str) -> bool:
        """Add one SMILES. Returns True if added, False if skipped (invalid)."""
        k = self._compute_key(smiles)
        if k is None:
            self.n_skipped += 1
            return False
        if self.backend == 'exact':
            self._exact.add(k)
        else:
            self._bloom.add(k)
        return True

    def add_many(self, smiles_iterable: Iterable[str]) -> int:
        """Add many SMILES. Returns the number successfully added."""
        added = 0
        for smi in smiles_iterable:
            if self.add(smi):
                added += 1
        return added

    def add_keys(self, keys: Iterable[str]) -> int:
        """Add PRE-COMPUTED identity keys directly (no re-standardisation / re-keying).

        Used when the draw pipeline already computed each molecule's InChIKey (for the
        target-exclusion check), so the novelty record reuses that key instead of paying
        for a second InChIKey pass."""
        added = 0
        for k in keys:
            if not k:
                self.n_skipped += 1
                continue
            if self.backend == 'exact':
                self._exact.add(k)
            else:
                self._bloom.add(k)
            added += 1
        return added

    # -- merge --------------------------------------------------------------

    def merge_from(self, other: 'SeenSet') -> 'SeenSet':
        """Merge ``other`` into this seen-set, in place, and return ``self``.

        Both seen-sets must agree on ``backend``, ``key`` and the standardiser
        kwargs (``std_kwargs``) -- otherwise their identity keys are not
        comparable and a merge would silently corrupt membership. For the
        ``exact`` backend this is a set-union; for the ``bloom`` backend it is
        an exact OR-merge of the two filters (which requires matched ``m, k``,
        i.e. both were sized for the same ``expected_n``).

        This is the recombination step for a sharded, multi-core corpus build:
        run G workers, each over a SUBSET of files but EACH producing a Bloom
        filter sized for the FULL corpus, then ``merge_from`` the shards.

        Raises:
            ValueError: on incompatible ``backend`` / ``key`` / ``std_kwargs``,
                or (bloom) incompatible filter parameters.
        """
        if not isinstance(other, SeenSet):
            raise ValueError(
                f'merge_from expects a SeenSet, got {type(other).__name__}'
            )
        if self.backend != other.backend:
            raise ValueError(
                f'Cannot merge SeenSets with different backends: '
                f'{self.backend!r} vs {other.backend!r}.'
            )
        if self.key != other.key:
            raise ValueError(
                f'Cannot merge SeenSets with different keys: '
                f'{self.key!r} vs {other.key!r}.'
            )
        if dict(self.std_kwargs) != dict(other.std_kwargs):
            raise ValueError(
                f'Cannot merge SeenSets with different std_kwargs: '
                f'{self.std_kwargs!r} vs {other.std_kwargs!r}. '
                'Identity keys would not be comparable.'
            )
        if self.backend == 'exact':
            self._exact |= other._exact
        else:
            self._bloom.merge_inplace(other._bloom)
        self.n_skipped += other.n_skipped
        return self

    # -- membership / size --------------------------------------------------

    def __contains__(self, smiles: str) -> bool:
        k = self._compute_key(smiles)
        if k is None:
            return False
        if self.backend == 'exact':
            return k in self._exact
        return k in self._bloom

    def __len__(self) -> int:
        if self.backend == 'exact':
            return len(self._exact)
        return len(self._bloom)

    # -- persistence --------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        """Persist the seen-set (+ meta) to ``path`` (pickle)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            'meta': self.meta,
            'key': self.key,
            'backend': self.backend,
            'expected_n': self.expected_n,
            'fp_rate': self.fp_rate,
            'standardize': self.standardize,
            'std_kwargs': self.std_kwargs,
            'n_skipped': self.n_skipped,
        }
        if self.backend == 'exact':
            state['exact'] = self._exact
        else:
            state['bloom'] = self._bloom.to_state()
        with open(path, 'wb') as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'SeenSet':
        """Load a seen-set saved by :meth:`save`.

        Warns (does not crash) if the stored RDKit version differs from the
        current one, since canonical keys are version-specific.
        """
        path = Path(path)
        with open(path, 'rb') as f:
            state = pickle.load(f)

        meta = state.get('meta', {})
        stored_ver = meta.get('rdkit_version')
        if stored_ver is not None and stored_ver != rdkit.__version__:
            logger.warning(
                f'SeenSet loaded from {path} was built with rdkit '
                f'{stored_ver}, but the current rdkit is {rdkit.__version__}. '
                f'Canonical {meta.get("key", "?")} keys are version-specific; '
                f'membership may be inconsistent across versions.'
            )

        obj = cls.__new__(cls)
        obj.key = state['key']
        obj.backend = state['backend']
        obj.expected_n = state.get('expected_n', 0)
        obj.fp_rate = state.get('fp_rate', 0.01)
        obj.standardize = state.get('standardize', True)
        obj.std_kwargs = dict(state.get('std_kwargs', DEFAULT_STD_KWARGS))
        obj.n_skipped = state.get('n_skipped', 0)
        obj.meta = meta if meta else obj.__class__._build_meta(obj)
        obj._standardizer = (
            MoleculeStandardizer(**obj.std_kwargs) if obj.standardize else None
        )

        obj._exact = None
        obj._bloom = None
        if obj.backend == 'exact':
            obj._exact = set(state.get('exact', set()))
        else:
            obj._bloom = _BloomFilter.from_state(state['bloom'])
        return obj

    def __repr__(self) -> str:
        return (f'SeenSet(backend={self.backend!r}, key={self.key!r}, '
                f'len={len(self)}, skipped={self.n_skipped})')
