"""
Automatic scaffold extraction + matching for the Stage-3 `scaffold` reward objective.

Idea: instead of (or alongside) per-molecule similarity to a reference set, extract the
*common Bemis–Murcko scaffolds* shared by the supplied chemicals (a high set, a low set,
or both pooled into one reference file), then reward generated molecules whose own
scaffold matches one of those auto-discovered scaffolds.

Modes:
  - 'exact'      : the molecule's exact Murcko scaffold must be one of the common
                   scaffolds (binary 0/1).
  - 'generic'    : match on the *generic* (ring-skeleton: atoms->C, bonds->single)
                   Murcko scaffold — more permissive, groups e.g. all 6-6 fused bicyclics.
  - 'similarity' : soft score = max Tanimoto (Morgan/ECFP4) of the molecule's Murcko
                   scaffold against the common scaffolds (0..1).
"""

import functools
from collections import Counter
from typing import List, Optional

from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator, BRICS
from loguru import logger


def murcko_scaffold(mol, generic: bool = False) -> Optional[str]:
    """Canonical Bemis–Murcko scaffold SMILES (or None for acyclic / failures)."""
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return None  # acyclic molecule has no Murcko scaffold
        if generic:
            scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
        smi = Chem.MolToSmiles(scaf)
        return smi or None
    except Exception:
        return None


class ScaffoldSet:
    """Common scaffolds of a reference set + a [0,1] match score for new molecules."""

    def __init__(self, mols=None, mode: str = 'exact', top_k: int = 20, min_count: int = 2,
                 scaffolds: Optional[List[str]] = None):
        """
        Build from a reference set (`mols`) by extracting common Murcko scaffolds, OR
        from explicitly-supplied `scaffolds` (SMILES) — in which case no dataset is needed.
        """
        self.mode = mode
        self.generic = (mode == 'generic')

        if scaffolds is not None:
            # Supplied directly. Normalise each to the matching Murcko form so candidates
            # (also Murcko-ified at match time) compare like-for-like; keep ring-free
            # inputs as their canonical SMILES.
            norm: List[str] = []
            for s in scaffolds:
                m = Chem.MolFromSmiles(s) if isinstance(s, str) else s
                if m is None:
                    continue
                ns = murcko_scaffold(m, self.generic) or (
                    Chem.MolToSmiles(m) if m.GetNumAtoms() else None)
                if ns:
                    norm.append(ns)
            self.scaffolds: List[str] = list(dict.fromkeys(norm))   # dedupe, keep order
            self.counts = Counter(self.scaffolds)
            self._supplied = True
        else:
            counts: Counter = Counter()
            for m in (mols or []):
                s = murcko_scaffold(m, self.generic)
                if s:
                    counts[s] += 1
            ranked = counts.most_common()
            common = [s for s, c in ranked if c >= min_count]
            if not common:                  # nothing repeats -> fall back to most frequent
                common = [s for s, _ in ranked]
            self.scaffolds = common[:top_k]
            self.counts = counts
            self._supplied = False

        self._set = set(self.scaffolds)

        # fingerprints for 'similarity' mode
        self._gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._fps = []
        for s in self.scaffolds:
            sm = Chem.MolFromSmiles(s)
            if sm is not None and sm.GetNumAtoms() > 0:
                self._fps.append(self._gen.GetFingerprint(sm))

        src = 'supplied' if self._supplied else 'extracted'
        logger.info(f'ScaffoldSet: {len(self.scaffolds)} {src} scaffolds (mode={mode})')

    @classmethod
    def from_scaffolds(cls, scaffold_smiles: List[str], mode: str = 'exact') -> 'ScaffoldSet':
        """Build directly from scaffold SMILES — no reference dataset required."""
        return cls(scaffolds=scaffold_smiles, mode=mode)

    def __len__(self) -> int:
        return len(self.scaffolds)

    def match(self, mol) -> float:
        """Score in [0,1]: scaffold membership (exact/generic) or max Tanimoto (similarity)."""
        if mol is None or not self.scaffolds:
            return 0.0
        s = murcko_scaffold(mol, self.generic)
        if s is None:
            return 0.0
        if self.mode in ('exact', 'generic'):
            return 1.0 if s in self._set else 0.0
        sm = Chem.MolFromSmiles(s)
        if sm is None or not self._fps:
            return 0.0
        fp = self._gen.GetFingerprint(sm)
        return max(DataStructs.TanimotoSimilarity(fp, f) for f in self._fps)

    def match_smiles(self, smiles: str) -> float:
        return self.match(Chem.MolFromSmiles(smiles) if smiles else None)


# ============================================================================
# BRICS fragment-overlap scaffold set
# ============================================================================

# Default stop-list: trivial/ubiquitous BRICS fragments that would let tiny
# molecules game the overlap score (e.g. a lone phenyl shared by half of
# medchem space). Canonical fragment SMILES (with dummy labels kept).
DEFAULT_BRICS_STOPLIST = frozenset({
    '[16*]c1ccccc1',   # lone phenyl
})


def _frag_heavy_atoms(frag_smiles: str) -> int:
    """Heavy (non-H, non-dummy) atom count of a BRICS fragment SMILES."""
    m = Chem.MolFromSmiles(frag_smiles)
    if m is None:
        return 0
    return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)


@functools.lru_cache(maxsize=100000)
def _brics_decompose_cached(canonical_smiles: str) -> frozenset:
    """Memoized BRICS decomposition, keyed on canonical SMILES.

    `BRICSDecompose` of an undecomposable molecule returns `{whole_mol}` (no
    dummies) — never empty — so the resulting set always has |C| >= 1.
    """
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return frozenset()
    try:
        return frozenset(BRICS.BRICSDecompose(mol))
    except Exception:
        return frozenset()


class BricsScaffoldSet:
    """Common BRICS fragments of a reference/supplied set + a [0,1] match score.

    Same interface as :class:`ScaffoldSet` (`__len__`, `match`, `match_smiles`,
    `from_scaffolds`). Matching is graded fragment-overlap between a candidate's
    BRICS fragments and the mined target fragment set `T`.

    Modes:
      - 'overlap' (default): score = |C & T| / max(1, |C|)
      - 'binary'           : 1.0 if C & T else 0.0
    """

    def __init__(self, mols=None, mode: str = 'overlap', top_k: int = 20,
                 min_count: int = 2, min_frag_atoms: int = 4,
                 stoplist=None, fragments: Optional[List[str]] = None):
        if mode not in ('overlap', 'binary'):
            raise ValueError("BricsScaffoldSet mode must be 'overlap' or 'binary'")
        self.mode = mode
        self.min_frag_atoms = min_frag_atoms
        self.stoplist = frozenset(DEFAULT_BRICS_STOPLIST if stoplist is None else stoplist)

        def _accept(frag: str) -> bool:
            if frag in self.stoplist:
                return False
            return _frag_heavy_atoms(frag) >= self.min_frag_atoms

        if fragments is not None:
            # Supplied directly: either explicit BRICS-fragment SMILES, or whole
            # molecules to decompose. Apply the same anti-gaming filter.
            target: List[str] = []
            for s in fragments:
                m = Chem.MolFromSmiles(s) if isinstance(s, str) else s
                if m is None:
                    continue
                # Has dummy atoms? -> treat as an explicit BRICS fragment.
                has_dummy = any(a.GetAtomicNum() == 0 for a in m.GetAtoms())
                if has_dummy:
                    frag = Chem.MolToSmiles(m)
                    if _accept(frag):
                        target.append(frag)
                else:
                    for frag in _brics_decompose_cached(Chem.MolToSmiles(m)):
                        if _accept(frag):
                            target.append(frag)
            self.fragments: List[str] = list(dict.fromkeys(target))  # dedupe, keep order
            self.counts = Counter(self.fragments)
            self._supplied = True
        else:
            counts: Counter = Counter()
            for m in (mols or []):
                if m is None:
                    continue
                for frag in _brics_decompose_cached(Chem.MolToSmiles(m)):
                    if _accept(frag):
                        counts[frag] += 1
            # Deterministic ranking: by descending count, then fragment SMILES.
            ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            common = [f for f, c in ranked if c >= min_count]
            if not common:                  # nothing repeats -> fall back to ranked order
                common = [f for f, _ in ranked]
            self.fragments = common[:top_k]
            self.counts = counts
            self._supplied = False

        self._set = set(self.fragments)
        src = 'supplied' if self._supplied else 'mined'
        logger.info(f'BricsScaffoldSet: {len(self.fragments)} {src} BRICS fragments '
                    f'(mode={mode}, min_frag_atoms={min_frag_atoms})')

    @classmethod
    def from_scaffolds(cls, scaffold_smiles: List[str], mode: str = 'overlap',
                       min_frag_atoms: int = 4, stoplist=None) -> 'BricsScaffoldSet':
        """Build directly from BRICS-fragment OR whole-molecule SMILES."""
        return cls(fragments=scaffold_smiles, mode=mode,
                   min_frag_atoms=min_frag_atoms, stoplist=stoplist)

    def __len__(self) -> int:
        return len(self.fragments)

    def match(self, mol) -> float:
        if mol is None or not self._set:
            return 0.0
        try:
            canon = Chem.MolToSmiles(mol)
        except Exception:
            return 0.0
        cand = _brics_decompose_cached(canon)
        if not cand:
            return 0.0
        inter = self._set & cand
        if self.mode == 'binary':
            return 1.0 if inter else 0.0
        return len(inter) / max(1, len(cand))

    def match_smiles(self, smiles: str) -> float:
        return self.match(Chem.MolFromSmiles(smiles) if smiles else None)


# ============================================================================
# Combined (union) scaffold set
# ============================================================================

class CombinedScaffoldSet:
    """Union of >=1 scaffold-set members (any ScaffoldSet/BricsScaffoldSet).

    Type-agnostic: a molecule matching ANY member scores. `match` returns the
    max member score; `__len__` is the sum of member sizes.
    """

    def __init__(self, members: list):
        self.members = list(members)

    def __len__(self) -> int:
        return sum(len(m) for m in self.members)

    def match(self, mol) -> float:
        return max((m.match(mol) for m in self.members), default=0.0)

    def match_smiles(self, smiles: str) -> float:
        return self.match(Chem.MolFromSmiles(smiles) if smiles else None)
