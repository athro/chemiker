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

from collections import Counter
from typing import List, Optional

from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator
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

    def __init__(self, mols, mode: str = 'exact', top_k: int = 20, min_count: int = 2):
        self.mode = mode
        self.generic = (mode == 'generic')

        counts: Counter = Counter()
        for m in mols:
            s = murcko_scaffold(m, self.generic)
            if s:
                counts[s] += 1
        ranked = counts.most_common()
        common = [s for s, c in ranked if c >= min_count]
        if not common:                      # nothing repeats -> fall back to most frequent
            common = [s for s, _ in ranked]
        self.scaffolds: List[str] = common[:top_k]
        self.counts = counts
        self._set = set(self.scaffolds)

        # fingerprints for 'similarity' mode
        self._gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._fps = []
        for s in self.scaffolds:
            sm = Chem.MolFromSmiles(s)
            if sm is not None and sm.GetNumAtoms() > 0:
                self._fps.append(self._gen.GetFingerprint(sm))

        top = ranked[0] if ranked else ('-', 0)
        logger.info(
            f'ScaffoldSet: {len(self.scaffolds)} common scaffolds kept '
            f'(mode={mode}, top_k={top_k}, min_count={min_count}); '
            f'{len(counts)} distinct, most common "{top[0]}" x{top[1]}')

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
