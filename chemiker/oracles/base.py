"""
Property oracles: compute named molecular properties used as RL objectives /
constraints. An oracle returns RAW property values; reward shaping (desirability,
goal, weight) is applied by the RewardFunction.
"""

import os
import sys
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from rdkit import Chem
from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdMolDescriptors
from loguru import logger


class BaseOracle(ABC):
    """Computes named properties for a molecule (raw values)."""

    @abstractmethod
    def supports(self, name: str) -> bool:
        ...

    @abstractmethod
    def compute(self, name: str, smiles: str, mol: Optional[Chem.Mol] = None) -> Optional[float]:
        """Return the raw property value, or None if it can't be computed."""
        ...


def _load_sascorer():
    """RDKit Contrib SA score (returns a callable or None)."""
    try:
        from rdkit.Chem import RDConfig
        sa_path = os.path.join(RDConfig.RDContribDir, 'SA_Score')
        if sa_path not in sys.path:
            sys.path.append(sa_path)
        import sascorer
        return sascorer.calculateScore
    except Exception as e:  # pragma: no cover
        logger.warning(f'SA score unavailable: {e}')
        return None


def largest_conjugated_system(mol: Chem.Mol) -> float:
    """
    Size (atom count) of the largest connected system of conjugated bonds.

    Union-find over every bond whose ``GetIsConjugated()`` is True; the returned
    value is the number of atoms in the biggest resulting component (0 when the
    molecule has no conjugated bond). This is the descriptor that actually tracks
    a chromophore's extent: octinoxate 12, biphenyl 12, benzene 6, hexane 0, and
    avobenzone 9 — the sp3 methylene of the beta-diketone SPLITS the system.
    """
    n = mol.GetNumAtoms()
    if n == 0:
        return 0.0
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    in_system = [False] * n
    for bond in mol.GetBonds():
        if bond.GetIsConjugated():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            union(i, j)
            in_system[i] = True
            in_system[j] = True

    sizes: Dict[int, int] = {}
    for a in range(n):
        if in_system[a]:
            r = find(a)
            sizes[r] = sizes.get(r, 0) + 1
    return float(max(sizes.values())) if sizes else 0.0


def num_conjugated_bonds(mol: Chem.Mol) -> float:
    """Count of bonds flagged conjugated by RDKit."""
    return float(sum(1 for b in mol.GetBonds() if b.GetIsConjugated()))


def frac_conjugated_bonds(mol: Chem.Mol) -> float:
    """Fraction of bonds that are conjugated (0 when the molecule has no bonds)."""
    nb = mol.GetNumBonds()
    if nb == 0:
        return 0.0
    return num_conjugated_bonds(mol) / nb


def frac_aromatic_atoms(mol: Chem.Mol) -> float:
    """Fraction of atoms that are aromatic (0 when the molecule has no atoms)."""
    n = mol.GetNumAtoms()
    if n == 0:
        return 0.0
    return float(sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())) / n


class RDKitOracle(BaseOracle):
    """Local, fast properties from RDKit. The dependency-free default oracle."""

    def __init__(self):
        self._sa = _load_sascorer()
        # 13 hand-written aliases (short, back-compatible names). These are kept
        # ON TOP of the auto-registered RDKit descriptor list below, so existing
        # objective names never change meaning.
        hand_written = {
            'qed': QED.qed,
            'logp': Crippen.MolLogP,
            'molecular_weight': Descriptors.MolWt,
            'mw': Descriptors.MolWt,
            'tpsa': rdMolDescriptors.CalcTPSA,
            'hbd': Lipinski.NumHDonors,
            'hba': Lipinski.NumHAcceptors,
            'rotatable_bonds': Lipinski.NumRotatableBonds,
            'num_rings': rdMolDescriptors.CalcNumRings,
            'num_aromatic_rings': rdMolDescriptors.CalcNumAromaticRings,
            'fraction_csp3': Lipinski.FractionCSP3,
            'num_heavy_atoms': lambda m: m.GetNumHeavyAtoms(),
        }
        if self._sa is not None:
            hand_written['sa'] = self._sa

        # Auto-register the entire RDKit descriptor catalogue (MolMR, all fr_*
        # fragment counts, NumRadicalElectrons, NumHeteroatoms, VSA families, ...).
        # Descriptors._descList is a list of (name, fn) pairs, fn taking a Mol.
        auto = {name: fn for name, fn in Descriptors._descList}

        # Conjugation / aromaticity helpers (chromophore-extent descriptors).
        extra = {
            'largest_conjugated_system': largest_conjugated_system,
            'num_conjugated_bonds': num_conjugated_bonds,
            'frac_conjugated_bonds': frac_conjugated_bonds,
            'frac_aromatic_atoms': frac_aromatic_atoms,
        }

        # Precedence: auto (base) < hand-written aliases < conjugation helpers.
        # Hand-written names win over any colliding auto name (e.g. 'qed').
        self._funcs = {**auto, **hand_written, **extra}

    def supports(self, name: str) -> bool:
        return name in self._funcs

    def available_properties(self) -> List[str]:
        return sorted(self._funcs)

    def compute(self, name: str, smiles: str, mol: Optional[Chem.Mol] = None) -> Optional[float]:
        fn = self._funcs.get(name)
        if fn is None:
            raise KeyError(f"RDKitOracle has no property '{name}'. "
                           f"Available: {self.available_properties()}")
        if mol is None:
            mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        try:
            return float(fn(mol))
        except Exception as e:
            logger.debug(f'Property {name} failed for {smiles}: {e}')
            return None
