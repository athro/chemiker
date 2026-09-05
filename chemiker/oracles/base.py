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
        # Register ALL RDKit descriptors first so curated names below win.
        self._funcs = {}
        for _name, _fn in Descriptors._descList:
            self._funcs[_name] = _fn
        # Curated entries take precedence (overwrite any _descList collisions).
        self._funcs.update({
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
            'largest_conjugated_system': self._largest_conjugated_system,
            'conjugation_fraction': self._conjugation_fraction,
            'aromatic_fraction': self._aromatic_fraction,
            # Phase-1a engine descriptors (kept alongside the Stage-2 names above:
            # these use BOND / ALL-ATOM denominators, the *_fraction pair uses HEAVY
            # atoms, so they are different measures and both stay).
            'num_conjugated_bonds': num_conjugated_bonds,
            'frac_conjugated_bonds': frac_conjugated_bonds,
            'frac_aromatic_atoms': frac_aromatic_atoms,
        })
        if self._sa is not None:
            self._funcs['sa'] = self._sa

    @staticmethod
    def _largest_conjugated_system(mol: Chem.Mol) -> int:
        """Number of atoms in the largest connected component of conjugated bonds.

        Union-find over the atom indices touched by conjugated bonds. Returns 0
        if the molecule has no conjugated bonds.
        """
        parent: Dict[int, int] = {}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            parent.setdefault(a, a)
            parent.setdefault(b, b)
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for bond in mol.GetBonds():
            if bond.GetIsConjugated():
                union(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if not parent:
            return 0
        from collections import Counter
        comps = Counter(find(x) for x in parent)
        return max(comps.values())

    @staticmethod
    def _conjugation_fraction(mol: Chem.Mol) -> float:
        """Fraction of heavy atoms participating in >=1 conjugated bond."""
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy == 0:
            return 0.0
        atoms = set()
        for bond in mol.GetBonds():
            if bond.GetIsConjugated():
                atoms.add(bond.GetBeginAtomIdx())
                atoms.add(bond.GetEndAtomIdx())
        return len(atoms) / n_heavy

    @staticmethod
    def _aromatic_fraction(mol: Chem.Mol) -> float:
        """Fraction of heavy atoms that are aromatic."""
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy == 0:
            return 0.0
        n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
        return n_arom / n_heavy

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
