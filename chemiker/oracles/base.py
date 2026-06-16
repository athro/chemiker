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


class RDKitOracle(BaseOracle):
    """Local, fast properties from RDKit. The dependency-free default oracle."""

    def __init__(self):
        self._sa = _load_sascorer()
        self._funcs = {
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
            self._funcs['sa'] = self._sa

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
