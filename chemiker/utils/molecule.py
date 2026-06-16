"""
Molecular utilities: validation, standardization, and property calculation.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
import numpy as np
from rdkit import Chem
from rdkit.Chem import (
    Descriptors, Lipinski, Crippen, MolSurf,
    rdMolDescriptors, AllChem, SaltRemover, MolStandardize
)
from rdkit.Chem.MolStandardize import rdMolStandardize
from loguru import logger


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class MoleculeProperties:
    """Container for calculated molecular properties."""
    # Basic properties
    molecular_weight: float
    exact_mass: float
    num_atoms: int
    num_heavy_atoms: int

    # Lipinski's Rule of Five
    logp: float
    hbd: int  # H-bond donors
    hba: int  # H-bond acceptors

    # Additional drug-like properties
    tpsa: float  # Topological Polar Surface Area
    num_rotatable_bonds: int
    num_aromatic_rings: int
    num_rings: int
    num_heteroatoms: int

    # Complexity metrics
    fraction_csp3: float
    num_aliphatic_rings: int
    num_saturated_rings: int

    # Electronic properties
    molar_refractivity: float

    # Validity flags
    is_valid: bool = True
    validation_errors: Optional[List[str]] = None


# ============================================================================
# Molecule Validator
# ============================================================================

class MoleculeValidator:
    """Validates molecules according to Lipinski's Rule of Five and custom filters."""

    def __init__(
        self,
        mw_range: Tuple[float, float] = (100, 900),
        logp_range: Tuple[float, float] = (-3, 7),
        hbd_max: int = 5,
        hba_max: int = 10,
        tpsa_max: float = 140,
        rotatable_bonds_max: int = 10,
        num_rings_range: Tuple[int, int] = (0, 6),
        check_valence: bool = True,
        check_aromaticity: bool = True,
        allow_radical: bool = False
    ):
        self.mw_range = mw_range
        self.logp_range = logp_range
        self.hbd_max = hbd_max
        self.hba_max = hba_max
        self.tpsa_max = tpsa_max
        self.rotatable_bonds_max = rotatable_bonds_max
        self.num_rings_range = num_rings_range
        self.check_valence = check_valence
        self.check_aromaticity = check_aromaticity
        self.allow_radical = allow_radical

    def validate(self, mol: Chem.Mol) -> Tuple[bool, List[str]]:
        """
        Validate molecule against all criteria.

        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        if mol is None:
            return False, ['Invalid molecule object (None)']

        errors = []

        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            errors.append(f'Sanitization failed: {str(e)}')
            return False, errors

        if self.check_valence:
            for atom in mol.GetAtoms():
                try:
                    if atom.GetExplicitValence() + atom.GetImplicitValence() < 0:
                        errors.append(f'Invalid valence for atom {atom.GetSymbol()}')
                except Exception:
                    pass

        if not self.allow_radical:
            for atom in mol.GetAtoms():
                if atom.GetNumRadicalElectrons() > 0:
                    errors.append('Molecule contains radical electrons')
                    break

        props = self._calculate_filter_properties(mol)

        if not (self.mw_range[0] <= props['mw'] <= self.mw_range[1]):
            errors.append(f'MW {props["mw"]:.2f} outside range {self.mw_range}')

        if not (self.logp_range[0] <= props['logp'] <= self.logp_range[1]):
            errors.append(f'LogP {props["logp"]:.2f} outside range {self.logp_range}')

        if props['hbd'] > self.hbd_max:
            errors.append(f'HBD {props["hbd"]} exceeds max {self.hbd_max}')

        if props['hba'] > self.hba_max:
            errors.append(f'HBA {props["hba"]} exceeds max {self.hba_max}')

        if props['tpsa'] > self.tpsa_max:
            errors.append(f'TPSA {props["tpsa"]:.2f} exceeds max {self.tpsa_max}')

        if props['rotatable_bonds'] > self.rotatable_bonds_max:
            errors.append(f'Rotatable bonds {props["rotatable_bonds"]} exceeds max {self.rotatable_bonds_max}')

        if not (self.num_rings_range[0] <= props['num_rings'] <= self.num_rings_range[1]):
            errors.append(f'Number of rings {props["num_rings"]} outside range {self.num_rings_range}')

        is_valid = len(errors) == 0
        return is_valid, errors

    def _calculate_filter_properties(self, mol: Chem.Mol) -> Dict:
        return {
            'mw': Descriptors.MolWt(mol),
            'logp': Crippen.MolLogP(mol),
            'hbd': Lipinski.NumHDonors(mol),
            'hba': Lipinski.NumHAcceptors(mol),
            'tpsa': MolSurf.TPSA(mol),
            'rotatable_bonds': Lipinski.NumRotatableBonds(mol),
            'num_rings': Lipinski.RingCount(mol),
        }

    def check_lipinski(self, mol: Chem.Mol) -> Tuple[bool, int]:
        """
        Check Lipinski's Rule of Five.

        Returns:
            Tuple of (passes_rule, number_of_violations)
        """
        violations = 0
        if Descriptors.MolWt(mol) > 500:
            violations += 1
        if Crippen.MolLogP(mol) > 5:
            violations += 1
        if Lipinski.NumHDonors(mol) > 5:
            violations += 1
        if Lipinski.NumHAcceptors(mol) > 10:
            violations += 1
        passes = violations <= 1
        return passes, violations


# ============================================================================
# Molecule Standardizer
# ============================================================================

class MoleculeStandardizer:
    """
    Standardizes molecules through normalization steps:
    salt removal, charge neutralization, tautomer canonicalization, fragment handling.
    """

    def __init__(
        self,
        remove_salts: bool = True,
        neutralize_charges: bool = True,
        canonicalize_tautomer: bool = True,
        remove_stereochemistry: bool = False,
        keep_largest_fragment: bool = True,
        min_fragment_size: int = 5
    ):
        self.remove_salts = remove_salts
        self.neutralize_charges = neutralize_charges
        self.canonicalize_tautomer = canonicalize_tautomer
        self.remove_stereochemistry = remove_stereochemistry
        self.keep_largest_fragment = keep_largest_fragment
        self.min_fragment_size = min_fragment_size

        self.salt_remover = SaltRemover.SaltRemover()
        self.uncharger = rdMolStandardize.Uncharger()
        self.tautomer_enumerator = rdMolStandardize.TautomerEnumerator()
        self.tautomer_enumerator.SetMaxTautomers(100)

    def standardize(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        """Apply full standardization pipeline to molecule."""
        if mol is None:
            return None

        try:
            mol = Chem.Mol(mol)
            Chem.SanitizeMol(mol)

            if self.remove_salts:
                mol = self._remove_salts(mol)
                if mol is None:
                    return None

            if self.keep_largest_fragment:
                mol = self._keep_largest_fragment(mol)
                if mol is None:
                    return None

            if self.neutralize_charges:
                mol = self._neutralize(mol)

            if self.canonicalize_tautomer:
                mol = self._canonicalize_tautomer(mol)

            if self.remove_stereochemistry:
                mol = self._remove_stereochemistry(mol)

            Chem.SanitizeMol(mol)
            return mol

        except Exception as e:
            logger.warning(f'Standardization failed: {e}')
            return None

    def _remove_salts(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        try:
            return self.salt_remover.StripMol(mol)
        except Exception as e:
            logger.debug(f'Salt removal failed: {e}')
            return mol

    def _keep_largest_fragment(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if len(frags) == 0:
            return None
        frags = [f for f in frags if f.GetNumAtoms() >= self.min_fragment_size]
        if len(frags) == 0:
            return None
        largest_frag = max(frags, key=lambda f: f.GetNumAtoms())
        try:
            Chem.SanitizeMol(largest_frag)
            return largest_frag
        except Exception as e:
            logger.debug(f'Fragment sanitization failed: {e}')
            return None

    def _neutralize(self, mol: Chem.Mol) -> Chem.Mol:
        try:
            return self.uncharger.uncharge(mol)
        except Exception as e:
            logger.debug(f'Charge neutralization failed: {e}')
            return mol

    def _canonicalize_tautomer(self, mol: Chem.Mol) -> Chem.Mol:
        try:
            return self.tautomer_enumerator.Canonicalize(mol)
        except Exception as e:
            logger.debug(f'Tautomer canonicalization failed: {e}')
            return mol

    def _remove_stereochemistry(self, mol: Chem.Mol) -> Chem.Mol:
        Chem.RemoveStereochemistry(mol)
        return mol


# ============================================================================
# Property Calculator
# ============================================================================

class PropertyCalculator:
    """Calculates comprehensive molecular properties."""

    @staticmethod
    def calculate_properties(mol: Chem.Mol) -> MoleculeProperties:
        """Calculate all molecular properties."""
        try:
            return MoleculeProperties(
                molecular_weight=Descriptors.MolWt(mol),
                exact_mass=Descriptors.ExactMolWt(mol),
                num_atoms=mol.GetNumAtoms(),
                num_heavy_atoms=Lipinski.HeavyAtomCount(mol),
                logp=Crippen.MolLogP(mol),
                hbd=Lipinski.NumHDonors(mol),
                hba=Lipinski.NumHAcceptors(mol),
                tpsa=MolSurf.TPSA(mol),
                num_rotatable_bonds=Lipinski.NumRotatableBonds(mol),
                num_aromatic_rings=Lipinski.NumAromaticRings(mol),
                num_rings=Lipinski.RingCount(mol),
                num_heteroatoms=Lipinski.NumHeteroatoms(mol),
                fraction_csp3=Lipinski.FractionCSP3(mol),
                num_aliphatic_rings=Lipinski.NumAliphaticRings(mol),
                num_saturated_rings=Lipinski.NumSaturatedRings(mol),
                molar_refractivity=Crippen.MolMR(mol),
                is_valid=True,
                validation_errors=None,
            )

        except Exception as e:
            logger.error(f'Property calculation failed: {e}')
            return MoleculeProperties(
                molecular_weight=0, exact_mass=0, num_atoms=0, num_heavy_atoms=0,
                logp=0, hbd=0, hba=0, tpsa=0, num_rotatable_bonds=0,
                num_aromatic_rings=0, num_rings=0, num_heteroatoms=0,
                fraction_csp3=0, num_aliphatic_rings=0, num_saturated_rings=0,
                molar_refractivity=0,
                is_valid=False,
                validation_errors=[str(e)],
            )

    @staticmethod
    def calculate_descriptors(
        mol: Chem.Mol,
        descriptor_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Calculate specific RDKit descriptors."""
        if descriptor_names is None:
            descriptor_names = [desc[0] for desc in Descriptors._descList]

        descriptors = {}
        for name in descriptor_names:
            try:
                desc_func = getattr(Descriptors, name)
                descriptors[name] = desc_func(mol)
            except Exception as e:
                logger.debug(f'Failed to calculate descriptor {name}: {e}')
                descriptors[name] = np.nan
        return descriptors


# ============================================================================
# Utility Functions
# ============================================================================

def smiles_to_mol(smiles: str, sanitize: bool = True) -> Optional[Chem.Mol]:
    """Convert SMILES string to RDKit molecule."""
    try:
        return Chem.MolFromSmiles(smiles, sanitize=sanitize)
    except Exception as e:
        logger.debug(f'Failed to parse SMILES \'{smiles}\': {e}')
        return None


def mol_to_smiles(
    mol: Chem.Mol,
    canonical: bool = True,
    isomeric: bool = True
) -> Optional[str]:
    """Convert RDKit molecule to SMILES string."""
    try:
        return Chem.MolToSmiles(mol, canonical=canonical, isomericSmiles=isomeric)
    except Exception as e:
        logger.debug(f'Failed to convert molecule to SMILES: {e}')
        return None


def calculate_scaffold(mol: Chem.Mol) -> Optional[str]:
    """Calculate Bemis-Murcko scaffold."""
    try:
        from rdkit.Chem.Scaffolds import MurckoScaffold
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except Exception as e:
        logger.debug(f'Failed to calculate scaffold: {e}')
        return None
