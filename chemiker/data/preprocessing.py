"""
Data preprocessing pipeline: multi-representation generation, augmentation, caching.
"""

from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field
import pickle

import numpy as np
from rdkit import Chem
from loguru import logger
from tqdm import tqdm

from chemiker.utils.molecule import calculate_scaffold
from chemiker.tokenizers import get_tokenizer
from chemiker.representations.fingerprints import FingerprintGenerator
from chemiker.data.loaders import MoleculeData


@dataclass
class ProcessedMolecule:
    """Container for fully processed molecule data."""
    smiles: str
    smiles_tokens: List[str]
    smiles_token_ids: List[int]
    selfies: Optional[str] = None
    selfies_tokens: Optional[List[str]] = None
    selfies_token_ids: Optional[List[int]] = None
    fingerprint: Optional[np.ndarray] = None
    properties: Optional[Dict] = None
    scaffold: Optional[str] = None
    mol_id: Optional[str] = None
    inchikey: Optional[str] = None       # draw-time key (target exclusion + novelty record)


class MolecularDataPreprocessor:
    """
    Preprocesses molecular data for training.

    Generates multiple representations (SMILES, SELFIES, fingerprints),
    augments data, and calculates scaffolds for splitting.
    """

    def __init__(
        self,
        use_selfies: bool = False,
        fingerprint_type: str = 'morgan',
        fingerprint_params: Optional[Dict] = None,
        augment_smiles: bool = True,
        num_augmentations: int = 5,
        cache_dir: Optional[Path] = None,
    ):
        self.use_selfies = use_selfies
        self.fingerprint_type = fingerprint_type
        self.fingerprint_params = fingerprint_params or {'radius': 2, 'n_bits': 2048}
        self.augment_smiles = augment_smiles
        self.num_augmentations = num_augmentations
        self.cache_dir = Path(cache_dir) if cache_dir else Path('./data/cache')
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.smiles_tokenizer = get_tokenizer('smiles', canonical=True, isomeric=True)
        self.selfies_tokenizer = get_tokenizer('selfies') if use_selfies else None
        self.fp_generator = FingerprintGenerator()

    def preprocess_molecule(
        self, mol_data: MoleculeData, include_augmentations: bool = False
    ) -> List[ProcessedMolecule]:
        """Preprocess a single molecule (returns multiple if augmented)."""
        results = []
        smiles_variants = [mol_data.smiles]

        if include_augmentations and self.augment_smiles:
            augmented = self.smiles_tokenizer.augment(
                mol_data.smiles, n=self.num_augmentations
            )
            smiles_variants.extend(augmented)

        for smiles in smiles_variants:
            try:
                smiles_enc = self.smiles_tokenizer.encode(smiles, validate=False)
                if not smiles_enc.is_valid:
                    continue

                selfies = selfies_tokens = selfies_token_ids = None
                if self.use_selfies and self.selfies_tokenizer is not None:
                    selfies_enc = self.selfies_tokenizer.encode(smiles)
                    if selfies_enc.is_valid:
                        selfies = selfies_enc.sequence
                        selfies_tokens = selfies_enc.tokens
                        selfies_token_ids = selfies_enc.token_ids

                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    continue

                fp_result = self.fp_generator.generate_morgan(mol, **self.fingerprint_params)
                scaffold = calculate_scaffold(mol)

                results.append(ProcessedMolecule(
                    smiles=smiles,
                    smiles_tokens=smiles_enc.tokens,
                    smiles_token_ids=smiles_enc.token_ids,
                    selfies=selfies,
                    selfies_tokens=selfies_tokens,
                    selfies_token_ids=selfies_token_ids,
                    fingerprint=fp_result.fingerprint,
                    properties=mol_data.properties,
                    scaffold=scaffold,
                    mol_id=mol_data.mol_id,
                ))

            except Exception as e:
                logger.debug(f'Failed to preprocess molecule: {e}')
                continue

        return results

    def preprocess_batch(
        self,
        molecules: List[MoleculeData],
        include_augmentations: bool = False,
        show_progress: bool = True,
    ) -> List[ProcessedMolecule]:
        """Preprocess a batch of molecules."""
        all_processed = []
        iterator = tqdm(molecules, desc='Preprocessing molecules') if show_progress else molecules
        for mol_data in iterator:
            processed = self.preprocess_molecule(mol_data, include_augmentations)
            all_processed.extend(processed)
        logger.info(
            f'Preprocessed {len(all_processed)} molecule representations '
            f'from {len(molecules)} molecules'
        )
        return all_processed

    def save_processed(self, processed_molecules: List[ProcessedMolecule], output_path: str | Path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            pickle.dump(processed_molecules, f)
        logger.info(f'Saved {len(processed_molecules)} processed molecules to {output_path}')

    def load_processed(self, input_path: str | Path) -> List[ProcessedMolecule]:
        with open(input_path, 'rb') as f:
            processed_molecules = pickle.load(f)
        logger.info(f'Loaded {len(processed_molecules)} processed molecules from {input_path}')
        return processed_molecules
