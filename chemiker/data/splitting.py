"""
Data splitting: random and scaffold-based train / val / test splits.
"""

from typing import List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from loguru import logger

from chemiker.data.preprocessing import ProcessedMolecule


class DataSplitter:
    """Split molecular data into train / val / test sets."""

    @staticmethod
    def random_split(
        molecules: List[ProcessedMolecule],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42,
    ) -> Tuple[List[ProcessedMolecule], List[ProcessedMolecule], List[ProcessedMolecule]]:
        """Random split."""
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            'Ratios must sum to 1'

        train, temp = train_test_split(
            molecules, train_size=train_ratio, random_state=random_seed
        )
        val_size = val_ratio / (val_ratio + test_ratio)
        val, test = train_test_split(
            temp, train_size=val_size, random_state=random_seed
        )
        logger.info(f'Split: {len(train)} train, {len(val)} val, {len(test)} test')
        return train, val, test

    @staticmethod
    def scaffold_split(
        molecules: List[ProcessedMolecule],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42,
    ) -> Tuple[List[ProcessedMolecule], List[ProcessedMolecule], List[ProcessedMolecule]]:
        """Scaffold-based split (different scaffolds in each set)."""
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            'Ratios must sum to 1'

        scaffold_to_mols: dict = {}
        for mol in molecules:
            scaffold = mol.scaffold or 'no_scaffold'
            scaffold_to_mols.setdefault(scaffold, []).append(mol)

        scaffolds = list(scaffold_to_mols.items())
        rng = np.random.RandomState(random_seed)
        rng.shuffle(scaffolds)

        train, val, test = [], [], []
        train_size = int(len(molecules) * train_ratio)
        val_size = int(len(molecules) * val_ratio)

        for _scaffold, mols in scaffolds:
            if len(train) < train_size:
                train.extend(mols)
            elif len(val) < val_size:
                val.extend(mols)
            else:
                test.extend(mols)

        logger.info(f'Scaffold split: {len(train)} train, {len(val)} val, {len(test)} test')
        return train, val, test
