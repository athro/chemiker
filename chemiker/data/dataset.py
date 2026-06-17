"""
PyTorch Dataset and DataLoader utilities for molecular generation training.
"""

from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from loguru import logger

from chemiker.data.preprocessing import ProcessedMolecule


class MolecularDataset(Dataset):
    """
    PyTorch Dataset for molecular generation.

    Supports SMILES, SELFIES, and fingerprint representations.
    Provides attention masks and teacher-forcing label shifts for
    autoregressive training.
    """

    def __init__(
        self,
        processed_molecules: List[ProcessedMolecule],
        representation: str = 'smiles',
        max_length: Optional[int] = None,
        pad_token_id: int = 0,
        add_start_end: bool = True,
        start_token_id: int = 1,
        end_token_id: int = 2,
    ):
        """
        Args:
            processed_molecules: List of ProcessedMolecule objects
            representation: 'smiles', 'selfies', or 'fingerprint'
            max_length: Maximum sequence length (auto-calculated if None)
            pad_token_id: Token ID used for padding
            add_start_end: Wrap sequences with START / END tokens
            start_token_id: ID for START token
            end_token_id: ID for END token
        """
        self.molecules = processed_molecules
        self.representation = representation
        self.pad_token_id = pad_token_id
        self.add_start_end = add_start_end
        self.start_token_id = start_token_id
        self.end_token_id = end_token_id

        if max_length is None:
            max_length = self._compute_max_length()
        self.max_length = max_length

    def _compute_max_length(self) -> int:
        extra = 2 if self.add_start_end else 0
        if self.representation == 'smiles':
            return max(len(m.smiles_token_ids) for m in self.molecules) + extra
        elif self.representation == 'selfies':
            lengths = [
                len(m.selfies_token_ids)
                for m in self.molecules
                if m.selfies_token_ids
            ]
            return (max(lengths) if lengths else 0) + extra
        return 0

    def __len__(self) -> int:
        return len(self.molecules)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        mol = self.molecules[idx]

        if self.representation in ('smiles', 'selfies'):
            if self.representation == 'smiles':
                raw_ids = mol.smiles_token_ids
            else:
                if mol.selfies_token_ids is None:
                    raise ValueError(f'SELFIES not available for molecule {idx}')
                raw_ids = mol.selfies_token_ids

            if self.add_start_end:
                token_ids = [self.start_token_id] + list(raw_ids) + [self.end_token_id]
            else:
                token_ids = list(raw_ids)

            # Pad or truncate
            seq_len = len(token_ids)
            if seq_len < self.max_length:
                token_ids = token_ids + [self.pad_token_id] * (self.max_length - seq_len)
            else:
                token_ids = token_ids[:self.max_length]
                seq_len = self.max_length

            input_ids = torch.tensor(token_ids, dtype=torch.long)

            # Attention mask: 1 for real tokens, 0 for padding
            attention_mask = torch.zeros(self.max_length, dtype=torch.long)
            attention_mask[:min(seq_len, self.max_length)] = 1

            # Teacher-forcing labels: input shifted right
            # labels[i] = input_ids[i+1], with padding at the end
            labels = torch.full((self.max_length,), -100, dtype=torch.long)
            real_len = min(seq_len, self.max_length)
            if real_len > 1:
                labels[:real_len - 1] = input_ids[1:real_len]

            result = {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels,
                'smiles': mol.smiles,
            }

            if mol.fingerprint is not None:
                result['fingerprint'] = torch.tensor(mol.fingerprint, dtype=torch.float32)

            return result

        elif self.representation == 'fingerprint':
            return {
                'fingerprint': torch.tensor(mol.fingerprint, dtype=torch.float32),
                'smiles': mol.smiles,
            }

        else:
            raise ValueError(f'Unknown representation: {self.representation}')


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function with dynamic padding to the longest
    sequence in the batch (rather than the dataset-wide max_length).
    """
    keys = batch[0].keys()
    result = {}

    # Single batch-wide real length (max number of non-pad tokens), applied to
    # input_ids, attention_mask and labels alike so their shapes stay aligned.
    if 'attention_mask' in keys:
        max_len = int(max(item['attention_mask'].sum().item() for item in batch))
        max_len = max(max_len, 1)
    else:
        max_len = None

    for key in keys:
        if key == 'smiles':
            result['smiles'] = [item['smiles'] for item in batch]
            continue

        tensors = [item[key] for item in batch if item.get(key) is not None]
        if not tensors:
            continue

        if key in ('input_ids', 'attention_mask', 'labels') and max_len is not None:
            trimmed = [t[:max_len] for t in tensors]
            result[key] = torch.stack(trimmed)
        else:
            result[key] = torch.stack(tensors)

    return result


def create_dataloaders(
    train_data: List[ProcessedMolecule],
    val_data: List[ProcessedMolecule],
    test_data: List[ProcessedMolecule],
    batch_size: int = 64,
    num_workers: int = 0,
    representation: str = 'smiles',
    max_length: Optional[int] = None,
    use_dynamic_padding: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for train / val / test splits."""
    train_dataset = MolecularDataset(train_data, representation, max_length)
    val_dataset = MolecularDataset(val_data, representation, max_length)
    test_dataset = MolecularDataset(test_data, representation, max_length)

    cfn = collate_fn if use_dynamic_padding else None

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, collate_fn=cfn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=cfn,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=cfn,
    )
    return train_loader, val_loader, test_loader
