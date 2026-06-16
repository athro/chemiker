"""
I/O utilities for reading and writing molecular data files.
"""

from pathlib import Path
from typing import List, Optional, Iterator
from loguru import logger


def read_smiles_file(
    filepath: str | Path,
    delimiter: str = '\n',
    skip_header: bool = False
) -> List[str]:
    """
    Read SMILES strings from a text file (one per line).

    Args:
        filepath: Path to the file
        delimiter: Line delimiter
        skip_header: Skip the first line

    Returns:
        List of SMILES strings
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f'File not found: {filepath}')

    smiles_list = []
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            if skip_header and i == 0:
                continue
            smi = line.strip()
            if smi:
                smiles_list.append(smi)

    logger.info(f'Read {len(smiles_list)} SMILES from {filepath}')
    return smiles_list


def write_smiles_file(
    smiles_list: List[str],
    filepath: str | Path,
    header: Optional[str] = None
) -> None:
    """
    Write SMILES strings to a text file (one per line).

    Args:
        smiles_list: List of SMILES strings
        filepath: Output file path
        header: Optional header line
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        if header:
            f.write(header + '\n')
        for smi in smiles_list:
            f.write(smi + '\n')

    logger.info(f'Wrote {len(smiles_list)} SMILES to {filepath}')


def read_smiles_csv(
    filepath: str | Path,
    smiles_column: str = 'smiles',
    delimiter: str = ','
) -> List[str]:
    """
    Read SMILES from a CSV file.

    Args:
        filepath: Path to CSV file
        smiles_column: Name of the SMILES column
        delimiter: CSV delimiter

    Returns:
        List of SMILES strings
    """
    import pandas as pd

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f'File not found: {filepath}')

    df = pd.read_csv(filepath, delimiter=delimiter)
    if smiles_column not in df.columns:
        raise ValueError(f'Column \'{smiles_column}\' not found. Available: {list(df.columns)}')

    smiles_list = df[smiles_column].dropna().tolist()
    logger.info(f'Read {len(smiles_list)} SMILES from {filepath}')
    return smiles_list
