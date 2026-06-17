"""
Chemical data loaders for CSV, SDF, PubChem, and ChEMBL.
"""

from pathlib import Path
from typing import List, Dict, Optional, Iterator
from dataclasses import dataclass
from abc import ABC, abstractmethod
import gzip
import os
import random
import time

import pandas as pd
from rdkit import Chem
from loguru import logger
from tqdm import tqdm

from chemiker.utils.molecule import (
    MoleculeValidator,
    MoleculeStandardizer,
    PropertyCalculator,
    smiles_to_mol,
    mol_to_smiles,
)


@dataclass
class MoleculeData:
    """Container for molecule data."""
    smiles: str
    mol_id: Optional[str] = None
    name: Optional[str] = None
    properties: Optional[Dict] = None
    source: Optional[str] = None
    is_valid: bool = True
    error_message: Optional[str] = None


class BaseDataLoader(ABC):
    """Abstract base class for chemical data loaders."""

    def __init__(
        self,
        standardize: bool = True,
        validate: bool = True,
        calculate_properties: bool = True,
        cache_dir: Optional[Path] = None,
        standardizer_kwargs: Optional[Dict] = None,
    ):
        self.standardize = standardize
        self.validate = validate
        self.calculate_properties = calculate_properties
        self.cache_dir = Path(cache_dir) if cache_dir else Path('./data/cache')
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.validator = MoleculeValidator() if validate else None
        # standardizer_kwargs lets callers drop the expensive tautomer
        # canonicalization (canonicalize_tautomer=False) for fast bulk loading.
        self.standardizer = (
            MoleculeStandardizer(**(standardizer_kwargs or {})) if standardize else None
        )
        self.property_calculator = PropertyCalculator() if calculate_properties else None

    @abstractmethod
    def load(self) -> Iterator[MoleculeData]:
        """Yield MoleculeData objects from the data source."""
        ...

    def process_molecule(
        self,
        smiles: str,
        mol_id: Optional[str] = None,
        name: Optional[str] = None,
        properties: Optional[Dict] = None,
    ) -> Optional[MoleculeData]:
        """Process a single molecule through standardization and validation."""
        try:
            mol = smiles_to_mol(smiles)
            if mol is None:
                return MoleculeData(
                    smiles=smiles, mol_id=mol_id, name=name,
                    is_valid=False, error_message='Failed to parse SMILES',
                )

            if self.standardize:
                mol = self.standardizer.standardize(mol)
                if mol is None:
                    return MoleculeData(
                        smiles=smiles, mol_id=mol_id, name=name,
                        is_valid=False, error_message='Standardization failed',
                    )
                smiles = mol_to_smiles(mol)

            if self.validate:
                is_valid, errors = self.validator.validate(mol)
                if not is_valid:
                    return MoleculeData(
                        smiles=smiles, mol_id=mol_id, name=name,
                        is_valid=False, error_message='; '.join(errors),
                    )

            if self.calculate_properties:
                if properties is None:
                    properties = {}
                mol_props = self.property_calculator.calculate_properties(mol)
                properties.update({
                    'molecular_weight': mol_props.molecular_weight,
                    'logp': mol_props.logp,
                    'hbd': mol_props.hbd,
                    'hba': mol_props.hba,
                    'tpsa': mol_props.tpsa,
                    'num_rotatable_bonds': mol_props.num_rotatable_bonds,
                    'num_rings': mol_props.num_rings,
                })

            return MoleculeData(
                smiles=smiles, mol_id=mol_id, name=name,
                properties=properties, is_valid=True,
            )

        except Exception as e:
            logger.debug(f'Molecule processing failed: {e}')
            return MoleculeData(
                smiles=smiles, mol_id=mol_id, name=name,
                is_valid=False, error_message=str(e),
            )


# ============================================================================
# File-Based Loaders
# ============================================================================

class CSVDataLoader(BaseDataLoader):
    """Load molecules from a CSV file."""

    def __init__(
        self,
        filepath: str | Path,
        smiles_column: str = 'smiles',
        id_column: Optional[str] = None,
        name_column: Optional[str] = None,
        property_columns: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filepath = Path(filepath)
        self.smiles_column = smiles_column
        self.id_column = id_column
        self.name_column = name_column
        self.property_columns = property_columns or []

    def load(self) -> Iterator[MoleculeData]:
        logger.info(f'Loading molecules from {self.filepath}')
        chunk_size = 10000
        total_processed = 0
        total_valid = 0

        for chunk in pd.read_csv(self.filepath, chunksize=chunk_size):
            for _, row in chunk.iterrows():
                smiles = row[self.smiles_column]
                mol_id = row[self.id_column] if self.id_column else None
                name = row[self.name_column] if self.name_column else None
                properties = {col: row[col] for col in self.property_columns if col in row}

                mol_data = self.process_molecule(smiles, mol_id, name, properties)
                total_processed += 1
                if mol_data and mol_data.is_valid:
                    total_valid += 1
                    yield mol_data

            logger.debug(f'Processed {total_processed} molecules, {total_valid} valid')

        logger.info(f'Completed loading: {total_valid}/{total_processed} valid molecules')


class SDFDataLoader(BaseDataLoader):
    """
    Load molecules from an SDF file.

    Supports plain ``.sdf`` and gzip-compressed ``.sdf.gz`` (streamed, so large
    PubChem/ChEMBL dumps never have to be decompressed or held in memory).

    Args:
        filepath: path to a .sdf or .sdf.gz file
        id_property / name_property: SD tags to use as molecule id / name
            (e.g. ``PUBCHEM_COMPOUND_CID`` / ``PUBCHEM_IUPAC_NAME``)
        smiles_property: if given, take SMILES from this SD tag instead of
            re-deriving it from coordinates (e.g. ``PUBCHEM_SMILES``)
        property_names: SD tags to copy into MoleculeData.properties
        limit: stop after yielding this many valid molecules (None = all)
    """

    def __init__(
        self,
        filepath: str | Path,
        id_property: Optional[str] = None,
        name_property: Optional[str] = None,
        smiles_property: Optional[str] = None,
        property_names: Optional[List[str]] = None,
        limit: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filepath = Path(filepath)
        self.id_property = id_property
        self.name_property = name_property
        self.smiles_property = smiles_property
        self.property_names = property_names or []
        self.limit = limit

    def _make_supplier(self):
        """Return an iterator of RDKit mols, transparently handling gzip."""
        if str(self.filepath).endswith('.gz'):
            stream = gzip.open(self.filepath, 'rb')
            return Chem.ForwardSDMolSupplier(stream, removeHs=True, sanitize=True)
        return Chem.SDMolSupplier(str(self.filepath))

    def load(self) -> Iterator[MoleculeData]:
        logger.info(f'Loading molecules from {self.filepath}'
                    + (f' (limit={self.limit})' if self.limit else ''))
        supplier = self._make_supplier()
        total_processed = 0
        total_valid = 0

        for mol in supplier:
            if self.limit is not None and total_valid >= self.limit:
                break
            if mol is None:
                continue
            total_processed += 1

            if self.smiles_property and mol.HasProp(self.smiles_property):
                smiles = mol.GetProp(self.smiles_property)
            else:
                smiles = mol_to_smiles(mol)
            if not smiles:
                continue

            mol_id = mol.GetProp(self.id_property) if self.id_property and mol.HasProp(self.id_property) else None
            name = mol.GetProp(self.name_property) if self.name_property and mol.HasProp(self.name_property) else None
            properties = {}
            for prop_name in self.property_names:
                if mol.HasProp(prop_name):
                    properties[prop_name] = mol.GetProp(prop_name)

            mol_data = self.process_molecule(smiles, mol_id, name, properties)
            if mol_data and mol_data.is_valid:
                total_valid += 1
                yield mol_data

            if total_processed % 10000 == 0:
                logger.debug(f'Processed {total_processed} molecules, {total_valid} valid')

        logger.info(f'Completed loading: {total_valid}/{total_processed} valid molecules')


class SmilesFileLoader(BaseDataLoader):
    """
    Load molecules from a flat SMILES (``.smi``) file.

    Each line holds a SMILES and (optionally) an id, whitespace/tab separated,
    with no header — e.g. PubChem's ``SMILES<TAB>CID`` dumps.

    Designed for very large files: it never reads the whole file. Sampling modes:
        - ``head``    : first ``limit`` molecules (fast, but biased to file order)
        - ``random``  : seek to random byte offsets so the sample is spread across
                        the whole file (representative; slight bias toward longer
                        lines)
        - ``indexed`` : use a prebuilt byte-offset index (SmilesIndex) for FAST,
                        exactly-uniform random access — best for repeated resampling
                        of huge corpora. Builds/caches the index on first use. With
                        standardize/validate/properties all off (e.g. a pre-cleaned
                        corpus) sampling is parse-free.

    Args:
        filepath: path to the .smi file
        smiles_col / id_col: 0-based column indices (PubChem: smiles=0, id=1)
        delimiter: column separator (None = any whitespace)
        limit: number of valid molecules to yield (None = all; head mode only)
        sample: 'head', 'random', or 'indexed'
        seed: RNG seed for 'random'/'indexed' sampling
        index_validate: build the index with an RDKit validity pass (drop invalid).
            Leave False for corpora already cleaned (e.g. by download_zinc.py).
    """

    def __init__(
        self,
        filepath: str | Path,
        smiles_col: int = 0,
        id_col: Optional[int] = 1,
        delimiter: Optional[str] = None,
        limit: Optional[int] = None,
        sample: str = 'head',
        seed: int = 42,
        index_validate: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filepath = Path(filepath)
        self.smiles_col = smiles_col
        self.id_col = id_col
        self.delimiter = delimiter
        self.limit = limit
        if sample not in ('head', 'random', 'indexed'):
            raise ValueError("sample must be 'head', 'random', or 'indexed'")
        self.sample = sample
        self.seed = seed
        self.index_validate = index_validate

    def _parse(self, line: str):
        """Return (smiles, mol_id) from a raw line, or (None, None)."""
        line = line.strip()
        if not line:
            return None, None
        parts = line.split(self.delimiter) if self.delimiter else line.split()
        if len(parts) <= self.smiles_col:
            return None, None
        smiles = parts[self.smiles_col]
        mol_id = parts[self.id_col] if (self.id_col is not None and len(parts) > self.id_col) else None
        return smiles, mol_id

    def load(self) -> Iterator[MoleculeData]:
        if self.sample == 'indexed':
            yield from self._load_indexed()
        elif self.sample == 'random' and self.limit:
            yield from self._load_random()
        else:
            yield from self._load_head()

    def _load_indexed(self) -> Iterator[MoleculeData]:
        """Fast uniform sampling via a cached byte-offset index (SmilesIndex)."""
        from chemiker.data.smiles_index import SmilesIndex
        index = SmilesIndex.load_or_build(
            self.filepath, smiles_col=self.smiles_col, id_col=self.id_col,
            delimiter=self.delimiter, validate=self.index_validate,
        )
        n = self.limit or len(index)
        pairs = index.sample(n, seed=self.seed)
        # Parse-free fast path when no standardize/validate/property work is requested.
        fast = not (self.standardize or self.validate or self.calculate_properties)
        total_valid = 0
        for smiles, mol_id in pairs:
            if not smiles:
                continue
            if fast:
                mol_data = MoleculeData(smiles=smiles, mol_id=mol_id, is_valid=True)
            else:
                mol_data = self.process_molecule(smiles, mol_id)
            if mol_data and mol_data.is_valid:
                total_valid += 1
                yield mol_data
        logger.info(f'Indexed sample: {total_valid} molecules from {self.filepath}')

    def _load_head(self) -> Iterator[MoleculeData]:
        logger.info(f'Loading SMILES from {self.filepath} (head'
                    + (f', limit={self.limit}' if self.limit else '') + ')')
        total_valid = 0
        with open(self.filepath, 'r') as f:
            for line in f:
                if self.limit is not None and total_valid >= self.limit:
                    break
                smiles, mol_id = self._parse(line)
                if not smiles:
                    continue
                mol_data = self.process_molecule(smiles, mol_id)
                if mol_data and mol_data.is_valid:
                    total_valid += 1
                    yield mol_data
        logger.info(f'Loaded {total_valid} valid molecules')

    def _load_random(self) -> Iterator[MoleculeData]:
        """Sample ~limit molecules via random byte-offset seeks (no full read)."""
        size = os.path.getsize(self.filepath)
        rng = random.Random(self.seed)
        logger.info(f'Loading SMILES from {self.filepath} '
                    f'(random sample of {self.limit} from {size / 1e9:.1f} GB)')

        seen_ids: set = set()
        total_valid = 0
        attempts = 0
        max_attempts = self.limit * 100  # safety against pathological inputs

        with open(self.filepath, 'rb') as f:
            while total_valid < self.limit and attempts < max_attempts:
                attempts += 1
                f.seek(rng.randint(0, max(0, size - 1)))
                f.readline()             # discard partial line
                raw = f.readline()       # first full line after the offset
                if not raw:
                    continue
                smiles, mol_id = self._parse(raw.decode('ascii', errors='ignore'))
                if not smiles:
                    continue
                key = mol_id or smiles
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                mol_data = self.process_molecule(smiles, mol_id)
                if mol_data and mol_data.is_valid:
                    total_valid += 1
                    yield mol_data

        logger.info(f'Sampled {total_valid} valid molecules '
                    f'({attempts} offset probes, {len(seen_ids)} unique lines hit)')


def get_loader_for_file(filepath: str | Path, **kwargs) -> BaseDataLoader:
    """
    Pick a loader based on file extension.

    .smi/.smiles/.txt -> SmilesFileLoader; .sdf/.sdf.gz -> SDFDataLoader;
    .csv -> CSVDataLoader.
    """
    name = str(filepath).lower()
    if name.endswith(('.smi', '.smiles', '.txt')):
        return SmilesFileLoader(filepath, **kwargs)
    if name.endswith(('.sdf', '.sdf.gz', '.sd.gz')):
        return SDFDataLoader(filepath, **kwargs)
    if name.endswith('.csv'):
        return CSVDataLoader(filepath, **kwargs)
    raise ValueError(f'No loader for file type: {filepath}')


# ============================================================================
# Database Loaders
# ============================================================================

class PubChemDataLoader(BaseDataLoader):
    """Load molecules from PubChem (requires pubchempy)."""

    def __init__(
        self,
        compound_ids: Optional[List[int]] = None,
        query: Optional[str] = None,
        max_compounds: int = 1000,
        rate_limit: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.compound_ids = compound_ids
        self.query = query
        self.max_compounds = max_compounds
        self.rate_limit = rate_limit

        try:
            import pubchempy as pcp
            self.pcp = pcp
        except ImportError:
            raise ImportError('pubchempy not installed. Install with: pip install pubchempy')

    def load(self) -> Iterator[MoleculeData]:
        logger.info('Loading molecules from PubChem')
        if self.compound_ids:
            yield from self._load_by_ids()
        elif self.query:
            yield from self._load_by_query()
        else:
            logger.warning('No compound IDs or query provided')

    def _load_by_ids(self) -> Iterator[MoleculeData]:
        total_valid = 0
        for cid in tqdm(self.compound_ids[:self.max_compounds], desc='Fetching from PubChem'):
            try:
                time.sleep(self.rate_limit)
                compound = self.pcp.Compound.from_cid(cid)
                smiles = compound.isomeric_smiles or compound.canonical_smiles
                if not smiles:
                    continue
                properties = {
                    'molecular_formula': compound.molecular_formula,
                    'molecular_weight': compound.molecular_weight,
                    'xlogp': compound.xlogp,
                    'charge': compound.charge,
                }
                mol_data = self.process_molecule(smiles, str(cid), compound.iupac_name, properties)
                if mol_data and mol_data.is_valid:
                    mol_data.source = 'PubChem'
                    total_valid += 1
                    yield mol_data
            except Exception as e:
                logger.debug(f'Failed to fetch compound {cid}: {e}')
        logger.info(f'Loaded {total_valid} valid molecules from PubChem')

    def _load_by_query(self) -> Iterator[MoleculeData]:
        try:
            results = self.pcp.get_compounds(self.query, 'name', listkey_count=self.max_compounds)
            total_valid = 0
            for compound in tqdm(results, desc='Processing PubChem results'):
                smiles = compound.isomeric_smiles or compound.canonical_smiles
                if not smiles:
                    continue
                properties = {
                    'molecular_formula': compound.molecular_formula,
                    'molecular_weight': compound.molecular_weight,
                    'xlogp': compound.xlogp,
                }
                mol_data = self.process_molecule(smiles, str(compound.cid), compound.iupac_name, properties)
                if mol_data and mol_data.is_valid:
                    mol_data.source = 'PubChem'
                    total_valid += 1
                    yield mol_data
            logger.info(f'Loaded {total_valid} valid molecules from PubChem')
        except Exception as e:
            logger.error(f'PubChem query failed: {e}')
            raise


class ChEMBLDataLoader(BaseDataLoader):
    """Load molecules from ChEMBL (requires chembl_webresource_client)."""

    def __init__(
        self,
        molecule_ids: Optional[List[str]] = None,
        target_chembl_id: Optional[str] = None,
        max_molecules: int = 1000,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.molecule_ids = molecule_ids
        self.target_chembl_id = target_chembl_id
        self.max_molecules = max_molecules

        try:
            from chembl_webresource_client.new_client import new_client
            self.molecule_client = new_client.molecule
            self.activity_client = new_client.activity
        except ImportError:
            raise ImportError(
                'chembl_webresource_client not installed. '
                'Install with: pip install chembl_webresource_client'
            )

    def load(self) -> Iterator[MoleculeData]:
        logger.info('Loading molecules from ChEMBL')
        if self.molecule_ids:
            yield from self._load_by_ids()
        elif self.target_chembl_id:
            yield from self._load_by_target()
        else:
            logger.warning('No molecule IDs or target ID provided')

    def _load_by_ids(self) -> Iterator[MoleculeData]:
        total_valid = 0
        for chembl_id in tqdm(self.molecule_ids[:self.max_molecules], desc='Fetching from ChEMBL'):
            try:
                molecule = self.molecule_client.get(chembl_id)
                smiles = molecule['molecule_structures']['canonical_smiles']
                if not smiles:
                    continue
                properties = {
                    'molecular_formula': molecule['molecule_properties'].get('full_molformula'),
                    'alogp': molecule['molecule_properties'].get('alogp'),
                    'psa': molecule['molecule_properties'].get('psa'),
                }
                mol_data = self.process_molecule(smiles, chembl_id, molecule.get('pref_name'), properties)
                if mol_data and mol_data.is_valid:
                    mol_data.source = 'ChEMBL'
                    total_valid += 1
                    yield mol_data
            except Exception as e:
                logger.debug(f'Failed to fetch molecule {chembl_id}: {e}')
        logger.info(f'Loaded {total_valid} valid molecules from ChEMBL')

    def _load_by_target(self) -> Iterator[MoleculeData]:
        try:
            activities = self.activity_client.filter(
                target_chembl_id=self.target_chembl_id
            ).only(['molecule_chembl_id'])[:self.max_molecules]
            self.molecule_ids = list({a['molecule_chembl_id'] for a in activities})
            yield from self._load_by_ids()
        except Exception as e:
            logger.error(f'ChEMBL target query failed: {e}')
            raise


# ============================================================================
# Batch Loader
# ============================================================================

class BatchDataLoader:
    """Combine multiple data loaders."""

    def __init__(self, loaders: List[BaseDataLoader]):
        self.loaders = loaders

    def load_all(self) -> List[MoleculeData]:
        all_molecules = []
        for loader in self.loaders:
            logger.info(f'Loading from {loader.__class__.__name__}')
            molecules = list(loader.load())
            all_molecules.extend(molecules)
            logger.info(f'Loaded {len(molecules)} molecules')
        logger.info(f'Total molecules loaded: {len(all_molecules)}')
        return all_molecules

    def to_dataframe(self) -> pd.DataFrame:
        molecules = self.load_all()
        data = []
        for mol in molecules:
            row = {
                'smiles': mol.smiles,
                'mol_id': mol.mol_id,
                'name': mol.name,
                'source': mol.source,
                'is_valid': mol.is_valid,
            }
            if mol.properties:
                row.update(mol.properties)
            data.append(row)
        return pd.DataFrame(data)
