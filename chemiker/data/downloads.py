"""
Dataset downloaders for well-known chemical databases.

Supports DrugBank, ChEMBL (bulk), ZINC, and MOSES.
Each downloader fetches data to a local cache directory and provides
an iterator of MoleculeData objects.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Type
import shutil
import urllib.request
import zipfile
import csv

import pandas as pd
from rdkit import Chem
from loguru import logger
from tqdm import tqdm

from chemiker.data.loaders import MoleculeData
from chemiker.utils.molecule import (
    MoleculeValidator,
    MoleculeStandardizer,
    PropertyCalculator,
    smiles_to_mol,
    mol_to_smiles,
)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class DatasetInfo:
    """Metadata about a chemical dataset."""
    name: str
    description: str
    url: str
    license: str
    num_molecules: Optional[int] = None
    format: str = 'CSV'
    requires_auth: bool = False
    available_subsets: Dict[str, str] = field(default_factory=dict)


# ============================================================================
# Base Downloader
# ============================================================================

class BaseDatasetDownloader(ABC):
    """
    Abstract base class for chemical dataset downloaders.

    Subclasses must implement download(), load(), is_downloaded(), and info().
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        standardize: bool = True,
        validate: bool = True,
        calculate_properties: bool = False,
    ):
        self.data_dir = Path(data_dir) if data_dir else Path('./data/downloads') / self._default_name()
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.standardize = standardize
        self.validate = validate
        self.calculate_properties = calculate_properties

        self.validator = MoleculeValidator() if validate else None
        self.standardizer = MoleculeStandardizer() if standardize else None
        self.property_calculator = PropertyCalculator() if calculate_properties else None

    @abstractmethod
    def _default_name(self) -> str:
        """Return default directory name for this data source."""
        ...

    @abstractmethod
    def download(self, **kwargs) -> Path:
        """
        Download dataset files to data_dir.

        Returns:
            Path to the main downloaded file.
        """
        ...

    @abstractmethod
    def load(self, **kwargs) -> Iterator[MoleculeData]:
        """
        Parse downloaded files and yield MoleculeData objects.

        Call download() first if not already downloaded.
        """
        ...

    @abstractmethod
    def is_downloaded(self) -> bool:
        """Check whether the expected files exist in data_dir."""
        ...

    @abstractmethod
    def info(self) -> DatasetInfo:
        """Return metadata about this dataset."""
        ...

    def list_subsets(self) -> Dict[str, str]:
        """Return available subsets with descriptions."""
        return self.info().available_subsets

    def clear_cache(self):
        """Remove all downloaded files."""
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir)
            logger.info(f'Cleared cache: {self.data_dir}')
            self.data_dir.mkdir(parents=True, exist_ok=True)

    def process_molecule(
        self,
        smiles: str,
        mol_id: Optional[str] = None,
        name: Optional[str] = None,
        properties: Optional[Dict] = None,
        source: Optional[str] = None,
    ) -> Optional[MoleculeData]:
        """Process a single molecule through standardization and validation."""
        try:
            mol = smiles_to_mol(smiles)
            if mol is None:
                return MoleculeData(
                    smiles=smiles, mol_id=mol_id, name=name,
                    is_valid=False, error_message='Failed to parse SMILES',
                )

            if self.standardize and self.standardizer:
                mol = self.standardizer.standardize(mol)
                if mol is None:
                    return MoleculeData(
                        smiles=smiles, mol_id=mol_id, name=name,
                        is_valid=False, error_message='Standardization failed',
                    )
                smiles = mol_to_smiles(mol)

            if self.validate and self.validator:
                is_valid, errors = self.validator.validate(mol)
                if not is_valid:
                    return MoleculeData(
                        smiles=smiles, mol_id=mol_id, name=name,
                        is_valid=False, error_message='; '.join(errors),
                    )

            if self.calculate_properties and self.property_calculator:
                if properties is None:
                    properties = {}
                mol_props = self.property_calculator.calculate_properties(mol)
                properties.update({
                    'molecular_weight': mol_props.molecular_weight,
                    'logp': mol_props.logp,
                    'hbd': mol_props.hbd,
                    'hba': mol_props.hba,
                    'tpsa': mol_props.tpsa,
                })

            return MoleculeData(
                smiles=smiles, mol_id=mol_id, name=name,
                properties=properties, source=source, is_valid=True,
            )

        except Exception as e:
            logger.debug(f'Molecule processing failed: {e}')
            return MoleculeData(
                smiles=smiles, mol_id=mol_id, name=name,
                is_valid=False, error_message=str(e),
            )


# ============================================================================
# DataSource Registry
# ============================================================================

class DataSourceRegistry:
    """
    Central registry for dataset downloader classes.

    Usage::

        @DataSourceRegistry.register('drugbank')
        class DrugBankDownloader(BaseDatasetDownloader):
            ...

        db = DataSourceRegistry.create('drugbank', data_dir='./data')
    """

    _registry: Dict[str, Type[BaseDatasetDownloader]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a downloader class under *name*."""
        def decorator(downloader_cls: Type[BaseDatasetDownloader]):
            cls._registry[name] = downloader_cls
            return downloader_cls
        return decorator

    @classmethod
    def create(cls, name: str, **kwargs) -> BaseDatasetDownloader:
        """Instantiate a registered downloader by name."""
        if name not in cls._registry:
            available = ', '.join(cls._registry.keys()) or '(none)'
            raise ValueError(f'Unknown dataset \'{name}\'. Available: {available}')
        return cls._registry[name](**kwargs)

    @classmethod
    def list_available(cls) -> List[str]:
        return list(cls._registry.keys())


def get_dataset(name: str, **kwargs) -> BaseDatasetDownloader:
    """Convenience factory for creating dataset downloaders."""
    return DataSourceRegistry.create(name, **kwargs)


# ============================================================================
# DrugBank Downloader
# ============================================================================

@DataSourceRegistry.register('drugbank')
class DrugBankDownloader(BaseDatasetDownloader):
    """
    Download and load DrugBank drug data.

    Access modes:
      - 'vocabulary': Free vocabulary CSV (DrugBank IDs, names, CAS, InChI Keys).
                      No authentication required. Does NOT contain SMILES structures.
      - 'structures': DrugBank structures with SMILES (requires free academic registration).
                      Uses drugbank-downloader package with username/password.
      - 'full': Complete DrugBank XML data via drugbank-downloader package.
                Requires username and password (academic license).

    You can also manually place a DrugBank CSV/SDF with SMILES in the data_dir.
    The loader auto-detects available columns including SMILES, InChI, etc.

    Load-time filters via drug_type parameter:
      'all', 'approved', 'experimental', 'investigational', 'withdrawn',
      'nutraceutical', 'illicit', 'small_molecule', 'biotech'
    """

    _DRUG_TYPE_FILTERS = {
        'all': 'All drugs',
        'approved': 'FDA/EMA approved drugs (~2,600)',
        'experimental': 'Experimental compounds (~6,000)',
        'investigational': 'In clinical trials (~1,800)',
        'withdrawn': 'Withdrawn from market (~200)',
        'nutraceutical': 'Nutraceuticals (~100)',
        'illicit': 'Illicit drugs (~200)',
        'small_molecule': 'Small molecules only (excludes biologics)',
        'biotech': 'Biotech drugs (proteins, antibodies)',
    }

    # DrugBank open data URL (vocabulary CSV — no structures)
    _OPEN_DATA_URL = 'https://go.drugbank.com/releases/latest/downloads/all-drugbank-vocabulary'

    def _default_name(self) -> str:
        return 'drugbank'

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name='DrugBank',
            description=(
                'Comprehensive drug database with ~15,000 drug entries. '
                'Open vocabulary: IDs, names, CAS (no SMILES). '
                'Structures download (free academic registration) provides SMILES.'
            ),
            url='https://go.drugbank.com/',
            license='Creative Commons Attribution-NonCommercial 4.0 (open data)',
            num_molecules=15000,
            format='CSV',
            requires_auth=False,
            available_subsets=self._DRUG_TYPE_FILTERS,
        )

    def is_downloaded(self) -> bool:
        """Check for any DrugBank data file."""
        return (
            (self.data_dir / 'drugbank_vocabulary.csv').exists()
            or (self.data_dir / 'drugbank_structures.csv').exists()
            or (self.data_dir / 'drugbank_structures.sdf').exists()
            or len(list(self.data_dir.glob('drugbank*.csv'))) > 0
        )

    def download(
        self,
        subset: str = 'vocabulary',
        username: Optional[str] = None,
        password: Optional[str] = None,
    ) -> Path:
        """
        Download DrugBank data.

        Args:
            subset: 'vocabulary' for free vocab CSV (no SMILES),
                    'structures' for structures with SMILES (requires auth),
                    'full' for complete XML data (requires auth).
            username: DrugBank username (required for 'structures'/'full').
            password: DrugBank password (required for 'structures'/'full').

        Returns:
            Path to the downloaded file.
        """
        if subset in ('structures', 'full'):
            return self._download_structures(username, password, full=(subset == 'full'))
        return self._download_vocabulary()

    def _download_vocabulary(self) -> Path:
        """Download the free DrugBank vocabulary (IDs, names — no SMILES)."""
        output_path = self.data_dir / 'drugbank_vocabulary.csv'
        if output_path.exists():
            logger.info(f'DrugBank vocabulary already downloaded: {output_path}')
            return output_path

        logger.info('Downloading DrugBank open vocabulary (note: no SMILES in open data)...')
        try:
            req = urllib.request.Request(
                self._OPEN_DATA_URL,
                headers={'User-Agent': 'chemiker/0.1.0'},
            )
            with urllib.request.urlopen(req) as response:
                content = response.read()

            temp_path = self.data_dir / 'drugbank_temp'
            temp_path.write_bytes(content)

            if zipfile.is_zipfile(temp_path):
                with zipfile.ZipFile(temp_path, 'r') as zf:
                    zf.extractall(self.data_dir)
                    csv_files = [f for f in zf.namelist() if f.endswith('.csv')]
                    if csv_files:
                        extracted = self.data_dir / csv_files[0]
                        if extracted != output_path:
                            extracted.rename(output_path)
                temp_path.unlink()
            else:
                temp_path.rename(output_path)

            logger.info(f'DrugBank vocabulary downloaded: {output_path}')
            logger.info(
                'Note: Open vocabulary does not contain SMILES structures. '
                'For structures, use download(subset=\'structures\', username=..., password=...). '
                'Register for free at https://go.drugbank.com/'
            )
            return output_path

        except Exception as e:
            logger.error(f'Failed to download DrugBank vocabulary: {e}')
            logger.info(
                'Visit https://go.drugbank.com/releases/latest and download manually to: '
                + str(output_path)
            )
            raise

    def _download_structures(
        self,
        username: Optional[str],
        password: Optional[str],
        full: bool = False,
    ) -> Path:
        """Download DrugBank structures via drugbank-downloader."""
        try:
            import drugbank_downloader
        except ImportError:
            raise ImportError(
                'drugbank-downloader not installed. '
                'Install with: pip install "chemiker[databases]"'
            )

        if not username or not password:
            raise ValueError(
                'DrugBank structures download requires username and password. '
                'Register for free academic access at https://go.drugbank.com/'
            )

        logger.info('Downloading DrugBank structures (this may take several minutes)...')
        try:
            path = drugbank_downloader.download_drugbank(
                username=username,
                password=password,
                path=self.data_dir,
            )
            logger.info(f'DrugBank data downloaded: {path}')

            # Extract SMILES from the downloaded data if it's XML
            downloaded = Path(path)
            csv_path = self.data_dir / 'drugbank_structures.csv'

            if not csv_path.exists() and downloaded.suffix in ('.xml', '.zip'):
                logger.info('Extracting SMILES from DrugBank XML...')
                self._extract_smiles_from_xml(downloaded, csv_path)

            return csv_path if csv_path.exists() else downloaded

        except Exception as e:
            logger.error(f'Failed to download DrugBank structures: {e}')
            raise

    def _extract_smiles_from_xml(self, xml_path: Path, output_csv: Path):
        """Extract drug entries with SMILES from DrugBank XML."""
        import xml.etree.ElementTree as ET

        # Handle gzipped XML
        actual_path = xml_path
        if str(xml_path).endswith('.zip'):
            with zipfile.ZipFile(xml_path, 'r') as zf:
                xml_files = [f for f in zf.namelist() if f.endswith('.xml')]
                if xml_files:
                    zf.extract(xml_files[0], self.data_dir)
                    actual_path = self.data_dir / xml_files[0]

        ns = '{http://www.drugbank.ca}'
        rows = []

        try:
            for event, elem in ET.iterparse(str(actual_path), events=('end',)):
                if elem.tag == f'{ns}drug':
                    drugbank_id = None
                    name = None
                    smiles = None
                    groups = None
                    drug_type = elem.get('type', '')
                    cas = None
                    inchi = None

                    # Extract DrugBank ID
                    for db_id in elem.findall(f'{ns}drugbank-id'):
                        if db_id.get('primary') == 'true' or drugbank_id is None:
                            drugbank_id = db_id.text

                    # Extract name
                    name_elem = elem.find(f'{ns}name')
                    if name_elem is not None:
                        name = name_elem.text

                    # Extract groups
                    groups_elem = elem.find(f'{ns}groups')
                    if groups_elem is not None:
                        groups = '; '.join(g.text for g in groups_elem.findall(f'{ns}group') if g.text)

                    # Extract CAS
                    cas_elem = elem.find(f'{ns}cas-number')
                    if cas_elem is not None:
                        cas = cas_elem.text

                    # Extract calculated properties (SMILES, InChI)
                    calc_props = elem.find(f'{ns}calculated-properties')
                    if calc_props is not None:
                        for prop in calc_props.findall(f'{ns}property'):
                            kind = prop.find(f'{ns}kind')
                            value = prop.find(f'{ns}value')
                            if kind is not None and value is not None:
                                if kind.text == 'SMILES':
                                    smiles = value.text
                                elif kind.text == 'InChI':
                                    inchi = value.text

                    rows.append({
                        'drugbank_id': drugbank_id,
                        'name': name,
                        'type': drug_type,
                        'groups': groups,
                        'cas': cas,
                        'smiles': smiles,
                        'inchi': inchi,
                    })

                    elem.clear()

        except ET.ParseError as e:
            logger.warning(f'XML parsing error (partial data may be available): {e}')

        df = pd.DataFrame(rows)
        df.to_csv(output_csv, index=False)
        smiles_count = df['smiles'].notna().sum()
        logger.info(f'Extracted {len(df)} drugs, {smiles_count} with SMILES to {output_csv}')

    def load(
        self,
        drug_type: str = 'all',
        has_smiles_only: bool = True,
    ) -> Iterator[MoleculeData]:
        """
        Load DrugBank molecules from downloaded data.

        Searches for structure files first (with SMILES), then falls back
        to vocabulary file (without SMILES).

        Args:
            drug_type: Filter by drug type. Options: 'all', 'approved',
                       'experimental', 'investigational', 'withdrawn',
                       'nutraceutical', 'illicit', 'small_molecule', 'biotech'.
            has_smiles_only: If True, skip entries without SMILES.

        Yields:
            MoleculeData objects.
        """
        # Try structures file first, then vocabulary
        csv_path = None
        for candidate in ['drugbank_structures.csv', 'drugbank_vocabulary.csv']:
            p = self.data_dir / candidate
            if p.exists():
                csv_path = p
                break

        # Also check for any other CSV files in the data dir
        if csv_path is None:
            csvs = list(self.data_dir.glob('drugbank*.csv'))
            if csvs:
                csv_path = csvs[0]

        if csv_path is None:
            raise FileNotFoundError(
                f'No DrugBank data found in {self.data_dir}. Call download() first.'
            )

        logger.info(f'Loading DrugBank data from {csv_path.name} (drug_type={drug_type})...')
        df = pd.read_csv(csv_path)

        # Normalize column names
        df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

        # Identify SMILES column
        smiles_col = None
        for candidate in ['smiles', 'canonical_smiles', 'structure']:
            if candidate in df.columns:
                smiles_col = candidate
                break

        # Try InChI fallback
        inchi_col = None
        if smiles_col is None:
            for candidate in ['inchi', 'standard_inchi']:
                if candidate in df.columns:
                    inchi_col = candidate
                    break

        if smiles_col is None and inchi_col is None and has_smiles_only:
            logger.warning(
                f'No SMILES or InChI column found in {csv_path.name}. '
                f'Available columns: {list(df.columns)}. '
                f'For structures, use download(subset=\'structures\', username=..., password=...).'
            )
            return

        struct_col = smiles_col or inchi_col

        # Identify other columns
        id_col = next((c for c in ['drugbank_id', 'accession_number'] if c in df.columns), None)
        name_col = next((c for c in ['common_name', 'name', 'generic_name'] if c in df.columns), None)
        type_col = next((c for c in ['drug_type', 'type', 'groups', 'drug_groups'] if c in df.columns), None)
        cas_col = next((c for c in ['cas_number', 'cas'] if c in df.columns), None)

        total = 0
        valid = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc='Loading DrugBank'):
            # Get structure (SMILES or InChI)
            smiles_str = ''
            if struct_col:
                raw = row.get(struct_col, '')
                if not pd.isna(raw) and str(raw).strip():
                    smiles_str = str(raw).strip()

            # Convert InChI to SMILES if needed
            if smiles_str.startswith('InChI'):
                mol = Chem.MolFromInchi(smiles_str)
                if mol is not None:
                    smiles_str = Chem.MolToSmiles(mol)
                else:
                    smiles_str = ''

            if has_smiles_only and not smiles_str:
                continue

            # Apply drug_type filter
            if drug_type != 'all' and type_col:
                groups = str(row.get(type_col, '')).lower()
                if drug_type == 'small_molecule':
                    if 'small' not in groups:
                        continue
                elif drug_type == 'biotech':
                    if 'biotech' not in groups:
                        continue
                elif drug_type not in groups:
                    continue

            total += 1
            mol_id = str(row[id_col]) if id_col and not pd.isna(row.get(id_col)) else None
            mol_name = str(row[name_col]) if name_col and not pd.isna(row.get(name_col)) else None

            properties = {}
            if cas_col and not pd.isna(row.get(cas_col)):
                properties['cas_number'] = str(row[cas_col])

            if not smiles_str:
                yield MoleculeData(
                    smiles='', mol_id=mol_id, name=mol_name,
                    properties=properties, source='DrugBank',
                    is_valid=False, error_message='No SMILES available',
                )
                continue

            mol_data = self.process_molecule(
                smiles=smiles_str, mol_id=mol_id, name=mol_name,
                properties=properties, source='DrugBank',
            )
            if mol_data:
                if mol_data.is_valid:
                    valid += 1
                yield mol_data

        logger.info(f'DrugBank: loaded {valid}/{total} valid molecules (drug_type={drug_type})')


# ============================================================================
# ChEMBL Bulk Downloader
# ============================================================================

@DataSourceRegistry.register('chembl')
class ChEMBLBulkDownloader(BaseDatasetDownloader):
    """
    Download and load ChEMBL data in bulk via chembl-downloader.

    Downloads the full ChEMBL SQLite database (cached), then extracts
    subsets via SQL queries. Available subsets:

      - approved_drugs: max_phase = 4 (~4,000)
      - phase3: max_phase >= 3 (~6,000)
      - phase2: max_phase >= 2 (~10,000)
      - phase1: max_phase >= 1 (~15,000)
      - clinical: max_phase >= 0.5 (~18,000)
      - bioactive: compounds with activity data (~500k-1M)
      - drug_like: Lipinski RO5 compliant (~1M)
      - kinase_inhibitors: targeting protein kinases (~50k)
      - gpcr_ligands: targeting GPCRs (~100k)
      - ion_channel: ion channel modulators (~30k)
      - ntd: Neglected Tropical Disease set (~30k)
    """

    _SUBSETS = {
        'approved_drugs': 'max_phase = 4, marketed drugs (~4,000)',
        'phase3': 'max_phase >= 3, late-stage clinical (~6,000)',
        'phase2': 'max_phase >= 2 (~10,000)',
        'phase1': 'max_phase >= 1, any clinical phase (~15,000)',
        'clinical': 'All clinical candidates, max_phase >= 0.5 (~18,000)',
        'bioactive': 'Compounds with measured bioactivity (~500k-1M)',
        'drug_like': 'Lipinski Rule of Five compliant (~1M)',
        'kinase_inhibitors': 'Compounds targeting protein kinases (~50k)',
        'gpcr_ligands': 'Compounds targeting GPCRs (~100k)',
        'ion_channel': 'Ion channel modulators (~30k)',
        'ntd': 'Neglected Tropical Disease set (~30k)',
    }

    # SQL queries for each subset
    _SUBSET_QUERIES = {
        'approved_drugs': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa,
                   cp.full_mwt, cp.num_ro5_violations
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            WHERE md.max_phase = 4
              AND cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
        ''',
        'phase3': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            WHERE md.max_phase >= 3
              AND cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
        ''',
        'phase2': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            WHERE md.max_phase >= 2
              AND cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
        ''',
        'phase1': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            WHERE md.max_phase >= 1
              AND cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
        ''',
        'clinical': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            WHERE md.max_phase >= 0.5
              AND cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
        ''',
        'bioactive': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            JOIN activities act ON md.molregno = act.molregno
            WHERE cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
              AND act.standard_value IS NOT NULL
        ''',
        'drug_like': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            JOIN compound_properties cp ON md.molregno = cp.molregno
            WHERE cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
              AND cp.num_ro5_violations = 0
        ''',
        'kinase_inhibitors': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            JOIN activities act ON md.molregno = act.molregno
            JOIN assays a ON act.assay_id = a.assay_id
            JOIN target_dictionary td ON a.tid = td.tid
            JOIN target_components tc ON td.tid = tc.tid
            JOIN component_class cc ON tc.component_id = cc.component_id
            WHERE cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
              AND cc.protein_class_desc LIKE '%kinase%'
        ''',
        'gpcr_ligands': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            JOIN activities act ON md.molregno = act.molregno
            JOIN assays a ON act.assay_id = a.assay_id
            JOIN target_dictionary td ON a.tid = td.tid
            JOIN target_components tc ON td.tid = tc.tid
            JOIN component_class cc ON tc.component_id = cc.component_id
            WHERE cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
              AND (cc.protein_class_desc LIKE '%GPCR%'
                   OR cc.protein_class_desc LIKE '%G protein-coupled%')
        ''',
        'ion_channel': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            JOIN activities act ON md.molregno = act.molregno
            JOIN assays a ON act.assay_id = a.assay_id
            JOIN target_dictionary td ON a.tid = td.tid
            JOIN target_components tc ON td.tid = tc.tid
            JOIN component_class cc ON tc.component_id = cc.component_id
            WHERE cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
              AND cc.protein_class_desc LIKE '%ion channel%'
        ''',
        'ntd': '''
            SELECT DISTINCT cs.canonical_smiles, md.chembl_id, md.pref_name,
                   cp.mw_freebase, cp.alogp, cp.hbd, cp.hba, cp.psa
            FROM molecule_dictionary md
            JOIN compound_structures cs ON md.molregno = cs.molregno
            LEFT JOIN compound_properties cp ON md.molregno = cp.molregno
            JOIN activities act ON md.molregno = act.molregno
            JOIN assays a ON act.assay_id = a.assay_id
            JOIN source src ON a.src_id = src.src_id
            WHERE cs.canonical_smiles IS NOT NULL
              AND cs.canonical_smiles != ''
              AND src.src_description LIKE '%Neglected%'
        ''',
    }

    def _default_name(self) -> str:
        return 'chembl'

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name='ChEMBL',
            description=(
                'Large-scale bioactivity database with 2M+ compounds. '
                'Provides curated binding, functional, and ADMET data. '
                'Downloaded via chembl-downloader as SQLite, then subset-extracted.'
            ),
            url='https://www.ebi.ac.uk/chembl/',
            license='Creative Commons Attribution-ShareAlike 3.0',
            num_molecules=2400000,
            format='SQLite',
            requires_auth=False,
            available_subsets=self._SUBSETS,
        )

    def is_downloaded(self) -> bool:
        # Check for any extracted subset CSV or the SQLite file
        csvs = list(self.data_dir.glob('chembl_*.csv'))
        return len(csvs) > 0

    def download(self, subset: str = 'approved_drugs', version: Optional[str] = None) -> Path:
        """
        Download ChEMBL SQLite and extract a subset.

        Args:
            subset: One of the available subset names.
            version: ChEMBL version (e.g. '34'). None for latest.

        Returns:
            Path to the extracted subset CSV.
        """
        if subset not in self._SUBSET_QUERIES:
            raise ValueError(
                f'Unknown ChEMBL subset \'{subset}\'. '
                f'Available: {list(self._SUBSET_QUERIES.keys())}'
            )

        output_csv = self.data_dir / f'chembl_{subset}.csv'
        if output_csv.exists():
            logger.info(f'ChEMBL {subset} already extracted: {output_csv}')
            return output_csv

        try:
            import chembl_downloader
        except ImportError:
            raise ImportError(
                'chembl-downloader not installed. '
                'Install with: pip install chembl-downloader'
            )

        logger.info(f'Downloading ChEMBL SQLite database (this may take several minutes)...')

        import sqlite3

        # Get the SQLite database path via chembl_downloader
        kwargs = {}
        if version:
            kwargs['version'] = version
        sqlite_path = chembl_downloader.download_extract_sqlite(**kwargs)

        logger.info(f'ChEMBL SQLite at: {sqlite_path}')
        logger.info(f'Extracting subset: {subset}...')

        # Run the SQL query and write to CSV
        conn = sqlite3.connect(str(sqlite_path))
        try:
            query = self._SUBSET_QUERIES[subset]
            df = pd.read_sql_query(query, conn)
            df.to_csv(output_csv, index=False)
            logger.info(f'Extracted {len(df)} molecules to {output_csv}')
        finally:
            conn.close()

        return output_csv

    def load(self, subset: str = 'approved_drugs') -> Iterator[MoleculeData]:
        """
        Load molecules from an extracted ChEMBL subset.

        Args:
            subset: Subset name (must have been downloaded first).

        Yields:
            MoleculeData objects.
        """
        csv_path = self.data_dir / f'chembl_{subset}.csv'
        if not csv_path.exists():
            raise FileNotFoundError(
                f'ChEMBL subset \'{subset}\' not found at {csv_path}. '
                f'Call download(subset=\'{subset}\') first.'
            )

        logger.info(f'Loading ChEMBL {subset} data...')
        df = pd.read_csv(csv_path)

        total = 0
        valid = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f'Loading ChEMBL {subset}'):
            smiles = row.get('canonical_smiles', '')
            if pd.isna(smiles) or not str(smiles).strip():
                continue

            total += 1
            chembl_id = str(row.get('chembl_id', '')) if not pd.isna(row.get('chembl_id')) else None
            pref_name = str(row.get('pref_name', '')) if not pd.isna(row.get('pref_name')) else None

            properties = {}
            for prop in ['mw_freebase', 'alogp', 'hbd', 'hba', 'psa', 'full_mwt', 'num_ro5_violations']:
                val = row.get(prop)
                if val is not None and not pd.isna(val):
                    properties[prop] = float(val)

            mol_data = self.process_molecule(
                smiles=str(smiles).strip(),
                mol_id=chembl_id,
                name=pref_name,
                properties=properties,
                source='ChEMBL',
            )
            if mol_data:
                if mol_data.is_valid:
                    valid += 1
                yield mol_data

        logger.info(f'ChEMBL {subset}: loaded {valid}/{total} valid molecules')


# ============================================================================
# ZINC Downloader (Scaffold)
# ============================================================================

@DataSourceRegistry.register('zinc')
class ZINCDownloader(BaseDatasetDownloader):
    """
    Download and load ZINC database subsets.

    Available subsets:
      - drug_like: MW < 500, logP < 5 (Lipinski) (~20M)
      - lead_like: MW 250-350, logP -1 to 3.5, rotatable bonds <= 7 (~6M)
      - fragment_like: MW < 300, logP < 3, rotatable bonds <= 3 (~1.5M)
      - goldilocks: MW 200-500, logP -2 to 5 (~30M)

    Status: scaffold — download and load not yet implemented.
    """

    _SUBSETS = {
        'drug_like': 'MW < 500, logP < 5 (Lipinski) (~20M molecules)',
        'lead_like': 'MW 250-350, logP -1 to 3.5, rotatable bonds <= 7 (~6M)',
        'fragment_like': 'MW < 300, logP < 3, rotatable bonds <= 3 (~1.5M)',
        'goldilocks': 'MW 200-500, logP -2 to 5 (~30M)',
    }

    def _default_name(self) -> str:
        return 'zinc'

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name='ZINC',
            description=(
                'Large-scale database of commercially available compounds. '
                'Organized into tranches by molecular weight and logP. '
                'Subsets: drug_like, lead_like, fragment_like, goldilocks.'
            ),
            url='https://zinc.docking.org/',
            license='Free for academic use',
            num_molecules=230000000,
            format='SMILES',
            requires_auth=False,
            available_subsets=self._SUBSETS,
        )

    def is_downloaded(self) -> bool:
        return len(list(self.data_dir.glob('zinc_*.smi'))) > 0

    def download(self, subset: str = 'drug_like', **kwargs) -> Path:
        raise NotImplementedError(
            'ZINC download not yet implemented. '
            'Visit https://zinc.docking.org/tranches/home/ to manually download subsets, '
            'then use CSVDataLoader to load the SMILES files.'
        )

    def load(self, **kwargs) -> Iterator[MoleculeData]:
        raise NotImplementedError(
            'ZINC loading not yet implemented. '
            'Use CSVDataLoader with manually downloaded ZINC files.'
        )


# ============================================================================
# MOSES Benchmark Downloader (Scaffold)
# ============================================================================

@DataSourceRegistry.register('moses')
class MosesDownloader(BaseDatasetDownloader):
    """
    Download and load the MOSES benchmark dataset.

    MOSES (Molecular Sets) is a standardized benchmark for molecular generation.
    Derived from ZINC Clean Leads (~1.9M molecules).

    Available subsets:
      - train: Training set (~1.6M)
      - test: Test set (~176k)
      - test_scaffolds: Scaffold-split test set (~176k)
      - all: Full dataset (~1.9M)

    Status: scaffold — download and load not yet implemented.
    """

    _SUBSETS = {
        'train': 'Training set (~1.6M molecules)',
        'test': 'Test set (~176k molecules)',
        'test_scaffolds': 'Scaffold-split test set (~176k molecules)',
        'all': 'Full dataset (~1.9M molecules)',
    }

    def _default_name(self) -> str:
        return 'moses'

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name='MOSES',
            description=(
                'Molecular Sets benchmark for molecular generation models. '
                'Derived from ZINC Clean Leads. Provides standardized train/test splits '
                'and evaluation metrics for comparing generation approaches.'
            ),
            url='https://github.com/molecularsets/moses',
            license='MIT',
            num_molecules=1936962,
            format='SMILES',
            requires_auth=False,
            available_subsets=self._SUBSETS,
        )

    def is_downloaded(self) -> bool:
        return len(list(self.data_dir.glob('moses_*.csv'))) > 0

    def download(self, subset: str = 'train', **kwargs) -> Path:
        raise NotImplementedError(
            'MOSES download not yet implemented. '
            'Visit https://github.com/molecularsets/moses to download the dataset, '
            'or install moses: pip install molsets'
        )

    def load(self, **kwargs) -> Iterator[MoleculeData]:
        raise NotImplementedError(
            'MOSES loading not yet implemented. '
            'Install moses (pip install molsets) and use moses.get_dataset() directly.'
        )
