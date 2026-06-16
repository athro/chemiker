"""
Demo: Download and explore ChEMBL approved drugs subset.

Downloads the ChEMBL SQLite database (~5 GB compressed, cached after first download),
extracts the approved_drugs subset, and loads molecules.
"""

import sys
from pathlib import Path

from loguru import logger

# Configure loguru for clean output
logger.remove()
logger.add(sys.stderr, level='INFO', format='{time:HH:mm:ss} | {level:<7} | {message}')


def main():
    from chemiker.data.downloads import get_dataset, DataSourceRegistry

    print('=' * 60)
    print('  ChEMBL Dataset Download Demo')
    print('=' * 60)

    # ------------------------------------------------------------------
    # 1. Show available datasets and ChEMBL subsets
    # ------------------------------------------------------------------
    print('\n--- 1. Available Datasets ---')
    print(f'  Registered: {DataSourceRegistry.list_available()}')

    chembl = get_dataset('chembl', data_dir='./data/downloads/chembl')
    info = chembl.info()
    print(f'\n  {info.name}: {info.description[:80]}...')
    print(f'  Total molecules: ~{info.num_molecules:,}')
    print(f'  License: {info.license}')
    print(f'  Auth required: {info.requires_auth}')

    print('\n  Available subsets:')
    for name, desc in chembl.list_subsets().items():
        print(f'    {name:20s} — {desc}')

    # ------------------------------------------------------------------
    # 2. Download approved_drugs subset
    # ------------------------------------------------------------------
    subset = 'approved_drugs'
    print(f'\n--- 2. Downloading ChEMBL subset: {subset} ---')
    print('  (First run downloads ~5 GB SQLite — subsequent runs use cache)')

    csv_path = chembl.download(subset=subset)
    print(f'  Extracted to: {csv_path}')

    # ------------------------------------------------------------------
    # 3. Load molecules
    # ------------------------------------------------------------------
    print(f'\n--- 3. Loading molecules from {subset} ---')
    molecules = list(chembl.load(subset=subset))

    total = len(molecules)
    valid = sum(1 for m in molecules if m.is_valid)
    with_name = sum(1 for m in molecules if m.name)

    print(f'  Total molecules: {total:,}')
    print(f'  Valid (parseable SMILES): {valid:,}')
    print(f'  With names: {with_name:,}')

    # ------------------------------------------------------------------
    # 4. Inspect some molecules
    # ------------------------------------------------------------------
    print(f'\n--- 4. Sample Molecules ---')
    valid_mols = [m for m in molecules if m.is_valid]
    for mol in valid_mols[:10]:
        name = mol.name if mol.name else '(unnamed)'
        props = mol.properties or {}
        mw = props.get('mw_freebase', '?')
        logp = props.get('alogp', '?')
        print(f'  {mol.mol_id:15s}  {name:30s}  MW={mw:>7}  logP={logp:>5}  {mol.smiles[:50]}')

    # ------------------------------------------------------------------
    # 5. Basic statistics
    # ------------------------------------------------------------------
    print(f'\n--- 5. Property Statistics ---')
    mw_values = [m.properties['mw_freebase'] for m in valid_mols if m.properties and 'mw_freebase' in m.properties]
    logp_values = [m.properties['alogp'] for m in valid_mols if m.properties and 'alogp' in m.properties]

    if mw_values:
        print(f'  Molecular Weight: min={min(mw_values):.1f}, max={max(mw_values):.1f}, '
              f'mean={sum(mw_values)/len(mw_values):.1f} (n={len(mw_values)})')
    if logp_values:
        print(f'  LogP:             min={min(logp_values):.2f}, max={max(logp_values):.2f}, '
              f'mean={sum(logp_values)/len(logp_values):.2f} (n={len(logp_values)})')

    # ------------------------------------------------------------------
    # 6. Integration with chemiker pipeline
    # ------------------------------------------------------------------
    print(f'\n--- 6. Pipeline Integration ---')
    from chemiker.tokenizers import get_tokenizer

    tokenizer = get_tokenizer('smiles')
    smiles_list = [m.smiles for m in valid_mols[:5]]

    for smi in smiles_list:
        enc = tokenizer.encode(smi)
        print(f'  {smi[:40]:40s} -> {len(enc.token_ids)} tokens')

    # ------------------------------------------------------------------
    # 7. Summary
    # ------------------------------------------------------------------
    print(f'\n--- 7. File Sizes ---')
    for f in sorted(chembl.data_dir.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f'  {f.name}: {size_mb:.1f} MB')

    print('\n' + '=' * 60)
    print(f'  Demo complete! {valid:,} approved drugs loaded.')
    print('=' * 60)


if __name__ == '__main__':
    main()
