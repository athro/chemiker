"""Tests for data loaders (SMILES file loader, extension dispatch)."""

import pytest

from chemiker.data.loaders import (
    SmilesFileLoader, SDFDataLoader, CSVDataLoader, get_loader_for_file,
)


SMI_CONTENT = """\
CCO\t1
CC(=O)Oc1ccccc1C(=O)O\t2
c1ccccc1\t3
not_a_valid_smiles\t4
CN1C=NC2=C1C(=O)N(C(=O)N2C)C\t5
"""


@pytest.fixture
def smi_file(tmp_path):
    p = tmp_path / 'mols.smi'
    p.write_text(SMI_CONTENT)
    return p


def test_smiles_loader_head(smi_file):
    loader = SmilesFileLoader(smi_file, sample='head',
                              standardize=False, validate=False, calculate_properties=False)
    mols = list(loader.load())
    # 4 valid (the invalid one is dropped)
    assert len(mols) == 4
    assert mols[0].mol_id == '1'
    smiles = [m.smiles for m in mols]
    assert any('c1ccccc1' in s or 'C1=CC=CC=C1' in s for s in smiles)


def test_smiles_loader_limit(smi_file):
    loader = SmilesFileLoader(smi_file, limit=2, sample='head',
                              standardize=False, validate=False, calculate_properties=False)
    mols = list(loader.load())
    assert len(mols) == 2


def test_smiles_loader_custom_columns(tmp_path):
    # id first, smiles second
    p = tmp_path / 'rev.smi'
    p.write_text('1 CCO\n2 c1ccccc1\n')
    loader = SmilesFileLoader(p, smiles_col=1, id_col=0,
                              standardize=False, validate=False, calculate_properties=False)
    mols = list(loader.load())
    assert len(mols) == 2
    assert mols[0].mol_id == '1'


def test_get_loader_dispatch(smi_file, tmp_path):
    assert isinstance(get_loader_for_file(smi_file), SmilesFileLoader)
    assert isinstance(get_loader_for_file('foo.sdf.gz'), SDFDataLoader)
    assert isinstance(get_loader_for_file('foo.csv'), CSVDataLoader)
    with pytest.raises(ValueError):
        get_loader_for_file('foo.parquet')


def test_invalid_sample_mode(smi_file):
    with pytest.raises(ValueError):
        SmilesFileLoader(smi_file, sample='bogus')
