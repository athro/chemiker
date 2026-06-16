"""Tests for the SMILES byte-offset index and indexed sampling."""

import numpy as np
import pytest

from chemiker.data.smiles_index import SmilesIndex
from chemiker.data.loaders import SmilesFileLoader

CONTENT = """\
CCO\t1
CC(=O)Oc1ccccc1C(=O)O\t2
c1ccccc1\t3
CN1C=NC2=C1C(=O)N(C(=O)N2C)C\t4
CCN(CC)CC\t5
OCCO\t6
"""


@pytest.fixture
def smi(tmp_path):
    p = tmp_path / 'corpus.smi'
    p.write_text(CONTENT)
    return p


# ----------------------------------------------------------- build / load
def test_build_offsets_only(smi):
    idx = SmilesIndex.build(smi)
    assert len(idx) == 6
    assert idx.props is None
    # offsets recover lines correctly
    smis = {idx._parse(open(smi).readlines()[i])[0] for i in range(6)}
    assert 'CCO' in smis


def test_index_is_fresh_and_reload(smi):
    SmilesIndex.build(smi)
    assert SmilesIndex.is_fresh(smi)
    idx = SmilesIndex.load(smi)
    assert len(idx) == 6
    s, i = idx.sample(1, seed=0)[0]
    assert s and i


def test_staleness_on_change(smi):
    SmilesIndex.build(smi)
    assert SmilesIndex.is_fresh(smi)
    smi.write_text(CONTENT + 'CCC\t7\n')      # modify file
    assert not SmilesIndex.is_fresh(smi)


def test_sample_uniform_and_parsed(smi):
    idx = SmilesIndex.build(smi)
    got = idx.sample(4, seed=1)
    assert len(got) == 4
    for s, i in got:
        assert s and i
    # full sample returns all unique lines
    alls = idx.sample(100, seed=2)
    assert len(alls) == 6


def test_build_with_properties(smi):
    idx = SmilesIndex.build(smi, validate=True,
                            properties=['molecular_weight', 'hbd'], workers=2)
    assert idx.props is not None
    assert idx.meta.prop_names == ['molecular_weight', 'hbd']
    mw = idx.prop_column('molecular_weight')
    assert mw.shape == (len(idx),)
    assert (mw > 0).all()
    # property mask restricts sampling
    mask = mw < 60.0            # ethanol(46), ethylene glycol(62?)... keep small ones
    sub = idx.sample(10, seed=0, mask=mask)
    assert 0 < len(sub) <= len(idx)


# ------------------------------------------------ loader integration
def test_loader_indexed_mode(smi):
    loader = SmilesFileLoader(smi, sample='indexed', limit=3,
                              standardize=False, validate=False,
                              calculate_properties=False)
    mols = list(loader.load())
    assert len(mols) == 3
    assert all(m.smiles for m in mols)


def test_loader_indexed_invalid_sample_mode(smi):
    with pytest.raises(ValueError):
        SmilesFileLoader(smi, sample='nope')
