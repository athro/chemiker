"""Tests for RDKitOracle: auto-registered _descList descriptors and the new
conjugation/aromaticity descriptors."""

import pytest

from chemiker.oracles.base import RDKitOracle


@pytest.fixture(scope="module")
def oracle():
    return RDKitOracle()


def test_benzene_conjugation(oracle):
    smi = "c1ccccc1"
    assert oracle.compute("largest_conjugated_system", smi) == 6
    assert oracle.compute("aromatic_fraction", smi) == 1.0
    assert oracle.compute("conjugation_fraction", smi) == 1.0


def test_hexane_no_conjugation(oracle):
    smi = "CCCCCC"
    assert oracle.compute("largest_conjugated_system", smi) == 0
    assert oracle.compute("conjugation_fraction", smi) == 0.0
    assert oracle.compute("aromatic_fraction", smi) == 0.0


def test_biphenyl_spans_both_rings(oracle):
    # The inter-ring single bond is conjugated, joining both aromatic rings
    # into one 12-atom conjugated system.
    smi = "c1ccc(-c2ccccc2)cc1"
    assert oracle.compute("largest_conjugated_system", smi) == 12


def test_desclist_generic_name_resolves(oracle):
    # NumAromaticRings is auto-registered from Descriptors._descList.
    val = oracle.compute("NumAromaticRings", "c1ccccc1")
    assert isinstance(val, float)
    assert val == 1.0


def test_curated_name_not_shadowed(oracle):
    # Curated names must win over any _descList collision.
    val = oracle.compute("molecular_weight", "CCO")
    assert val is not None
    assert abs(val - 46.07) < 0.1
