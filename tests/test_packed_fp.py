"""Tests for the packed-bit ECFP cache (Phase-2 ①)."""

import json

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from chemiker.representations.packed_fp import (
    pack_morgan, unpack_fp, packed_to_bitvect, tanimoto,
    save_packed_fps, load_packed_fps, fp_paths,
    DEFAULT_N_BITS, DEFAULT_RADIUS,
)
from chemiker.data.smiles_index import SmilesIndex


SMILES = [
    'CC(=O)Oc1ccccc1C(=O)O',           # aspirin
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',    # caffeine
    'c1ccccc1',                        # benzene
    'CC(C)Cc1ccc(cc1)C(C)C(O)=O',      # ibuprofen
]


def _fresh_bv(smi, n_bits=DEFAULT_N_BITS, radius=DEFAULT_RADIUS):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    bits = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi)).astype(np.uint8)
    bv = DataStructs.ExplicitBitVect(n_bits)
    bv.SetBitsFromList([int(i) for i in np.nonzero(bits)[0]])
    return bv


# ---------------------------------------------------------------------------
# Round-trip: packed -> bitvector == freshly computed bitvector
# ---------------------------------------------------------------------------

def test_pack_unpack_roundtrip():
    mol = Chem.MolFromSmiles(SMILES[0])
    packed = pack_morgan(mol)
    assert packed.dtype == np.uint8
    assert packed.shape == (DEFAULT_N_BITS // 8,)   # 256 bytes / mol
    bits = unpack_fp(packed)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=DEFAULT_N_BITS)
    fresh = gen.GetFingerprintAsNumPy(mol).astype(np.int8)
    assert np.array_equal(bits, fresh)


def test_packed_to_bitvector_matches_fresh():
    for smi in SMILES:
        packed = pack_morgan(Chem.MolFromSmiles(smi))
        cached_bv = packed_to_bitvect(packed)
        fresh_bv = _fresh_bv(smi)
        assert list(cached_bv.GetOnBits()) == list(fresh_bv.GetOnBits())


def test_tanimoto_cached_equals_fresh():
    packed = [pack_morgan(Chem.MolFromSmiles(s)) for s in SMILES]
    for i in range(len(SMILES)):
        for j in range(len(SMILES)):
            fresh = DataStructs.TanimotoSimilarity(_fresh_bv(SMILES[i]), _fresh_bv(SMILES[j]))
            cached = tanimoto(packed[i], packed[j])
            assert cached == fresh


# ---------------------------------------------------------------------------
# Store save / load round-trip + meta
# ---------------------------------------------------------------------------

def test_save_load_packed_store(tmp_path):
    smi_path = tmp_path / 'corpus.smi'
    packed = np.stack([pack_morgan(Chem.MolFromSmiles(s)) for s in SMILES])
    save_packed_fps(smi_path, packed)
    fp_npy, fp_meta = fp_paths(smi_path)
    assert fp_npy.exists() and fp_meta.exists()
    meta = json.loads(fp_meta.read_text())
    assert meta['n_bits'] == DEFAULT_N_BITS
    assert meta['radius'] == DEFAULT_RADIUS
    assert meta['n'] == len(SMILES)
    assert 'rdkit_version' in meta

    store = load_packed_fps(smi_path)
    assert len(store) == len(SMILES)
    for i, smi in enumerate(SMILES):
        assert list(store.get_fp(i).GetOnBits()) == list(_fresh_bv(smi).GetOnBits())
    # diagonal Tanimoto == 1.0
    assert store.tanimoto(0, 0) == 1.0


# ---------------------------------------------------------------------------
# Build via SmilesIndex.build(fingerprints=True): rows align after validate-drop
# ---------------------------------------------------------------------------

def test_index_build_with_fingerprints_aligned(tmp_path):
    # Insert an INVALID line so a row is dropped; FP rows must stay aligned to offsets.
    lines = [
        f'{SMILES[0]}\t1',
        f'{SMILES[1]}\t2',
        'this_is_not_a_valid_smiles\t3',     # dropped under validate
        f'{SMILES[2]}\t4',
        f'{SMILES[3]}\t5',
    ]
    smi_path = tmp_path / 'mini.smi'
    smi_path.write_text('\n'.join(lines) + '\n')

    idx = SmilesIndex.build(str(smi_path), validate=True, fingerprints=True, workers=1)
    store = load_packed_fps(smi_path)
    # 4 valid molecules survive; index and FP store agree in length.
    assert len(idx) == 4
    assert len(store) == 4

    # Row i of the FP store must be the FP of the molecule at index row i.
    surviving = [SMILES[0], SMILES[1], SMILES[2], SMILES[3]]
    with open(smi_path, 'rb') as f:
        for i in range(len(idx)):
            f.seek(int(idx.offsets[i]))
            smi = f.readline().decode().split()[0]
            assert smi == surviving[i]
            assert list(store.get_fp(i).GetOnBits()) == list(_fresh_bv(smi).GetOnBits())
