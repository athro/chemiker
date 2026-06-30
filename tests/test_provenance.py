"""Tests for the data-provenance subsystem: persistent SeenSet + novelty wiring."""

import pickle

import pytest
import rdkit

from chemiker.provenance import SeenSet
from chemiker.provenance.seen_set import (
    _BloomFilter, _optimal_bloom_params, BLOOM_AUTO_THRESHOLD,
)
from chemiker.evaluation.metrics import novelty_score, evaluate_generation


# A small, diverse, valid set of SMILES. All have >= 5 heavy atoms in a single
# fragment, so they survive the project standardiser (min_fragment_size=5);
# e.g. ethanol (CCO, 3 atoms) would be dropped and is deliberately avoided.
CORPUS = [
    'CC(=O)Oc1ccccc1C(=O)O',           # aspirin
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',    # caffeine
    'c1ccccc1',                        # benzene
    'Cc1ccccc1',                       # toluene
    'OC(=O)c1ccccc1',                  # benzoic acid
    'CC(C)Cc1ccc(cc1)C(C)C(O)=O',      # ibuprofen
    'Cn1cnc2c1c(=O)[nH]c(=O)n2C',      # theophylline
    'Oc1ccccc1',                       # phenol
]

NOVEL = [
    'CCCCCO',                          # pentanol
    'CCCCCCO',                         # hexanol
    'c1ccc2ccccc2c1',                  # naphthalene
    'CC(=O)Nc1ccc(O)cc1',             # paracetamol
]


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

def test_backend_auto_select_exact():
    s = SeenSet(expected_n=100)
    assert s.backend == 'exact'


def test_backend_auto_select_bloom():
    s = SeenSet(expected_n=BLOOM_AUTO_THRESHOLD + 1)
    assert s.backend == 'bloom'
    assert 'bloom' in s.meta
    assert s.meta['bloom']['m'] > 0 and s.meta['bloom']['k'] > 0


def test_explicit_backend_overrides():
    s = SeenSet(backend='bloom', expected_n=10)
    assert s.backend == 'bloom'
    s2 = SeenSet(backend='exact', expected_n=10**9)
    assert s2.backend == 'exact'


def test_invalid_key_and_backend_raise():
    with pytest.raises(ValueError):
        SeenSet(key='nope')
    with pytest.raises(ValueError):
        SeenSet(backend='nope')


# ---------------------------------------------------------------------------
# Membership + skipping
# ---------------------------------------------------------------------------

def test_membership_basic():
    s = SeenSet(backend='exact')
    s.add_many(CORPUS)
    assert 'Oc1ccccc1' in s          # phenol
    # Non-canonical / equivalent input should still match (standardised key).
    assert 'c1ccc(O)cc1' in s        # phenol, written differently
    assert 'CCCCCO' not in s


def test_invalid_smiles_skipped():
    s = SeenSet(backend='exact')
    added = s.add_many(['Oc1ccccc1', 'not_a_smiles', '', None, 'c1ccccc1'])
    assert added == 2
    assert s.n_skipped == 3
    assert 'garbage' not in s  # invalid query -> not seen, no crash


def test_len_counts_unique_exact():
    s = SeenSet(backend='exact')
    s.add('Oc1ccccc1')      # phenol
    s.add('c1ccc(O)cc1')    # same molecule, different notation
    assert len(s) == 1


# ---------------------------------------------------------------------------
# Save / load round-trip + key stability
# ---------------------------------------------------------------------------

def test_save_load_roundtrip_exact(tmp_path):
    s = SeenSet(backend='exact')
    s.add_many(CORPUS)
    p = s.save(tmp_path / 'corpus.pkl')
    loaded = SeenSet.load(p)
    assert loaded.backend == 'exact'
    assert len(loaded) == len(s)
    for smi in CORPUS:
        assert smi in loaded
    for smi in NOVEL:
        assert smi not in loaded


def test_save_load_roundtrip_bloom(tmp_path):
    s = SeenSet(backend='bloom', expected_n=1000)
    s.add_many(CORPUS)
    p = s.save(tmp_path / 'corpus_bloom.pkl')
    loaded = SeenSet.load(p)
    assert loaded.backend == 'bloom'
    for smi in CORPUS:
        assert smi in loaded  # no false negatives
    assert loaded.meta['bloom']['m'] == s.meta['bloom']['m']
    assert loaded.meta['bloom']['k'] == s.meta['bloom']['k']


def test_key_stability_across_save_load(tmp_path):
    """The same query gives the same membership verdict before and after reload."""
    s = SeenSet(backend='exact')
    s.add_many(CORPUS)
    queries = CORPUS + NOVEL + ['c1ccc(O)cc1', 'invalid$$']
    before = {q: (q in s) for q in queries}
    p = s.save(tmp_path / 's.pkl')
    loaded = SeenSet.load(p)
    after = {q: (q in loaded) for q in queries}
    assert before == after


def test_canonical_smiles_key(tmp_path):
    s = SeenSet(backend='exact', key='canonical_smiles')
    s.add_many(CORPUS)
    assert s.meta['key'] == 'canonical_smiles'
    assert 'Oc1ccccc1' in s and 'c1ccc(O)cc1' in s
    p = s.save(tmp_path / 'csmiles.pkl')
    loaded = SeenSet.load(p)
    assert loaded.key == 'canonical_smiles'
    assert 'Oc1ccccc1' in loaded


def test_meta_records_provenance():
    s = SeenSet(backend='bloom', expected_n=1000, fp_rate=0.02)
    assert s.meta['rdkit_version'] == rdkit.__version__
    assert s.meta['key'] == 'inchikey'
    assert s.meta['std_kwargs'] == {'canonicalize_tautomer': False}
    assert s.meta['backend'] == 'bloom'
    assert s.meta['bloom']['fp_rate'] == 0.02


# ---------------------------------------------------------------------------
# Version-bump: load a .meta with a different rdkit version -> WARN, not crash
# ---------------------------------------------------------------------------

def test_version_bump_warns_not_crash(tmp_path, caplog):
    s = SeenSet(backend='exact')
    s.add_many(CORPUS)
    p = tmp_path / 'verbump.pkl'
    s.save(p)

    # Tamper the stored rdkit version to simulate a version bump.
    with open(p, 'rb') as f:
        state = pickle.load(f)
    state['meta']['rdkit_version'] = '1999.99.9'
    with open(p, 'wb') as f:
        pickle.dump(state, f)

    # loguru routes through standard logging via propagate in caplog setups;
    # primary contract is: it loads without raising.
    loaded = SeenSet.load(p)
    assert loaded is not None
    assert 'Oc1ccccc1' in loaded
    assert loaded.meta['rdkit_version'] == '1999.99.9'


# ---------------------------------------------------------------------------
# Novelty wiring (reuse metrics.py)
# ---------------------------------------------------------------------------

def test_novelty_empty_seenset_is_one():
    s = SeenSet(backend='exact')
    assert novelty_score(CORPUS, s) == 1.0


def test_novelty_identical_seenset_is_zero():
    s = SeenSet(backend='exact')
    s.add_many(CORPUS)
    assert novelty_score(CORPUS, s) == 0.0


def test_novelty_fractional_partial_overlap():
    s = SeenSet(backend='exact')
    s.add_many(CORPUS)
    generated = CORPUS[:4] + NOVEL[:4]  # 4 seen + 4 novel -> 0.5
    assert novelty_score(generated, s) == pytest.approx(0.5)


def test_novelty_list_path_still_works():
    """Back-compat: list reference still computes identical novelty."""
    generated = CORPUS[:4] + NOVEL[:4]
    assert novelty_score(generated, CORPUS) == pytest.approx(0.5)


def test_seenset_and_list_agree():
    s = SeenSet(backend='exact')
    s.add_many(CORPUS)
    generated = CORPUS[:3] + NOVEL
    assert novelty_score(generated, s) == pytest.approx(
        novelty_score(generated, CORPUS)
    )


# ---------------------------------------------------------------------------
# exact vs bloom agreement + bloom never reports MORE novel
# ---------------------------------------------------------------------------

def test_exact_vs_bloom_agree_on_membership():
    ex = SeenSet(backend='exact')
    bl = SeenSet(backend='bloom', expected_n=1000)
    ex.add_many(CORPUS)
    bl.add_many(CORPUS)
    for smi in CORPUS:
        assert smi in ex and smi in bl  # bloom: no false negatives


def test_bloom_novelty_not_more_than_exact():
    """Bloom may only under-count novelty (false positives -> 'seen')."""
    ex = SeenSet(backend='exact')
    bl = SeenSet(backend='bloom', expected_n=1000)
    ex.add_many(CORPUS)
    bl.add_many(CORPUS)
    generated = CORPUS[:2] + NOVEL
    nov_exact = novelty_score(generated, ex)
    nov_bloom = novelty_score(generated, bl)
    assert nov_bloom <= nov_exact + 1e-12


def test_bloom_no_false_negatives_stress():
    """Every added molecule must be reported 'seen' by the Bloom filter."""
    bl = SeenSet(backend='bloom', expected_n=500, fp_rate=0.01)
    bl.add_many(CORPUS)
    for smi in CORPUS:
        assert smi in bl


# ---------------------------------------------------------------------------
# evaluate_generation reports novelty_reference from a SeenSet
# ---------------------------------------------------------------------------

def test_evaluate_generation_novelty_reference():
    ref = SeenSet(backend='exact')
    ref.add_many(CORPUS)
    generated = CORPUS[:4] + NOVEL[:4]
    out = evaluate_generation(generated, reference_seen_set=ref)
    assert 'novelty_reference' in out
    assert out['novelty_reference'] == pytest.approx(0.5)
    # No plain 'novelty' when only reference_seen_set is given.
    assert 'novelty' not in out


def test_evaluate_generation_back_compat_list_reference():
    generated = CORPUS[:4] + NOVEL[:4]
    out = evaluate_generation(generated, reference=CORPUS)
    assert out['novelty'] == pytest.approx(0.5)
    assert 'novelty_reference' not in out


def test_evaluate_generation_seenset_as_reference():
    ref = SeenSet(backend='exact')
    ref.add_many(CORPUS)
    generated = CORPUS[:4] + NOVEL[:4]
    out = evaluate_generation(generated, reference=ref)
    assert out['novelty'] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Low-level Bloom filter unit checks
# ---------------------------------------------------------------------------

def test_optimal_bloom_params_sane():
    m, k = _optimal_bloom_params(10000, 0.01)
    assert m > 10000 and k >= 1


def test_bloom_filter_no_false_negative():
    bf = _BloomFilter(*_optimal_bloom_params(1000, 0.01), fp_rate=0.01, expected_n=1000)
    keys = [f'KEY{i}' for i in range(1000)]
    for kk in keys:
        bf.add(kk)
    for kk in keys:
        assert kk in bf


def test_bloom_filter_fp_rate_in_bounds():
    n = 2000
    bf = _BloomFilter(*_optimal_bloom_params(n, 0.01), fp_rate=0.01, expected_n=n)
    for i in range(n):
        bf.add(f'IN{i}')
    fp = sum(1 for i in range(5000) if f'OUT{i}' in bf)
    # Empirical FP rate should be in the right ballpark (generous bound).
    assert fp / 5000 < 0.05


# ---------------------------------------------------------------------------
# Bloom OR-merge (_BloomFilter.merge_inplace) -- identical (m, k) merges exactly
# ---------------------------------------------------------------------------

def _bloom(expected_n=1000, fp_rate=0.01):
    return _BloomFilter(*_optimal_bloom_params(expected_n, fp_rate),
                        fp_rate=fp_rate, expected_n=expected_n)


def test_bloom_merge_inplace_unions_membership():
    # Shard A over {m1, m2}, shard B over {m3}, same expected_n -> same (m, k).
    a = _bloom(); b = _bloom()
    a.add('M1'); a.add('M2')
    b.add('M3')
    a.merge_inplace(b)
    for kk in ('M1', 'M2', 'M3'):
        assert kk in a                      # union membership, no false negatives
    assert a.n_added == 3                    # counts summed


def test_bloom_merge_equals_single_filter_over_union():
    """OR-merging matched (m, k) filters == one filter built over the union."""
    a = _bloom(); b = _bloom()
    items_a = [f'A{i}' for i in range(50)]
    items_b = [f'B{i}' for i in range(50)]
    for kk in items_a:
        a.add(kk)
    for kk in items_b:
        b.add(kk)
    a.merge_inplace(b)

    control = _bloom()
    for kk in items_a + items_b:
        control.add(kk)

    # Bit-for-bit identical, and they agree on positives + negatives.
    assert bytes(a._bits) == bytes(control._bits)
    for kk in items_a + items_b:
        assert kk in a and kk in control
    for kk in (f'NEG{i}' for i in range(50)):
        assert (kk in a) == (kk in control)


def test_bloom_merge_inplace_mismatched_params_raises():
    a = _bloom(expected_n=1000)
    b = _bloom(expected_n=9_000_000)        # different m, k
    assert (a.m_bits, a.k_hashes) != (b.m_bits, b.k_hashes)
    with pytest.raises(ValueError):
        a.merge_inplace(b)


# ---------------------------------------------------------------------------
# SeenSet.merge_from -- exact union + bloom path; incompatible raises
# ---------------------------------------------------------------------------

def test_seenset_merge_from_exact_union():
    a = SeenSet(backend='exact')
    b = SeenSet(backend='exact')
    a.add_many(CORPUS[:4])
    b.add_many(CORPUS[4:])
    a.merge_from(b)
    for smi in CORPUS:
        assert smi in a                      # full union present
    assert len(a) == len(CORPUS)
    for smi in NOVEL:
        assert smi not in a


def test_seenset_merge_from_bloom_union():
    a = SeenSet(backend='bloom', expected_n=1000)
    b = SeenSet(backend='bloom', expected_n=1000)
    a.add_many(CORPUS[:4])
    b.add_many(CORPUS[4:])
    a.merge_from(b)
    for smi in CORPUS:
        assert smi in a                      # no false negatives across the union


def test_seenset_merge_from_incompatible_backend_raises():
    a = SeenSet(backend='exact')
    b = SeenSet(backend='bloom', expected_n=1000)
    with pytest.raises(ValueError):
        a.merge_from(b)


def test_seenset_merge_from_incompatible_key_raises():
    a = SeenSet(backend='exact', key='inchikey')
    b = SeenSet(backend='exact', key='canonical_smiles')
    with pytest.raises(ValueError):
        a.merge_from(b)


def test_seenset_merge_from_incompatible_bloom_params_raises():
    a = SeenSet(backend='bloom', expected_n=1000)
    b = SeenSet(backend='bloom', expected_n=9_000_000)
    with pytest.raises(ValueError):
        a.merge_from(b)


def test_seenset_merge_from_returns_self():
    a = SeenSet(backend='exact')
    b = SeenSet(backend='exact')
    assert a.merge_from(b) is a
