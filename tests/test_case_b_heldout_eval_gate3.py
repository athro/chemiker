"""Pi Gate-3 focused tests for the scaffold held-out evaluator + launchers.

Covers the four conditions Pi named for the narrow scaffold Gate-3 patch:
  * comparator-absent  -> FATAL (no silent comparator_absent null)
  * comparator SHA-mismatch -> FATAL (both scaffold launchers preflight model AND vocab)
  * metrics-completeness    -> _score + _scaffold_metrics emit EVERY required FINAL/BASE/comparator key
  * delta-type-guard        -> _numeric_delta never subtracts booleans / lists / non-finite

These exercise the PURE (no-GPU) surface of scripts/case_b_heldout_eval.py plus structural
assertions on the two scaffold launchers. They do NOT run RL or generation.
"""
import re
from pathlib import Path

import pytest
from rdkit import Chem

from scripts.case_b_heldout_eval import (
    _isnum, _numeric_delta, _require_comparator, _score, _scaffold_metrics, SCAFFOLD_METRIC_KEYS,
)

ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD_LAUNCHERS = ('scripts/launch_case_b_uv_scaffold.sh', 'scripts/launch_case_a_bee_scaffold.sh')

# metric keys _score must always emit (Pi Gate-3: held-out AND training copy rates + basics)
SCORE_KEYS = ('n_generated', 'n_valid', 'validity', 'unique_frac', 'int_diversity',
              'heldout_nn_homing_mean', 'heldout_exact_copy_rate', 'training_exact_copy_rate')


# ---- comparator absence is FATAL (item 1) -----------------------------------------------------
def test_require_comparator_fatal_on_absent_model(tmp_path):
    with pytest.raises(SystemExit):
        _require_comparator(str(tmp_path / 'nope.pt'), str(tmp_path / 'nope.vocab.json'))


def test_require_comparator_fatal_on_absent_vocab(tmp_path):
    model = tmp_path / 'm.pt'; model.write_text('x')          # model present, vocab missing
    with pytest.raises(SystemExit):
        _require_comparator(str(model), str(tmp_path / 'missing.vocab.json'))


def test_require_comparator_none_is_noop():
    _require_comparator(None, None)                            # no comparator requested -> fine


def test_no_comparator_absent_fail_open_branch_remains():
    # the silent 'comparator_absent' recorded-null must be GONE from the evaluator.
    src = (ROOT / 'scripts/case_b_heldout_eval.py').read_text()
    assert 'comparator_absent' not in src


# ---- comparator SHA-mismatch is FATAL: launchers preflight model AND vocab (item 1) -----------
@pytest.mark.parametrize('script', SCAFFOLD_LAUNCHERS)
def test_scaffold_launcher_preflights_comparator(script):
    text = (ROOT / script).read_text()
    pins = dict(re.findall(r'^([A-Z0-9_]+_SHA)=([0-9a-f]{64})\s*$', text, re.M))
    assert 'COMPARATOR_SHA' in pins and 'COMPARATOR_VOCAB_SHA' in pins, f'{script}: comparator pins missing'
    # both the model and its vocab must be _check_sha'd BEFORE training (fatal on mismatch/absence),
    # and both hashes must land in the immutable launch manifest.
    assert '_check_sha "$COMPARATOR"' in text and '_check_sha "$COMPARATOR_VOCAB"' in text
    assert '"comparator_model":"$COMPARATOR_SHA"' in text
    assert '"comparator_vocab":"$COMPARATOR_VOCAB_SHA"' in text


# ---- metrics completeness for FINAL / BASE / comparator (item 2) -------------------------------
def test_score_emits_all_required_keys():
    # every one of FINAL/BASE/comparator is scored by this same _score() -> keys hold for all three.
    m = _score(['CCO', 'c1ccccc1', 'not_a_mol'], heldout_fps=[], heldout_keys=set(),
               train_keys={'FAKEKEY'})
    for k in SCORE_KEYS:
        assert k in m, f'missing score key {k}'
    assert 'heldout_exact_copy_rate' in m and 'training_exact_copy_rate' in m


def test_scaffold_metrics_emits_complete_analyze_evidence():
    bss = BricsScaffoldSet_or_skip()
    m = _scaffold_metrics(['CCO', 'c1ccc(O)cc1', 'CC(=O)Nc1ccccc1'], bss)
    for k in SCAFFOLD_METRIC_KEYS:
        assert k in m, f'missing scaffold key {k}'
    # non-numeric evidence must be present but is excluded from deltas by _numeric_delta.
    assert isinstance(m['gaming_reasons'], list)
    assert isinstance(m['top_structures'], list)


def test_scaffold_metrics_empty_when_no_set():
    assert _scaffold_metrics(['CCO'], None) == {}


# ---- delta type-guard: numeric only, never bool / list / non-finite (item 2) -------------------
def test_numeric_delta_excludes_bool_list_and_nonfinite():
    a = {'x': 1.0, 'n': 5, 'flag': True, 'reasons': ['a'], 'nan': float('nan'), 'inf': float('inf')}
    b = {'x': 0.25, 'n': 2, 'flag': False, 'reasons': [], 'nan': 0.0, 'inf': 0.0}
    d = _numeric_delta(a, b)
    assert d == {'x': 0.75, 'n': 3}
    assert 'flag' not in d and 'reasons' not in d and 'nan' not in d and 'inf' not in d


def test_isnum_rejects_bool():
    assert _isnum(1.0) and _isnum(3) and not _isnum(True) and not _isnum(False)


def test_scaffold_metrics_deltas_drop_gaming_fail():
    bss = BricsScaffoldSet_or_skip()
    fm = _scaffold_metrics(['CCO', 'c1ccc(O)cc1'], bss)
    bm = _scaffold_metrics(['CC(=O)Nc1ccccc1', 'CCN'], bss)
    d = _numeric_delta(fm, bm)
    assert 'gaming_fail' not in d and 'gaming_reasons' not in d and 'top_structures' not in d
    assert 'scaffold_mean' in d and 'mean_sa' in d      # numeric scaffold metrics DO delta


def BricsScaffoldSet_or_skip():
    from chemiker.rag.scaffolds import BricsScaffoldSet
    frags = ['[16*]c1ccccc1', '[16*]c1ccc(O)cc1', '[3*]OC']
    bss = BricsScaffoldSet.from_scaffolds(frags, mode='overlap', min_frag_atoms=4)
    if len(bss) == 0:
        pytest.skip('BRICS scaffold set empty for inline fragments')
    return bss
