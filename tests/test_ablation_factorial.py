"""Scaffold×SA factorial ablation build (Pi Gate-1 21:59) — cell-equivalence, anti-leakage, aggregator.

BUILD-ONLY guards: the 4 new configs each differ from their baseline by EXACTLY one knob; the S-off
cell launchers/smokes carry NO scaffold objective and NEVER pass --scaffolds to training (Pi #2),
while every cell is evaluator-scored on the same frozen panel; and the factorial aggregator is
fail-closed on seed/base/N/cell-map and correct on interaction + bootstrap determinism.
"""
import re
from pathlib import Path

import pytest
import yaml

import hashlib
import json

from scripts.ablation_factorial_report import (
    simple_effects, bootstrap_diff, bootstrap_interaction, crosslink_cell,
    BASE_SHA_EXPECTED, OPT_EXPECTED, N_EXPECTED, GEN_SEED_EXPECTED, CHUNK_EXPECTED,
    GEN_PROTOCOL_EXPECTED, PINS, REQUIRED_METRIC_KEYS, _obj_sha,
)

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / 'config'

# new config -> (baseline, sa_from, sa_to, scaffold_obj_expected)
CELL_CONFIGS = {
    'objectives_case_b_uv_scaffoldonly_soft.yaml': ('objectives_case_b_uv_scaffold_soft.yaml', 0.5, 0.2, True),
    'objectives_case_a_bee_scaffoldonly_soft.yaml': ('objectives_case_a_bee_scaffold_soft.yaml', 0.5, 0.2, True),
    'objectives_case_b_uv_saonly_soft.yaml': ('objectives_case_b_uv_soft.yaml', 0.2, 0.5, False),
    'objectives_case_a_bee_saonly_soft.yaml': ('objectives_case_a_bee_soft.yaml', 0.2, 0.5, False),
}

# launcher -> S-on (passes --scaffolds to training)
LAUNCHERS = {
    'launch_case_b_uv_scaffoldonly.sh': True, 'launch_case_b_uv_saonly.sh': False,
    'launch_case_a_bee_scaffoldonly.sh': True, 'launch_case_a_bee_saonly.sh': False,
    'launch_case_b_uv_seed2_y00.sh': False, 'launch_case_b_uv_seed2_y10.sh': True,
    'launch_case_b_uv_seed2_y01.sh': False, 'launch_case_b_uv_seed2_y11.sh': True,
}
SMOKES = {'smoke_case_b_uv_scaffoldonly.sh': True, 'smoke_case_a_bee_scaffoldonly.sh': True,
          'smoke_case_b_uv_saonly.sh': False, 'smoke_case_a_bee_saonly.sh': False}


def _objs(rel):
    return {o['name']: o for o in yaml.safe_load((CFG / rel).read_text())['objectives']}


# ---- cell-equivalence: EXACTLY one knob vs baseline (Pi task #4) --------------------------------
@pytest.mark.parametrize('new', sorted(CELL_CONFIGS))
def test_config_differs_from_baseline_by_only_sa_weight(new):
    base, sa_from, sa_to, _ = CELL_CONFIGS[new]
    dn, db = yaml.safe_load((CFG / new).read_text()), yaml.safe_load((CFG / base).read_text())
    on, ob = _objs(new), _objs(base)
    assert set(on) == set(ob), 'objective set changed'
    diffs = [k for k in on if on[k] != ob[k]]
    assert diffs == ['sa'], f'expected only sa to differ, got {diffs}'
    assert ob['sa']['weight'] == sa_from and on['sa']['weight'] == sa_to
    # everything outside `objectives` byte-identical after parse
    assert {k: v for k, v in dn.items() if k != 'objectives'} == \
           {k: v for k, v in db.items() if k != 'objectives'}


@pytest.mark.parametrize('new', sorted(CELL_CONFIGS))
def test_active_objectives_keep_abstain_false(new):
    for name, o in _objs(new).items():
        if not o.get('report_only'):
            assert o.get('abstain_on_fail') is False, f'{new}:{name} must keep abstain_on_fail:false'


# ---- anti-leakage: S-off cells never train on scaffolds; all cells evaluator-scored (Pi #2) -----
def _training_block(text):
    return text.split('scripts/finetune_rl.py')[-1].split('--output')[0]


def _eval_block(text):
    return text.split('scripts/case_b_heldout_eval.py')[-1].split('--out ')[0]


@pytest.mark.parametrize('launcher', sorted(LAUNCHERS))
def test_launcher_training_scaffolds_matches_cell(launcher):
    text = (ROOT / 'scripts' / launcher).read_text()
    s_on = LAUNCHERS[launcher]
    assert ('--scaffolds' in _training_block(text)) is s_on, \
        f'{launcher}: training --scaffolds must be {"present" if s_on else "ABSENT"} (Pi #2)'
    # every cell — S-on AND S-off — is scored on the SAME frozen panel by the evaluator.
    assert '--scaffolds' in _eval_block(text), f'{launcher}: evaluator must score on the panel'
    # mandatory SHA-pinned comparator retained for every cell.
    assert '_check_sha "$COMPARATOR"' in text and 'COMPARATOR_SHA=' in text


@pytest.mark.parametrize('launcher', sorted(LAUNCHERS))
def test_soff_launcher_config_has_no_scaffold_objective(launcher):
    if LAUNCHERS[launcher]:
        return
    m = re.search(r'^OBJ=config/(\S+)$', (ROOT / 'scripts' / launcher).read_text(), re.M)
    assert m, f'{launcher}: no OBJ= line'
    names = set(_objs(m.group(1)))
    assert 'uv_scaffold' not in names and 'bee_scaffold' not in names, \
        f'{launcher}: S-off cell config must have NO scaffold objective'


@pytest.mark.parametrize('smoke', sorted(SMOKES))
def test_smoke_training_scaffolds_matches_cell(smoke):
    text = (ROOT / 'scripts' / smoke).read_text()
    s_on = SMOKES[smoke]
    train = text.split('scripts/finetune_rl.py')[-1].split('scripts/smoke_case_b_check.py')[0]
    assert ('--scaffolds' in train) is s_on, f'{smoke}: training --scaffolds must match S={s_on}'
    assert ('--scaffold-term' in text) is s_on, f'{smoke}: checker scaffold-term must match S={s_on}'


# ---- aggregator: arithmetic, fail-closed, bootstrap determinism (Pi #4,#6,#7) -------------------
def test_simple_effects_and_interaction_arithmetic():
    se = simple_effects({'y00': 1.0, 'y10': 3.0, 'y01': 2.0, 'y11': 5.0})
    assert se['simple_effect_S_at_A_baseline'] == 2.0     # y10 - y00
    assert se['simple_effect_S_at_A_raised'] == 3.0       # y11 - y01
    assert se['simple_effect_A_at_S_off'] == 1.0          # y01 - y00
    assert se['simple_effect_A_at_S_on'] == 2.0           # y11 - y10
    assert se['interaction'] == 1.0                       # 5 - 3 - 2 + 1
    assert se['main_effect_S_avg_of_simple_effects'] == 2.5
    assert 'no unique %-split' in se['_label']


def test_bootstrap_is_deterministic_for_fixed_seed():
    a, b = [0.1, 0.5, 0.9, 0.3, 0.7] * 20, [0.2, 0.2, 0.4] * 20
    assert bootstrap_diff(a, b, seed=42) == bootstrap_diff(a, b, seed=42)
    assert bootstrap_diff(a, b, seed=42) != bootstrap_diff(a, b, seed=7)
    bi = bootstrap_interaction({'y00': a, 'y10': b, 'y01': a, 'y11': b}, seed=3)
    assert bi == bootstrap_interaction({'y00': a, 'y10': b, 'y01': a, 'y11': b}, seed=3)


# ---- cross-linking fixture: a fully-consistent Case-B y10 (S-on) cell on disk ------------------
COMMIT = 'a' * 40
TAG = 'case_b_scaffoldonly_authorized'
SEED_TRAIN = 20260905


def _metric_block():
    return {k: (False if k == 'gaming_fail' else 0.5) for k in REQUIRED_METRIC_KEYS}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_cell(tmp, case='B', cell='y10'):
    """Write a valid, internally cross-linked cell; return (spec, paths) for later mutation."""
    p = {n: tmp / n for n in ('model.pt', 'final.smi', 'base.smi', 'comp.smi',
                              'complete.json', 'published.json', 'manifest.json', 'heldout.json')}
    p['model.pt'].write_bytes(b'MODEL-' + cell.encode())
    p['final.smi'].write_text('CCO\nc1ccccc1\n')
    p['base.smi'].write_text('CCN\nCCC\n')
    p['comp.smi'].write_text('CCCO\nCCOC\n')
    hm, hf, hb, hc = (_sha(p['model.pt']), _sha(p['final.smi']), _sha(p['base.smi']), _sha(p['comp.smi']))
    pins = PINS[case]
    p['complete.json'].write_text(json.dumps({
        'status': 'COMPLETE', 'sha256': {'model_pt': hm},
        'run_identity': {'seed': SEED_TRAIN, 'base_sha256': BASE_SHA_EXPECTED,
                         'objectives_sha256': _obj_sha(case, cell), 'git_commit': COMMIT,
                         'opt': dict(OPT_EXPECTED)}}))
    p['published.json'].write_text(json.dumps({'status': 'PUBLISHED', 'launch_manifest_sha256': 'x'}))
    p['manifest.json'].write_text(json.dumps({
        'commit': COMMIT, 'tag_commit': COMMIT, 'authorized_tag': TAG, 'ablation_cell': cell}))
    p['heldout.json'].write_text(json.dumps({
        'frozen_protocol': {'n': N_EXPECTED, 'seed': GEN_SEED_EXPECTED, 'chunk': CHUNK_EXPECTED,
                            'generation': dict(GEN_PROTOCOL_EXPECTED)},
        'sha256': {'final_model': hm, 'final_sample': hf, 'base_sample': hb,
                   'scaffolds': pins['panel_sha'], 'training_reference': pins['ref_sha']},
        'final': _metric_block(), 'base': _metric_block(),
        'comparator_no_scaffold': {'model_sha256': pins['comp_model_sha'],
                                   'vocab_sha256': pins['comp_vocab_sha'], 'sample_sha256': hc,
                                   'metrics': _metric_block()}}))
    spec = {'case': case, 'cell': cell, 'seed': SEED_TRAIN,
            'expected_commit': COMMIT, 'expected_tag': TAG,
            'model': str(p['model.pt']), 'final_sample': str(p['final.smi']),
            'base_sample': str(p['base.smi']), 'comparator_sample': str(p['comp.smi']),
            'complete': str(p['complete.json']), 'published': str(p['published.json']),
            'launch_manifest': str(p['manifest.json']), 'heldout': str(p['heldout.json'])}
    return spec, p


def _edit(path, fn):
    d = json.loads(Path(path).read_text())
    fn(d)
    Path(path).write_text(json.dumps(d))


def test_crosslink_happy_path(tmp_path):
    spec, _ = make_cell(tmp_path)
    he = crosslink_cell(spec)                    # returns the loaded report, no raise
    assert he['final']['scaffold_mean'] == 0.5


# one mutation per cross-link (Pi 22:27: "mutation tests for each link")
def _m_ondisk_model(spec, p):
    p['model.pt'].write_bytes(b'TAMPERED')                                    # disk != recorded


def _m_ondisk_final_sample(spec, p):
    p['final.smi'].write_text('CCO\nCCO\nDIFFERENT\n')                         # disk != report


def _m_evidence_model(spec, p):
    _edit(p['complete.json'], lambda d: d['sha256'].update(model_pt='b' * 64))  # COMPLETE != disk


def _m_comparator_model(spec, p):
    _edit(p['heldout.json'], lambda d: d['comparator_no_scaffold'].update(model_sha256='b' * 64))


def _m_comparator_vocab(spec, p):
    _edit(p['heldout.json'], lambda d: d['comparator_no_scaffold'].update(vocab_sha256='b' * 64))


def _m_eval_seed(spec, p):
    _edit(p['heldout.json'], lambda d: d['frozen_protocol'].update(seed=111))


def _m_wrong_N(spec, p):
    _edit(p['heldout.json'], lambda d: d['frozen_protocol'].update(n=1000))


def _m_protocol_sampling(spec, p):
    _edit(p['heldout.json'], lambda d: d['frozen_protocol']['generation'].update(temperature=0.7))


def _m_panel_sha(spec, p):
    _edit(p['heldout.json'], lambda d: d['sha256'].update(scaffolds='b' * 64))


def _m_reference_sha(spec, p):
    _edit(p['heldout.json'], lambda d: d['sha256'].update(training_reference='b' * 64))


def _m_commit(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(git_commit='c' * 40))


def _m_tag(spec, p):
    _edit(p['manifest.json'], lambda d: d.update(authorized_tag='wrong_tag'))


def _m_manifest_cell(spec, p):
    _edit(p['manifest.json'], lambda d: d.update(ablation_cell='y00'))


def _m_training_seed(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(seed=20991231))


def _m_base_sha(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(base_sha256='d' * 64))


def _m_opt(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity']['opt'].update(steps=150))


def _m_cellmap_objsha(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(objectives_sha256=_obj_sha('B', 'y11')))


def _m_status_incomplete(spec, p):
    _edit(p['complete.json'], lambda d: d.update(status='RUNNING'))


def _m_published_status(spec, p):
    _edit(p['published.json'], lambda d: d.update(status='ROLLED_BACK'))


def _m_missing_metric(spec, p):
    _edit(p['heldout.json'], lambda d: d['final'].pop('scaffold_mean'))


MUTATIONS = [
    _m_ondisk_model, _m_ondisk_final_sample, _m_evidence_model, _m_comparator_model,
    _m_comparator_vocab, _m_eval_seed, _m_wrong_N, _m_protocol_sampling, _m_panel_sha,
    _m_reference_sha, _m_commit, _m_tag, _m_manifest_cell, _m_training_seed, _m_base_sha,
    _m_opt, _m_cellmap_objsha, _m_status_incomplete, _m_published_status, _m_missing_metric,
]


@pytest.mark.parametrize('mutate', MUTATIONS, ids=[m.__name__[3:] for m in MUTATIONS])
def test_crosslink_rejects_each_broken_link(tmp_path, mutate):
    spec, p = make_cell(tmp_path)
    mutate(spec, p)
    with pytest.raises(ValueError):
        crosslink_cell(spec)
