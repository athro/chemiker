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

from scripts.ablation_factorial_report import (
    simple_effects, bootstrap_diff, bootstrap_interaction, validate_cell,
    BASE_SHA_EXPECTED, OPT_EXPECTED, N_EXPECTED, _obj_sha,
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


def _good_complete(seed):
    return {'run_identity': {'seed': seed, 'base_sha256': BASE_SHA_EXPECTED,
                             'objectives_sha256': _obj_sha('B', 'y10'), 'opt': dict(OPT_EXPECTED)}}


def test_validate_cell_happy_path():
    assert validate_cell('B', 'y10', 20260905, _good_complete(20260905),
                         {'frozen_protocol': {'n': N_EXPECTED}}, 'M', 'S', 'M', 'S')


@pytest.mark.parametrize('mutate', ['seed', 'base', 'n', 'cellmap', 'opt', 'model_sha', 'sample_sha'])
def test_validate_cell_fail_closed(mutate):
    comp, held = _good_complete(20260905), {'frozen_protocol': {'n': N_EXPECTED}}
    args = dict(case='B', cell='y10', seed=20260905, complete=comp, heldout=held,
                model_sha_disk='M', sample_sha_disk='S', expected_model_sha='M', expected_sample_sha='S')
    if mutate == 'seed':
        comp['run_identity']['seed'] = 20270101
    elif mutate == 'base':
        comp['run_identity']['base_sha256'] = 'deadbeef'
    elif mutate == 'n':
        held['frozen_protocol']['n'] = 1000
    elif mutate == 'cellmap':
        comp['run_identity']['objectives_sha256'] = _obj_sha('B', 'y11')   # wrong cell's config
    elif mutate == 'opt':
        comp['run_identity']['opt']['steps'] = 150
    elif mutate == 'model_sha':
        args['expected_model_sha'] = 'other'
    elif mutate == 'sample_sha':
        args['expected_sample_sha'] = 'other'
    with pytest.raises(ValueError):
        validate_cell(**args)
