"""§5.1d BINDING contract: report_only excluded from numerator AND active-weight denominator
in score_one/score_batch, still emitted by evaluate(); all-report_only + weight validation."""
import math

import pytest
from pydantic import ValidationError

from chemiker.config import RLConfig, ObjectiveSpec
from chemiker.rl.reward import RewardFunction

ASPIRIN = 'CC(=O)Oc1ccccc1C(=O)O'


def _rf(objs):
    return RewardFunction(RLConfig(objectives=objs))


def test_report_only_changes_no_reward():
    qed = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=1.0)
    logp_ro = ObjectiveSpec(name='logp', source='rdkit', goal='maximize', low=-2, high=5,
                            weight=1.0, report_only=True)
    active_only = _rf([qed])
    with_ro = _rf([qed, logp_ro])
    # identical reward in BOTH score_one and score_batch — the report_only term contributes
    # neither to the numerator nor to the denominator.
    assert with_ro.score_one(ASPIRIN).reward == pytest.approx(active_only.score_one(ASPIRIN).reward)
    smis = [ASPIRIN, 'CCO', 'c1ccccc1']
    assert list(with_ro.score_batch(smis)) == pytest.approx(list(active_only.score_batch(smis)))


def test_report_only_still_emitted_by_evaluate():
    qed = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=1.0)
    logp_ro = ObjectiveSpec(name='logp', source='rdkit', goal='maximize', low=-2, high=5,
                            weight=1.0, report_only=True)
    out = _rf([qed, logp_ro]).evaluate([ASPIRIN, 'CCO'])
    assert 'des_logp' in out and 'raw_logp' in out       # diagnostics still emitted
    assert out['n_active_objectives'] == 1               # only qed is active


def test_all_report_only_evaluate_allowed_training_fails():
    ro = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1,
                       weight=1.0, report_only=True)
    rf = _rf([ro])
    # evaluate() (diagnostics) is ALLOWED with zero active objectives.
    out = rf.evaluate([ASPIRIN])
    assert out['mean_reward'] is None                    # no fabricated denominator
    assert out['n_active_objectives'] == 0
    assert 'des_qed' in out                              # still computed + emitted
    # a training/scoring call FAILS FAST (never fabricate a denominator).
    with pytest.raises(RuntimeError):
        rf.score_batch([ASPIRIN])


def test_zero_active_weight_fails_scoring():
    # active objective present but zero weight -> zero active weight -> scoring fails fast.
    z = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=0.0)
    with pytest.raises(RuntimeError):
        _rf([z]).score_batch([ASPIRIN])


@pytest.mark.parametrize('bad', [-1.0, -0.001, float('inf'), float('nan')])
def test_bad_weight_rejected_at_load(bad):
    with pytest.raises(ValidationError):
        ObjectiveSpec(name='x', weight=bad)
