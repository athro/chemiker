"""Pi Stage-2 Gate-1 blocker F — pure science-check helpers (no GPU/model needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import stage2_science_checks as S
from chemiker.config import RLConfig, ObjectiveSpec
from dataclasses import dataclass, field


def test_abstention_trajectory_detects_enrichment():
    rising = [{'step': 1, 'abstain_x': 0.0}, {'step': 5, 'abstain_x': 0.3}]
    out = S.abstention_trajectory(rising)
    assert out['abstain_x']['delta'] == 0.3 and out['enrichment_detected'] is True
    flat = [{'step': 1, 'abstain_x': 0.0}, {'step': 5, 'abstain_x': 0.0}]
    assert S.abstention_trajectory(flat)['enrichment_detected'] is False


def test_qed_ablation_structure_and_effect():
    from chemiker.rl.reward import RewardFunction
    from chemiker.oracles.base import RDKitOracle
    import copy
    active = RLConfig(objectives=[
        ObjectiveSpec(name='qed', goal='maximize', low=0, high=1, weight=1.0),
        ObjectiveSpec(name='logp', goal='maximize', low=-2, high=5, weight=1.0)])
    report = copy.deepcopy(active)
    report.objectives[0].report_only = True
    oracles = {'rdkit': RDKitOracle()}
    out = S.qed_ablation(RewardFunction(active, oracles=oracles),
                         RewardFunction(report, oracles=oracles),
                         ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'CCCCCC'])
    assert out['n'] == 4
    assert 0.0 <= out['mean_reward_qed_active'] <= 1.0
    # dropping qed to report_only changes the reward (qed is not inert here)
    assert out['mean_abs_delta'] > 0.0
    assert out['rank_correlation'] is None or -1.0 <= out['rank_correlation'] <= 1.0


@dataclass
class _BD:
    constraints_ok: bool
    raw: dict = field(default_factory=dict)


class _StubReward:
    def __init__(self, table):
        self.table = table
    def score_one(self, s):
        return self.table[s]


def test_joint_pass_rate():
    rf = _StubReward({
        'a': _BD(True, {'skin': 0.1, 'carcinogenicity': 0.2}),   # pass
        'b': _BD(True, {'skin': 0.9, 'carcinogenicity': 0.1}),   # fail (skin)
        'c': _BD(True, {'skin': 0.1, 'carcinogenicity': 0.1}),   # pass
        'd': _BD(False, {}),                                     # not scored
    })
    out = S.joint_pass_rate(rf, ['a', 'b', 'c', 'd'])
    assert out['n_scored'] == 3
    assert abs(out['joint_pass_rate'] - 2 / 3) < 1e-9
