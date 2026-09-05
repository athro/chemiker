"""
Phase-1a shared reward-engine tests (blueprint 5.1b / 5.1c / 5.1d, acceptance 13).

Covers: sigmoid/band desirabilities + limits/monotonicity/symmetry/stability;
every invalid-config rejection path; report_only arithmetic + all-report-only;
oracle abstention; hard-threshold-leakage linter + migration; RDKit descriptor
additions incl. the avobenzone-9 conjugation correctness check; oracle direction.
"""

import math

import numpy as np
import pytest
from pydantic import ValidationError

from chemiker.config import RLConfig, ObjectiveSpec, ConstraintSpec
from chemiker.oracles.base import RDKitOracle, BaseOracle
from chemiker.rl.reward import RewardFunction, _desirability, _logistic
from chemiker.rl.constraints_migration import (
    hard_constraint_leakage, assert_no_hard_threshold_leakage, migrate_hard_constraints,
)

ASPIRIN = 'CC(=O)Oc1ccccc1C(=O)O'
BENZENE = 'c1ccccc1'
HEXANE = 'CCCCCC'
OCTINOXATE = 'CCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1'
AVOBENZONE = 'CC(C)(C)c1ccc(cc1)C(=O)CC(=O)c1ccc(OC)cc1'
BIPHENYL = 'c1ccc(-c2ccccc2)cc1'


# ============================================================ item 1: sigmoid
def _sig(direction='increasing', midpoint=0.0, width=1.0, name='x'):
    return ObjectiveSpec(name=name, goal='sigmoid', direction=direction,
                         midpoint=midpoint, width=width)


def test_sigmoid_midpoint_is_exactly_half():
    assert _desirability(_sig(midpoint=5.0), 5.0) == pytest.approx(0.5)


def test_sigmoid_limits():
    s = _sig(midpoint=0.0, width=1.0)
    assert _desirability(s, 1e9) == pytest.approx(1.0)
    assert _desirability(s, -1e9) == pytest.approx(0.0)
    assert _desirability(s, float('inf')) == pytest.approx(1.0)
    assert _desirability(s, float('-inf')) == pytest.approx(0.0)


def test_sigmoid_monotone_increasing_and_decreasing():
    inc = _sig('increasing', 0.0, 1.0)
    xs = [-3, -1, 0, 1, 3]
    ys = [_desirability(inc, x) for x in xs]
    assert all(b > a for a, b in zip(ys, ys[1:]))          # strictly increasing
    dec = _sig('decreasing', 0.0, 1.0)
    yd = [_desirability(dec, x) for x in xs]
    assert all(b < a for a, b in zip(yd, yd[1:]))          # strictly decreasing
    # decreasing is the mirror of increasing about the midpoint
    assert _desirability(dec, 2.0) == pytest.approx(_desirability(inc, -2.0))


# ============================================================ item 1: band
def _band(low=0.0, high=10.0, edge_width=1.0, name='x'):
    return ObjectiveSpec(name=name, goal='band', low=low, high=high, edge_width=edge_width)


def test_band_symmetric_about_centre():
    b = _band(0.0, 10.0, 1.0)          # centre = 5
    for delta in (0.5, 2.0, 4.0, 20.0):
        assert _desirability(b, 5 + delta) == pytest.approx(_desirability(b, 5 - delta))


def test_band_peaks_inside_and_decays_outside():
    b = _band(0.0, 10.0, 1.0)
    assert _desirability(b, 5.0) > _desirability(b, 0.0)   # inside > edge
    assert _desirability(b, 5.0) > _desirability(b, 15.0)  # inside > outside
    assert _desirability(b, -1e6) == pytest.approx(0.0)
    assert _desirability(b, 1e6) == pytest.approx(0.0)


def test_band_limits_and_infinities():
    b = _band(0.0, 10.0, 1.0)
    assert _desirability(b, float('inf')) == pytest.approx(0.0)
    assert _desirability(b, float('-inf')) == pytest.approx(0.0)


# ================================================= item 1: numerical stability
def test_desirability_finite_at_extremes():
    for spec in (_sig(midpoint=0, width=1e-3), _band(0, 10, 1e-3),
                 ObjectiveSpec(name='x', goal='maximize', low=0, high=1),
                 ObjectiveSpec(name='x', goal='target', target=0, tol=1.0)):
        for x in (1e300, -1e300, float('inf'), float('-inf')):
            v = _desirability(spec, x)
            assert math.isfinite(v) and 0.0 <= v <= 1.0
        assert _desirability(spec, float('nan')) == 0.0    # nan handled explicitly


def test_logistic_stable_no_overflow():
    assert _logistic(1000.0) == pytest.approx(1.0)
    assert _logistic(-1000.0) == pytest.approx(0.0)
    assert _logistic(0.0) == pytest.approx(0.5)


# ==================================== item 1/2: invalid-config rejection paths
@pytest.mark.parametrize('kwargs', [
    dict(goal='sigmoid', midpoint=0.0, width=1.0),                     # no direction
    dict(goal='sigmoid', direction='up', midpoint=0.0, width=1.0),     # bad direction
    dict(goal='sigmoid', direction='increasing', width=1.0),           # no midpoint
    dict(goal='sigmoid', direction='increasing', midpoint=0.0),        # no width
    dict(goal='sigmoid', direction='increasing', midpoint=0.0, width=0.0),   # width<=0
    dict(goal='sigmoid', direction='increasing', midpoint=0.0, width=-1.0),  # width<0
    dict(goal='sigmoid', direction='increasing', midpoint=float('nan'), width=1.0),
    dict(goal='band', high=10.0, edge_width=1.0),                      # no low
    dict(goal='band', low=0.0, edge_width=1.0),                        # no high
    dict(goal='band', low=0.0, high=10.0),                             # no edge_width
    dict(goal='band', low=10.0, high=0.0, edge_width=1.0),             # high<=low
    dict(goal='band', low=0.0, high=0.0, edge_width=1.0),              # high==low
    dict(goal='band', low=0.0, high=10.0, edge_width=0.0),             # edge_width<=0
    dict(goal='band', low=0.0, high=10.0, edge_width=float('inf')),    # non-finite
    dict(goal='bogus'),                                                # unknown goal
    dict(goal='maximize', weight=-1.0),                               # negative weight
    dict(goal='maximize', weight=float('nan')),                      # non-finite weight
    dict(goal='maximize', weight=float('inf')),                     # non-finite weight
])
def test_invalid_objective_specs_fail_fast(kwargs):
    with pytest.raises(ValidationError):
        ObjectiveSpec(name='x', **kwargs)


def test_valid_sigmoid_and_band_accepted():
    ObjectiveSpec(name='x', goal='sigmoid', direction='decreasing', midpoint=500, width=25)
    ObjectiveSpec(name='x', goal='band', low=290, high=400, edge_width=10)


# ================================================= item 2: report_only contract
def _mols():
    return [ASPIRIN, BENZENE, 'CCO', OCTINOXATE, 'bad_smiles']


def test_report_only_changes_no_reward_value():
    active = RLConfig(objectives=[ObjectiveSpec(name='qed', goal='maximize', low=0, high=1)])
    withdiag = RLConfig(objectives=[
        ObjectiveSpec(name='qed', goal='maximize', low=0, high=1),
        ObjectiveSpec(name='logp', goal='maximize', low=-3, high=7, weight=5.0,
                      report_only=True),
    ])
    rf_a, rf_b = RewardFunction(active), RewardFunction(withdiag)
    ra = rf_a.score_batch(_mols())
    rb = rf_b.score_batch(_mols())
    assert list(ra) == pytest.approx(list(rb))            # report_only shifts NOTHING
    # ... yet the diagnostic term is still emitted
    ev = rf_b.evaluate(_mols())
    assert 'des_logp' in ev and 'des_qed' in ev
    assert ev['n_active_objectives'] == 1


def test_report_only_excluded_from_score_one_too():
    cfg = RLConfig(objectives=[
        ObjectiveSpec(name='qed', goal='maximize', low=0, high=1),
        ObjectiveSpec(name='mw', goal='maximize', low=0, high=1000, weight=9.0,
                      report_only=True),
    ])
    only = RLConfig(objectives=[ObjectiveSpec(name='qed', goal='maximize', low=0, high=1)])
    assert RewardFunction(cfg).score_one(ASPIRIN).reward == pytest.approx(
        RewardFunction(only).score_one(ASPIRIN).reward)


def test_all_report_only_evaluate_ok_but_scoring_fails():
    cfg = RLConfig(objectives=[
        ObjectiveSpec(name='qed', goal='maximize', low=0, high=1, report_only=True)])
    rf = RewardFunction(cfg)
    ev = rf.evaluate([ASPIRIN, BENZENE])
    assert ev['mean_reward'] is None                      # no fabricated denominator
    assert ev['n_active_objectives'] == 0
    assert 'des_qed' in ev                                # still reported
    with pytest.raises(ValueError):
        rf.score_one(ASPIRIN)
    with pytest.raises(ValueError):
        rf.score_batch([ASPIRIN])


def test_zero_active_weight_scoring_fails():
    cfg = RLConfig(objectives=[ObjectiveSpec(name='qed', goal='maximize', weight=0.0)])
    rf = RewardFunction(cfg)
    with pytest.raises(ValueError):
        rf.score_batch([ASPIRIN])


# ==================================================== item 4: oracle abstention
class _NoneOracle(BaseOracle):
    """An oracle that always fails to produce a value (returns None)."""
    def supports(self, name):
        return True
    def compute(self, name, smiles, mol=None):
        return None


def _abstain_cfg(abstain):
    return RLConfig(objectives=[
        ObjectiveSpec(name='qed', goal='maximize', low=0, high=1, weight=1.0),
        ObjectiveSpec(name='broken', source='none', goal='maximize', low=0, high=1,
                      weight=3.0, abstain_on_fail=abstain),
    ])


def test_abstain_on_fail_does_not_collapse_reward():
    oracles = {'rdkit': RDKitOracle(), 'none': _NoneOracle()}
    qed_only = RewardFunction(
        RLConfig(objectives=[ObjectiveSpec(name='qed', goal='maximize', low=0, high=1)]))
    exp = qed_only.score_one(ASPIRIN).reward
    # abstain: the failing oracle drops out of num AND den -> reward == qed-only
    rf_ab = RewardFunction(_abstain_cfg(True), oracles=oracles)
    assert rf_ab.score_one(ASPIRIN).reward == pytest.approx(exp)
    assert rf_ab.score_batch([ASPIRIN])[0] == pytest.approx(exp)
    # without abstain: the failing term scores 0 and drags the reward DOWN
    rf_no = RewardFunction(_abstain_cfg(False), oracles=oracles)
    assert rf_no.score_one(ASPIRIN).reward < exp


# ============================================ item 4: hard-threshold leakage
def _leaky_cfg():
    return RLConfig(
        constraints=[ConstraintSpec(property='molecular_weight', min=100, max=600),
                     ConstraintSpec(property='num_rings', max=8)],
        no_radicals=True,
        objectives=[ObjectiveSpec(name='qed', goal='maximize', low=0, high=1)])


def test_leakage_linter_flags_property_constraints():
    leak = hard_constraint_leakage(_leaky_cfg())
    assert set(leak) == {'molecular_weight', 'num_rings'}
    with pytest.raises(ValueError):
        assert_no_hard_threshold_leakage(_leaky_cfg())


def test_migration_removes_all_leakage_and_preserves_input():
    src = _leaky_cfg()
    migrated = migrate_hard_constraints(src)
    # input untouched (pure function)
    assert len(src.constraints) == 2 and src.no_radicals is True
    # migrated config is clean and loads/scan-clean
    assert hard_constraint_leakage(migrated) == []
    assert_no_hard_threshold_leakage(migrated)
    assert migrated.no_radicals is False
    names = {o.name for o in migrated.objectives}
    assert {'molecular_weight', 'num_rings', 'NumRadicalElectrons'} <= names
    goals = {o.name: o.goal for o in migrated.objectives}
    assert goals['molecular_weight'] == 'band'      # min+max -> band
    assert goals['num_rings'] == 'sigmoid'          # max-only -> sigmoid
    # migrated config actually scores
    rf = RewardFunction(migrated)
    assert 0.0 <= rf.score_one(ASPIRIN).reward <= 1.0


def test_shipped_configs_untouched_still_have_hard_constraints():
    # We deliberately did NOT auto-migrate shipped configs (would change reward values).
    from chemiker.config import load_rl_config
    cfg = load_rl_config('config/objectives.yaml')
    assert hard_constraint_leakage(cfg)              # still present, by design


# ================================= item 3: RDKit descriptor additions + direction
def test_descriptor_autoregister_and_aliases():
    o = RDKitOracle()
    props = o.available_properties()
    # auto-registered RDKit descriptors now available
    for name in ('MolMR', 'NumRadicalElectrons', 'NumHeteroatoms'):
        assert name in props
    # 13 hand-written aliases kept on top (qed maps to QED, not shadowed)
    assert o.compute('qed', ASPIRIN) == pytest.approx(0.55, abs=0.02)
    assert len(props) > 200


def test_largest_conjugated_system_validation_numbers():
    o = RDKitOracle()
    lcs = lambda s: o.compute('largest_conjugated_system', s)
    assert lcs(OCTINOXATE) == 12
    assert lcs(BIPHENYL) == 12
    assert lcs(BENZENE) == 6
    assert lcs(HEXANE) == 0
    assert lcs(AVOBENZONE) == 9        # beta-diketone SPLITS the conjugation


def test_conjugation_fraction_helpers():
    o = RDKitOracle()
    assert o.compute('frac_aromatic_atoms', BENZENE) == pytest.approx(1.0)
    assert o.compute('frac_aromatic_atoms', HEXANE) == pytest.approx(0.0)
    assert o.compute('frac_conjugated_bonds', HEXANE) == pytest.approx(0.0)
    assert o.compute('num_conjugated_bonds', BENZENE) == 6


def test_inert_alkane_does_not_score_as_uv_filter():
    # 'is a chromophore' desirability over conjugated-system size
    o = RDKitOracle()
    chrom = ObjectiveSpec(name='largest_conjugated_system', goal='sigmoid',
                          direction='increasing', midpoint=6.0, width=1.0)
    d_alkane = _desirability(chrom, o.compute('largest_conjugated_system', HEXANE))
    d_filter = _desirability(chrom, o.compute('largest_conjugated_system', OCTINOXATE))
    assert d_alkane < 0.05          # hexane: not a UV filter
    assert d_filter > 0.95          # octinoxate: strong chromophore
