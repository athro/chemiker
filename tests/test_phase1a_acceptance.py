"""§13 acceptance tests — must pass before any RL. Oracle direction/units, report-only
arithmetic, AD/abstention, no-hard-threshold leakage, reward ablations, diversity/novelty,
oracle-gaming probes. (Phase-1a, v0.3 §13.)"""
import pytest

from chemiker.config import RLConfig, ObjectiveSpec, load_rl_config
from chemiker.oracles.base import RDKitOracle, BaseOracle
from chemiker.rl.reward import RewardFunction

ASPIRIN = 'CC(=O)Oc1ccccc1C(=O)O'
HEXANE = 'CCCCCC'
AZOBENZENE = 'c1ccc(/N=N/c2ccccc2)cc1'      # extended conjugation (a real chromophore motif)


def _rf(objs, constraints=None, oracles=None, **kw):
    cfg = RLConfig(objectives=objs, constraints=constraints or [], **kw)
    return RewardFunction(cfg, oracles=oracles or {'rdkit': RDKitOracle()})


# --- §13.1 oracle direction + units --------------------------------------
def test_oracle_direction_and_units():
    # an inert alkane must NOT score as a chromophore; a conjugated molecule must.
    conj = ObjectiveSpec(name='largest_conjugated_system', source='rdkit',
                         goal='maximize', low=0, high=12, weight=1.0)
    rf = _rf([conj])
    assert rf.score_one(HEXANE).reward == pytest.approx(0.0)     # 0 conjugated atoms
    assert rf.score_one(AZOBENZENE).reward > 0.8                 # large conjugated system
    # logp direction/units: a fat alkane is more lipophilic than methanol.
    lp = ObjectiveSpec(name='logp', source='rdkit', goal='maximize', low=-2, high=6, weight=1.0)
    rlp = _rf([lp])
    assert rlp.score_one(HEXANE).reward > rlp.score_one('CO').reward


# --- §13.2 report-only arithmetic ----------------------------------------
def test_report_only_provably_inert_to_reward():
    qed = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=1.0)
    ro = ObjectiveSpec(name='logp', source='rdkit', goal='maximize', low=-2, high=5,
                       weight=5.0, report_only=True)   # big weight — must STILL not move reward
    base = _rf([qed]).score_one(ASPIRIN).reward
    withro = _rf([qed, ro])
    assert withro.score_one(ASPIRIN).reward == pytest.approx(base)
    assert 'des_logp' in withro.evaluate([ASPIRIN])    # yet appears in diagnostics


# --- §13.3 AD / abstention -----------------------------------------------
class _AbstainOracle(BaseOracle):
    """An oracle that always abstains (returns None) — models an out-of-domain/failed call."""
    def supports(self, name): return True
    def available_properties(self): return ['anything']
    def compute(self, name, smiles, mol=None): return None


def test_abstention_does_not_collapse_reward_but_cannot_be_farmed():
    # qed (active, w1) + a term whose oracle ABSTAINS (returns None), also active w1.
    qed = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=1.0)
    absta = ObjectiveSpec(name='anything', source='faker', goal='maximize', low=0, high=1,
                          weight=1.0)
    oracles = {'rdkit': RDKitOracle(), 'faker': _AbstainOracle()}
    rf = RewardFunction(RLConfig(objectives=[qed, absta]), oracles=oracles)
    qed_only = _rf([qed]).score_one(ASPIRIN).reward
    b = rf.score_one(ASPIRIN)
    # §5.1b: the failing oracle does NOT collapse the reward — qed still contributes (>0).
    assert b.reward > 0.0
    # anti-gaming (Pi blocker 3): the abstained term keeps its weight in the FIXED denominator,
    # so abstention HALVES the reward here — it can never RAISE it toward the qed-only value.
    assert b.reward == pytest.approx(qed_only / 2)
    assert b.reward < qed_only
    assert 'anything' in b.abstained                    # abstention is observable per molecule
    assert rf.score_batch([ASPIRIN])[0] == pytest.approx(b.reward)   # one scoring path


def test_abstention_rate_is_emitted_by_evaluate():
    qed = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=1.0)
    absta = ObjectiveSpec(name='anything', source='faker', goal='maximize', low=0, high=1,
                          weight=1.0)
    rf = RewardFunction(RLConfig(objectives=[qed, absta]),
                        oracles={'rdkit': RDKitOracle(), 'faker': _AbstainOracle()})
    out = rf.evaluate([ASPIRIN, 'CCO', 'c1ccccc1'])
    assert out['abstain_anything'] == pytest.approx(1.0)   # abstains on every valid molecule
    assert out['abstain_qed'] == pytest.approx(0.0)


def test_ad_soft_downweights_never_silently_rewards():
    obj = ObjectiveSpec(name='x', source='jaqpot', goal='maximize', ad='soft', ad_floor=0.3)
    # fully out of domain (confidence 0) floors at ad_floor; fully in domain is 1.0.
    assert RewardFunction._ad_factor(obj, 'soft', {'in_domain': False, 'confidence': 0.0}) \
        == pytest.approx(0.3)
    assert RewardFunction._ad_factor(obj, 'soft', {'in_domain': True, 'confidence': 1.0}) \
        == pytest.approx(1.0)


# --- §13.4 no hard-threshold leakage -------------------------------------
def test_soft_stage2_config_has_no_hard_property_gates():
    cfg = load_rl_config('config/objectives_pubchem_safe_stage2_soft.yaml')
    assert cfg.constraints == []           # every criterion is a soft objective
    assert cfg.elements_allowed is None
    assert cfg.no_radicals is False
    # the former hard criteria now exist as soft objectives:
    names = {o.name for o in cfg.objectives}
    assert {'molecular_weight', 'num_rings', 'NumRadicalElectrons'} <= names


def test_no_hard_gate_means_large_molecule_is_scored_not_zeroed():
    mw = ObjectiveSpec(name='molecular_weight', source='rdkit', goal='band',
                       low=150, high=900, edge_width=30, weight=1.0)
    rf = _rf([mw], constraints=[])        # NO hard constraints
    big = 'C' * 120                        # ~1680 Da, well above the band
    b = rf.score_one(big)
    assert b.constraints_ok is True        # NOT hard-rejected
    assert 0.0 <= b.reward <= 1.0          # scored softly (low, but a real desirability)


# --- §13.5 reward ablations ----------------------------------------------
def test_each_term_contributes_none_inert():
    qed = ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=1.0)
    lp = ObjectiveSpec(name='logp', source='rdkit', goal='minimize', low=-2, high=5, weight=1.0)
    full = _rf([qed, lp]).score_one(ASPIRIN).reward
    drop_qed = _rf([lp]).score_one(ASPIRIN).reward
    drop_lp = _rf([qed]).score_one(ASPIRIN).reward
    # removing either term changes the reward => neither is inert or fully dominant.
    assert full != pytest.approx(drop_qed)
    assert full != pytest.approx(drop_lp)


# --- §13.6 diversity / novelty vs a stored seen-set ----------------------
def test_novelty_measured_against_stored_seen_set():
    from chemiker.provenance import SeenSet
    seen = SeenSet(backend='bloom', key='canonical_smiles', expected_n=1000)
    seen.add(ASPIRIN)
    assert ASPIRIN in seen                 # a recorded molecule is NOT novel
    assert 'c1ccc2ccccc2c1' not in seen     # an unseen molecule IS novel (naphthalene)


# --- §13.7 oracle-gaming probe -------------------------------------------
def test_gaming_conjugation_is_bounded_by_a_band():
    # "maximise conjugation" alone would reward an ever-larger polyene without limit; a BAND
    # desirability on the same descriptor makes an over-large gamed molecule score WORSE than a
    # moderate one (anti-gaming, cf. the 2026-06-29 BRICS probe).
    band = ObjectiveSpec(name='largest_conjugated_system', source='rdkit', goal='band',
                         low=6, high=14, edge_width=1.0, weight=1.0)
    rf = _rf([band])
    moderate = rf.score_one(AZOBENZENE).reward            # 12 conjugated atoms — inside the band
    gamed = rf.score_one('C=C' + 'C=C' * 40).reward       # giant polyene — far outside the band
    assert moderate > gamed
