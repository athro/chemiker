"""Tests for Stage-2 RL: oracle, reward function, and the RL trainer plumbing."""

import math

import pytest
import torch

from chemiker.config import (
    RLConfig, ObjectiveSpec, ConstraintSpec, RLOptimizationConfig, load_rl_config,
)
from chemiker.oracles.base import RDKitOracle
from chemiker.rl.reward import RewardFunction, _desirability
from chemiker.rl.reinforce import MolecularRLTrainer, sequence_log_probs
from chemiker.tokenizers import get_tokenizer
from chemiker.config import ModelConfig
from chemiker.models import get_model

ASPIRIN = 'CC(=O)Oc1ccccc1C(=O)O'


# ----------------------------------------------------------------- oracle
def test_rdkit_oracle_basic():
    o = RDKitOracle()
    assert o.supports('qed') and o.supports('logp')
    qed = o.compute('qed', ASPIRIN)
    assert 0.0 <= qed <= 1.0
    assert o.compute('logp', 'not_a_smiles') is None


def test_rdkit_oracle_unknown_property():
    with pytest.raises(KeyError):
        RDKitOracle().compute('bogus', ASPIRIN)


# ------------------------------------------------------------- desirability
def test_desirability_maximize_minimize_target():
    mx = ObjectiveSpec(name='x', goal='maximize', low=0, high=10)
    assert _desirability(mx, 0) == 0.0
    assert _desirability(mx, 10) == 1.0
    assert _desirability(mx, 5) == pytest.approx(0.5)

    mn = ObjectiveSpec(name='x', goal='minimize', low=0, high=10)
    assert _desirability(mn, 0) == 1.0
    assert _desirability(mn, 10) == 0.0

    tg = ObjectiveSpec(name='x', goal='target', target=5, tol=1.0)
    assert _desirability(tg, 5) == pytest.approx(1.0)
    assert _desirability(tg, 5) > _desirability(tg, 7)


# --------------------------------------------------------------- reward
def _reward_cfg():
    return RLConfig(
        constraints=[ConstraintSpec(property='molecular_weight', min=100, max=400)],
        elements_allowed=['C', 'H', 'N', 'O'],
        objectives=[ObjectiveSpec(name='qed', goal='maximize', low=0, high=1, weight=1.0)],
    )


def test_reward_valid_in_unit_interval():
    rf = RewardFunction(_reward_cfg())
    r = rf.score_one(ASPIRIN)
    assert r.valid and r.constraints_ok
    assert 0.0 < r.reward <= 1.0


def test_reward_invalid_smiles_is_zero():
    rf = RewardFunction(_reward_cfg())
    r = rf.score_one('xxx not a mol')
    assert not r.valid and r.reward == 0.0


def test_reward_constraint_violation_zero():
    # constrain MW <= 50 -> aspirin (180) violates -> reward 0
    cfg = RLConfig(constraints=[ConstraintSpec(property='molecular_weight', max=50)],
                   objectives=[ObjectiveSpec(name='qed', goal='maximize')])
    rf = RewardFunction(cfg)
    r = rf.score_one(ASPIRIN)
    assert r.valid and not r.constraints_ok and r.reward == 0.0


def test_reward_element_whitelist():
    # disallow Cl -> a chlorinated molecule is rejected
    cfg = RLConfig(elements_allowed=['C', 'H'],
                   objectives=[ObjectiveSpec(name='qed', goal='maximize')])
    rf = RewardFunction(cfg)
    assert rf.score_one('CCCl').constraints_ok is False


def test_evaluate_batch_keys():
    rf = RewardFunction(_reward_cfg())
    out = rf.evaluate([ASPIRIN, 'CCO', 'bad'])
    assert 'mean_reward' in out and 'validity' in out and 'des_qed' in out


def test_score_batch_matches_score_one():
    rf = RewardFunction(_reward_cfg())
    smis = [ASPIRIN, 'CCO', 'bad', 'c1ccccc1']
    batch = rf.score_batch(smis)
    one = [rf.score_one(s).reward for s in smis]
    assert list(batch) == pytest.approx(one)


def test_load_rl_config_yaml():
    cfg = load_rl_config('config/objectives.yaml')
    assert len(cfg.objectives) >= 1
    assert any(o.name == 'qed' for o in cfg.objectives)


# --------------------------------------------------------- RL trainer
def _tiny_agent():
    tok = get_tokenizer('smiles')
    cfg = ModelConfig(model_type='transformer', hidden_dim=32, num_layers=2,
                      num_heads=2, dropout=0.0, max_seq_length=40)
    return get_model('transformer', cfg, tok), tok


def test_sequence_log_probs_shape_and_grad():
    agent, _ = _tiny_agent()
    dev = torch.device('cpu')
    ids = [[5, 6, 7], [8, 9]]
    lp = sequence_log_probs(agent, ids, dev, 40)
    assert lp.shape == (2,)
    assert (lp <= 0).all()          # log-probs are non-positive
    lp.sum().backward()             # differentiable
    assert any(p.grad is not None for p in agent.parameters())


def test_rl_trainer_runs_two_steps():
    agent, _ = _tiny_agent()
    prior, _ = _tiny_agent()
    rf = RewardFunction(RLConfig(objectives=[ObjectiveSpec(name='qed', goal='maximize')]))
    opt = RLOptimizationConfig(steps=2, batch_size=8, log_every=1)
    trainer = MolecularRLTrainer(agent, prior, rf, opt, torch.device('cpu'))
    hist = trainer.train()
    assert len(hist) == 2
    assert all('mean_reward' in h for h in hist)
    # prior must stay frozen
    assert all(not p.requires_grad for p in trainer.prior.parameters())
