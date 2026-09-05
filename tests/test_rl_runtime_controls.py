"""Pi Stage-2 Gate-1 blocker 5 — RL runtime/resume controls: checkpoint cadence, resume
semantics, wall-clock cap, step cap. (Trainer-level; the output-collision O_EXCL lock lives in
finetune_rl.main and mirrors the Stage-1 launcher's tested pattern.)"""
import pytest
import torch

from chemiker.config import RLConfig, ObjectiveSpec, RLOptimizationConfig, ModelConfig
from chemiker.rl.reward import RewardFunction
from chemiker.rl.reinforce import MolecularRLTrainer, RL_CKPT_FORMAT
from chemiker.tokenizers import get_tokenizer
from chemiker.models import get_model


def _tiny():
    tok = get_tokenizer('smiles')
    cfg = ModelConfig(model_type='transformer', hidden_dim=32, num_layers=2,
                      num_heads=2, dropout=0.0, max_seq_length=40)
    return get_model('transformer', cfg, tok)


def _trainer(steps=4, batch=8):
    agent, prior = _tiny(), _tiny()
    rf = RewardFunction(RLConfig(objectives=[ObjectiveSpec(name='qed', goal='maximize')]))
    opt = RLOptimizationConfig(steps=steps, batch_size=batch, log_every=1)
    return MolecularRLTrainer(agent, prior, rf, opt, torch.device('cpu'))


def test_checkpoint_cadence_and_final(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer(steps=4)
    t.train(steps=4, checkpoint_path=str(ck), save_every=2)
    assert ck.exists()
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    assert blob['format'] == RL_CKPT_FORMAT
    assert blob['step'] == 4                       # final checkpoint at the last step
    assert len(blob['history']) == 4


def test_resume_continues_step_count(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    a = _trainer(steps=4)
    a.train(steps=4, checkpoint_path=str(ck), save_every=2)
    # a fresh trainer resumes and runs only the remaining steps 5..6
    b = _trainer(steps=6)
    start = b.load_checkpoint(str(ck))
    assert start == 4
    assert len(b.history) == 4                      # history restored
    hist = b.train(steps=6, checkpoint_path=str(ck), save_every=10, start_step=start)
    assert len(hist) == 6                           # 4 restored + 2 new
    assert hist[-1]['step'] == 6


def test_resume_at_or_past_cap_is_noop(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    a = _trainer(steps=4)
    a.train(steps=4, checkpoint_path=str(ck), save_every=4)
    b = _trainer(steps=4)
    start = b.load_checkpoint(str(ck))
    hist = b.train(steps=4, start_step=start)       # already complete -> no further steps
    assert len(hist) == 4
    assert hist[-1]['step'] == 4


def test_wall_cap_stops_early_and_checkpoints(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer(steps=100)
    # a near-zero wall cap trips after the first step -> stop early + checkpoint written.
    hist = t.train(steps=100, checkpoint_path=str(ck), save_every=1000, max_wall_seconds=1e-6)
    assert 1 <= len(hist) < 100
    assert ck.exists()
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    assert blob['step'] == len(hist)               # checkpoint matches where it stopped


def test_step_cap_respected():
    t = _trainer(steps=3)
    hist = t.train(steps=3)
    assert len(hist) == 3 and hist[-1]['step'] == 3


def test_load_checkpoint_rejects_foreign_file(tmp_path):
    bad = tmp_path / 'not_a_ckpt.pt'
    torch.save({'format': 'something-else'}, str(bad))
    with pytest.raises(ValueError):
        _trainer().load_checkpoint(str(bad))
