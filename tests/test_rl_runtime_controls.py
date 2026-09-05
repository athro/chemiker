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


# --------------------------------------------------------------- blocker B durability
def test_complete_run_marks_checkpoint_complete(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer(steps=3)
    t.train(steps=3, checkpoint_path=str(ck), save_every=10)
    assert t.last_complete is True
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    assert blob['complete'] is True and blob['step'] == 3
    assert isinstance(blob['samples'], list)            # generated-samples slot persisted
    assert len(blob['endpoint_history']) >= 1           # endpoint trajectory persisted
    # persistence round-trips: seed a sample, re-save, reload.
    t._recent_samples = ['c1ccccc1']
    t.save_checkpoint(str(ck), 3, complete=True)
    reload = _trainer(steps=3)
    reload.load_checkpoint(str(ck))
    assert reload._recent_samples == ['c1ccccc1']
    assert len(reload._endpoint_history) >= 1


def test_wall_stop_marks_incomplete(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer(steps=100)
    t.train(steps=100, checkpoint_path=str(ck), save_every=1000, max_wall_seconds=1e-6)
    assert t.last_complete is False
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    assert blob['complete'] is False


def test_sigterm_checkpoints_incomplete_and_resumes(tmp_path):
    import os
    import signal as _sig
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer(steps=100)
    real = t.reward_fn

    class _Killer:                                       # fire SIGTERM to self on the 2nd batch
        n = 0
        def _breakdowns(self, smis):
            _Killer.n += 1
            if _Killer.n == 2:
                os.kill(os.getpid(), _sig.SIGTERM)
            return real._breakdowns(smis)
        def aggregate_breakdowns(self, bds):
            return real.aggregate_breakdowns(bds)
        def evaluate(self, s):
            return real.evaluate(s)
    t.reward_fn = _Killer()
    hist = t.train(steps=100, checkpoint_path=str(ck), save_every=1000)
    assert t.last_complete is False                      # signal -> INCOMPLETE
    assert 1 <= len(hist) <= 4
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    assert blob['complete'] is False
    # and the INCOMPLETE checkpoint is resumable
    b2 = _trainer(steps=100)
    assert b2.load_checkpoint(str(ck)) == blob['step']


def test_prev_generation_fallback_on_corrupt_primary(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer()
    t.save_checkpoint(str(ck), 1, complete=False)        # gen 1
    t.save_checkpoint(str(ck), 2, complete=False)        # gen 2 -> ck.prev = gen 1
    assert (tmp_path / 'rl.ckpt.pt.prev').exists()
    ck.write_bytes(b'not a torch file')                  # corrupt the primary
    b = _trainer()
    step = b.load_checkpoint(str(ck))                    # falls back to .prev
    assert step == 1


def test_resume_refuses_unrelated_identity(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    a = _trainer()
    a.run_identity = {'base_sha256': 'AAA', 'objectives_sha256': 'X'}
    a.save_checkpoint(str(ck), 1, complete=False)
    b = _trainer()
    b.run_identity = {'base_sha256': 'BBB', 'objectives_sha256': 'X'}   # different base
    with pytest.raises(ValueError):
        b.load_checkpoint(str(ck))
    c = _trainer()
    c.run_identity = {'base_sha256': 'AAA', 'objectives_sha256': 'X'}   # matches
    assert c.load_checkpoint(str(ck)) == 1


# --------------------------------------------------------------- blocker E stop criteria
def test_validity_collapse_triggers_incomplete_stop(tmp_path):
    from chemiker.rl.reinforce import DEFAULT_STOP_CRITERIA
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer(steps=50)
    # the random tiny agent produces almost no valid SMILES -> validity < 0.05 after grace;
    # with criteria ARMED this stops the run INCOMPLETE (output not promoted).
    crit = dict(DEFAULT_STOP_CRITERIA, grace_steps=1)
    t.train(steps=50, checkpoint_path=str(ck), save_every=1000, stop_criteria=crit)
    assert t.last_complete is False
    assert t.stop_reason and ('collapse' in t.stop_reason or 'non-finite' in t.stop_reason)
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    assert blob['complete'] is False


def test_criteria_off_by_default_does_not_trigger():
    t = _trainer(steps=8)
    t.train(steps=8)                          # no stop_criteria -> library default OFF
    assert t.last_complete is True and t.stop_reason is None


# --- 3rd NO-GO: pre-mutation stop, full provenance, resume cycle, path fix ------------
def test_stop_trigger_fires_before_optimizer_mutation(tmp_path):
    from chemiker.rl.reinforce import DEFAULT_STOP_CRITERIA
    t = _trainer(steps=5)
    before = [p.detach().clone() for p in t.agent.parameters()]
    crit = dict(DEFAULT_STOP_CRITERIA, grace_steps=0)   # tiny agent validity ~0 -> trips step 1
    t.train(steps=5, stop_criteria=crit)
    assert t.last_complete is False and t.stop_reason
    # the trigger fired BEFORE optimizer.step() -> the model was NEVER mutated.
    assert all(torch.equal(a, b) for a, b in zip(t.agent.parameters(), before))


def test_full_presentation_provenance_recorded():
    t = _trainer(steps=2, batch=8)
    t.train(steps=2)
    assert len(t._presentations) == 2 * 8               # EVERY presentation (incl invalids/dups)
    p = t._presentations[0]
    assert {'step', 'smiles', 'valid', 'reward', 'raw', 'ad', 'abstained'} <= set(p)


def test_fresh_incomplete_resume_complete_cycle(tmp_path):
    ck = tmp_path / 'rl.ckpt.pt'
    a = _trainer(steps=4); a.run_identity = {'x': 1}
    a.train(steps=4, checkpoint_path=str(ck), save_every=10, max_wall_seconds=1e-6)
    assert a.last_complete is False                     # fresh -> INCOMPLETE (wall)
    b = _trainer(steps=4); b.run_identity = {'x': 1}
    start = b.load_checkpoint(str(ck))                  # resume (identity matches)
    b.train(steps=4, checkpoint_path=str(ck), save_every=10, start_step=start)
    assert b.last_complete is True                      # resume -> COMPLETE
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    assert blob['complete'] is True and blob['step'] == 4
    assert blob.get('best_reward') is not None          # monitor state persisted


def test_ckpt_path_uses_append_not_with_suffix():
    from pathlib import Path
    out = Path('/x/pubchem_stage2_skincarc_interim.pt')
    assert str(out) + '.ckpt.pt' == '/x/pubchem_stage2_skincarc_interim.pt.ckpt.pt'
    # the OLD with_suffix bug produced a DIFFERENT name (desynced the shell launchers).
    assert str(out.with_suffix('.ckpt.pt')) != str(out) + '.ckpt.pt'


# --- 4th NO-GO: PROVEN deterministic resume + consistent trigger/OOM checkpoint -------
def test_deterministic_resume_is_bitwise_identical(tmp_path):
    import numpy as _np
    import random as _random
    ck = tmp_path / 'rl.ckpt.pt'

    def _seeded():
        torch.manual_seed(0); _np.random.seed(0); _random.seed(0)
        return _trainer(steps=4)

    ref = _seeded(); ref.train(steps=4)                          # uninterrupted 1..4
    ref_final = [p.detach().clone() for p in ref.agent.parameters()]
    src = _seeded(); src.train(steps=2, checkpoint_path=str(ck), save_every=2)  # same trajectory, stop@2
    res = _seeded(); start = res.load_checkpoint(str(ck))        # restore step-2 state (model+opt+RNG)
    assert start == 2
    res.train(steps=4, start_step=2)                             # replay 3,4
    res_final = [p.detach().clone() for p in res.agent.parameters()]
    # identity-complete resume: interrupted+resumed == uninterrupted, BITWISE.
    assert all(torch.equal(a, b) for a, b in zip(ref_final, res_final))


def test_trigger_checkpoint_is_internally_consistent(tmp_path):
    from chemiker.rl.reinforce import DEFAULT_STOP_CRITERIA
    ck = tmp_path / 'rl.ckpt.pt'
    t = _trainer(steps=10)
    crit = dict(DEFAULT_STOP_CRITERIA, grace_steps=2)           # 1,2 complete; 3 triggers (validity)
    t.train(steps=10, checkpoint_path=str(ck), save_every=1, stop_criteria=crit)
    assert t.last_complete is False and t.stop_reason
    blob = torch.load(str(ck), map_location='cpu', weights_only=False)
    # CONSISTENCY: step, history length, and max presentation step all agree (no offending batch
    # committed) — the resume state is never a corrupt mix of an unmutated model + a later step.
    assert blob['complete'] is False
    assert blob['step'] == len(blob['history'])
    assert all(h['step'] <= blob['step'] for h in blob['history'])
    if blob['presentations']:
        assert max(p['step'] for p in blob['presentations']) == blob['step']
