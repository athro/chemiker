"""B2 restart-safe checkpoint tests: transactional coherence, identity gating,
full state round-trip, RNG determinism, and uninterrupted-vs-restart equivalence."""
import os
import random

import numpy as np
import pytest
import torch

from chemiker.training import checkpoint as ck
from chemiker.training.checkpoint import (
    TrainingState, save_checkpoint_bundle, load_checkpoint_bundle, verify_identity,
    restore_into, IdentityMismatch, capture_rng_states, restore_rng_states,
    IDENTITY_KEYS,
)


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))


def _identity(**over):
    from chemiker.training.checkpoint import make_identity
    base = dict(
        model_type='transformer', hidden_dim=8, num_layers=2, num_heads=2,
        max_seq_length=192, dropout=0.1, vocab_sha256='abc', corpus_path='/c.smi',
        corpus_sha256=' csha', corpus_size=100, corpus_mtime_ns=1, index_path='/c.idx.npy',
        index_sha256='idx', holdout_sha256='hsha', no_validate=True, keep_salts=True,
        keep_charges=True, exclude_inchikeys_sha='esha',
        learning_rate=3e-4, weight_decay=0.01, lr_schedule='cosine',
        lr_decay_steps=1000, lr_min_ratio=0.1, warmup_steps=10, batch_size=64,
        gradient_accumulation_steps=1, seed=0, chunk_size=150000, epochs_per_round=1,
        max_updates=61760, patience=3, min_delta=1e-3, git_commit='abcd', script_sha256='ssha')
    base.update(over)
    return make_identity(**base)   # enforces exactly IDENTITY_KEYS


def _setup():
    m = _model()
    opt = torch.optim.AdamW(m.parameters(), lr=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 ** s)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    # take a couple of steps so opt/sched carry non-trivial state
    for _ in range(3):
        opt.zero_grad()
        loss = m(torch.randn(4, 8)).sum()
        loss.backward(); opt.step(); sched.step()
    return m, opt, sched, scaler


def test_bundle_roundtrip_restores_all_state(tmp_path):
    m, opt, sched, scaler = _setup()
    st = TrainingState(global_step=3, round_idx=5, next_seed=42, best_val=0.7,
                       no_improve=2, history={'val_loss': [0.9, 0.7]},
                       budget={'presented': 12345})
    p = tmp_path / 'ck.pt'
    save_checkpoint_bundle(p, model=m, optimizer=opt, scheduler=sched, scaler=scaler,
                           state=st, identity=_identity())
    # fresh objects, then restore
    m2 = _model()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1.0)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 0.5 ** s)
    bundle = load_checkpoint_bundle(p)
    st2 = restore_into(bundle, model=m2, optimizer=opt2, scheduler=sched2)
    # weights identical
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
    # scheduler + state restored
    assert sched2.last_epoch == sched.last_epoch
    assert opt2.param_groups[0]['lr'] == pytest.approx(opt.param_groups[0]['lr'])
    assert (st2.global_step, st2.round_idx, st2.next_seed, st2.no_improve) == (3, 5, 42, 2)
    assert st2.best_val == pytest.approx(0.7)
    assert st2.budget['presented'] == 12345


def test_single_atomic_file_no_partial_on_crash(tmp_path, monkeypatch):
    m, opt, sched, scaler = _setup()
    p = tmp_path / 'ck.pt'
    # a good generation exists
    save_checkpoint_bundle(p, model=m, optimizer=opt, scheduler=sched, scaler=scaler,
                           state=TrainingState(global_step=1), identity=_identity())
    good = p.read_bytes()
    # now crash mid-save (torch.save raises) -> no .tmp left, old generation intact
    real_save = torch.save
    def boom(*a, **k):
        real_save(*a, **k)          # write the tmp...
        raise RuntimeError('inject crash after write, before replace')
    monkeypatch.setattr(torch, 'save', boom)
    with pytest.raises(RuntimeError):
        save_checkpoint_bundle(p, model=m, optimizer=opt, scheduler=sched, scaler=scaler,
                               state=TrainingState(global_step=2), identity=_identity())
    assert not (tmp_path / 'ck.pt.tmp').exists()      # temp cleaned
    assert p.read_bytes() == good                      # old generation UNCHANGED (no mix)


@pytest.mark.parametrize('changed', [
    dict(vocab_sha256='DIFFERENT'), dict(batch_size=128), dict(lr_schedule='linear'),
    dict(corpus_mtime_ns=999), dict(gradient_accumulation_steps=2),
    dict(max_seq_length=124), dict(index_sha256='other'),
])
def test_identity_mismatch_rejected(changed):
    with pytest.raises(IdentityMismatch):
        verify_identity(_identity(), _identity(**changed))


def test_identity_match_ok():
    verify_identity(_identity(), _identity())          # no raise


def test_rng_restore_reproduces_draws():
    st = capture_rng_states()
    a = (random.random(), float(np.random.rand()), torch.randn(3).tolist())
    restore_rng_states(st)
    b = (random.random(), float(np.random.rand()), torch.randn(3).tolist())
    assert a == b


def test_uninterrupted_vs_restart_equivalence(tmp_path):
    """Train N steps straight vs N/2 -> save -> restore -> N/2; weights + LR + RNG-driven
    data must match exactly."""
    def run(steps, resume_at=None, ckpt=None):
        torch.manual_seed(123); np.random.seed(123); random.seed(123)
        m = _model()
        opt = torch.optim.AdamW(m.parameters(), lr=0.1)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.9 ** s)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        done = 0
        if resume_at is not None:
            b = load_checkpoint_bundle(ckpt)
            restore_into(b, model=m, optimizer=opt, scheduler=sched, scaler=scaler)
            done = resume_at
        for s in range(done, steps):
            x = torch.randn(4, 8)              # RNG-driven "data"
            opt.zero_grad(); (m(x).sum()).backward(); opt.step(); sched.step()
            if ckpt is not None and resume_at is None and s == steps // 2 - 1:
                save_checkpoint_bundle(ckpt, model=m, optimizer=opt, scheduler=sched,
                                       scaler=scaler,
                                       state=TrainingState(global_step=s + 1),
                                       identity=_identity())
                return m, opt, sched, s + 1
        return m, opt, sched, steps

    N = 8
    ck_path = tmp_path / 'mid.pt'
    # phase 1: run to the midpoint, saving there
    run(N, resume_at=None, ckpt=ck_path)
    # restart path: restore + finish
    m_r, opt_r, sched_r, _ = run(N, resume_at=N // 2, ckpt=ck_path)
    # straight path
    m_s, opt_s, sched_s, _ = run(N, resume_at=None, ckpt=None)
    for a, b in zip(m_s.state_dict().values(), m_r.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6)
    assert opt_r.param_groups[0]['lr'] == pytest.approx(opt_s.param_groups[0]['lr'])
