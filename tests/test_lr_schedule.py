"""B1 LR-schedule tests: the pure build_lr_lambda + its wiring in Trainer._setup_optimizer.

Contract (multiplier on the base LR):
  * warmup: linear 0 -> 1 over [0, warmup); 1.0 at the boundary.
  * flat/none or decay_steps<=0: constant 1.0 after warmup (no regression).
  * cosine/linear: 1.0 at warmup end -> min_ratio at warmup+decay, held at the floor
    beyond; monotone non-increasing; never <min_ratio or >1.
"""
import math

import pytest

from chemiker.config import TrainingConfig
from chemiker.training.trainer import build_lr_lambda, Trainer, VALID_LR_SCHEDULES


def test_warmup_ramp():
    f = build_lr_lambda(warmup_steps=100, schedule='flat')
    assert f(0) == 0.0
    assert f(50) == pytest.approx(0.5)
    assert f(99) == pytest.approx(0.99)
    assert f(100) == pytest.approx(1.0)      # boundary
    assert f(500) == 1.0                      # flat after warmup


def test_flat_is_constant_after_warmup_backcompat():
    f = build_lr_lambda(warmup_steps=10, schedule='flat', decay_steps=1000, min_ratio=0.0)
    # flat ignores decay_steps entirely -> today's behaviour
    for s in (10, 100, 10_000):
        assert f(s) == 1.0


def test_warmup_zero_no_decay_is_all_ones():
    f = build_lr_lambda(warmup_steps=0, schedule='flat')
    assert f(0) == 1.0 and f(123) == 1.0


def test_cosine_boundaries_and_shape():
    W, D, m = 100, 1000, 0.1
    f = build_lr_lambda(W, 'cosine', D, m)
    assert f(W) == pytest.approx(1.0)                       # start of decay
    assert f(W + D) == pytest.approx(m)                     # end of decay -> floor
    assert f(W + D // 2) == pytest.approx(m + (1 - m) * 0.5)  # midpoint (cos(pi/2)=0)
    assert f(W + 2 * D) == pytest.approx(m)                 # held at floor beyond
    # monotone non-increasing across the decay
    prev = 2.0
    for s in range(W, W + D + 1, 50):
        cur = f(s)
        assert cur <= prev + 1e-9 and m - 1e-9 <= cur <= 1.0 + 1e-9
        prev = cur


def test_linear_exact_interpolation():
    W, D, m = 0, 200, 0.0
    f = build_lr_lambda(W, 'linear', D, m)
    assert f(0) == pytest.approx(1.0)
    assert f(50) == pytest.approx(0.75)
    assert f(100) == pytest.approx(0.5)
    assert f(200) == pytest.approx(0.0)
    assert f(10_000) == pytest.approx(0.0)                  # floor held


def test_linear_with_floor():
    f = build_lr_lambda(0, 'linear', 100, 0.2)
    assert f(0) == pytest.approx(1.0)
    assert f(100) == pytest.approx(0.2)
    assert f(50) == pytest.approx(1.0 - 0.8 * 0.5)


def test_decay_steps_zero_falls_back_to_flat():
    f = build_lr_lambda(10, 'cosine', 0, 0.0)
    assert f(10) == 1.0 and f(1000) == 1.0


@pytest.mark.parametrize('bad', [
    dict(warmup_steps=-1), dict(schedule='bogus'), dict(decay_steps=-5),
    dict(min_ratio=-0.1), dict(min_ratio=1.5),
])
def test_invalid_args_raise(bad):
    kw = dict(warmup_steps=10, schedule='cosine', decay_steps=100, min_ratio=0.1)
    kw.update(bad)
    with pytest.raises(ValueError):
        build_lr_lambda(**kw)


def test_trainer_setup_flat_has_scheduler_only_with_warmup():
    # warmup>0, flat -> scheduler present (warmup ramp); warmup=0 flat -> no scheduler
    import torch
    tr = Trainer(TrainingConfig(warmup_steps=5, lr_schedule='flat'))
    tr._setup_optimizer(_TinyModel())
    assert tr.scheduler is not None
    tr0 = Trainer(TrainingConfig(warmup_steps=0, lr_schedule='flat'))
    tr0._setup_optimizer(_TinyModel())
    assert tr0.scheduler is None


def test_trainer_cosine_scheduler_follows_curve():
    import torch
    cfg = TrainingConfig(learning_rate=1.0, warmup_steps=0, lr_schedule='cosine',
                         lr_decay_steps=10, lr_min_ratio=0.0)
    tr = Trainer(cfg)
    tr._setup_optimizer(_TinyModel())
    assert tr.scheduler is not None
    lrs = []
    for _ in range(11):
        lrs.append(tr.optimizer.param_groups[0]['lr'])
        tr.optimizer.step()
        tr.scheduler.step()
    assert lrs[0] == pytest.approx(1.0)
    assert lrs[5] == pytest.approx(0.5, abs=1e-6)   # cosine midpoint
    assert lrs[10] == pytest.approx(0.0, abs=1e-6)  # floor


class _TinyModel:
    """Minimal stand-in exposing .parameters() for the optimizer."""
    def __init__(self):
        import torch
        self._p = torch.nn.Linear(2, 2)

    def parameters(self):
        return self._p.parameters()
