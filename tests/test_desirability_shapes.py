"""§5.1c BINDING schema: sigmoid + band desirability shapes and their validation."""
import math

import pytest
from pydantic import ValidationError

from chemiker.config import ObjectiveSpec
from chemiker.rl.reward import _desirability, _logistic


# ---------------------------------------------------------------- sigmoid
def _sig(direction, midpoint=5.0, width=1.0):
    return ObjectiveSpec(name='x', goal='sigmoid', direction=direction,
                         midpoint=midpoint, width=width)


def test_sigmoid_midpoint_is_half():
    assert _desirability(_sig('increasing'), 5.0) == pytest.approx(0.5)
    assert _desirability(_sig('decreasing'), 5.0) == pytest.approx(0.5)


def test_sigmoid_limits_and_monotonicity():
    inc = _sig('increasing')
    assert _desirability(inc, 5.0 + 1e6) == pytest.approx(1.0)   # x->+inf => 1
    assert _desirability(inc, 5.0 - 1e6) == pytest.approx(0.0)   # x->-inf => 0
    xs = [0, 2, 4, 5, 6, 8, 10]
    ds = [_desirability(inc, x) for x in xs]
    assert all(b >= a for a, b in zip(ds, ds[1:]))              # non-decreasing
    dec = _sig('decreasing')
    assert _desirability(dec, 5.0 + 1e6) == pytest.approx(0.0)  # mirror direction
    assert _desirability(dec, 5.0 - 1e6) == pytest.approx(1.0)
    ds2 = [_desirability(dec, x) for x in xs]
    assert all(b <= a for a, b in zip(ds2, ds2[1:]))           # non-increasing


def test_logistic_is_overflow_safe():
    assert _logistic(1e9) == pytest.approx(1.0)
    assert _logistic(-1e9) == pytest.approx(0.0)
    assert _logistic(0.0) == pytest.approx(0.5)


def test_sigmoid_width_controls_softness():
    sharp = _desirability(_sig('increasing', width=0.5), 6.0)
    soft = _desirability(_sig('increasing', width=5.0), 6.0)
    # one step past the midpoint: the sharper (smaller width) curve is closer to 1
    assert sharp > soft > 0.5


# ------------------------------------------------------------------- band
def _band(low=290.0, high=400.0, edge_width=10.0):
    return ObjectiveSpec(name='x', goal='band', low=low, high=high, edge_width=edge_width)


def test_band_symmetric_about_centre():
    b = _band()
    centre = (290.0 + 400.0) / 2
    for delta in (5, 20, 55, 100):
        assert _desirability(b, centre - delta) == pytest.approx(_desirability(b, centre + delta))


def test_band_peaks_in_middle_and_falls_off():
    b = _band()
    centre = 345.0
    assert _desirability(b, centre) > _desirability(b, 300.0)
    assert _desirability(b, centre) > _desirability(b, 390.0)
    assert _desirability(b, 100.0) == pytest.approx(0.0, abs=1e-3)    # far below
    assert _desirability(b, 600.0) == pytest.approx(0.0, abs=1e-3)    # far above
    assert 0.0 <= _desirability(b, centre) <= 1.0


# ---------------------------------------------------- validation (fail fast)
@pytest.mark.parametrize('kw', [
    dict(goal='sigmoid', midpoint=5.0, width=1.0),                       # missing direction
    dict(goal='sigmoid', direction='sideways', midpoint=5.0, width=1.0), # bad direction
    dict(goal='sigmoid', direction='increasing', width=1.0),             # missing midpoint
    dict(goal='sigmoid', direction='increasing', midpoint=5.0),          # missing width
    dict(goal='sigmoid', direction='increasing', midpoint=5.0, width=0), # width not > 0
    dict(goal='band', high=400.0, edge_width=10.0),                      # missing low
    dict(goal='band', low=290.0, edge_width=10.0),                       # missing high
    dict(goal='band', low=400.0, high=290.0, edge_width=10.0),           # high <= low
    dict(goal='band', low=290.0, high=400.0, edge_width=0.0),            # edge_width not > 0
])
def test_invalid_shape_config_rejected(kw):
    with pytest.raises(ValidationError):
        ObjectiveSpec(name='x', **kw)


def test_valid_shape_config_accepted():
    ObjectiveSpec(name='x', goal='sigmoid', direction='decreasing', midpoint=6, width=1)
    ObjectiveSpec(name='x', goal='band', low=290, high=400, edge_width=10)
