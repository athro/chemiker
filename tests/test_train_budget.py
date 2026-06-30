"""Tests for Phase-2 ③: compound budget + 50% coverage cap (pure stop logic).

These exercise the importable stop helpers from the streaming trainer WITHOUT
running any real training (no model / no data prep).
"""

import importlib.util
from pathlib import Path

import pytest

# Load the trainer script as a module (it lives under scripts/, not a package).
_SCRIPT = Path(__file__).resolve().parent.parent / 'scripts' / 'train_pubchem_streaming.py'
_spec = importlib.util.spec_from_file_location('train_pubchem_streaming', _SCRIPT)
trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trainer)


# ---------------------------------------------------------------------------
# Coverage clamp at 0.50
# ---------------------------------------------------------------------------

def test_target_coverage_clamps_above_half():
    val, clamped = trainer.clamp_target_coverage(0.9)
    assert val == 0.50
    assert clamped is True


def test_target_coverage_unchanged_below_cap():
    val, clamped = trainer.clamp_target_coverage(0.3)
    assert val == 0.3
    assert clamped is False


def test_target_coverage_at_cap_not_clamped():
    val, clamped = trainer.clamp_target_coverage(0.50)
    assert val == 0.50
    assert clamped is False


def test_target_coverage_none_passthrough():
    val, clamped = trainer.clamp_target_coverage(None)
    assert val is None and clamped is False


# ---------------------------------------------------------------------------
# max-compounds stop
# ---------------------------------------------------------------------------

def test_max_compounds_fires_at_threshold():
    # Not yet reached.
    assert trainer.budget_stop_reason(99, 0, 1000, max_compounds=100) == ''
    # Reached / exceeded.
    assert 'max-compounds' in trainer.budget_stop_reason(100, 0, 1000, max_compounds=100)
    assert 'max-compounds' in trainer.budget_stop_reason(150, 0, 1000, max_compounds=100)


def test_no_stop_when_no_budget_set():
    assert trainer.budget_stop_reason(10**9, 10**8, 10**8) == ''


# ---------------------------------------------------------------------------
# coverage stop (uses the CID unique-counter, clamped target)
# ---------------------------------------------------------------------------

def test_coverage_stop_fires_at_target():
    # 400/1000 = 0.40 < 0.50 -> keep going.
    assert trainer.budget_stop_reason(0, 400, 1000, target_coverage=0.50) == ''
    # 500/1000 = 0.50 -> stop.
    assert 'target-coverage' in trainer.budget_stop_reason(0, 500, 1000, target_coverage=0.50)


def test_clamped_target_used_for_stop():
    # A user-passed 0.9 must be clamped to 0.50 BEFORE being handed to the stop check,
    # so 600/1000 = 0.60 already triggers a stop at the 0.50 cap.
    clamped, _ = trainer.clamp_target_coverage(0.9)
    assert 'target-coverage' in trainer.budget_stop_reason(0, 600, 1000, target_coverage=clamped)


def test_max_compounds_takes_precedence_when_both_set():
    reason = trainer.budget_stop_reason(100, 10, 1000, max_compounds=100, target_coverage=0.50)
    assert reason.startswith('max-compounds')
