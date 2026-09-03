"""Restart-safe training checkpoint as ONE transactionally-coherent generation (B2).

The streaming trainer historically saved only model weights + vocab (a WARM restart:
optimizer/scheduler/RNG/round/early-stop state were lost, so an interrupted long run
could not resume its exact trajectory).  This module persists the WHOLE training
generation and restores it exactly.

Transactional coherence: everything is written into ONE dict and saved with a single
``torch.save`` to a ``.tmp`` sibling that is ``fsync``'d and then ``os.replace``'d into
place (one atomic rename + a directory ``fsync``).  A crash therefore leaves EITHER the
previous complete generation OR the new complete one -- never a mix of independently
replaced files.

The bundle carries: model / AdamW / LR-scheduler / AMP GradScaler state_dicts; the
global optimizer step; completed round + next sampling seed; best value + no-improve
counter; histories; budget/coverage counters; Python/NumPy/Torch/CUDA RNG states; and a
TRAINING IDENTITY (model shape, data policy, vocab SHA-256, corpus + index identity, LR
schedule, batch/accum).  It deliberately does NOT re-store the vocab or the held-out set:
:func:`verify_identity` checks the on-disk vocab's SHA-256 (and the caller re-loads the
existing vocab + holdout, never re-drawing them), so a resume with a changed
model/policy/corpus/index/schedule/batch/accum/vocab is REJECTED.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

CHECKPOINT_FORMAT_VERSION = 1

# Identity keys that MUST match on resume; a change means a DIFFERENT run and the
# checkpoint is rejected (Pi 2026-09-03: model shape + data corpus/index/holdout +
# data policy + optimiser/schedule + stopping budget + code identity).
IDENTITY_KEYS = (
    # model shape
    'model_type', 'hidden_dim', 'num_layers', 'num_heads', 'max_seq_length', 'dropout',
    # data identity (paths + content hashes, not just size/mtime)
    'vocab_sha256', 'corpus_path', 'corpus_sha256', 'corpus_size', 'corpus_mtime_ns',
    'index_path', 'index_sha256', 'holdout_sha256',
    # data policy (incl. the draw-time target-exclusion set)
    'no_validate', 'keep_salts', 'keep_charges', 'exclude_inchikeys_sha',
    # optimiser + LR schedule
    'learning_rate', 'weight_decay', 'lr_schedule', 'lr_decay_steps', 'lr_min_ratio',
    'warmup_steps',
    # batching + sampling + stopping budget
    'batch_size', 'gradient_accumulation_steps', 'seed', 'chunk_size',
    'epochs_per_round', 'max_updates', 'patience', 'min_delta',
    # code identity
    'git_commit', 'script_sha256',
)

# Top-level bundle keys a valid checkpoint MUST carry.
REQUIRED_BUNDLE_KEYS = ('format_version', 'identity', 'state', 'model_state', 'rng')


def sha256_file(path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def make_identity(**kwargs) -> Dict[str, Any]:
    """Assemble the run identity, requiring EXACTLY the IDENTITY_KEYS (fail-loud on a
    missing/extra key so no identity field is silently omitted)."""
    missing = [k for k in IDENTITY_KEYS if k not in kwargs]
    extra = [k for k in kwargs if k not in IDENTITY_KEYS]
    if missing or extra:
        raise ValueError(f'make_identity: missing={missing} extra={extra}')
    return {k: kwargs[k] for k in IDENTITY_KEYS}


def git_commit(cwd=None) -> str:
    import subprocess
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=cwd,
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ''


def capture_rng_states() -> Dict[str, Any]:
    """Snapshot Python / NumPy / Torch(CPU) / CUDA(all devices) RNG states."""
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
    }


def restore_rng_states(d: Dict[str, Any]) -> None:
    if not d:
        return
    random.setstate(d['python'])
    np.random.set_state(d['numpy'])
    torch.set_rng_state(_as_byte_tensor(d['torch']))
    if d.get('cuda') is not None and torch.cuda.is_available():
        states = [_as_byte_tensor(s) for s in d['cuda']]
        # restore only as many device states as we have devices
        n = min(len(states), torch.cuda.device_count())
        if n:
            torch.cuda.set_rng_state_all(states[:n])


def _as_byte_tensor(x):
    # torch RNG states must be a uint8 CPU ByteTensor; torch.load returns exactly that,
    # but guard against numpy/ndarray round-trips.
    if isinstance(x, torch.Tensor):
        return x.to(torch.uint8).cpu()
    return torch.as_tensor(np.asarray(x, dtype=np.uint8))


@dataclass
class TrainingState:
    """Non-tensor training-loop state (the scalars/counters the stopping rule needs)."""
    global_step: int = 0
    round_idx: int = 0                    # last COMPLETED round
    next_seed: int = 0                    # seed for the next round to run
    best_val: float = float('inf')
    no_improve: int = 0
    history: Dict[str, list] = field(default_factory=dict)
    budget: Dict[str, Any] = field(default_factory=dict)   # coverage / presented counters

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'TrainingState':
        known = {f: d[f] for f in cls.__dataclass_fields__ if f in d}
        return cls(**known)


def _unwrap(model):
    """The bare module (unwrap DataParallel / a generator's .model attr if present)."""
    m = model
    if isinstance(m, torch.nn.DataParallel):
        m = m.module
    return m


def save_checkpoint_bundle(path, *, model, optimizer, scheduler, scaler,
                           state: TrainingState, identity: Dict[str, Any]) -> None:
    """Atomically publish ONE coherent training generation (temp -> fsync -> replace)."""
    m = _unwrap(model)
    bundle = {
        'format_version': CHECKPOINT_FORMAT_VERSION,
        'identity': dict(identity),
        'state': state.to_dict(),
        'model_state': (m.state_dict() if hasattr(m, 'state_dict')
                        else m.model.state_dict()),
        'optimizer_state': optimizer.state_dict() if optimizer is not None else None,
        'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
        'scaler_state': (scaler.state_dict()
                         if scaler is not None and hasattr(scaler, 'state_dict') else None),
        'rng': capture_rng_states(),
    }
    path = os.fspath(path)
    tmp = path + '.tmp'
    try:
        with open(tmp, 'wb') as fh:
            torch.save(bundle, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)                 # single atomic rename = coherent generation
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(os.path.dirname(path) or '.')


def load_checkpoint_bundle(path) -> dict:
    """Load + STRUCTURALLY VALIDATE a checkpoint bundle (Pi B2): supported
    format_version + all required top-level keys + every IDENTITY_KEY present."""
    bundle = torch.load(os.fspath(path), map_location='cpu', weights_only=False)
    if not isinstance(bundle, dict):
        raise ValueError(f'{path}: not a checkpoint bundle')
    fv = bundle.get('format_version')
    if fv != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f'{path}: unsupported checkpoint format_version {fv!r} '
                         f'(expected {CHECKPOINT_FORMAT_VERSION})')
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f'{path}: checkpoint missing required keys {missing}')
    ident = bundle['identity']
    missing_id = [k for k in IDENTITY_KEYS if k not in ident]
    if missing_id:
        raise ValueError(f'{path}: checkpoint identity missing keys {missing_id}')
    return bundle


class IdentityMismatch(ValueError):
    pass


def verify_identity(bundle_identity: Dict[str, Any], current: Dict[str, Any]) -> None:
    """Reject a resume whose run identity differs on ANY key in IDENTITY_KEYS (B2)."""
    diffs = []
    for k in IDENTITY_KEYS:
        b, c = bundle_identity.get(k), current.get(k)
        if b != c:
            diffs.append(f'{k}: checkpoint={b!r} != current={c!r}')
    if diffs:
        raise IdentityMismatch('Refusing to resume -- run identity changed:\n  '
                               + '\n  '.join(diffs))


def restore_into(bundle: dict, *, model, optimizer=None, scheduler=None,
                 scaler=None, restore_rng: bool = True) -> TrainingState:
    """Load every component's state_dict into the live objects + restore RNG; return
    the :class:`TrainingState`."""
    m = _unwrap(model)
    (m if hasattr(m, 'load_state_dict') else m.model).load_state_dict(bundle['model_state'])
    if optimizer is not None and bundle.get('optimizer_state') is not None:
        optimizer.load_state_dict(bundle['optimizer_state'])
        # Defensive: re-home each per-parameter optimizer-state tensor onto its param's
        # device (load_state_dict's cast depends on params already being on-device; this
        # guarantees no cpu/cuda mismatch on the first step after resume).
        for _grp in optimizer.param_groups:
            for _p in _grp['params']:
                _st = optimizer.state.get(_p)
                if not _st:
                    continue
                for _k, _v in _st.items():
                    if isinstance(_v, torch.Tensor) and _v.device != _p.device:
                        _st[_k] = _v.to(_p.device)
    if scheduler is not None and bundle.get('scheduler_state') is not None:
        scheduler.load_state_dict(bundle['scheduler_state'])
    if scaler is not None and bundle.get('scaler_state') is not None \
            and hasattr(scaler, 'load_state_dict'):
        scaler.load_state_dict(bundle['scaler_state'])
    if restore_rng:
        restore_rng_states(bundle.get('rng'))
    return TrainingState.from_dict(bundle['state'])


def _fsync_dir(d: str) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
