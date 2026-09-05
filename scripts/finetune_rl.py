#!/usr/bin/env python3
"""
Stage-2: RL multi-objective fine-tuning of a pretrained generator.

Loads a base (Stage-1) checkpoint, reads constraints/objectives from a YAML, and
runs REINVENT-style policy-gradient so generation moves toward the objectives
while staying close to the base (prior). Reports before/after metrics.

Example:
    python scripts/finetune_rl.py \
        --base checkpoints/base_generic.pt \
        --objectives config/objectives.yaml \
        --steps 150 --device mps \
        --output checkpoints/rl_qed_logp_sa.pt
"""

import argparse
import atexit
import os
from pathlib import Path

import torch

from chemiker.config import load_rl_config, load_config, JaqpotConfig
from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary
from chemiker.models.transformer import TransformerGenerator
from chemiker.rl.builders import (build_reward_function, add_fingerprint_args,
                                  apply_fingerprint_overrides, describe_fingerprint)
from chemiker.rl.reinforce import MolecularRLTrainer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True, help='Stage-1 base checkpoint (.pt)')
    p.add_argument('--objectives', default='config/objectives.yaml')
    p.add_argument('--config', default='config/default_config.yaml',
                   help='Main config (for the jaqpot credential block)')
    p.add_argument('--jaqpot-mode', default='offline', choices=['offline', 'online'],
                   help="Jaqpot prediction mode: offline (download model, local ONNX; "
                        "default, best for RL) or online (predict_sync)")
    p.add_argument('--vocab', default=None, help='Vocab json (default <base>.vocab.json)')
    p.add_argument('--reference', default=None,
                   help='Reference .smi/.csv for source=rag objectives (Stage-3 homing). '
                        'Tip: for Stage 3 set --base to the Stage-2 checkpoint so the RL '
                        'prior anchors to the constrained model (preserves its constraints).')
    p.add_argument('--reference-limit', type=int, default=20000,
                   help='Max reference molecules to load into the similarity store')
    p.add_argument('--scaffolds', default=None,
                   help='File of scaffold SMILES (one per line) for a source=scaffold '
                        'objective — supplies scaffolds directly, no reference dataset needed')
    add_fingerprint_args(p)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--eval-samples', type=int, default=300)
    p.add_argument('--output', default='checkpoints/rl_finetuned.pt')
    # optional overrides of the YAML optimization block
    p.add_argument('--steps', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--sigma', type=float, default=None)
    p.add_argument('--lr', type=float, default=None)
    # --- Gate-3 runtime/resume controls (Pi blocker 5) ---
    p.add_argument('--checkpoint-every', type=int, default=25,
                   help='save an RL checkpoint every N steps (0=only at the end)')
    p.add_argument('--max-wall-seconds', type=float, default=0.0,
                   help='wall-clock cap: checkpoint + stop cleanly past this (0=off)')
    p.add_argument('--resume', default=None,
                   help='resume from an RL checkpoint (<output>.ckpt.pt); continues the step count')
    p.add_argument('--force', action='store_true',
                   help='overwrite existing outputs (skip the collision preflight)')
    p.add_argument('--seed', type=int, default=0,
                   help='seed torch/numpy/random before build+train (deterministic fresh runs; a '
                        'resume restores the checkpoint RNG so it is bitwise-exact regardless)')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    # deterministic fresh runs (a resume overrides RNG from the checkpoint) — Pi CLI-resume proof.
    import random as _random
    import numpy as _np
    _random.seed(args.seed); _np.random.seed(args.seed & 0xFFFFFFFF)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # --- output-collision + atomic lock preflight (Pi blocker 5) ---
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # APPEND-semantics sidecar paths (Pi item 1): these MUST match the shell launchers' "$OUT.<sfx>"
    # exactly (Path.with_suffix would REPLACE '.pt' and desync resume/no-clobber).
    def _side(sfx):
        return Path(str(out) + sfx)
    ckpt_path = _side('.ckpt.pt')
    _resuming = bool(args.resume)
    if not _resuming and not args.force:
        clash = [str(p) for p in (out, _side('.vocab.json'), ckpt_path) if p.exists()]
        if clash:
            raise SystemExit('Output collision (use --resume / --force): ' + ', '.join(clash))
    _lock = str(out) + '.lock'
    try:
        _fd = os.open(_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(_fd, f'pid={os.getpid()}\n'.encode())
        os.close(_fd)
    except FileExistsError:
        raise SystemExit(f'Run lock present ({_lock}); another RL run may be writing this '
                         f'output. Remove it only if no run is active.')
    atexit.register(lambda: os.path.exists(_lock) and os.remove(_lock))

    # tokenizer + vocab
    tok = get_tokenizer('smiles', canonical=True, isomeric=True)
    vocab_path = args.vocab or str(Path(args.base).with_suffix('.vocab.json'))
    if Path(vocab_path).exists():
        tok.vocabulary = Vocabulary.load(vocab_path)

    print('=' * 64)
    print('  Chemiker Stage-2 — RL multi-objective fine-tuning')
    print('=' * 64)

    # base -> agent + frozen prior
    agent = TransformerGenerator.load(args.base, tok)
    prior = TransformerGenerator.load(args.base, tok)
    print(f'  Base: {args.base} ({agent.num_parameters:,} params)')

    rl_cfg = load_rl_config(args.objectives)
    if args.steps is not None:      rl_cfg.optimization.steps = args.steps
    if args.batch_size is not None: rl_cfg.optimization.batch_size = args.batch_size
    if args.sigma is not None:      rl_cfg.optimization.sigma = args.sigma
    if args.lr is not None:         rl_cfg.optimization.learning_rate = args.lr
    apply_fingerprint_overrides(rl_cfg, args)

    print(f'  Constraints: {[c.property for c in rl_cfg.constraints]}')
    print(f'  Objectives : ' + ', '.join(
        f'{o.name}({o.goal})x{o.weight}' for o in rl_cfg.objectives))
    if any(o.source == 'rag' for o in rl_cfg.objectives):
        print(f'  RAG fingerprint: {describe_fingerprint(rl_cfg.rag_fingerprint)}, '
              f'metric={rl_cfg.rag_fingerprint.metric}')

    jaqpot_cfg = load_config(args.config).jaqpot if Path(args.config).exists() else JaqpotConfig()
    reward_fn = build_reward_function(
        rl_cfg, jaqpot_cfg=jaqpot_cfg, reference_path=args.reference,
        reference_limit=args.reference_limit, jaqpot_mode=args.jaqpot_mode,
        scaffolds_path=args.scaffolds)
    trainer = MolecularRLTrainer(agent, prior, reward_fn, rl_cfg.optimization, device)

    # Attest the run identity into every checkpoint (Pi A): base + vocab + objectives hashes +
    # commit, so --resume refuses an unrelated checkpoint. Set BEFORE the resume load.
    from chemiker.training.checkpoint import sha256_file
    import subprocess as _sp
    try:
        _commit = _sp.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                          timeout=10).stdout.strip()
    except Exception:
        _commit = None
    _opt = rl_cfg.optimization
    trainer.run_identity = {
        'base_sha256': sha256_file(args.base),
        'vocab_sha256': sha256_file(vocab_path) if Path(vocab_path).exists() else None,
        'objectives_sha256': sha256_file(args.objectives),
        'git_commit': _commit,
        # COMPLETE identity (Pi item 2): the EFFECTIVE optimization params (post CLI-override) +
        # seed + device, so a resume with any changed hyperparameter is refused — the YAML sha
        # alone would miss --steps/--sigma/--lr/--batch-size overrides.
        'seed': int(args.seed),
        'device': str(device),
        'opt': {'algorithm': _opt.algorithm, 'sigma': _opt.sigma, 'steps': _opt.steps,
                'batch_size': _opt.batch_size, 'learning_rate': _opt.learning_rate,
                'temperature': _opt.temperature, 'max_length': _opt.max_length,
                'top_k': _opt.top_k, 'top_p': _opt.top_p},
    }

    start_step = trainer.load_checkpoint(args.resume) if args.resume else 0

    def _fmt(v):
        return f'{v:.3f}' if isinstance(v, (int, float)) else str(v)

    # before
    print('\n--- Before fine-tuning ---')
    before = trainer.evaluate(args.eval_samples)
    for k, v in before.items():
        print(f'    {k:18s}: {_fmt(v)}')

    # train (with checkpoint cadence + wall cap + resume — Pi blocker 5)
    print(f'\n--- Fine-tuning ({rl_cfg.optimization.steps} steps, from step {start_step}) ---')
    from chemiker.rl.reinforce import DEFAULT_STOP_CRITERIA
    trainer.train(
        checkpoint_path=str(ckpt_path),
        save_every=(args.checkpoint_every or None),
        max_wall_seconds=(args.max_wall_seconds or None),
        start_step=start_step,
        stop_criteria=DEFAULT_STOP_CRITERIA,     # Pi blocker E: predeclared runtime stop triggers
    )
    if trainer.stop_reason:
        print(f'\n  Stop trigger fired: {trainer.stop_reason}')

    import hashlib as _hl
    import json as _json

    def _atomic_write(path, text):
        tmp = str(path) + '.tmp'
        with open(tmp, 'w') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, str(path))
        d = os.open(os.path.dirname(os.path.abspath(str(path))) or '.', os.O_RDONLY)
        try:
            os.fsync(d)
        finally:
            os.close(d)

    def _sha(path):
        h = _hl.sha256()
        with open(path, 'rb') as fh:
            for c in iter(lambda: fh.read(1 << 20), b''):
                h.update(c)
        return h.hexdigest()

    # FULL per-presentation provenance (Pi item 4): one JSONL row per generated molecule (step,
    # raw SMILES, validity, reward, raw endpoint values, AD, abstention) — every presentation,
    # incl invalids/duplicates; NOT a deduped sorted sample. Written regardless of completion.
    _atomic_write(_side('.presentations.jsonl'),
                  '\n'.join(_json.dumps(p, default=str) for p in trainer._presentations) + '\n')
    _atomic_write(_side('.endpoint_history.json'),
                  _json.dumps(trainer._endpoint_history, indent=2, default=str))

    # Distinct completion semantics (Pi blocker B/E): an INCOMPLETE run (signal/wall/stop-trigger/
    # OOM) is NOT promoted — the .ckpt.pt holds the state; resume via the resume launcher. Exit 75
    # (EX_TEMPFAIL) so automation resumes rather than treating the run as finished.
    if not getattr(trainer, 'last_complete', False):
        _atomic_write(_side('.INCOMPLETE.json'), _json.dumps(
            {'status': 'INCOMPLETE', 'stop_reason': trainer.stop_reason,
             'last_step': trainer.history[-1]['step'] if trainer.history else 0,
             'n_presentations': len(trainer._presentations)}, indent=2, default=str))
        print(f'\n=== RUN INCOMPLETE ({trainer.stop_reason}) — output NOT promoted; '
              f'resume from {ckpt_path} ===')
        raise SystemExit(75)

    # after (COMPLETE only)
    print('\n--- After fine-tuning ---')
    after = trainer.evaluate(args.eval_samples)
    for k, v in after.items():
        delta = (v - before.get(k, 0.0)) if isinstance(v, (int, float)) \
            and isinstance(before.get(k), (int, float)) else None
        tail = f'  ({delta:+.3f})' if delta is not None else ''
        print(f'    {k:18s}: {_fmt(v)}{tail}')

    agent.save(str(out))
    tok.vocabulary.save(_side('.vocab.json'))
    # ATOMIC hash-bearing COMPLETION manifest (Pi item 4), written LAST as the completion marker.
    manifest = {
        'status': 'COMPLETE',
        'final_step': trainer.history[-1]['step'] if trainer.history else 0,
        'n_presentations': len(trainer._presentations),
        'run_identity': trainer.run_identity,
        'before_eval': before, 'after_eval': after,
        'sha256': {
            'model_pt': _sha(out),
            'vocab_json': _sha(_side('.vocab.json')),
            'presentations_jsonl': _sha(_side('.presentations.jsonl')),
            'endpoint_history_json': _sha(_side('.endpoint_history.json')),
            'checkpoint_pt': _sha(ckpt_path) if ckpt_path.exists() else None,
        },
    }
    _atomic_write(_side('.COMPLETE.json'), _json.dumps(manifest, indent=2, default=str))
    print(f'\n  Saved fine-tuned model -> {out}  (COMPLETE; manifest {_side(".COMPLETE.json")})')
    print('=' * 64)


if __name__ == '__main__':
    main()
