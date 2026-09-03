#!/usr/bin/env python3
"""
Streaming / resampled training of a TransformerGenerator on a huge SMILES file.

Instead of one fixed sample, this draws a FRESH random chunk from the file every
few epochs ("round"). Over many rounds the model sees far more distinct molecules
than fit in memory, while only one chunk is ever held at a time — so it scales to
the full 7.2 GB PubChem dump. Model + optimizer state carry across rounds, and a
checkpoint is written after every round (reusable / resumable).

Rounds run in BLOCKS of --rounds. After each block, if the best validation loss
improved by more than --epsilon over that block (i.e. it hasn't levelled off),
another block is run automatically, up to --max-rounds total.

Progress (each round + each epoch/iteration) is logged via loguru so it streams
live even when piped.

Example:
    python scripts/train_pubchem_streaming.py \
        --file data/downloads/pubchem/pubchem_2026-05-18.smi \
        --chunk-size 150000 --epochs-per-round 5 --rounds 8 --epsilon 1e-3 \
        --device mps --output checkpoints/pubchem_streaming.pt
"""

import argparse
import hashlib
import json
import os
import signal
from multiprocessing import Pool
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from loguru import logger

from chemiker.data.loaders import SmilesFileLoader
from chemiker.data.preprocessing import MolecularDataPreprocessor, ProcessedMolecule
from chemiker.data.smiles_index import SmilesIndex
from chemiker.data.dataset import MolecularDataset, collate_fn
from chemiker.tokenizers import get_tokenizer
from chemiker.config import ModelConfig, GenerationConfig, TrainingConfig
from chemiker.models import get_model
from chemiker.models.transformer import TransformerGenerator
from chemiker.training.callbacks import LoggingCallback
from chemiker.training.trainer import Trainer
from chemiker.evaluation.metrics import evaluate_generation


# ---------------------------------------------------------------------------
# Phase-2 budget / coverage helpers (pure; module-level so they're unit-testable).
# ---------------------------------------------------------------------------

#: Hard cap on --target-coverage. With (effectively) with-replacement aggregate
#: sampling, coverage f needs ~N*ln(1/(1-f)) draws (50% ~ 0.69N, 90% ~ 2.3N), so
#: anything past 0.50 climbs the coupon-collector tail. We clamp rather than reject.
MAX_TARGET_COVERAGE = 0.50


def clamp_target_coverage(target):
    """Clamp --target-coverage to <= 0.50. Returns (clamped_value, was_clamped)."""
    if target is None:
        return None, False
    if target > MAX_TARGET_COVERAGE:
        return MAX_TARGET_COVERAGE, True
    return target, False


def budget_stop_reason(total_presented, n_unique, corpus_size,
                       max_compounds=None, target_coverage=None):
    """Return a non-empty reason string if a budget/coverage stop has fired.

    target_coverage is assumed already clamped (see clamp_target_coverage).
    Coverage uses the existing CID unique-counter (n_unique / corpus_size).
    """
    if max_compounds is not None and total_presented >= max_compounds:
        return f'max-compounds: presented {total_presented:,} >= {max_compounds:,}'
    if target_coverage is not None:
        cov = n_unique / max(1, corpus_size)
        if cov >= target_coverage:
            return (f'target-coverage: {cov:.4f} >= {target_coverage:.3f} '
                    f'({n_unique:,}/{corpus_size:,})')
    return ''


# ---------------------------------------------------------------------------
# Robust unique-compound key (B2). ZINC / arbitrary-corpus ids may be strings
# (``ZINC000...``) or ints; `int(mol_id)` throws on the former, silently zeroing
# the coverage counter. Hash the id (or, absent one, the canonical SMILES) to a
# stable 64-bit int so `seen_cids` stays a compact int-set for ANY id scheme.
# ---------------------------------------------------------------------------

def stable_id_key(mol_id, smiles) -> int:
    """Stable 64-bit key for unique-compound accounting (string- or int-id safe)."""
    basis = mol_id if mol_id not in (None, '') else smiles
    return int.from_bytes(
        hashlib.blake2b(str(basis).encode('utf-8'), digest_size=8).digest(), 'big'
    )


def atomic_save(final_path, writer) -> None:
    """Write via a temp sibling then ``os.replace`` (atomic on POSIX same-fs).

    ``writer`` is a callable taking the temp path string and performing the
    actual write (``model.save`` / ``vocab.save`` / ``SeenSet.save``). A crash
    or SIGTERM mid-write leaves the previous good file untouched instead of a
    truncated checkpoint (Pi-5).
    """
    final_path = Path(final_path)
    tmp = final_path.with_name(final_path.name + '.tmp')
    writer(str(tmp))
    os.replace(tmp, final_path)


# Set by a SIGTERM handler (Pi-5): the round loop checks it after each round's
# atomic checkpoint and exits cleanly. `timeout --signal=TERM` (no --kill-after)
# then lets the process finish the in-flight round and stop on a complete,
# atomically-saved checkpoint. This is a WARM restart (weights/config only; no
# optimiser/scheduler/RNG state) — NOT exact resume.
_TERM_REQUESTED = False


def _install_term_handler():
    def _handler(signum, frame):
        global _TERM_REQUESTED
        _TERM_REQUESTED = True
        logger.warning(f'Received signal {signum}; will checkpoint + stop at the '
                       f'next round boundary (warm-restart-safe).')
    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


# ---------------------------------------------------------------------------
# Parallel per-round data prep.
#
# The default load_chunk runs single-threaded and (via preprocess_batch) also
# computes a Morgan fingerprint + Bemis-Murcko scaffold per molecule — both
# unused for SMILES language-model training. This fast path skips that work and
# fans the standardise+tokenise step out across CPU workers. Worker state is
# built once per process via the Pool initializer (fork-friendly on Linux).
# ---------------------------------------------------------------------------
_PROC: dict = {}
# Path to a FROZEN SMILES vocab artifact (B3). Set in main() BEFORE the worker pool
# forks, so every _init_proc worker loads EXACTLY this vocab -- otherwise workers build
# the default 52-token vocab and would silently reject the extended chemistry.
_FROZEN_SMILES_VOCAB: 'str | None' = None


#: Attrition tally keys reported per round + summed over the run (Pi-2).
_ATTR_KEYS = ('parse', 'unk', 'roundtrip', 'toolong', 'empty', 'excluded',
              'target_excluded')
# Draw-time InChIKey target exclusion (human 2026-09-03): the ~800 UV+bee target
# InChIKeys, loaded once and set BEFORE the worker pool forks (inherited by workers).
# When set, each ACCEPTED drawn molecule's InChIKey is computed and the row is dropped
# if it matches a target (guarantees zero target contamination). _COMPUTE_IK also turns
# on when --record-sampled is used, so the novelty record reuses the same key.
_EXCLUDE_IK: 'frozenset | None' = None
_COMPUTE_IK: bool = False


def _empty_attr():
    return {k: 0 for k in _ATTR_KEYS}


def validate_holdout(holdout, val_seed, val_size, source, expected_ids,
                     expected_smiles=None):
    """Validate a LOADED holdout against the run args + the deterministic draw (Gate-3 #3):
    seed/size/source must match, the stored ids must equal the ids the (val_seed, val_size)
    draw re-derives, AND (when ``expected_smiles`` is given) the stored SMILES must equal the
    SMILES that re-processing that same deterministic draw yields -- so tampering ONLY the
    stored smiles (which would silently change the validation data) is caught. Compared as
    multisets (the parallel proc pool does not guarantee order). Returns the dict or raises
    SystemExit."""
    for k, want in (('val_seed', val_seed), ('val_size', val_size), ('source', source)):
        if holdout.get(k) != want:
            raise SystemExit(f'Holdout {k}={holdout.get(k)!r} != run {want!r} -- refusing '
                             f'(unexpected/wrong holdout for this run).')
    if set(holdout.get('ids', [])) != set(expected_ids):
        raise SystemExit(f'Holdout ids != the deterministic (seed={val_seed}, size='
                         f'{val_size}) draw -- TAMPERED/stale holdout, refusing.')
    if expected_smiles is not None:
        if sorted(holdout.get('smiles', [])) != sorted(expected_smiles):
            raise SystemExit(f'Holdout smiles != the re-derived (seed={val_seed}, size='
                             f'{val_size}) draw -- TAMPERED holdout SMILES, refusing.')
    return holdout


def _init_proc(validate, std_kwargs, max_token_len):
    from chemiker.data.loaders import SmilesFileLoader as _Loader
    from chemiker.tokenizers import get_tokenizer as _get_tok
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _PROC['loader'] = _Loader(
        'x', smiles_col=0, id_col=1, standardize=True, validate=validate,
        calculate_properties=False, standardizer_kwargs=std_kwargs,
    )
    tok = _get_tok('smiles', canonical=True, isomeric=True)
    if _FROZEN_SMILES_VOCAB:                 # B3: workers load the SAME frozen vocab
        from chemiker.tokenizers.base import Vocabulary
        tok.vocabulary = Vocabulary.load(_FROZEN_SMILES_VOCAB)
    _PROC['tok'] = tok
    _PROC['mtl'] = max_token_len
    _PROC['unk_id'] = tok.vocabulary.unk_id


def _proc_pairs(pairs):
    """Standardise + tokenise a shard of (smiles, mol_id) pairs.

    Returns ``(molecules, attrition)``. A row enters training ONLY if it is
    losslessly representable by the fixed-vocab tokenizer (Pi-2): no ``<UNK>``
    token AND an exact encode->decode round-trip back to the standardised
    canonical SMILES. Every drop is bucketed into ``attrition`` so the caller
    can report the rate (target <=0.1%).
    """
    loader = _PROC['loader']
    tok = _PROC['tok']
    mtl = _PROC['mtl']
    unk_id = _PROC['unk_id']
    out = []
    attr = _empty_attr()
    for smi, mid in pairs:
        if not smi:
            attr['parse'] += 1
            continue
        md = loader.process_molecule(smi, mid)
        if not (md and md.is_valid):
            attr['parse'] += 1
            continue
        try:
            enc = tok.encode(md.smiles, validate=False)
        except Exception:
            attr['parse'] += 1
            continue
        if not enc.is_valid:
            attr['parse'] += 1
            continue
        ids = enc.token_ids
        if len(ids) == 0:
            attr['empty'] += 1
            continue
        if len(ids) > mtl:
            attr['toolong'] += 1
            continue
        # Pi-2: reject corrupted representations. UNK-bearing rows never train.
        if unk_id in ids:
            attr['unk'] += 1
            continue
        # Round-trip fidelity: encode->decode must reconstruct the standardised
        # canonical SMILES exactly. Catches any tokenise/detokenise loss beyond a
        # bare UNK (measured + reported, per S5), so only lossless rows train.
        decoded = tok.decode(ids)
        if decoded != md.smiles:
            attr['roundtrip'] += 1
            continue
        ik = None
        if _COMPUTE_IK:
            # InChIKey of the standardised molecule (matches the target-key path);
            # computed HERE in the worker pool (parallel) and reused for the novelty
            # record, so there is no second serial InChIKey pass.
            from rdkit import Chem as _Chem
            _m = _Chem.MolFromSmiles(md.smiles)
            ik = _Chem.MolToInchiKey(_m) if _m is not None else None
            if _EXCLUDE_IK and ik is not None and ik in _EXCLUDE_IK:
                attr['target_excluded'] += 1        # a UV/bee target — never trained on
                continue
        out.append(ProcessedMolecule(
            smiles=md.smiles, smiles_tokens=enc.tokens,
            smiles_token_ids=ids, mol_id=md.mol_id, inchikey=ik,
        ))
    return out, attr


def proc_pairs_pool(pairs, max_token_len, validate, std_kwargs, n_workers):
    """Standardise+tokenise a list of (smiles, id) pairs, fanned over workers.

    Returns ``(molecules, attrition)``. Shared by the per-round sampler and the
    held-out-val builder so both use the identical reject/round-trip logic.
    """
    if n_workers <= 1 or len(pairs) < 20000:
        _init_proc(validate, std_kwargs, max_token_len)
        return _proc_pairs(pairs)
    shard = (len(pairs) + n_workers - 1) // n_workers
    shards = [pairs[i:i + shard] for i in range(0, len(pairs), shard)]
    with Pool(n_workers, initializer=_init_proc,
              initargs=(validate, std_kwargs, max_token_len)) as pool:
        results = pool.map(_proc_pairs, shards)
    out = []
    attr = _empty_attr()
    for r, a in results:
        out.extend(r)
        for k in _ATTR_KEYS:
            attr[k] += a[k]
    return out, attr


def load_chunk_parallel(index, n, seed, max_token_len, validate, std_kwargs,
                        n_workers, exclude_ids=None):
    """Indexed uniform sample of n molecules, standardised+tokenised in parallel.

    Returns ``(molecules, attrition)``. ``exclude_ids`` (a set of RAW corpus ids,
    e.g. the held-out validation ids) is filtered O(1) BEFORE any heavy work so
    validation molecules can never enter a training round (Pi-3); the excluded
    count is recorded in ``attrition['excluded']``.
    """
    pairs = index.sample(n, seed=seed)          # raw (smiles, mol_id), single read
    n_excluded = 0
    if exclude_ids:
        kept = [(s, i) for (s, i) in pairs if i not in exclude_ids]
        n_excluded = len(pairs) - len(kept)
        pairs = kept
    out, attr = proc_pairs_pool(pairs, max_token_len, validate, std_kwargs, n_workers)
    attr['excluded'] += n_excluded
    return out, attr


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file', required=True, help='Path to a large .smi file')
    p.add_argument('--chunk-size', type=int, default=50000,
                   help='Molecules sampled per round (resampled each round)')
    p.add_argument('--epochs-per-round', type=int, default=5)
    p.add_argument('--rounds', type=int, default=8,
                   help='Rounds per block (a new block runs if not yet converged)')
    p.add_argument('--epsilon', type=float, default=1e-3,
                   help='(legacy block mode) stop when best val_loss improves '
                        'by <= epsilon over a whole block; ignored when --patience set')
    p.add_argument('--patience', type=int, default=None,
                   help='Early stopping: stop after this many consecutive rounds with '
                        'no val_loss improvement (> --min-delta). The "k=3 lookback". '
                        'When set, supersedes the legacy block/epsilon logic.')
    p.add_argument('--min-delta', type=float, default=1e-3,
                   help='Minimum val_loss decrease to count as an improvement (patience).')
    p.add_argument('--max-rounds', type=int, default=32,
                   help='Hard cap on total rounds')
    p.add_argument('--val-size', type=int, default=5000)
    p.add_argument('--max-token-len', type=int, default=90)
    # data policy (Stage 1 = generic chemical language => use --no-validate)
    p.add_argument('--no-validate', action='store_true',
                   help='Do NOT apply drug-like property filters; keep every valid '
                        'molecule (generic chemical-language pretraining).')
    p.add_argument('--keep-charges', action='store_true',
                   help='Do not neutralize charges (preserve zwitterions, etc.).')
    p.add_argument('--keep-salts', action='store_true',
                   help='Do not remove salts / keep all fragments.')
    # model / representation (diffusion-vs-AR head-to-head: additive; defaults
    # keep the SMILES-AR path byte-identical).
    p.add_argument('--model', default='transformer',
                   choices=['transformer', 'diffusion'],
                   help='Generative family: autoregressive transformer (default) '
                        'or masked-diffusion (MDLM). Dispatched via the model registry.')
    p.add_argument('--tokenizer', default='smiles', choices=['smiles', 'selfies'],
                   help='Representation for BOTH training and eval. SELFIES requires a '
                        'pre-encoded subset via --selfies-corpus (frozen vocab).')
    p.add_argument('--selfies-corpus', default=None,
                   help='Path to a FIXED pre-encoded SELFIES corpus '
                        '(scripts/build_selfies_subset.py). Its frozen '
                        '<corpus>.vocab.json is LOADED (never rebuilt/lazy-grown). '
                        'Required when --tokenizer selfies.')
    p.add_argument('--num-diffusion-steps', type=int, default=1000,
                   help='(diffusion) number of absorbing-schedule steps for the '
                        'noise schedule / timestep embedding.')
    p.add_argument('--num-sampling-steps', type=int, default=None,
                   help='(diffusion) reverse-process sampler steps at generation '
                        '(pinned + reported for the cost comparison; default '
                        'min(num_diffusion_steps, 128)).')
    p.add_argument('--hidden-dim', type=int, default=256)
    p.add_argument('--num-layers', type=int, default=4)
    p.add_argument('--num-heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    # training
    p.add_argument('--batch-size', type=int, default=128,
                   help='Effective batch; with --data-parallel it is split across GPUs')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--data-parallel', action='store_true',
                   help='Replicate forward/backward across all visible CUDA GPUs '
                        '(nn.DataParallel). Effective batch is split across GPUs.')
    p.add_argument('--require-cuda-devices', type=int, default=None,
                   help='Fail-fast guard (Pi-1): with --data-parallel, abort unless '
                        'EXACTLY this many CUDA devices are visible (e.g. 3). Also '
                        'checks --batch-size is divisible by it. Default: no check.')
    p.add_argument('--amp', action='store_true',
                   help='Enable mixed-precision (autocast + GradScaler) on CUDA. '
                        'Default OFF (fp32) — matches the historical recipe; enable '
                        'once the pilot confirms finite/stable loss (Pi-4).')
    p.add_argument('--warmup-steps', type=int, default=200,
                   help='LR linear-warmup steps, then flat (no decay). Historically '
                        'a fixed 200; for a long run set ~1-2%% of expected optimiser '
                        'steps (Pi-4). Default 200 preserves prior behaviour.')
    p.add_argument('--lr-decay', choices=['none', 'cosine', 'linear'], default='none',
                   help='LR schedule AFTER warmup (B1). none=flat (default, no '
                        'regression); cosine/linear decay 1.0 -> --lr-min-ratio over '
                        '--lr-decay-steps optimiser steps, then hold the floor.')
    p.add_argument('--lr-decay-steps', type=int, default=0,
                   help='Optimiser-step horizon for the decay (after warmup). Compute '
                        'from the SELECTED global batch x measured accepted rows, NOT '
                        'raw chunk size. Required (>0) when --lr-decay != none.')
    p.add_argument('--lr-min-ratio', type=float, default=0.0,
                   help='LR floor as a fraction of --lr at the end of decay (e.g. 0.1).')
    p.add_argument('--num-workers', type=int, default=1,
                   help='CPU processes for per-round data prep (standardise+tokenise). '
                        '1 = single-threaded (legacy path).')
    p.add_argument('--seed', type=int, default=0,
                   help='Base RNG seed; round r samples with seed+r')
    p.add_argument('--val-seed', type=int, default=None,
                   help='Seed for the fixed validation set (defaults to --seed). '
                        'Set this equal across runs so val_loss stays comparable when '
                        'resuming with a different --seed for fresh training chunks.')
    p.add_argument('--val-holdout', default=None,
                   help='(SMILES + indexed mode) TRULY held-out validation (Pi-3): '
                        'draw --val-size ids uniformly by --val-seed from the corpus '
                        'index, persist {ids, canonical SMILES} to this .json, and '
                        'EXCLUDE those raw ids from every training round. Measured '
                        'train/val overlap is reported (expect 0). Default OFF (legacy '
                        'val sampling, no exclusion).')
    p.add_argument('--sample-mode', default='random', choices=['random', 'indexed'],
                   help="How to sample each chunk: 'random' (byte-offset seek) or "
                        "'indexed' (prebuilt offset index; fast + uniform; best for huge "
                        "files resampled many times)")
    p.add_argument('--assert-index-fresh', action='store_true',
                   help='Refuse to launch if the offset index is stale/missing '
                        '(Pi-4/S3): otherwise load_or_build would silently re-scan '
                        'all N lines INSIDE the timed run (hours on ZINC). Re-index '
                        'deliberately beforehand instead.')
    # generation / eval
    p.add_argument('--num-samples', type=int, default=200)
    p.add_argument('--temperature', type=float, default=0.9)
    p.add_argument('--top-k', type=int, default=30)
    p.add_argument('--top-p', type=float, default=0.9)
    # provenance / budget (Phase-2; all optional, default OFF -> behaviour unchanged)
    p.add_argument('--record-sampled', default=None,
                   help='Persist a SeenSet (bloom, inchikey) of every compound drawn '
                        'during training to this .pkl (next to the checkpoint), for '
                        'novelty-vs-actually-sampled afterwards. Default OFF.')
    p.add_argument('--exclude-inchikeys', nargs='+', default=None,
                   help='Target .smi file(s) (UV filters + bee_safe + bee_toxic). Their '
                        'InChIKeys are computed once (under this run policy) and any drawn '
                        'molecule whose InChIKey matches is DROPPED at draw time '
                        '(guarantees the downstream target refs are never trained on). '
                        'Excluded count -> attrition["target_excluded"].')
    p.add_argument('--max-compounds', type=int, default=None,
                   help='Stop after this many compounds PRESENTED (cumulative across '
                        'rounds). Reuses the existing presented counter. Default: no cap.')
    p.add_argument('--target-coverage', type=float, default=None,
                   help='Stop when UNIQUE corpus coverage (distinct sampled CIDs / corpus '
                        'size) reaches this fraction. HARD CAP 0.50 (clamped+warned if '
                        'higher), to stay off the coupon-collector tail. Default: no cap.')
    # io
    p.add_argument('--output', default='checkpoints/pubchem_streaming.pt')
    p.add_argument('--samples-out', default='checkpoints/streaming_samples.txt')
    p.add_argument('--resume', default=None, help='Checkpoint to continue from')
    p.add_argument('--resume-bundle', default=None,
                   help='B2 transactional checkpoint bundle (.bundle.pt) to EXACTLY '
                        'resume from (model+optimizer+scheduler+scaler+RNG+round/seed/'
                        'best/patience+global_step); identity-verified, holdout NOT redrawn.')
    p.add_argument('--force', action='store_true',
                   help='overwrite pre-existing output targets (bypass collision preflight)')
    p.add_argument('--assert-params', type=int, default=0,
                   help='fail-fast unless the built model has EXACTLY this many parameters '
                        '(Gate-3 #1: guards against training the wrong-size default model).')
    p.add_argument('--expect-corpus-sha256', default=None)
    p.add_argument('--expect-index-sha256', default=None)
    p.add_argument('--expect-vocab-sha256', default=None)
    p.add_argument('--expect-script-sha256', default=None,
                   help='trusted SHA-256 to VERIFY (not just compute) at launch; mismatch aborts.')
    p.add_argument('--min-free-gb', type=float, default=0.0,
                   help='fail-fast if the output volume has less than this free (0=off).')
    p.add_argument('--max-loadavg', type=float, default=0.0,
                   help='fail-fast (#3) if the 1-min load average exceeds this (0=off, '
                        'snapshot only).')
    p.add_argument('--max-updates', type=int, default=0,
                   help='HARD optimizer-step cap (B2/Gate-3): stop when global_step >= '
                        'this. 0 = no cap.')
    p.add_argument('--vocab', default=None,
                   help='FROZEN append-only SMILES vocab .json (B3). Loaded into the '
                        'main tokenizer AND every worker (else workers build the default '
                        '52-token vocab and silently reject extended chemistry).')
    return p.parse_args()


class RoundEpochLogger(LoggingCallback):
    """Like LoggingCallback but tags every line with the current global round."""
    round_idx = 0

    def on_step(self, trainer, step, metrics):
        if step % self.log_every_n_steps == 0:
            loss = ', '.join(f'{k}={v:.4f}' for k, v in metrics.items())
            logger.info(f'Round {self.round_idx} | step {step} | {loss}')

    def on_epoch_end(self, trainer, epoch, metrics):
        loss = ', '.join(f'{k}={v:.4f}' for k, v in metrics.items())
        logger.info(f'Round {self.round_idx} | epoch {epoch}/{trainer.config.epochs} '
                    f'complete | {loss}')


def load_chunk(file, n, seed, max_token_len, preprocessor, validate, std_kwargs,
               sample='random'):
    """Sample n molecules and return filtered ProcessedMolecule list."""
    loader = SmilesFileLoader(
        file, smiles_col=0, id_col=1, limit=n, sample=sample, seed=seed,
        standardize=True, validate=validate, calculate_properties=False,
        standardizer_kwargs=std_kwargs,
    )
    molecules = list(loader.load())
    processed = preprocessor.preprocess_batch(
        molecules, include_augmentations=False, show_progress=False
    )
    return [p for p in processed if 0 < len(p.smiles_token_ids) <= max_token_len]


def main():
    args = parse_args()
    device = torch.device(args.device)
    max_length = args.max_token_len + 2  # + START / END

    # Graceful, warm-restart-safe shutdown (Pi-5) + reproducible init/dropout.
    _install_term_handler()
    import random as _random
    import numpy as _np
    _random.seed(args.seed)
    _np.random.seed(args.seed & 0xFFFFFFFF)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- Gate-3 launch preflight: BEFORE model build + ANY output mutation (#2/#3) ----
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    _resuming = bool(args.resume or args.resume_bundle)
    _targets = [out, out.with_suffix('.best.pt'), out.with_suffix('.bundle.pt'),
                out.with_suffix('.vocab.json')]
    if args.record_sampled:
        _targets.append(Path(args.record_sampled))
    if args.samples_out:
        _targets.append(Path(args.samples_out))          # samples included in collision (#2)
    if not _resuming and not args.force:
        _clash = [str(p) for p in _targets if p.exists()]
        if _clash:
            raise SystemExit('Output collision (use --force / --resume / --resume-bundle): '
                             + ', '.join(_clash))
    # ATOMIC run lock (O_CREAT|O_EXCL) -- not check-then-write (#2).
    _lock = str(out) + '.lock'
    try:
        _lfd = os.open(_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(_lfd, f'pid={os.getpid()}\n'.encode())
        os.close(_lfd)
    except FileExistsError:
        raise SystemExit(f'Run lock present ({_lock}); another run may be writing this '
                         f'output. Remove it only if no run is active.')
    import atexit as _atexit
    _atexit.register(lambda: os.path.exists(_lock) and os.remove(_lock))
    # VERIFY trusted hashes (not merely compute) (#2/#6).
    from chemiker.training.checkpoint import sha256_file as _sha256_file
    def _verify_sha(path, expected, label):
        if not expected:
            return
        got = _sha256_file(path)
        if got != expected:
            raise SystemExit(f'{label} SHA-256 mismatch: got {got} != expected {expected}')
        logger.info(f'{label} SHA-256 verified: {got}')
    _verify_sha(args.file, args.expect_corpus_sha256, 'corpus')
    _verify_sha(str(args.file) + '.idx.npy', args.expect_index_sha256, 'index')
    if args.vocab:
        _verify_sha(args.vocab, args.expect_vocab_sha256, 'vocab')
    _verify_sha(os.path.abspath(__file__), args.expect_script_sha256, 'script')
    # free space + load snapshot.
    if args.min_free_gb > 0:
        import shutil as _shutil
        _free_gb = _shutil.disk_usage(out.parent).free / 1e9
        if _free_gb < args.min_free_gb:
            raise SystemExit(f'Free space {_free_gb:.1f} GB < required {args.min_free_gb} GB '
                             f'at {out.parent}.')
        logger.info(f'Free space OK: {_free_gb:.1f} GB at {out.parent}')
    try:
        _la = os.getloadavg()
        logger.info(f'Preflight loadavg={tuple(round(x,2) for x in _la)}')
        # #3: turn the load snapshot into a real fail-fast gate when a threshold is given.
        if args.max_loadavg > 0 and _la[0] > args.max_loadavg:
            raise SystemExit(f'Preflight loadavg {_la[0]:.2f} > --max-loadavg '
                             f'{args.max_loadavg} — refusing to launch onto a busy host.')
    except OSError:
        pass

    logger.info('=' * 60)
    logger.info('Chemiker — streaming/resampled training')
    logger.info(f'file={args.file}')
    logger.info(f'block={args.rounds} rounds x {args.epochs_per_round} epochs x '
                f'{args.chunk_size} mols | epsilon={args.epsilon} | '
                f'max_rounds={args.max_rounds} | device={device}')

    # --- tokenizer + representation (SMILES-AR default byte-identical) ---
    repr_name = args.tokenizer          # 'smiles' | 'selfies'
    frozen_vocab = None
    if repr_name == 'selfies':
        if not args.selfies_corpus:
            raise SystemExit('--tokenizer selfies requires --selfies-corpus '
                             '(a fixed pre-encoded subset from '
                             'scripts/build_selfies_subset.py).')
        from chemiker.data.selfies_subset import load_frozen_vocab
        tokenizer = get_tokenizer('selfies')
        # LOAD the FROZEN vocab (never rebuild / lazy-add) so ids are byte-identical
        # across shards and across both arms.
        frozen_vocab = load_frozen_vocab(args.selfies_corpus)
        tokenizer.vocabulary = frozen_vocab
        logger.info(f'SELFIES: frozen vocab loaded ({len(frozen_vocab)} tokens) '
                    f'from {args.selfies_corpus}.vocab.json | corpus={args.selfies_corpus}')
    else:
        tokenizer = get_tokenizer('smiles', canonical=True, isomeric=True)
        if args.vocab:
            # B3: load the FROZEN append-only vocab into the MAIN tokenizer AND publish
            # its path to the worker pool (module global inherited across fork), so the
            # main process and every _init_proc worker use byte-identical ids. Record
            # the SHA-256 for provenance (must match the artifact recorded at freeze).
            import hashlib as _hashlib
            from chemiker.tokenizers.base import Vocabulary
            global _FROZEN_SMILES_VOCAB
            _FROZEN_SMILES_VOCAB = args.vocab
            tokenizer.vocabulary = Vocabulary.load(args.vocab)
            _vsha = _hashlib.sha256(open(args.vocab, 'rb').read()).hexdigest()
            logger.info(f'SMILES: frozen vocab loaded ({len(tokenizer.vocabulary)} tokens) '
                        f'from {args.vocab} | sha256={_vsha}')
    preprocessor = MolecularDataPreprocessor(use_selfies=False, augment_smiles=False)

    # Data policy. Stage-1 (generic chemical language) uses --no-validate so no
    # drug-like property filter is applied; constraints/objectives are imposed
    # later in the RL fine-tuning stage instead.
    validate = not args.no_validate
    std_kwargs = {'canonicalize_tautomer': False}  # tautomer enum dominates load time
    if args.keep_charges:
        std_kwargs['neutralize_charges'] = False
    if args.keep_salts:
        std_kwargs['remove_salts'] = False
        std_kwargs['keep_largest_fragment'] = False
    logger.info(f'Data policy: druglike_filter={validate}, standardizer={std_kwargs}')

    # --- model (fresh or resumed) ---
    from chemiker.models import load_generator
    if args.resume and Path(args.resume).exists():
        logger.info(f'Resuming from {args.resume} (model={args.model})')
        # load_generator dispatches on the checkpoint's saved model_type, so both
        # AR and diffusion resume correctly through one call.
        model = load_generator(args.resume, tokenizer)
        max_length = model.config.max_seq_length
    else:
        model_config = ModelConfig(
            model_type=args.model, hidden_dim=args.hidden_dim,
            num_layers=args.num_layers, num_heads=args.num_heads,
            dropout=args.dropout, max_seq_length=max_length,
            num_diffusion_steps=args.num_diffusion_steps,
        )
        model = get_model(args.model, model_config, tokenizer)
    logger.info(f'Model: {args.model} | Parameters: {model.num_parameters:,} '
                f'({model.num_trainable_parameters:,} trainable) | '
                f'max_seq_length={max_length} | vocab={tokenizer.vocab_size} | '
                f'hidden={args.hidden_dim} layers={args.num_layers} heads={args.num_heads}')
    if args.assert_params and model.num_parameters != args.assert_params:
        raise SystemExit(
            f'--assert-params {args.assert_params:,} != built model {model.num_parameters:,} '
            f'(hidden={args.hidden_dim}/layers={args.num_layers}/heads={args.num_heads}, '
            f'vocab={tokenizer.vocab_size}, max_seq={max_length}). Wrong architecture — refusing.')

    # For SELFIES the corpus/index is the FIXED pre-encoded subset, not --file.
    if repr_name == 'selfies':
        from chemiker.data.selfies_subset import load_selfies_subset_chunk
        train_source = args.selfies_corpus
    else:
        train_source = args.file

    def _load_chunk(source, n, seed):
        """Representation-aware chunk loader -> ProcessedMolecule list."""
        if repr_name == 'selfies':
            return load_selfies_subset_chunk(
                source, frozen_vocab, n, seed=seed,
                max_token_len=args.max_token_len,
            )
        # SMILES legacy val path returns just a list (no attrition needed here).
        return load_chunk(source, n, seed, args.max_token_len,
                          preprocessor, validate, std_kwargs, sample=args.sample_mode)

    # Load the byte-offset index once and reuse it for every round's sample. For
    # SELFIES this is the FIXED pre-encoded subset's index; for SMILES it's --file.
    # Index freshness (Pi-4 #4 / S3): a stale index makes load_or_build silently
    # re-scan all N lines (hours on ZINC) INSIDE the timed run. With
    # --assert-index-fresh we refuse that and demand a deliberate pre-run reindex.
    fresh = SmilesIndex.is_fresh(train_source)
    _idx_npy, _idx_json, _ = SmilesIndex.paths(train_source)
    logger.info(f'Index freshness: fresh={fresh} | idx.npy={_idx_npy.exists()} '
                f'idx.json={_idx_json.exists()} | source={train_source}')
    if args.assert_index_fresh and not fresh:
        raise SystemExit(
            f'--assert-index-fresh: offset index for {train_source} is STALE/missing '
            f'(idx.npy={_idx_npy.exists()}, idx.json={_idx_json.exists()}). Re-index '
            f'deliberately BEFORE the timed run — refusing to auto-rebuild inside it.')
    train_index = SmilesIndex.load_or_build(train_source, smiles_col=0, id_col=1)
    logger.info(f'Index: {len(train_index):,} molecules | source={train_source} | '
                f'data-prep workers={args.num_workers}')

    # --- validation set: LOAD-OR-DRAW (Gate-3 #3) ---
    val_seed = args.val_seed if args.val_seed is not None else args.seed
    val_exclude_ids = None
    if args.val_holdout and repr_name != 'selfies':
        _hp = Path(args.val_holdout)
        # The exact draw is a deterministic function of (val_seed, val_size, index); keep the
        # RAW (smiles, id) pairs so we can re-derive BOTH the ids AND the processed SMILES to
        # validate an existing holdout (tamper detection on ids AND smiles, #2c/#3).
        raw_val_pairs = train_index.sample(args.val_size, seed=val_seed)
        expected_ids = {i for (_s, i) in raw_val_pairs if i is not None}
        if _hp.exists():
            # LOAD (never rewrite): validate seed/size/source + CONTENT. We RE-DERIVE the
            # canonical val set from the deterministic draw and USE it (never trust the stored
            # smiles), and refuse if the stored ids OR stored smiles disagree with the draw.
            val_data, _val_attr = proc_pairs_pool(
                raw_val_pairs, args.max_token_len, validate, std_kwargs, args.num_workers)
            expected_smiles = [p.smiles for p in val_data]
            holdout = validate_holdout(json.loads(_hp.read_text()), val_seed,
                                       args.val_size, str(train_source), expected_ids,
                                       expected_smiles)
            val_exclude_ids = set(holdout['ids'])
            logger.info(f'Held-out val LOADED + RE-DERIVED (not redrawn, stored smiles not '
                        f'trusted): {len(val_exclude_ids):,} ids, {len(val_data):,} val '
                        f'molecules from {_hp} (seed/size/source/ids/smiles validated).')
        elif _resuming:
            raise SystemExit(f'--resume: holdout {_hp} is missing — refusing to redraw a '
                             f'DIFFERENT validation set on resume.')
        else:
            logger.info(f'Held-out validation: drawing {args.val_size} ids '
                        f'(seed={val_seed}) from the corpus index ...')
            val_pairs = raw_val_pairs
            val_exclude_ids = {i for (_s, i) in val_pairs if i is not None}
            val_data, _val_attr = proc_pairs_pool(
                val_pairs, args.max_token_len, validate, std_kwargs, args.num_workers)
            holdout = {
                'val_seed': val_seed, 'val_size': args.val_size,
                'n_drawn': len(val_pairs), 'n_ids': len(val_exclude_ids),
                'n_processed': len(val_data),
                'ids': sorted(val_exclude_ids),
                'smiles': [p.smiles for p in val_data],
                'source': str(train_source),
            }
            atomic_save(args.val_holdout,
                        lambda t: Path(t).write_text(json.dumps(holdout)))
            logger.info(f'Held-out val: {len(val_exclude_ids):,} unique ids excluded '
                        f'from training; {len(val_data):,} val molecules -> '
                        f'{args.val_holdout}')
    else:
        logger.info(f'Building fixed validation set ({args.val_size}, seed={val_seed}) '
                    f'[legacy: no train exclusion] ...')
        val_data = _load_chunk(train_source, args.val_size, val_seed)
    val_loader = DataLoader(
        MolecularDataset(val_data, repr_name, max_length=max_length),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
    )
    logger.info(f'Validation molecules: {len(val_data)} (representation={repr_name})')

    # --- multi-GPU fail-fast (Pi-1) ---
    # DataParallel is NOT automatic: the trainer only replicates when
    # `trainer.data_parallel` is True AND >1 CUDA device is visible (see
    # chemiker/training/trainer.py). Make that explicit and refuse to launch a
    # long run on the wrong device topology.
    if args.data_parallel:
        n_dev = torch.cuda.device_count()
        if device.type != 'cuda':
            raise SystemExit(f'--data-parallel requires --device cuda, got '
                             f'{device.type!r}.')
        if n_dev < 2:
            raise SystemExit(f'--data-parallel needs >1 visible CUDA device, saw '
                             f'{n_dev}. Set CUDA_VISIBLE_DEVICES.')
        if args.require_cuda_devices is not None:
            if n_dev != args.require_cuda_devices:
                raise SystemExit(
                    f'--require-cuda-devices={args.require_cuda_devices} but '
                    f'{n_dev} CUDA device(s) are visible. Fix CUDA_VISIBLE_DEVICES '
                    f'before launching (guard against a partial-GPU run).')
            if args.batch_size % args.require_cuda_devices != 0:
                raise SystemExit(
                    f'--batch-size {args.batch_size} is not divisible by '
                    f'{args.require_cuda_devices} GPUs (B3): DataParallel would '
                    f'split unevenly. Pass per_GPU_fit x {args.require_cuda_devices}.')
        logger.info(f'Multi-GPU: DataParallel ACTIVE over {n_dev} visible CUDA '
                    f'device(s); effective batch {args.batch_size} split '
                    f'{args.batch_size // n_dev}/GPU.')

    # --- trainer ---
    lr_schedule = 'flat' if args.lr_decay == 'none' else args.lr_decay
    if lr_schedule != 'flat' and args.lr_decay_steps <= 0:
        p_err = f'--lr-decay {args.lr_decay} requires --lr-decay-steps > 0'
        raise SystemExit(p_err)
    training_config = TrainingConfig(
        epochs=args.epochs_per_round, learning_rate=args.lr,
        batch_size=args.batch_size, gradient_clip=1.0, use_amp=args.amp,
        warmup_steps=args.warmup_steps, log_every_n_steps=200,
        lr_schedule=lr_schedule, lr_decay_steps=args.lr_decay_steps,
        lr_min_ratio=args.lr_min_ratio, max_updates=args.max_updates,
    )
    _decay_desc = ('flat, no decay' if lr_schedule == 'flat'
                   else f'{lr_schedule} decay over {args.lr_decay_steps} steps '
                        f'-> floor {args.lr_min_ratio}x')
    logger.info(f'Runtime policy: AMP={args.amp} (fp32 fallback), '
                f'warmup_steps={args.warmup_steps}, lr={args.lr} ({_decay_desc}).')
    cb = RoundEpochLogger(log_every_n_steps=200)
    trainer = Trainer(config=training_config, callbacks=[cb])
    trainer.data_parallel = args.data_parallel

    best_val = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    per_round_val: list = []
    recent_train_smiles: list = []

    # ---- draw-time target-exclusion set (human 2026-09-03): compute the UV+bee target
    # InChIKeys ONCE under THIS run's std policy, so drawn PubChem molecules matching a
    # target are dropped at draw time (guarantees zero target contamination). Also turns
    # on in-worker InChIKey computation when --record-sampled is used. ----
    global _EXCLUDE_IK, _COMPUTE_IK
    import hashlib as _hl_
    exclude_sha = ''
    n_exclude_ik = 0
    if args.exclude_inchikeys:
        from chemiker.data.loaders import SmilesFileLoader as _TLoader
        from rdkit import Chem as _TChem
        _tld = _TLoader('x', smiles_col=0, id_col=1, standardize=True, validate=False,
                        calculate_properties=False, standardizer_kwargs=std_kwargs)
        _ikset = set()
        _files_seen = 0
        for _f in args.exclude_inchikeys:
            if not os.path.exists(_f):
                raise SystemExit(f'--exclude-inchikeys file not found: {_f}')
            _files_seen += 1
            for _line in open(_f, encoding='utf-8', errors='ignore'):
                _line = _line.strip()
                if not _line:
                    continue
                _s = _line.split()[0]
                if _s.lower() == 'smiles':
                    continue
                _md = _tld.process_molecule(_s, None)
                if _md and _md.is_valid:
                    _m = _TChem.MolFromSmiles(_md.smiles)
                    if _m is not None:
                        _ikset.add(_TChem.MolToInchiKey(_m))
        _EXCLUDE_IK = frozenset(_ikset)
        n_exclude_ik = len(_EXCLUDE_IK)
        exclude_sha = _hl_.sha256('\n'.join(sorted(_EXCLUDE_IK)).encode()).hexdigest()
        logger.info(f'Draw-time target exclusion: {n_exclude_ik} InChIKeys from '
                    f'{_files_seen} file(s) {args.exclude_inchikeys} | set_sha256={exclude_sha}')
    _COMPUTE_IK = bool(_EXCLUDE_IK) or bool(args.record_sampled)

    # ---- B2: transactional restart-safe checkpoint identity + optional resume ----
    import hashlib as _hl
    from chemiker.training.checkpoint import (
        save_checkpoint_bundle, load_checkpoint_bundle, verify_identity, restore_into,
        make_identity, TrainingState, sha256_file, git_commit as _git_commit)
    _corpus = str(args.file)
    _cstat = os.stat(_corpus)
    _idx = _corpus + '.idx.npy'
    _holdout = args.val_holdout
    run_identity = make_identity(
        model_type=args.model, hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, max_seq_length=max_length, dropout=args.dropout,
        vocab_sha256=(sha256_file(args.vocab) if args.vocab
                      else _hl.sha256(json.dumps(tokenizer.vocabulary._token_to_id,
                                                 sort_keys=True).encode()).hexdigest()),
        corpus_path=_corpus, corpus_sha256=sha256_file(_corpus),
        corpus_size=_cstat.st_size, corpus_mtime_ns=_cstat.st_mtime_ns,
        index_path=_idx, index_sha256=(sha256_file(_idx) if os.path.exists(_idx) else ''),
        holdout_sha256=(sha256_file(_holdout)
                        if _holdout and os.path.exists(_holdout) else ''),
        no_validate=bool(args.no_validate), keep_salts=bool(args.keep_salts),
        keep_charges=bool(args.keep_charges), exclude_inchikeys_sha=exclude_sha,
        learning_rate=float(args.lr), weight_decay=float(training_config.weight_decay),
        lr_schedule=lr_schedule, lr_decay_steps=int(args.lr_decay_steps),
        lr_min_ratio=float(args.lr_min_ratio), warmup_steps=int(args.warmup_steps),
        batch_size=int(args.batch_size),
        gradient_accumulation_steps=int(training_config.gradient_accumulation_steps),
        seed=int(args.seed), chunk_size=int(args.chunk_size),
        epochs_per_round=int(args.epochs_per_round), max_updates=int(args.max_updates),
        patience=int(args.patience or 0), min_delta=float(args.min_delta),
        git_commit=_git_commit(os.path.dirname(os.path.abspath(__file__))),
        script_sha256=_hl.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest())
    bundle_path = out.with_suffix('.bundle.pt')
    resume_round0 = 0        # rounds already COMPLETED before this process (B2 resume)
    resume_no_improve = 0
    resume_next_seed = None
    resume_budget = None
    if args.resume_bundle:
        _b = load_checkpoint_bundle(args.resume_bundle)          # validates format+keys
        verify_identity(_b['identity'], run_identity)            # rejects a changed run
        # Move params to the TRAIN device BEFORE building/restoring the optimizer, so the
        # CPU-loaded optimizer state is cast onto the params' device by load_state_dict.
        # (Else params end up on cuda but Adam's exp_avg stays on cpu -> device-mismatch on
        # the first step after resume.) restore_into also re-homes the state defensively.
        model = model.to(device)
        trainer._setup_optimizer(model)                         # build opt/sched/scaler…
        _st = restore_into(_b, model=model, optimizer=trainer.optimizer,
                           scheduler=trainer.scheduler, scaler=trainer.scaler)
        trainer.global_step = int(_st.global_step)
        resume_round0 = int(_st.round_idx)
        best_val = float(_st.best_val)
        resume_no_improve = int(_st.no_improve)
        resume_next_seed = int(_st.next_seed)
        history = _st.history or history
        resume_budget = _st.budget or {}
        logger.info(f'B2 RESUME from {args.resume_bundle}: completed_round={resume_round0} '
                    f'global_step={trainer.global_step} best={best_val:.4f} '
                    f'no_improve={resume_no_improve} next_seed={resume_next_seed} '
                    f'(holdout NOT redrawn; identity verified).')

    # --- unique-example accounting (Stage 1: distinct SAMPLED compounds by id) ---
    # `seen_cids` holds stable 64-bit id hashes (B2), so string ZINC ids work.
    seen_cids: set = set()
    total_presented = 0
    run_attr = _empty_attr()          # cumulative tokeniser attrition (Pi-2)
    run_val_overlap = 0               # cumulative train/val id overlaps (Pi-3)
    if resume_budget:
        # Restart-coherent provenance (Gate-3 #5): restore the cumulative accounting so
        # presented/distinct/attrition continue exactly (else resume would under-report
        # and the novelty record would falsely mark pre-restart rows "novel").
        seen_cids = set(resume_budget.get('seen_cids', []))
        total_presented = int(resume_budget.get('total_presented', 0))
        run_val_overlap = int(resume_budget.get('run_val_overlap', 0))
        for _k, _v in (resume_budget.get('run_attr', {}) or {}).items():
            if _k in run_attr:
                run_attr[_k] = int(_v)
        logger.info(f'B2 RESUME provenance restored: seen_cids={len(seen_cids):,} '
                    f'total_presented={total_presented:,} val_overlap={run_val_overlap:,}')

    # --- Phase-2 provenance/budget knobs (all optional; default OFF) ---
    # ② sampled SeenSet (live record of every drawn compound's InChIKey).
    from chemiker.provenance import SeenSet
    sampled_seen = None
    sampled_seen_path = None
    if args.record_sampled:
        # Size the Bloom filter to the budget if one is set, else the corpus size.
        expected = args.max_compounds or len(train_index)
        sampled_seen_path = Path(args.record_sampled)
        if args.resume_bundle:
            # #2a: the bundle ATTESTS the exact SeenSet it produced -- require the file to
            # EXIST and its checksum to MATCH, else refuse. A silent empty/behind/tampered
            # Bloom would otherwise falsely mark pre-restart training rows "novel" (#5).
            att_sha = (resume_budget or {}).get('sampled_sha256')
            if not att_sha:
                raise SystemExit('--resume-bundle: bundle carries no attested --record-sampled '
                                 'record but --record-sampled was given; refusing (novelty '
                                 'coherence cannot be guaranteed).')
            if not sampled_seen_path.exists():
                raise SystemExit(f'--resume-bundle: attested sampled record {sampled_seen_path} '
                                 f'is MISSING; refusing (empty Bloom -> false novel).')
            _got = _sha256_file(sampled_seen_path)
            if _got != att_sha:
                raise SystemExit(f'--resume-bundle: sampled record {sampled_seen_path} SHA-256 '
                                 f'{_got} != bundle-attested {att_sha} (behind/tampered); '
                                 f'refusing.')
            sampled_seen = SeenSet.load(sampled_seen_path)
            logger.info(f'Recorded-sampled SeenSet LOADED + attested on resume '
                        f'({sampled_seen_path}, sha256={_got[:16]}…).')
        else:
            sampled_seen = SeenSet(backend='bloom', key='inchikey', expected_n=expected)
        logger.info(f'Recording sampled compounds -> {sampled_seen_path} '
                    f'(bloom, inchikey, expected_n={expected:,})')

    # ③ target-coverage hard cap at 0.50 (coupon-collector tail guard).
    target_coverage, clamped = clamp_target_coverage(args.target_coverage)
    if clamped:
        logger.warning(f'--target-coverage {args.target_coverage} exceeds the '
                       f'{MAX_TARGET_COVERAGE} hard cap; clamping to {MAX_TARGET_COVERAGE} '
                       f'(with-replacement sampling needs ~0.69N draws for 50%, ~2.3N for '
                       f'90% — staying off the coupon-collector tail).')
    if args.max_compounds is not None:
        logger.info(f'Compound budget: stop after {args.max_compounds:,} presented.')
    if target_coverage is not None:
        logger.info(f'Coverage target: stop at {target_coverage:.3f} unique corpus coverage '
                    f'(of {len(train_index):,}).')

    def budget_reached() -> str:
        """Return a reason string if a Phase-2 stop condition has fired, else ''."""
        return budget_stop_reason(
            total_presented, len(seen_cids), len(train_index),
            max_compounds=args.max_compounds, target_coverage=target_coverage,
        )

    def do_round(round_idx, extra=''):
        """One round: parallel sample -> unique-track -> train -> return val_loss."""
        nonlocal total_presented, run_val_overlap
        cb.round_idx = round_idx
        seed_r = args.seed + round_idx
        logger.info(f'===== ROUND {round_idx}/{args.max_rounds} (seed={seed_r}{extra}) =====')

        if repr_name == 'selfies':
            # Pre-encoded corpus: cheap re-tokenise against the frozen vocab
            # (single-threaded is fine; no RDKit standardise per round).
            train_data = load_selfies_subset_chunk(
                train_source, frozen_vocab, args.chunk_size, seed=seed_r,
                max_token_len=args.max_token_len,
            )
            attr = _empty_attr()
        else:
            train_data, attr = load_chunk_parallel(
                train_index, args.chunk_size, seed_r, args.max_token_len,
                validate, std_kwargs, args.num_workers,
                exclude_ids=val_exclude_ids,
            )
        for k in _ATTR_KEYS:
            run_attr[k] += attr[k]
        run_val_overlap += attr['excluded']
        # Stage-1 unique accounting: distinct SAMPLED compounds by stable id hash
        # (B2 — string- or int-id safe; falls back to canonical SMILES if id-less).
        round_cids = {stable_id_key(p.mol_id, p.smiles) for p in train_data}
        new_unique = len(round_cids - seen_cids)
        seen_cids.update(round_cids)
        total_presented += len(train_data)
        # ② live-record accepted trained compounds (InChIKey) into the sampled
        # SeenSet -> post-run target-compound match report + novelty-vs-trained.
        if sampled_seen is not None:
            # reuse the InChIKey already computed in the workers (no 2nd pass); fall
            # back to SMILES-keying only if a row somehow lacks a key.
            if all(p.inchikey for p in train_data):
                sampled_seen.add_keys(p.inchikey for p in train_data)
            else:
                sampled_seen.add_many(p.smiles for p in train_data)
        n_raw = len(train_data) + sum(attr[k] for k in _ATTR_KEYS)
        attr_rate = 100.0 * (n_raw - len(train_data)) / max(1, n_raw)
        logger.info(f'Round {round_idx}: {len(train_data):,} molecules loaded | '
                    f'UNIQUE round_distinct={len(round_cids):,} new={new_unique:,} '
                    f'cumulative={len(seen_cids):,} total_presented={total_presented:,}')
        logger.info(f'Round {round_idx} attrition: {attr_rate:.3f}% of {n_raw:,} raw | '
                    f'parse={attr["parse"]:,} unk={attr["unk"]:,} '
                    f'roundtrip={attr["roundtrip"]:,} toolong={attr["toolong"]:,} '
                    f'empty={attr["empty"]:,} val_excluded={attr["excluded"]:,} '
                    f'target_excluded={attr["target_excluded"]:,}')

        train_loader = DataLoader(
            MolecularDataset(train_data, repr_name, max_length=max_length),
            batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
        )
        h = trainer.train(
            model, train_loader, val_loader,
            epochs=args.epochs_per_round, device=device,
            reset_optimizer=(round_idx == 1 and not args.resume_bundle),
        )
        history['train_loss'].extend(h['train_loss'])
        history['val_loss'].extend(h['val_loss'])
        rv = h['val_loss'][-1] if h['val_loss'] else float('inf')
        per_round_val.append(rv)
        return rv, [p.smiles for p in train_data]

    def save_checkpoint(is_best, round_idx=0, no_improve=0):
        """Atomic temp->rename saves (Pi-5): a crash/SIGTERM mid-write can never
        truncate the live checkpoint. Weights/config + vocab (+ optional seen-set) AND
        the B2 transactional bundle (one atomic generation: model+optimizer+scheduler+
        scaler+RNG+round/seed/best/patience+global_step) so --resume-bundle is EXACT."""
        if is_best:
            atomic_save(out.with_suffix('.best.pt'), model.save)
        atomic_save(out, model.save)
        atomic_save(out.with_suffix('.vocab.json'), tokenizer.vocabulary.save)
        # Marker-last: write the SeenSet FIRST, then ATTEST its exact checksum inside the
        # bundle (#2a) so a resume can prove the on-disk novelty record is the one this
        # generation produced (no silent empty/behind/tampered Bloom -> no false "novel").
        sampled_meta = {}
        if sampled_seen is not None:
            atomic_save(sampled_seen_path, sampled_seen.save)
            sampled_meta = {'sampled_path': str(sampled_seen_path),
                            'sampled_sha256': _sha256_file(sampled_seen_path)}
        if trainer.optimizer is not None:            # B2 bundle (after round 1 built it)
            tstate = TrainingState(
                global_step=trainer.global_step, round_idx=round_idx,
                next_seed=args.seed + round_idx + 1, best_val=best_val,
                no_improve=no_improve, history=history,
                # restart-coherent provenance (Gate-3 #5): the EXACT accounting state so a
                # resume continues presented/distinct/attrition without under-reporting.
                budget={'total_presented': total_presented,
                        'distinct_seen': len(seen_cids),
                        'seen_cids': list(seen_cids),
                        'run_attr': dict(run_attr),
                        'run_val_overlap': run_val_overlap,
                        **sampled_meta})
            save_checkpoint_bundle(bundle_path, model=model, optimizer=trainer.optimizer,
                                   scheduler=trainer.scheduler, scaler=trainer.scaler,
                                   state=tstate, identity=run_identity)

    def _plateau_armed() -> bool:
        """Plateau early-stop is DISABLED until 90% of the decay is done (Pi Gate-3):
        don't stop on a transient plateau before the LR has meaningfully decayed."""
        if lr_schedule == 'flat' or args.lr_decay_steps <= 0:
            return True
        return trainer.global_step >= args.warmup_steps + int(0.9 * args.lr_decay_steps)

    def _step_cap_reached() -> bool:
        return args.max_updates > 0 and trainer.global_step >= args.max_updates

    round_idx = resume_round0
    if args.patience is not None:
        # --- early stopping with a k=patience lookback on val_loss ---
        logger.info(f'Early stopping: patience={args.patience} (lookback rounds), '
                    f'min_delta={args.min_delta}, max_rounds={args.max_rounds}, '
                    f'max_updates={args.max_updates} (0=off), start_round={round_idx}')
        no_improve = resume_no_improve
        while round_idx < args.max_rounds:
            if _step_cap_reached():
                # The per-step cap fires only AFTER a step, so a bundle resumed AT the cap
                # would otherwise do ONE extra step here; guard BEFORE drawing/training.
                logger.info(f'At step cap before round (global_step={trainer.global_step} '
                            f'>= max_updates={args.max_updates}) — complete, no further '
                            f'steps.')
                break
            round_idx += 1
            round_val, recent_train_smiles = do_round(round_idx)
            improved = round_val < best_val - args.min_delta
            is_best = round_val < best_val
            if is_best:
                best_val = round_val
            if not _plateau_armed():
                # Scientific (Pi Gate-3): while the plateau gate is DISARMED (LR not yet
                # meaningfully decayed) the counter must not accumulate, else at the arm
                # point it could stop immediately on plateaus accrued over the whole run.
                # Freeze at 0, then count `patience` consecutive post-arm non-improving rounds.
                no_improve = 0
            else:
                no_improve = 0 if improved else no_improve + 1
            save_checkpoint(is_best=is_best, round_idx=round_idx, no_improve=no_improve)
            logger.info(f'ROUND {round_idx} DONE | val_loss={round_val:.4f} | '
                        f'best={best_val:.4f} | no_improve={no_improve}/{args.patience} | '
                        f'global_step={trainer.global_step} | checkpoint={out}')
            if _TERM_REQUESTED:
                logger.info(f'SIGTERM/SIGINT: transactional bundle written after '
                            f'round {round_idx}; --resume-bundle continues EXACTLY.')
                break
            if _step_cap_reached():
                logger.info(f'HARD step cap reached (global_step={trainer.global_step} '
                            f'>= max_updates={args.max_updates}) — stopping.')
                break
            stop_reason = budget_reached()
            if stop_reason:
                logger.info(f'Budget stop ({stop_reason}) — stopped after {round_idx} rounds.')
                break
            if no_improve >= args.patience and _plateau_armed():
                logger.info(f'Early stop: no val_loss improvement (> {args.min_delta}) in '
                            f'{args.patience} consecutive rounds (plateau armed at '
                            f'step {trainer.global_step}; stopped after {round_idx}).')
                break
        else:
            logger.info(f'Reached max_rounds={args.max_rounds} — stopping.')
    else:
        # --- legacy block / epsilon continuation (when --patience not given) ---
        block = 0
        budget_stop = False
        while True:
            block += 1
            block_start_best = best_val
            logger.info(f'########## BLOCK {block}: rounds '
                        f'{round_idx + 1}..{round_idx + args.rounds} ##########')
            for _ in range(args.rounds):
                if _step_cap_reached():           # #2b: resume/at-cap => zero further steps
                    logger.info(f'At step cap before round (global_step='
                                f'{trainer.global_step} >= max_updates={args.max_updates}) '
                                f'— complete.')
                    budget_stop = True
                    break
                round_idx += 1
                round_val, recent_train_smiles = do_round(round_idx, f', block {block}')
                is_best = round_val < best_val
                if is_best:
                    best_val = round_val
                save_checkpoint(is_best=is_best, round_idx=round_idx)
                logger.info(f'ROUND {round_idx} DONE | val_loss={round_val:.4f} | '
                            f'best={best_val:.4f} | global_step={trainer.global_step} | '
                            f'checkpoint={out}')
                if _TERM_REQUESTED:
                    logger.info(f'SIGTERM/SIGINT: warm-restart checkpoint written after '
                                f'round {round_idx}; stopping cleanly.')
                    budget_stop = True
                    break
                stop_reason = budget_reached()
                if stop_reason:
                    logger.info(f'Budget stop ({stop_reason}) — stopped after '
                                f'{round_idx} rounds.')
                    budget_stop = True
                    break
            if budget_stop:
                break
            block_improvement = block_start_best - best_val
            logger.info(f'BLOCK {block} done | best val_loss improved by '
                        f'{block_improvement:.5f} (epsilon={args.epsilon}) | '
                        f'per-round val_loss so far: {[round(v, 4) for v in per_round_val]}')
            if round_idx >= args.max_rounds:
                logger.info(f'Reached max_rounds={args.max_rounds} — stopping.')
                break
            if block_improvement <= args.epsilon:
                logger.info(f'Levelled off (improvement {block_improvement:.5f} '
                            f'<= epsilon {args.epsilon}) — stopping after {round_idx} rounds.')
                break
            logger.info(f'Not levelled off — continuing with another block of {args.rounds}.')

    logger.info(f'UNIQUE SUMMARY (Stage 1) | rounds={round_idx} | '
                f'total_presented={total_presented:,} | '
                f'distinct_compounds_sampled={len(seen_cids):,} '
                f'({100 * len(seen_cids) / max(1, len(train_index)):.3f}% of corpus)')

    # Attrition + val-overlap summary (Pi-2 / Pi-3).
    total_dropped = sum(run_attr[k] for k in _ATTR_KEYS)
    n_raw_total = total_presented + total_dropped
    logger.info(f'ATTRITION SUMMARY | dropped={total_dropped:,}/{n_raw_total:,} '
                f'({100.0 * total_dropped / max(1, n_raw_total):.4f}%) | '
                f'parse={run_attr["parse"]:,} unk={run_attr["unk"]:,} '
                f'roundtrip={run_attr["roundtrip"]:,} toolong={run_attr["toolong"]:,} '
                f'empty={run_attr["empty"]:,}')
    if val_exclude_ids is not None:
        logger.info(f'VAL OVERLAP (Pi-3) | held-out ids={len(val_exclude_ids):,} | '
                    f'train draws hitting a val id (excluded)={run_val_overlap:,} '
                    f'-> zero val molecules entered training.')

    if sampled_seen is not None:
        atomic_save(sampled_seen_path, sampled_seen.save)
        logger.info(f'Sampled SeenSet ({len(sampled_seen):,} InChIKeys) saved -> '
                    f'{sampled_seen_path}')

    logger.info(f'Training finished after {round_idx} rounds. '
                f'best val_loss={best_val:.4f}')
    logger.info(f'per-round val_loss: {[round(v, 4) for v in per_round_val]}')

    # --- generate + evaluate ---
    logger.info(f'Generating {args.num_samples} molecules ...')
    gen_kwargs = {}
    if args.model == 'diffusion':
        # Pin + report the sampler step count (diffusion's ~10x cost lever).
        gen_kwargs['num_sampling_steps'] = args.num_sampling_steps
        logger.info(f'Diffusion sampler steps: '
                    f'{args.num_sampling_steps or "min(num_diffusion_steps, 128)"}')
    import time as _time
    _t0 = _time.perf_counter()
    gen = model.generate(
        num_samples=args.num_samples,
        generation_config=GenerationConfig(
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            max_length=max_length, num_samples=args.num_samples,
        ),
        **gen_kwargs,
    )
    logger.info(f'Generation wall-clock: {_time.perf_counter() - _t0:.2f}s for '
                f'{args.num_samples} samples (model={args.model}).')
    valid = [s for s, v in zip(gen.sequences, gen.is_valid) if v]
    Path(args.samples_out).write_text('\n'.join(gen.sequences))
    for s in valid[:15]:
        logger.info(f'  sample: {s}')

    metrics = evaluate_generation(gen.sequences, reference=recent_train_smiles[:20000])
    logger.info(f'RESULTS | valid={metrics["validity"]:.3f} '
                f'uniq={metrics["uniqueness"]:.3f} '
                f'novel={metrics.get("novelty", float("nan")):.3f} '
                f'div={metrics["diversity"]:.3f} '
                f'MW_mean={metrics["mw"]["mean"]:.1f}')

    # Property-distribution proxy (FCD stand-in): MW/LogP KS + Wasserstein of
    # generated vs the held-out reference sample. See property_distance docstring.
    from chemiker.evaluation.property_distance import (
        property_distance, format_property_distance,
    )
    if recent_train_smiles:
        pdist = property_distance(gen.sequences, recent_train_smiles[:20000])
        logger.info(f'PROPERTY-DIST (FCD proxy) | {format_property_distance(pdist)}')
    logger.info(f'Reusable checkpoint: {out} (+ .best.pt, .vocab.json)')
    logger.info('Load later: scripts/generate.py --checkpoint ' + str(out))


if __name__ == '__main__':
    main()
