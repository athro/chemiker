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
# Parallel per-round data prep.
#
# The default load_chunk runs single-threaded and (via preprocess_batch) also
# computes a Morgan fingerprint + Bemis-Murcko scaffold per molecule — both
# unused for SMILES language-model training. This fast path skips that work and
# fans the standardise+tokenise step out across CPU workers. Worker state is
# built once per process via the Pool initializer (fork-friendly on Linux).
# ---------------------------------------------------------------------------
_PROC: dict = {}


def _init_proc(validate, std_kwargs, max_token_len):
    from chemiker.data.loaders import SmilesFileLoader as _Loader
    from chemiker.tokenizers import get_tokenizer as _get_tok
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _PROC['loader'] = _Loader(
        'x', smiles_col=0, id_col=1, standardize=True, validate=validate,
        calculate_properties=False, standardizer_kwargs=std_kwargs,
    )
    _PROC['tok'] = _get_tok('smiles', canonical=True, isomeric=True)
    _PROC['mtl'] = max_token_len


def _proc_pairs(pairs):
    """Standardise + tokenise a shard of (smiles, mol_id) pairs -> ProcessedMolecule."""
    loader = _PROC['loader']
    tok = _PROC['tok']
    mtl = _PROC['mtl']
    out = []
    for smi, mid in pairs:
        if not smi:
            continue
        md = loader.process_molecule(smi, mid)
        if not (md and md.is_valid):
            continue
        try:
            enc = tok.encode(md.smiles, validate=False)
        except Exception:
            continue
        if not enc.is_valid:
            continue
        ids = enc.token_ids
        if not (0 < len(ids) <= mtl):
            continue
        out.append(ProcessedMolecule(
            smiles=md.smiles, smiles_tokens=enc.tokens,
            smiles_token_ids=ids, mol_id=md.mol_id,
        ))
    return out


def load_chunk_parallel(index, n, seed, max_token_len, validate, std_kwargs, n_workers):
    """Indexed uniform sample of n molecules, standardised+tokenised in parallel."""
    pairs = index.sample(n, seed=seed)          # raw (smiles, mol_id), single read
    if n_workers <= 1 or len(pairs) < 20000:
        _init_proc(validate, std_kwargs, max_token_len)
        return _proc_pairs(pairs)
    shard = (len(pairs) + n_workers - 1) // n_workers
    shards = [pairs[i:i + shard] for i in range(0, len(pairs), shard)]
    with Pool(n_workers, initializer=_init_proc,
              initargs=(validate, std_kwargs, max_token_len)) as pool:
        results = pool.map(_proc_pairs, shards)
    out = []
    for r in results:
        out.extend(r)
    return out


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
    p.add_argument('--num-workers', type=int, default=1,
                   help='CPU processes for per-round data prep (standardise+tokenise). '
                        '1 = single-threaded (legacy path).')
    p.add_argument('--seed', type=int, default=0,
                   help='Base RNG seed; round r samples with seed+r')
    p.add_argument('--val-seed', type=int, default=None,
                   help='Seed for the fixed validation set (defaults to --seed). '
                        'Set this equal across runs so val_loss stays comparable when '
                        'resuming with a different --seed for fresh training chunks.')
    p.add_argument('--sample-mode', default='random', choices=['random', 'indexed'],
                   help="How to sample each chunk: 'random' (byte-offset seek) or "
                        "'indexed' (prebuilt offset index; fast + uniform; best for huge "
                        "files resampled many times)")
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
                f'max_seq_length={max_length} | vocab={tokenizer.vocab_size}')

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
        return load_chunk(source, n, seed, args.max_token_len,
                          preprocessor, validate, std_kwargs, sample=args.sample_mode)

    # --- fixed validation set (sampled once) ---
    val_seed = args.val_seed if args.val_seed is not None else args.seed
    logger.info(f'Building fixed validation set ({args.val_size}, seed={val_seed}) ...')
    val_data = _load_chunk(train_source, args.val_size, val_seed)
    val_loader = DataLoader(
        MolecularDataset(val_data, repr_name, max_length=max_length),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
    )
    logger.info(f'Validation molecules: {len(val_data)} (representation={repr_name})')

    # --- trainer ---
    training_config = TrainingConfig(
        epochs=args.epochs_per_round, learning_rate=args.lr,
        batch_size=args.batch_size, gradient_clip=1.0, use_amp=False,
        warmup_steps=200, log_every_n_steps=200,
    )
    cb = RoundEpochLogger(log_every_n_steps=200)
    trainer = Trainer(config=training_config, callbacks=[cb])
    trainer.data_parallel = args.data_parallel
    if args.data_parallel:
        logger.info(f'Multi-GPU: DataParallel requested over '
                    f'{torch.cuda.device_count()} visible CUDA device(s); '
                    f'effective batch {args.batch_size} split across them')

    # Load the byte-offset index once and reuse it for every round's sample. For
    # SELFIES this is the FIXED pre-encoded subset's index; for SMILES it's --file.
    train_index = SmilesIndex.load_or_build(train_source, smiles_col=0, id_col=1)
    logger.info(f'Index: {len(train_index):,} molecules | source={train_source} | '
                f'data-prep workers={args.num_workers}')

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    best_val = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    per_round_val: list = []
    recent_train_smiles: list = []

    # --- unique-example accounting (Stage 1: distinct SAMPLED compounds by CID) ---
    seen_cids: set = set()
    total_presented = 0

    # --- Phase-2 provenance/budget knobs (all optional; default OFF) ---
    # ② sampled SeenSet (live record of every drawn compound's InChIKey).
    from chemiker.provenance import SeenSet
    sampled_seen = None
    sampled_seen_path = None
    if args.record_sampled:
        # Size the Bloom filter to the budget if one is set, else the corpus size.
        expected = args.max_compounds or len(train_index)
        sampled_seen = SeenSet(backend='bloom', key='inchikey', expected_n=expected)
        sampled_seen_path = Path(args.record_sampled)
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
        nonlocal total_presented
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
        else:
            train_data = load_chunk_parallel(
                train_index, args.chunk_size, seed_r, args.max_token_len,
                validate, std_kwargs, args.num_workers,
            )
        # Stage-1 unique accounting: distinct SAMPLED compounds by PubChem CID.
        round_cids = set()
        for p in train_data:
            try:
                round_cids.add(int(p.mol_id))
            except (TypeError, ValueError):
                continue
        new_unique = len(round_cids - seen_cids)
        seen_cids.update(round_cids)
        total_presented += len(train_data)
        # ② live-record drawn compounds (InChIKey) into the sampled SeenSet.
        if sampled_seen is not None:
            sampled_seen.add_many(p.smiles for p in train_data)
        logger.info(f'Round {round_idx}: {len(train_data):,} molecules loaded | '
                    f'UNIQUE round_distinct={len(round_cids):,} new={new_unique:,} '
                    f'cumulative={len(seen_cids):,} total_presented={total_presented:,}')

        train_loader = DataLoader(
            MolecularDataset(train_data, repr_name, max_length=max_length),
            batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
        )
        h = trainer.train(
            model, train_loader, val_loader,
            epochs=args.epochs_per_round, device=device,
            reset_optimizer=(round_idx == 1),
        )
        history['train_loss'].extend(h['train_loss'])
        history['val_loss'].extend(h['val_loss'])
        rv = h['val_loss'][-1] if h['val_loss'] else float('inf')
        per_round_val.append(rv)
        return rv, [p.smiles for p in train_data]

    round_idx = 0
    if args.patience is not None:
        # --- early stopping with a k=patience lookback on val_loss ---
        logger.info(f'Early stopping: patience={args.patience} (lookback rounds), '
                    f'min_delta={args.min_delta}, max_rounds={args.max_rounds}')
        no_improve = 0
        while round_idx < args.max_rounds:
            round_idx += 1
            round_val, recent_train_smiles = do_round(round_idx)
            improved = round_val < best_val - args.min_delta
            if round_val < best_val:
                best_val = round_val
                model.save(str(out.with_suffix('.best.pt')))
            model.save(str(out))
            tokenizer.vocabulary.save(out.with_suffix('.vocab.json'))
            no_improve = 0 if improved else no_improve + 1
            if sampled_seen is not None:
                sampled_seen.save(sampled_seen_path)
            logger.info(f'ROUND {round_idx} DONE | val_loss={round_val:.4f} | '
                        f'best={best_val:.4f} | no_improve={no_improve}/{args.patience} | '
                        f'global_step={trainer.global_step} | checkpoint={out}')
            stop_reason = budget_reached()
            if stop_reason:
                logger.info(f'Budget stop ({stop_reason}) — stopped after {round_idx} rounds.')
                break
            if no_improve >= args.patience:
                logger.info(f'Early stop: no val_loss improvement (> {args.min_delta}) in '
                            f'{args.patience} consecutive rounds (stopped after {round_idx}).')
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
                round_idx += 1
                round_val, recent_train_smiles = do_round(round_idx, f', block {block}')
                model.save(str(out))
                tokenizer.vocabulary.save(out.with_suffix('.vocab.json'))
                if round_val < best_val:
                    best_val = round_val
                    model.save(str(out.with_suffix('.best.pt')))
                if sampled_seen is not None:
                    sampled_seen.save(sampled_seen_path)
                logger.info(f'ROUND {round_idx} DONE | val_loss={round_val:.4f} | '
                            f'best={best_val:.4f} | global_step={trainer.global_step} | '
                            f'checkpoint={out}')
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

    if sampled_seen is not None:
        sampled_seen.save(sampled_seen_path)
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
