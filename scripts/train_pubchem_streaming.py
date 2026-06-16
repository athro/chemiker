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
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from loguru import logger

from chemiker.data.loaders import SmilesFileLoader
from chemiker.data.preprocessing import MolecularDataPreprocessor
from chemiker.data.dataset import MolecularDataset, collate_fn
from chemiker.tokenizers import get_tokenizer
from chemiker.config import ModelConfig, GenerationConfig, TrainingConfig
from chemiker.models import get_model
from chemiker.models.transformer import TransformerGenerator
from chemiker.training.callbacks import LoggingCallback
from chemiker.training.trainer import Trainer
from chemiker.evaluation.metrics import evaluate_generation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file', required=True, help='Path to a large .smi file')
    p.add_argument('--chunk-size', type=int, default=50000,
                   help='Molecules sampled per round (resampled each round)')
    p.add_argument('--epochs-per-round', type=int, default=5)
    p.add_argument('--rounds', type=int, default=8,
                   help='Rounds per block (a new block runs if not yet converged)')
    p.add_argument('--epsilon', type=float, default=1e-3,
                   help='Convergence threshold: stop when best val_loss improves '
                        'by <= epsilon over a whole block')
    p.add_argument('--max-rounds', type=int, default=32,
                   help='Hard cap on total rounds across all blocks')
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
    # model
    p.add_argument('--hidden-dim', type=int, default=256)
    p.add_argument('--num-layers', type=int, default=4)
    p.add_argument('--num-heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    # training
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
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
    if args.resume and Path(args.resume).exists():
        logger.info(f'Resuming from {args.resume}')
        model = TransformerGenerator.load(args.resume, tokenizer)
        max_length = model.config.max_seq_length
    else:
        model_config = ModelConfig(
            model_type='transformer', hidden_dim=args.hidden_dim,
            num_layers=args.num_layers, num_heads=args.num_heads,
            dropout=args.dropout, max_seq_length=max_length,
        )
        model = get_model('transformer', model_config, tokenizer)
    logger.info(f'Parameters: {model.num_parameters:,} | max_seq_length={max_length}')

    # --- fixed validation set (sampled once) ---
    val_seed = args.val_seed if args.val_seed is not None else args.seed
    logger.info(f'Building fixed validation set ({args.val_size}, seed={val_seed}) ...')
    val_data = load_chunk(args.file, args.val_size, val_seed, args.max_token_len,
                          preprocessor, validate, std_kwargs, sample=args.sample_mode)
    val_loader = DataLoader(
        MolecularDataset(val_data, 'smiles', max_length=max_length),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
    )
    logger.info(f'Validation molecules: {len(val_data)}')

    # --- trainer ---
    training_config = TrainingConfig(
        epochs=args.epochs_per_round, learning_rate=args.lr,
        batch_size=args.batch_size, gradient_clip=1.0, use_amp=False,
        warmup_steps=200, log_every_n_steps=200,
    )
    cb = RoundEpochLogger(log_every_n_steps=200)
    trainer = Trainer(config=training_config, callbacks=[cb])

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    best_val = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    per_round_val: list = []
    recent_train_smiles: list = []

    # --- block / round loop with convergence-based continuation ---
    round_idx = 0
    block = 0
    while True:
        block += 1
        block_start_best = best_val
        logger.info(f'########## BLOCK {block}: rounds '
                    f'{round_idx + 1}..{round_idx + args.rounds} ##########')

        for _ in range(args.rounds):
            round_idx += 1
            cb.round_idx = round_idx
            seed_r = args.seed + round_idx
            logger.info(f'===== ROUND {round_idx}/{args.max_rounds} '
                        f'(block {block}, seed={seed_r}) =====')

            train_data = load_chunk(args.file, args.chunk_size, seed_r,
                                    args.max_token_len, preprocessor, validate, std_kwargs,
                                    sample=args.sample_mode)
            logger.info(f'Round {round_idx}: {len(train_data)} train molecules loaded')
            recent_train_smiles = [p.smiles for p in train_data]

            train_loader = DataLoader(
                MolecularDataset(train_data, 'smiles', max_length=max_length),
                batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
            )

            h = trainer.train(
                model, train_loader, val_loader,
                epochs=args.epochs_per_round, device=device,
                reset_optimizer=(round_idx == 1),
            )
            history['train_loss'].extend(h['train_loss'])
            history['val_loss'].extend(h['val_loss'])
            round_val = h['val_loss'][-1] if h['val_loss'] else float('inf')
            per_round_val.append(round_val)

            model.save(str(out))
            tokenizer.vocabulary.save(out.with_suffix('.vocab.json'))
            if round_val < best_val:
                best_val = round_val
                model.save(str(out.with_suffix('.best.pt')))
            logger.info(f'ROUND {round_idx} DONE | val_loss={round_val:.4f} | '
                        f'best={best_val:.4f} | global_step={trainer.global_step} | '
                        f'checkpoint={out}')

        block_improvement = block_start_best - best_val
        logger.info(f'BLOCK {block} done | best val_loss improved by '
                    f'{block_improvement:.5f} (epsilon={args.epsilon}) | '
                    f'per-round val_loss so far: '
                    f'{[round(v, 4) for v in per_round_val]}')

        if round_idx >= args.max_rounds:
            logger.info(f'Reached max_rounds={args.max_rounds} — stopping.')
            break
        if block_improvement <= args.epsilon:
            logger.info(f'Levelled off (improvement {block_improvement:.5f} '
                        f'<= epsilon {args.epsilon}) — stopping after {round_idx} rounds.')
            break
        logger.info(f'Not levelled off — continuing with another block of {args.rounds} rounds.')

    logger.info(f'Training finished after {round_idx} rounds. '
                f'best val_loss={best_val:.4f}')
    logger.info(f'per-round val_loss: {[round(v, 4) for v in per_round_val]}')

    # --- generate + evaluate ---
    logger.info(f'Generating {args.num_samples} molecules ...')
    gen = model.generate(
        num_samples=args.num_samples,
        generation_config=GenerationConfig(
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            max_length=max_length, num_samples=args.num_samples,
        ),
    )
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
    logger.info(f'Reusable checkpoint: {out} (+ .best.pt, .vocab.json)')
    logger.info('Load later: scripts/generate.py --checkpoint ' + str(out))


if __name__ == '__main__':
    main()
