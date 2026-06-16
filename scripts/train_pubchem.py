#!/usr/bin/env python3
"""
Train a TransformerGenerator on molecules from a (PubChem) SDF dump, then
generate and evaluate novel molecules.

Pipeline:
    SDF.gz -> load/standardise -> preprocess/tokenise -> split ->
    train transformer -> generate -> evaluate (validity/uniqueness/novelty/diversity)

Example:
    python scripts/train_pubchem.py \
        --file data/downloads/chembl/Compound_000000001_000500000.sdf.gz \
        --limit 5000 --epochs 5 --output checkpoints/pubchem_transformer.pt
"""

import argparse
from pathlib import Path

import torch

from chemiker.data.loaders import SDFDataLoader, SmilesFileLoader
from chemiker.data.preprocessing import MolecularDataPreprocessor
from chemiker.data.dataset import create_dataloaders
from chemiker.data.splitting import DataSplitter
from chemiker.tokenizers import get_tokenizer
from chemiker.config import ModelConfig, GenerationConfig, TrainingConfig
from chemiker.models import get_model
from chemiker.training.trainer import Trainer
from chemiker.training.callbacks import LoggingCallback
from chemiker.evaluation.metrics import evaluate_generation


PUBCHEM_TAGS = dict(
    id_property='PUBCHEM_COMPOUND_CID',
    name_property='PUBCHEM_IUPAC_NAME',
    smiles_property='PUBCHEM_SMILES',
)


def build_loader(args):
    """Pick an SDF or SMILES loader based on the file extension."""
    name = args.file.lower()
    common = dict(limit=args.limit, standardize=True, validate=True,
                  calculate_properties=False,
                  # Skip slow tautomer canonicalization for bulk loading.
                  standardizer_kwargs={'canonicalize_tautomer': False})
    if name.endswith(('.smi', '.smiles', '.txt')):
        return SmilesFileLoader(
            args.file, smiles_col=0, id_col=1,
            sample=args.sample, seed=args.seed, **common,
        )
    return SDFDataLoader(args.file, **common, **PUBCHEM_TAGS)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file', required=True, help='Path to .sdf/.sdf.gz or .smi')
    p.add_argument('--limit', type=int, default=5000, help='Molecules to load')
    p.add_argument('--sample', default='head', choices=['head', 'random'],
                   help='.smi sampling: head (first N) or random (spread across file)')
    p.add_argument('--seed', type=int, default=42, help='Seed for random sampling')
    p.add_argument('--max-token-len', type=int, default=100,
                   help='Drop molecules whose SMILES exceeds this many tokens')
    p.add_argument('--augment', action='store_true',
                   help='Augment with randomised SMILES')
    p.add_argument('--num-augmentations', type=int, default=2)
    # model
    p.add_argument('--hidden-dim', type=int, default=256)
    p.add_argument('--num-layers', type=int, default=4)
    p.add_argument('--num-heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    # training
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    # generation / eval
    p.add_argument('--num-samples', type=int, default=100)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--top-k', type=int, default=0)
    p.add_argument('--top-p', type=float, default=0.9)
    p.add_argument('--output', default='checkpoints/pubchem_transformer.pt')
    p.add_argument('--samples-out', default='checkpoints/generated_samples.txt')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    print('=' * 64)
    print('  Chemiker — train transformer on SDF data')
    print('=' * 64)
    print(f'  Source: {args.file} | limit={args.limit} | device={device}')

    # --- 1. Load ---
    print('\n--- 1. Load & standardise ---')
    loader = build_loader(args)
    molecules = list(loader.load())
    print(f'  Loaded {len(molecules)} valid molecules')
    if len(molecules) < 20:
        print('  Too few molecules to train; aborting.')
        return

    # --- 2. Preprocess / tokenise ---
    print('\n--- 2. Preprocess & tokenise ---')
    preprocessor = MolecularDataPreprocessor(
        use_selfies=False,
        augment_smiles=args.augment,
        num_augmentations=args.num_augmentations,
    )
    processed = preprocessor.preprocess_batch(
        molecules, include_augmentations=args.augment, show_progress=True
    )
    # Bound sequence length (memory + causal-mask size)
    before = len(processed)
    processed = [p for p in processed if 0 < len(p.smiles_token_ids) <= args.max_token_len]
    print(f'  {before} -> {len(processed)} representations after length filter '
          f'(<= {args.max_token_len} tokens)')

    max_length = max(len(p.smiles_token_ids) for p in processed) + 2  # +START/+END
    print(f'  max sequence length: {max_length}')

    # --- 3. Split ---
    print('\n--- 3. Split ---')
    train_data, val_data, test_data = DataSplitter.random_split(
        processed, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1
    )
    train_loader, val_loader, _ = create_dataloaders(
        train_data, val_data, test_data,
        batch_size=args.batch_size, representation='smiles',
        max_length=max_length, use_dynamic_padding=True,
    )

    # --- 4. Model ---
    print('\n--- 4. Build model ---')
    tokenizer = get_tokenizer('smiles', canonical=True, isomeric=True)
    model_config = ModelConfig(
        model_type='transformer',
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        num_heads=args.num_heads, dropout=args.dropout,
        max_seq_length=max_length,
    )
    model = get_model('transformer', model_config, tokenizer)
    print(f'  Parameters: {model.num_parameters:,}')

    # --- 5. Train ---
    print(f'\n--- 5. Train ({args.epochs} epochs) ---')
    training_config = TrainingConfig(
        epochs=args.epochs, learning_rate=args.lr,
        batch_size=args.batch_size, gradient_clip=1.0,
        use_amp=False, warmup_steps=min(100, len(train_loader)),
        log_every_n_steps=max(1, len(train_loader) // 4),
    )
    trainer = Trainer(
        config=training_config,
        callbacks=[LoggingCallback(log_every_n_steps=training_config.log_every_n_steps)],
    )
    history = trainer.train(model, train_loader, val_loader, device=device)
    print(f'  Train loss: {[f"{l:.3f}" for l in history["train_loss"]]}')
    if history['val_loss']:
        print(f'  Val   loss: {[f"{l:.3f}" for l in history["val_loss"]]}')

    # Save checkpoint + vocab
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    tokenizer.vocabulary.save(out.with_suffix('.vocab.json'))
    print(f'  Saved model -> {out}')

    # --- 6. Generate ---
    print(f'\n--- 6. Generate {args.num_samples} molecules ---')
    gen_config = GenerationConfig(
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        max_length=max_length, num_samples=args.num_samples,
    )
    gen = model.generate(num_samples=args.num_samples, generation_config=gen_config)
    valid_smiles = [s for s, v in zip(gen.sequences, gen.is_valid) if v]
    print(f'  {len(valid_smiles)}/{len(gen.sequences)} valid')
    for s in valid_smiles[:15]:
        print(f'    {s}')

    samples_path = Path(args.samples_out)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path.write_text('\n'.join(gen.sequences))
    print(f'  Wrote all samples -> {samples_path}')

    # --- 7. Evaluate ---
    print('\n--- 7. Evaluate ---')
    train_smiles = [p.smiles for p in train_data]
    metrics = evaluate_generation(gen.sequences, reference=train_smiles)
    print(f'  Validity:   {metrics["validity"]:.3f}')
    print(f'  Uniqueness: {metrics["uniqueness"]:.3f}')
    print(f'  Novelty:    {metrics.get("novelty", float("nan")):.3f}')
    print(f'  Diversity:  {metrics["diversity"]:.3f}')
    if metrics['mw']['count']:
        print(f'  MW (valid): mean={metrics["mw"]["mean"]:.1f} '
              f'[{metrics["mw"]["min"]:.0f}-{metrics["mw"]["max"]:.0f}]')

    print('\n' + '=' * 64)
    print('  Training run complete!')
    print('=' * 64)


if __name__ == '__main__':
    main()
