#!/usr/bin/env python3
"""
Load a saved chemiker checkpoint and generate molecules — demonstrates reuse of
a trained model.

Example:
    python scripts/generate.py \
        --checkpoint checkpoints/pubchem_streaming.pt \
        --num-samples 50 --temperature 0.9 --top-k 30
"""

import argparse
from pathlib import Path

import torch

from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary
from chemiker.models.transformer import TransformerGenerator
from chemiker.config import GenerationConfig
from chemiker.evaluation.metrics import validity_score, uniqueness_score


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Path to a saved .pt model')
    p.add_argument('--vocab', default=None,
                   help='Optional vocab .json (defaults to <checkpoint>.vocab.json '
                        'or the built-in SMILES vocab)')
    p.add_argument('--num-samples', type=int, default=50)
    p.add_argument('--temperature', type=float, default=0.9)
    p.add_argument('--top-k', type=int, default=30)
    p.add_argument('--top-p', type=float, default=0.9)
    p.add_argument('--max-length', type=int, default=None)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--out', default=None, help='Optional file to write samples to')
    return p.parse_args()


def main():
    args = parse_args()

    # Tokenizer (load saved vocab if available, else rebuild the default).
    tokenizer = get_tokenizer('smiles', canonical=True, isomeric=True)
    vocab_path = args.vocab or str(Path(args.checkpoint).with_suffix('.vocab.json'))
    if Path(vocab_path).exists():
        tokenizer.vocabulary = Vocabulary.load(vocab_path)
        print(f'Loaded vocab from {vocab_path}')

    model = TransformerGenerator.load(args.checkpoint, tokenizer)
    model = model.to(torch.device(args.device))
    print(f'Loaded model: {model.num_parameters:,} params, '
          f'max_seq_length={model.config.max_seq_length}')

    max_length = args.max_length or model.config.max_seq_length
    gen = model.generate(
        num_samples=args.num_samples,
        generation_config=GenerationConfig(
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            max_length=max_length, num_samples=args.num_samples,
        ),
    )

    valid = [s for s, v in zip(gen.sequences, gen.is_valid) if v]
    print(f'\nGenerated {len(gen.sequences)} molecules, {len(valid)} valid '
          f'(validity={validity_score(gen.sequences):.3f}, '
          f'uniqueness={uniqueness_score(gen.sequences):.3f})\n')
    for s in valid:
        print(f'  {s}')

    if args.out:
        Path(args.out).write_text('\n'.join(gen.sequences))
        print(f'\nWrote samples -> {args.out}')


if __name__ == '__main__':
    main()
