#!/usr/bin/env python3
"""
Print the parameter count of a chemiker generator — for param-matching the
diffusion-vs-AR arms to +/-3% TOTAL trainable params (Gate-1 correction #6:
diffusion has an untied head + timestep MLP, AR ties its head, so equal d_model
does NOT mean equal params — match the counts, not the width).

Two modes:

  * BUILD a fresh model from a spec and print its counts (before training):
        python scripts/model_param_count.py \
            --model diffusion --tokenizer selfies \
            --selfies-corpus data/subsets/pubchem_selfies_500k.smi \
            --hidden-dim 256 --num-layers 6 --num-heads 8

  * INSPECT an existing checkpoint:
        python scripts/model_param_count.py --checkpoint checkpoints/arm.pt \
            --tokenizer selfies --selfies-corpus data/subsets/pubchem_selfies_500k.smi

Reports total + trainable parameters (via BaseGenerator.num_parameters /
num_trainable_parameters) and a per-submodule breakdown.
"""

import argparse
import json

from loguru import logger

from chemiker.config import ModelConfig
from chemiker.tokenizers import get_tokenizer
from chemiker.models import get_model, load_generator


def _build_tokenizer(tokenizer_name, selfies_corpus):
    if tokenizer_name == 'selfies':
        tok = get_tokenizer('selfies')
        if selfies_corpus:
            from chemiker.data.selfies_subset import load_frozen_vocab
            tok.vocabulary = load_frozen_vocab(selfies_corpus)
        return tok
    return get_tokenizer('smiles', canonical=True, isomeric=True)


def submodule_breakdown(model) -> dict:
    """Top-level submodule -> parameter count."""
    out = {}
    for name, module in model.named_children():
        out[name] = sum(p.numel() for p in module.parameters())
    return out


def count_params(model, tokenizer_name='smiles', selfies_corpus=None,
                 model_name='transformer', hidden_dim=256, num_layers=4,
                 num_heads=8, dropout=0.1, max_seq_length=128,
                 num_diffusion_steps=1000, checkpoint=None) -> dict:
    """Build (or load) a model and return its parameter-count summary dict."""
    tok = _build_tokenizer(tokenizer_name, selfies_corpus)
    if checkpoint:
        model = load_generator(checkpoint, tok)
        model_name = getattr(model.config, 'model_type', model_name)
    else:
        cfg = ModelConfig(
            model_type=model_name, hidden_dim=hidden_dim, num_layers=num_layers,
            num_heads=num_heads, dropout=dropout, max_seq_length=max_seq_length,
            num_diffusion_steps=num_diffusion_steps,
        )
        model = get_model(model_name, cfg, tok)

    summary = {
        'model': model_name,
        'tokenizer': tokenizer_name,
        'vocab_size': tok.vocab_size,
        'total_parameters': model.num_parameters,
        'trainable_parameters': model.num_trainable_parameters,
        'submodules': submodule_breakdown(model),
    }
    return summary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default=None,
                   help='Inspect an existing checkpoint instead of building fresh.')
    p.add_argument('--model', default='transformer',
                   choices=['transformer', 'diffusion'])
    p.add_argument('--tokenizer', default='smiles', choices=['smiles', 'selfies'])
    p.add_argument('--selfies-corpus', default=None,
                   help='Frozen-vocab SELFIES corpus (sets the real vocab size).')
    p.add_argument('--hidden-dim', type=int, default=256)
    p.add_argument('--num-layers', type=int, default=4)
    p.add_argument('--num-heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--max-seq-length', type=int, default=128)
    p.add_argument('--num-diffusion-steps', type=int, default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    summary = count_params(
        None, tokenizer_name=args.tokenizer, selfies_corpus=args.selfies_corpus,
        model_name=args.model, hidden_dim=args.hidden_dim,
        num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
        max_seq_length=args.max_seq_length,
        num_diffusion_steps=args.num_diffusion_steps, checkpoint=args.checkpoint,
    )
    logger.info(f'{summary["model"]} | total={summary["total_parameters"]:,} '
                f'trainable={summary["trainable_parameters"]:,} '
                f'vocab={summary["vocab_size"]}')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
