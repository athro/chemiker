#!/usr/bin/env python3
"""
Stage-3 RAG, Option 2 (BASELINE): generation-time filtering — NO training.

Generate from a model (e.g. the Stage-2 checkpoint), score every molecule by its
similarity to a reference set, and keep the top ones. This is the control to
compare against the Option-1 RL homing run (rl_rag_*): same base model, but the
reference influence is applied purely at generation time.

Example:
    python scripts/generate_rag_filter.py \
        --checkpoint checkpoints/rl_nontoxic.pt \
        --reference my_reference.smi \
        --num-samples 2000 --top 100 --device mps \
        --out checkpoints/rag_filtered.smi
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary
from chemiker.models.transformer import TransformerGenerator
from chemiker.config import GenerationConfig
from chemiker.data.loaders import get_loader_for_file
from chemiker.embeddings import get_embedder
from chemiker.rag import MoleculeStore
from chemiker.evaluation.metrics import validity_score, uniqueness_score


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--reference', required=True, help='Reference .smi/.csv to score against')
    p.add_argument('--reference-limit', type=int, default=20000)
    p.add_argument('--num-samples', type=int, default=2000, help='How many to generate')
    p.add_argument('--top', type=int, default=100, help='How many to keep (highest similarity)')
    p.add_argument('--rag-k', type=int, default=10)
    p.add_argument('--rag-agg', default='mean', choices=['mean', 'max'])
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--top-k', type=int, default=30)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--out', default=None)
    return p.parse_args()


def main():
    args = parse_args()

    tok = get_tokenizer('smiles', canonical=True, isomeric=True)
    vpath = Path(args.checkpoint).with_suffix('.vocab.json')
    if vpath.exists():
        tok.vocabulary = Vocabulary.load(str(vpath))
    model = TransformerGenerator.load(args.checkpoint, tok).to(torch.device(args.device))

    # reference similarity store
    loader = get_loader_for_file(args.reference, limit=args.reference_limit, sample='head',
                                 standardize=False, validate=False, calculate_properties=False)
    store = MoleculeStore(get_embedder('morgan'), metric='tanimoto')
    store.add_molecules(list(loader.load()))
    print(f'Reference store: {len(store)} molecules')

    # generate
    gen = model.generate(num_samples=args.num_samples, generation_config=GenerationConfig(
        temperature=args.temperature, top_k=args.top_k,
        max_length=model.config.max_seq_length, num_samples=args.num_samples))
    valid = [s for s, v in zip(gen.sequences, gen.is_valid) if v]
    print(f'Generated {len(gen.sequences)}, valid {len(valid)} '
          f'(validity={validity_score(gen.sequences):.3f}, uniq={uniqueness_score(gen.sequences):.3f})')

    # score by reference similarity and rank
    sims = store.batch_topk_similarity(valid, k=args.rag_k, agg=args.rag_agg)
    order = np.argsort(sims)[::-1]
    kept = [(valid[i], sims[i]) for i in order[:args.top]]
    mean_all = float(np.mean(sims)) if sims else 0.0
    mean_top = float(np.mean([s for _, s in kept])) if kept else 0.0
    print(f'Reference similarity: mean(all valid)={mean_all:.3f}  mean(top {len(kept)})={mean_top:.3f}')
    print('\nTop molecules by reference similarity:')
    for smi, s in kept[:15]:
        print(f'  {s:.3f}  {smi}')

    if args.out:
        Path(args.out).write_text('\n'.join(f'{smi}\t{s:.4f}' for smi, s in kept))
        print(f'\nWrote {len(kept)} -> {args.out}')


if __name__ == '__main__':
    main()
