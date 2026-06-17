#!/usr/bin/env python3
"""
Generate many molecules from a model, score them with the FULL multi-objective
reward, and keep only the top-N — i.e. mass-generate then harvest the best.

Generation is chunked so very large --max-generate values don't blow up memory.
Scoring uses the same RewardFunction as RL (rdkit / jaqpot / rag objectives), so
"best" means the same overall reward the model was trained against.

Example (bee-safe agrochemicals, harvest top 500 of 100k):
    python scripts/generate_topk.py \
        --checkpoint checkpoints/rl_bee_safe_v2.pt \
        --objectives config/objectives_apistox.yaml \
        --reference data/RAG/apistox/bee_safe.smi \
        --max-generate 100000 --keep-generate 500 --device mps \
        --out checkpoints/bee_safe_top500.smi
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit import RDLogger

from chemiker.config import load_rl_config, load_config, JaqpotConfig, GenerationConfig
from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary
from chemiker.models.transformer import TransformerGenerator
from chemiker.rl.builders import (build_reward_function, add_fingerprint_args,
                                  apply_fingerprint_overrides, describe_fingerprint)

RDLogger.DisableLog('rdApp.*')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--objectives', required=True, help='Reward objectives YAML (same as RL)')
    p.add_argument('--reference', default=None, help='Reference .smi for source=rag objectives')
    p.add_argument('--scaffolds', default=None,
                   help='File of scaffold SMILES (one per line) for a source=scaffold objective')
    add_fingerprint_args(p)
    p.add_argument('--config', default='config/default_config.yaml', help='jaqpot credential block')
    p.add_argument('--jaqpot-mode', default='offline', choices=['offline', 'online'])
    p.add_argument('--vocab', default=None)
    p.add_argument('--max-generate', type=int, default=100000, help='Total molecules to sample')
    p.add_argument('--keep-generate', type=int, default=500, help='How many top-reward to keep')
    p.add_argument('--batch', type=int, default=2000, help='Generation chunk size')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--top-k', type=int, default=30)
    p.add_argument('--top-p', type=float, default=1.0)
    p.add_argument('--no-unique', action='store_true', help='Keep duplicate canonical SMILES')
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--out', default='checkpoints/topk.smi')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    tok = get_tokenizer('smiles', canonical=True, isomeric=True)
    vpath = args.vocab or str(Path(args.checkpoint).with_suffix('.vocab.json'))
    if Path(vpath).exists():
        tok.vocabulary = Vocabulary.load(vpath)
    model = TransformerGenerator.load(args.checkpoint, tok).to(device)

    rl_cfg = load_rl_config(args.objectives)
    apply_fingerprint_overrides(rl_cfg, args)
    if any(o.source == 'rag' for o in rl_cfg.objectives):
        print(f'RAG fingerprint: {describe_fingerprint(rl_cfg.rag_fingerprint)}, '
              f'metric={rl_cfg.rag_fingerprint.metric}')
    jaqpot_cfg = load_config(args.config).jaqpot if Path(args.config).exists() else JaqpotConfig()
    reward_fn = build_reward_function(rl_cfg, jaqpot_cfg=jaqpot_cfg,
                                      reference_path=args.reference, jaqpot_mode=args.jaqpot_mode,
                                      scaffolds_path=args.scaffolds)

    print(f'Generating up to {args.max_generate:,} (chunk {args.batch}), keeping top '
          f'{args.keep_generate} by overall reward ...')

    best_smi, best_rew = [], []          # current top-K (unsorted-ish, trimmed periodically)
    seen = set()
    produced = valid_n = 0
    while produced < args.max_generate:
        n = min(args.batch, args.max_generate - produced)
        gen = model.generate(num_samples=n, generation_config=GenerationConfig(
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            max_length=model.config.max_seq_length, num_samples=n))
        produced += n

        smis, keep = [], []
        for s, ok in zip(gen.sequences, gen.is_valid):
            if not ok:
                continue
            valid_n += 1
            if not args.no_unique:
                can = Chem.MolToSmiles(Chem.MolFromSmiles(s))
                if can in seen:
                    continue
                seen.add(can)
                s = can
            smis.append(s)
        if not smis:
            continue
        rewards = reward_fn.score_batch(smis)
        best_smi.extend(smis)
        best_rew.extend(rewards.tolist())
        # trim to top-K periodically
        if len(best_smi) > args.keep_generate * 4:
            order = np.argsort(best_rew)[::-1][:args.keep_generate]
            best_smi = [best_smi[i] for i in order]
            best_rew = [best_rew[i] for i in order]
        print(f'  generated {produced:,} | valid {valid_n:,} | unique kept {len(seen):,}', end='\r')

    order = np.argsort(best_rew)[::-1][:args.keep_generate]
    top_smi = [best_smi[i] for i in order]
    top_rew = [best_rew[i] for i in order]

    print(f'\n\nGenerated {produced:,}, valid {valid_n:,}, unique {len(seen):,}.')
    if top_rew:
        print(f'Top-{len(top_smi)} reward: max={top_rew[0]:.3f} '
              f'min={top_rew[-1]:.3f} mean={np.mean(top_rew):.3f}')
        print('\nBest molecules (reward  SMILES):')
        for s, r in zip(top_smi[:15], top_rew[:15]):
            print(f'  {r:.3f}  {s}')

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(f'{s}\t{r:.4f}' for s, r in zip(top_smi, top_rew)))
    print(f'\nWrote top {len(top_smi)} -> {out}')


if __name__ == '__main__':
    main()
