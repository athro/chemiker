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
from pathlib import Path

import torch

from chemiker.config import load_rl_config, load_config, JaqpotConfig
from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary
from chemiker.models.transformer import TransformerGenerator
from chemiker.oracles.base import RDKitOracle
from chemiker.oracles.jaqpot_oracle import JaqpotOracle
from chemiker.oracles import jaqpot as jaqpot_creds
from chemiker.rl.reward import RewardFunction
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
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    p.add_argument('--eval-samples', type=int, default=300)
    p.add_argument('--output', default='checkpoints/rl_finetuned.pt')
    # optional overrides of the YAML optimization block
    p.add_argument('--steps', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--sigma', type=float, default=None)
    p.add_argument('--lr', type=float, default=None)
    return p.parse_args()


def build_oracles(rl_cfg, jaqpot_cfg: JaqpotConfig, jaqpot_mode: str = 'offline'):
    """RDKit always; build a JaqpotOracle iff objectives need it.

    Returns (oracles_dict, jaqpot_oracle_or_None).
    """
    oracles = {'rdkit': RDKitOracle()}
    sources = {o.source for o in rl_cfg.objectives}
    extra = sources - {'rdkit', 'rag'}     # 'rag' handled via the reference store
    jaqpot = None
    if extra:
        if extra - {'jaqpot'}:
            raise NotImplementedError(f'Unsupported objective source(s): {extra - {"jaqpot"}}')
        # Force-enable for credential resolution (the user explicitly asked for jaqpot objectives).
        cfg = jaqpot_cfg.model_copy(update={'enabled': True})
        if not jaqpot_creds.jaqpotpy_installed():
            raise RuntimeError('jaqpot objectives need jaqpotpy: pip install chemiker[jaqpot]')
        jaqpot_creds.require_credentials(cfg)   # raises clearly if missing
        jaqpot = JaqpotOracle(cfg, mode=jaqpot_mode)
    return oracles, jaqpot


def build_reference_store(rl_cfg, reference_path, limit):
    """Build a MoleculeStore from a reference .smi for source=rag objectives."""
    needs_rag = any(o.source == 'rag' for o in rl_cfg.objectives)
    if not needs_rag:
        return None
    if not reference_path:
        raise ValueError('rag objective present but --reference not given')
    from chemiker.data.loaders import get_loader_for_file
    from chemiker.embeddings import get_embedder
    from chemiker.rag import MoleculeStore
    loader = get_loader_for_file(reference_path, limit=limit, sample='head',
                                 standardize=False, validate=False, calculate_properties=False)
    mols = list(loader.load())
    store = MoleculeStore(get_embedder('morgan'), metric='tanimoto')
    store.add_molecules(mols)
    print(f'  RAG reference store: {len(store)} molecules from {reference_path}')
    return store


def main():
    args = parse_args()
    device = torch.device(args.device)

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

    print(f'  Constraints: {[c.property for c in rl_cfg.constraints]}')
    print(f'  Objectives : ' + ', '.join(
        f'{o.name}({o.goal})x{o.weight}' for o in rl_cfg.objectives))

    jaqpot_cfg = load_config(args.config).jaqpot if Path(args.config).exists() else JaqpotConfig()
    oracles, jaqpot = build_oracles(rl_cfg, jaqpot_cfg, args.jaqpot_mode)
    if jaqpot is not None:
        models = sorted({o.model_id for o in rl_cfg.objectives if o.source == 'jaqpot'})
        print(f'  Jaqpot oracle: ENABLED (models: {models})')

    # Stage-3 RAG: build a reference similarity store if any objective needs it.
    rag_store = build_reference_store(rl_cfg, args.reference, args.reference_limit)

    reward_fn = RewardFunction(rl_cfg, oracles=oracles, jaqpot=jaqpot, rag_store=rag_store)
    trainer = MolecularRLTrainer(agent, prior, reward_fn, rl_cfg.optimization, device)

    # before
    print('\n--- Before fine-tuning ---')
    before = trainer.evaluate(args.eval_samples)
    for k, v in before.items():
        print(f'    {k:18s}: {v:.3f}')

    # train
    print(f'\n--- Fine-tuning ({rl_cfg.optimization.steps} steps) ---')
    trainer.train()

    # after
    print('\n--- After fine-tuning ---')
    after = trainer.evaluate(args.eval_samples)
    for k, v in after.items():
        delta = v - before.get(k, 0.0)
        print(f'    {k:18s}: {v:.3f}  ({delta:+.3f})')

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(out))
    tok.vocabulary.save(out.with_suffix('.vocab.json'))
    print(f'\n  Saved fine-tuned model -> {out}')

    # show some samples
    gen = trainer.agent.generate(num_samples=15, generation_config=trainer._gen_config())
    print('\n  Sample molecules:')
    for s, ok in zip(gen.sequences, gen.is_valid):
        if ok:
            print(f'    {s}')
    print('=' * 64)


if __name__ == '__main__':
    main()
