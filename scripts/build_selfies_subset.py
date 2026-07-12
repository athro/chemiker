#!/usr/bin/env python3
"""
Build a FIXED, pre-encoded SELFIES subset + a FROZEN vocabulary for the
diffusion-vs-AR Stage-1 head-to-head.

Why this exists (Gate-1 correction #3 — SELFIES vocab desync):
    The SELFIES tokenizer ``add_token``s new tokens lazily *during* encode. In a
    streaming trainer whose mp-pool workers each own a private tokenizer, this
    yields INCONSISTENT token ids across shards -> corrupt training. This script
    removes the desync at the source: it SELFIES-encodes a chosen subset ONCE,
    builds a single FROZEN vocabulary over the WHOLE subset (no lazy growth), and
    writes a fixed corpus file + the frozen ``.vocab.json`` + a byte-offset index
    (via :class:`SmilesIndex`). That fixed subset+vocab is then consumed
    byte-identically by BOTH arms.

Determinism:
    Molecule selection is a seeded uniform sample over the source index
    (``SmilesIndex.sample``); given the same source file + ``--n`` + ``--seed``
    you get the SAME molecules in the SAME order, hence the SAME frozen vocab.

Outputs (next to ``--output``, a ``.smi`` path):
    <output>                the fixed corpus, TAB-delimited ``SELFIES\\tID`` lines
                            (col 0 = the SELFIES string, col 1 = source id)
    <output>.vocab.json     the FROZEN Vocabulary (specials + every SELFIES token
                            seen in the subset), ID order stable
    <output>.idx.npy/.json  the byte-offset index (reuse SmilesIndex) for O(1)
                            uniform random access during training

Example:
    python scripts/build_selfies_subset.py \
        --source data/downloads/pubchem/pubchem_2026-05-18.smi \
        --n 500000 --seed 0 \
        --output data/subsets/pubchem_selfies_500k.smi
"""

import argparse
import json
from pathlib import Path

from loguru import logger

from chemiker.data.smiles_index import SmilesIndex
from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True,
                   help='Source SMILES .smi (col0=SMILES, col1=id, whitespace/TAB).')
    p.add_argument('--n', type=int, required=True,
                   help='Number of molecules to draw (uniform, seeded).')
    p.add_argument('--seed', type=int, default=0,
                   help='RNG seed for the subset draw (deterministic).')
    p.add_argument('--output', required=True,
                   help='Output .smi path for the fixed SELFIES corpus.')
    p.add_argument('--smiles-col', type=int, default=0)
    p.add_argument('--id-col', type=int, default=1)
    p.add_argument('--add-mask-token', action='store_true',
                   help='Also append a <MASK> token to the frozen vocab (diffusion '
                        'arm). Harmless for the AR arm — it never references it. '
                        'Appended LAST so all other ids stay identical either way.')
    return p.parse_args()


def build_selfies_subset(source, n, seed, output, smiles_col=0, id_col=1,
                         add_mask_token=False):
    """Draw n molecules, SELFIES-encode with a FROZEN vocab, write corpus+vocab+index.

    Returns a dict summary (counts, paths, vocab size).
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic uniform draw of raw (smiles, id) pairs from the source.
    index = SmilesIndex.load_or_build(source, smiles_col=smiles_col, id_col=id_col)
    logger.info(f'Source index: {len(index):,} molecules | drawing n={n:,} seed={seed}')
    pairs = index.sample(n, seed=seed)

    # 2. SELFIES-encode every molecule ONCE. Collect (selfies_str, id) and the
    #    set of all tokens seen — the vocabulary is built ONCE over the WHOLE
    #    subset (no lazy per-encode growth downstream).
    tok = get_tokenizer('selfies')
    encoded = []            # list[(selfies_str, id)]
    all_tokens = []         # token stream (dedup later, stable order)
    seen_tokens = set()
    n_fail = 0
    for smi, mid in pairs:
        if not smi:
            n_fail += 1
            continue
        enc = tok.encode(smi)          # SMILES -> SELFIES TokenizedSequence
        if not enc.is_valid or not enc.tokens:
            n_fail += 1
            continue
        encoded.append((enc.sequence, mid if mid is not None else ''))
        for t in enc.tokens:
            if t not in seen_tokens:
                seen_tokens.add(t)
                all_tokens.append(t)

    # 3. FREEZE the vocabulary: specials (PAD/START/END/UNK) + every SELFIES token
    #    seen in the subset, in first-seen order (deterministic given the draw).
    vocab = Vocabulary(all_tokens)
    if add_mask_token:
        vocab.add_mask_token()         # appended LAST (diffusion opt-in)

    # 4. Write the fixed corpus (SELFIES\tID). We store the SELFIES *string* (not
    #    token ids) so it stays human-readable and re-tokenisable against the
    #    frozen vocab with NO further vocab growth.
    with open(output, 'w', encoding='utf-8', newline='') as f:
        for selfies_str, mid in encoded:
            f.write(f'{selfies_str}\t{mid}\n')

    # 5. Persist the frozen vocab next to the corpus.
    vocab_path = Path(str(output) + '.vocab.json')
    vocab.save(vocab_path)

    # 6. Build the byte-offset index over the fixed corpus (reuse SmilesIndex).
    #    Offsets-only fast path (no validate/props) — the SELFIES strings are
    #    already validity-by-construction.
    SmilesIndex.build(str(output), smiles_col=0, id_col=1)

    summary = {
        'source': str(source),
        'n_requested': n,
        'n_drawn': len(pairs),
        'n_encoded': len(encoded),
        'n_failed': n_fail,
        'seed': seed,
        'vocab_size': len(vocab),
        'has_mask_token': vocab.has_mask_token,
        'corpus': str(output),
        'vocab': str(vocab_path),
    }
    logger.info(f'Fixed SELFIES subset written: {len(encoded):,} molecules '
                f'({n_fail:,} failed) | vocab={len(vocab)} -> {output}')
    logger.info(json.dumps(summary, indent=2))
    return summary


def main():
    args = parse_args()
    build_selfies_subset(
        args.source, args.n, args.seed, args.output,
        smiles_col=args.smiles_col, id_col=args.id_col,
        add_mask_token=args.add_mask_token,
    )


if __name__ == '__main__':
    main()
