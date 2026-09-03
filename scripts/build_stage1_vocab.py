#!/usr/bin/env python
"""Build the FROZEN append-only Stage-1 SMILES vocab (B3).

Data-driven, target-protecting union:
  * BASE   = the default SMILES tokenizer vocab (specials + common organic subset),
  * TARGET = EVERY token any target molecule (bee_safe/bee_toxic/UV_* …) needs, regardless
             of PubChem frequency -- so target chemistry is losslessly representable,
  * PUBCHEM= element/syntax tokens observed in >= --min-count PubChem molecules (a PINNED,
             REPORTED frequency rule),
all APPENDED after the base (existing ids never shift). Because the SMILES tokenizer only
emits a 2-char token when it is in the vocab, target/PubChem tokens are discovered with a
SUPERSET tokenizer (all 2-letter element symbols + %10..%40 known) and only the tokens
actually EMITTED are kept.

Writes the vocab JSON + prints its SHA-256. ACCEPTANCE: asserts ZERO UNK rows on every
target set with the frozen vocab; reports residual PubChem UNK by token/count. The main
tokenizer and every training worker must load EXACTLY this artifact (train_pubchem_streaming
--vocab). FINAL FREEZE waits on the UV sets.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

# Standard two-letter element symbols (organic + metals/metalloids seen in PubChem/targets).
_TWO_LETTER = [
    'He','Li','Be','Ne','Na','Mg','Al','Si','Cl','Ar','Ca','Sc','Ti','Cr','Mn','Fe','Co',
    'Ni','Cu','Zn','Ga','Ge','As','Se','Br','Kr','Rb','Sr','Zr','Nb','Mo','Tc','Ru','Rh',
    'Pd','Ag','Cd','In','Sn','Sb','Te','Xe','Cs','Ba','La','Ce','Pr','Nd','Sm','Eu','Gd',
    'Tb','Dy','Ho','Er','Tm','Yb','Lu','Hf','Ta','Re','Os','Ir','Pt','Au','Hg','Tl','Pb',
    'Bi','Po','At','Rn','Ra','Ac','Th','Pa','Np','Pu',
    # aromatic lower-case two-letter (rare, e.g. [se], [te], [as])
    'se','te','as','si',
]


def _superset_tokenizer():
    from chemiker.tokenizers import get_tokenizer
    tok = get_tokenizer('smiles', canonical=True, isomeric=True)
    for e in _TWO_LETTER:
        tok.vocabulary.add_token(e)
    for i in range(10, 41):
        tok.vocabulary.add_token(f'%{i}')
    return tok


def _base_tokens():
    from chemiker.tokenizers import get_tokenizer
    v = get_tokenizer('smiles', canonical=True, isomeric=True).vocabulary
    return list(v.tokens())          # specials + base organic subset, in id order


def _iter_smiles(path, sample=0):
    n = 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            smi = line.split()[0]
            if smi.lower() == 'smiles':
                continue
            yield smi
            n += 1
            if sample and n >= sample:
                return


def emitted_tokens(paths, superset_tok, sample=0):
    """Multiset of tokens the SUPERSET tokenizer emits over the given .smi files."""
    c = Counter()
    for p in paths:
        for smi in _iter_smiles(p, sample):
            c.update(superset_tok.tokenize(smi))
    return c


def _count_chunk(args):
    """Worker: tokenize+count one byte-range of a .smi (skip the partial first line)."""
    path, start, end = args
    sup = _superset_tokenizer()
    c = Counter()
    with open(path, 'rb') as f:
        f.seek(start)
        if start != 0:
            f.readline()
        while f.tell() < end:
            raw = f.readline()
            if not raw:
                break
            s = raw.decode('utf-8', 'ignore').split()
            if not s or s[0].lower() == 'smiles':
                continue
            c.update(sup.tokenize(s[0]))
    return c


def count_tokens_parallel(path, workers):
    """EXACT full-corpus token frequencies via parallel byte-range chunks (unbiased;
    no sampling). Merges per-chunk Counters."""
    import multiprocessing as mp
    size = os.path.getsize(path)
    bounds = [(i * size // workers, (i + 1) * size // workers) for i in range(workers)]
    with mp.Pool(workers) as pool:
        parts = pool.map(_count_chunk, [(path, s, e) for s, e in bounds])
    total = Counter()
    for p in parts:
        total.update(p)
    return total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--targets', nargs='+', required=True,
                    help='target .smi (bee_safe, bee_toxic, UV_* …) — ALL tokens kept')
    ap.add_argument('--pubchem', default=None, help='PubChem .smi for the frequency rule')
    ap.add_argument('--pubchem-sample', type=int, default=0,
                    help='0 = FULL exact scan (default); >0 = head-limited (testing only)')
    ap.add_argument('--pubchem-workers', type=int, default=24,
                    help='parallel byte-chunk workers for the full PubChem token count')
    ap.add_argument('--min-count', type=int, default=100,
                    help='keep a PubChem-observed token appearing in >= this many rows')
    ap.add_argument('--out', required=True, help='frozen vocab .json to write')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)

    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f'FAIL-FAST: {args.out} exists (use --force to overwrite).')

    from chemiker.tokenizers.base import Vocabulary
    sup = _superset_tokenizer()
    base = _base_tokens()
    base_set = set(base)

    # TARGET: every emitted token, regardless of frequency
    tgt = emitted_tokens(args.targets, sup)
    target_extra = sorted(t for t in tgt if t not in base_set)

    # PUBCHEM: observed tokens above the pinned frequency (row-count proxy = token count)
    pubchem_extra, pubchem_report = [], {}
    if args.pubchem:
        # FULL exact scan (parallel byte-chunks) unless a head-limit is forced.
        if args.pubchem_sample and args.pubchem_sample > 0:
            pc = emitted_tokens([args.pubchem], sup, sample=args.pubchem_sample)
        else:
            pc = count_tokens_parallel(args.pubchem, args.pubchem_workers)
        tgt_set = set(target_extra)
        cand = {t: c for t, c in pc.items() if t not in base_set and t not in tgt_set}
        pubchem_extra = sorted(t for t, c in cand.items() if c >= args.min_count)
        below = sorted(((t, c) for t, c in cand.items() if c < args.min_count),
                       key=lambda kv: -kv[1])
        pubchem_report = {
            'sample': args.pubchem_sample, 'min_count': args.min_count,
            'kept': pubchem_extra,
            'kept_counts': {t: cand[t] for t in pubchem_extra},
            'below_threshold_top': below[:40],           # data to justify the pin
            'below_threshold_distinct': len(below),
        }

    # APPEND-ONLY: base (id order) THEN sorted target extras THEN pubchem extras
    frozen = Vocabulary(tokens=None)                 # specials only
    for t in base:
        frozen.add_token(t)
    for t in target_extra + pubchem_extra:
        frozen.add_token(t)

    # ACCEPTANCE: zero UNK on every target with the FROZEN vocab
    from chemiker.tokenizers import get_tokenizer
    chk = get_tokenizer('smiles', canonical=True, isomeric=True)
    chk.vocabulary = frozen
    known = set(frozen._token_to_id)
    residual = {}
    for p in args.targets:
        bad = Counter()
        for smi in _iter_smiles(p):
            bad.update(t for t in chk.tokenize(smi) if t not in known)
        if bad:
            residual[p] = bad.most_common(20)
    if residual:
        raise SystemExit(f'ACCEPTANCE FAILED: residual UNK on targets: {residual}')

    frozen.save(args.out)
    sha = hashlib.sha256(open(args.out, 'rb').read()).hexdigest()
    report = {
        'out': args.out, 'sha256': sha, 'n_tokens': len(frozen),
        'base_tokens': len(base), 'target_extra': target_extra,
        'pubchem': pubchem_report,
        'acceptance': 'ZERO UNK on all target sets',
    }
    print(json.dumps(report, indent=2))
    print(f'# FROZEN vocab {args.out} sha256={sha} n={len(frozen)}', file=sys.stderr)


if __name__ == '__main__':
    main()
