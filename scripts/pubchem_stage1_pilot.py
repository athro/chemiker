#!/usr/bin/env python
"""PubChem Stage-1 PILOT analysis (design inputs for Pi Gate-1).

INVESTIGATIVE ONLY -- no training. Computes, for one or more ``.smi`` inputs
(PubChem corpus AND the target sets), the numbers the brief's Gate-1 questions need:

  * token-length histogram (p50/p90/p99/max) + %dropped at each --max-token-len;
  * vocab UNK coverage BEFORE vs AFTER a proposed vocab extension (tokens append via
    Vocabulary._add, so existing ids never shift);
  * production attrition (parse / empty / too-long / unk / round-trip) via the SAME
    reject path the streaming trainer uses (scripts.train_pubchem_streaming._proc_pairs),
    optionally salt-strip ON (--keep-charges) vs OFF, to expose the multi-fragment effect.

It writes nothing outside ``--out-dir`` (default: stdout only). Point --out-dir at
/data/chemiker/data/pubchem_stage1/ for the real pilot; it fail-fasts if a target
report already exists.
"""
import argparse
import json
import os
import sys
from collections import Counter

# make the streaming reject path importable (it lives in scripts/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _iter_smiles(path, sample):
    """Yield SMILES (first whitespace/tab field) from a .smi, up to `sample` rows."""
    n = 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            smi = line.split()[0]
            if smi.lower() in ('smiles',):        # header
                continue
            yield smi
            n += 1
            if sample and n >= sample:
                return


def _pctl(sorted_vals, q):
    if not sorted_vals:
        return 0
    i = min(len(sorted_vals) - 1, int(q * (len(sorted_vals) - 1) + 0.5))
    return sorted_vals[i]


def token_length_report(path, tok, max_token_lens, sample):
    lengths = []
    n_unparsed = 0
    for smi in _iter_smiles(path, sample):
        try:
            toks = tok.tokenize(smi)
        except Exception:
            n_unparsed += 1
            continue
        lengths.append(len(toks) + 2)             # +2 for START/END, matches encode()
    lengths.sort()
    n = len(lengths)
    rep = {
        'rows': n, 'unparsed': n_unparsed,
        'p50': _pctl(lengths, 0.50), 'p90': _pctl(lengths, 0.90),
        'p99': _pctl(lengths, 0.99), 'max': lengths[-1] if lengths else 0,
        'dropped_pct_at': {},
    }
    for mtl in max_token_lens:
        dropped = sum(1 for L in lengths if L > mtl)
        rep['dropped_pct_at'][mtl] = round(100.0 * dropped / n, 4) if n else 0.0
    return rep


def vocab_coverage_report(path, tok_base, tok_ext, extend_tokens, sample):
    """UNK-row rate BEFORE and AFTER extending the vocab.

    IMPORTANT: the SMILES tokenizer only emits a 2-char token (e.g. ``Na``) when it
    is ALREADY in the vocabulary (greedy 2-char-then-1-char, gated on membership).
    So the "after" pass must RE-TOKENIZE with the EXTENDED tokenizer -- tokenizing
    with the base vocab pre-splits ``Na`` -> ``N``,``a`` and would understate the
    extension's effect.  Extension is append-only (``add_token`` -> ``_add`` at the
    current end), so existing ids never shift."""
    base_known = set(tok_base.vocabulary._token_to_id)
    ext_known = set(tok_ext.vocabulary._token_to_id)
    rows = unk_before = unk_after = 0
    missing_before = Counter()
    missing_after = Counter()
    for smi in _iter_smiles(path, sample):
        rows += 1
        toks_b = tok_base.tokenize(smi)
        toks_a = tok_ext.tokenize(smi)            # re-tokenized with extended vocab
        miss_b = [t for t in toks_b if t not in base_known]
        miss_a = [t for t in toks_a if t not in ext_known]
        if miss_b:
            unk_before += 1
            missing_before.update(miss_b)
        if miss_a:
            unk_after += 1
            missing_after.update(miss_a)
    added = [t for t in extend_tokens if t not in base_known]
    return {
        'rows': rows, 'base_vocab_size': len(tok_base.vocabulary),
        'extended_vocab_size': len(tok_ext.vocabulary),
        'tokens_added': added,
        'unk_row_pct_before': round(100.0 * unk_before / rows, 4) if rows else 0.0,
        'unk_row_pct_after': round(100.0 * unk_after / rows, 4) if rows else 0.0,
        'top_missing_before': missing_before.most_common(20),
        'top_missing_after': missing_after.most_common(20),
    }


def _extended_tokenizer(base_tok_factory, extend_tokens):
    tok = base_tok_factory()
    for t in extend_tokens:
        tok.vocabulary.add_token(t)               # append-only (_add at len(vocab))
    return tok


def _std_kwargs(keep_charges, keep_salts):
    """Mirror the streaming trainer's std_kwargs assembly EXACTLY (line ~466):
    tautomer-enum off (load-time), + optional keep-charges / keep-salts."""
    sk = {'canonicalize_tautomer': False}
    if keep_charges:
        sk['neutralize_charges'] = False
    if keep_salts:                      # keep ALL fragments (salt-strip OFF)
        sk['remove_salts'] = False
        sk['keep_largest_fragment'] = False
    return sk


def _init_proc_extended(validate, std_kwargs, mtl, extend_tokens):
    """Pool initializer: production _init_proc, THEN extend the worker's tokenizer
    vocab so attrition is measured at the EXTENDED vocab (Pi C.3)."""
    from train_pubchem_streaming import _init_proc, _PROC
    _init_proc(validate, std_kwargs, mtl)
    for t in (extend_tokens or []):
        _PROC['tok'].vocabulary.add_token(t)      # append-only; unk_id unchanged


def attrition_report(path, max_token_len, keep_charges, keep_salts, sample, workers,
                     extend_tokens=None, validate=True):
    """Production reject path (parse/empty/too-long/unk/round-trip) for authentic
    attrition -- reuses the streaming trainer's exact logic + std policy.  When
    ``extend_tokens`` is given, the worker tokenizer vocab is extended first so the
    reported attrition is at the EXTENDED vocab."""
    from train_pubchem_streaming import _proc_pairs, _ATTR_KEYS
    import multiprocessing as mp
    pairs = [(smi, str(i)) for i, smi in enumerate(_iter_smiles(path, sample))]
    std_kwargs = _std_kwargs(keep_charges, keep_salts)
    if workers <= 1 or len(pairs) < 20000:
        _init_proc_extended(validate, std_kwargs, max_token_len, extend_tokens)
        mols, attr = _proc_pairs(pairs)
    else:
        shard = (len(pairs) + workers - 1) // workers
        shards = [pairs[i:i + shard] for i in range(0, len(pairs), shard)]
        with mp.Pool(workers, initializer=_init_proc_extended,
                     initargs=(validate, std_kwargs, max_token_len, extend_tokens)) as pool:
            results = pool.map(_proc_pairs, shards)
        mols = []
        attr = {k: 0 for k in _ATTR_KEYS}
        for r, a in results:
            mols.extend(r)
            for k in _ATTR_KEYS:
                attr[k] += a[k]
    total = len(pairs)
    kept = len(mols)
    return {
        'rows': total, 'kept': kept,
        'kept_pct': round(100.0 * kept / total, 4) if total else 0.0,
        'attrition_pct': round(100.0 * (total - kept) / total, 4) if total else 0.0,
        'buckets': {k: attr[k] for k in _ATTR_KEYS},
        'std_kwargs': std_kwargs,
        'extended_vocab': bool(extend_tokens),
        'druglike_filter': validate,
    }


DEFAULT_EXTEND = ['Na', 'K', 'Ca', 'Cu', 'Zn', 'Fe', 'Mn', 'Al', 'As', 'Sn',
                  'Hg', 'Cr', 'Cd', 'Ba', '%16', '%17', '%18', '%19', '%20']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+', help='one or more .smi files to analyse')
    ap.add_argument('--sample', type=int, default=1_000_000,
                    help='max rows per input (0 = all)')
    ap.add_argument('--max-token-lens', type=int, nargs='+',
                    default=[122, 152, 184, 190])
    ap.add_argument('--extend', nargs='*', default=DEFAULT_EXTEND)
    ap.add_argument('--attrition-max-token-len', type=int, default=190)
    ap.add_argument('--attrition-sample', type=int, default=None,
                    help='rows for the (heavy) attrition pass; default = --sample')
    ap.add_argument('--attrition-extended-vocab', action='store_true',
                    help='measure attrition at the EXTENDED vocab (C.3)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--with-attrition', action='store_true',
                    help='also run the production reject-path attrition (needs a '
                         'vocab-bearing tokenizer; slower)')
    ap.add_argument('--no-validate', action='store_true',
                    help='disable the druglike filter (isolates tokenizer attrition)')
    ap.add_argument('--keep-charges', action='store_true',
                    help='neutralize_charges=False (mirrors the trainer flag)')
    ap.add_argument('--keep-salts', action='store_true',
                    help='remove_salts=False + keep_largest_fragment=False (salt-strip OFF)')
    ap.add_argument('--out-dir', default=None,
                    help='write <name>.pilot.json here (fail-fast if it exists); '
                         'default: stdout only')
    args = ap.parse_args(argv)

    from chemiker.tokenizers import get_tokenizer
    factory = lambda: get_tokenizer('smiles', canonical=True, isomeric=True)
    tok = factory()
    tok_ext = _extended_tokenizer(factory, args.extend)

    for path in args.inputs:
        name = os.path.basename(path)
        rep = {'input': path, 'sample': args.sample}
        rep['token_length'] = token_length_report(path, tok, args.max_token_lens, args.sample)
        rep['vocab_coverage'] = vocab_coverage_report(
            path, tok, tok_ext, args.extend, args.sample)
        if args.with_attrition:
            asample = args.attrition_sample if args.attrition_sample is not None else args.sample
            ext = args.extend if args.attrition_extended_vocab else None
            rep['attrition'] = attrition_report(
                path, args.attrition_max_token_len, args.keep_charges,
                args.keep_salts, asample, args.workers, extend_tokens=ext,
                validate=not args.no_validate)
        text = json.dumps(rep, indent=2)
        print(text)
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            out = os.path.join(args.out_dir, name + '.pilot.json')
            if os.path.exists(out):
                raise SystemExit(f'FAIL-FAST: {out} already exists (scope guard).')
            with open(out, 'w') as fh:
                fh.write(text)
            print(f'# wrote {out}', file=sys.stderr)


if __name__ == '__main__':
    main()
