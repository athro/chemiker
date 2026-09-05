#!/usr/bin/env python3
"""
Build the FROZEN Stage-2/3 evaluation TEST set (Pi Stage-2 Gate-1 BLOCKER 4).

A reproducible, deterministic draw of N molecules from the PubChem corpus that
is DISJOINT from BOTH:

  * the Stage-1 training-sampled compounds (the ``--record-sampled`` SeenSet of
    every InChIKey actually drawn during Stage-1 training), AND
  * the 50k Stage-1 early-stop holdout (excluded by its raw corpus ids).

so Stage-2/3 numbers are reported on molecules the model never trained on and
never early-stopped against. The draw is a deterministic function of
``(seed, corpus index)``: a fixed permutation of all corpus rows is walked in
order, each candidate is standardised with the EXACT Stage-1 policy
(keep_salts=keep_charges=True, no drug-like filter), tokenizer round-trip
verified, and its InChIKey computed the same way Stage-1 recorded them; a
candidate is KEPT only if its id is not in the holdout, its InChIKey is not in
the Stage-1 SeenSet, and it is a fresh InChIKey within the eval set. We keep
drawing until N kept or the index is exhausted (then the shortfall is reported,
never fabricated).

Before writing, the kept set is INDEPENDENTLY re-verified: the number of kept
molecules colliding with the holdout ids OR the Stage-1 SeenSet must both be 0,
or the script fails loudly and writes nothing.

Outputs (to a FRESH ``--out-dir``, e.g. /data/chemiker/data/pubchem_stage2/;
NEVER stage1):

  * ``stage2_eval_10k.smi``           kept ``SMILES<TAB>id`` rows
  * ``stage2_eval_10k.manifest.json`` seed, N_requested, N_kept, sha256 of the
    eval file + each input (index, holdout, seenset), corpus path, and the
    disjointness proof counts.

``--dry-run`` does everything except write the outputs (a cheap self-check that
still runs the zero-collision assertion). ``--help`` works with no heavy
imports (numpy / rdkit / torch / chemiker are all imported lazily).
"""

import argparse
import hashlib
import json
import os
import sys
import time

# A fixed seed baked into the script so the draw is reproducible run-to-run.
STAGE2_EVAL_SEED = 20260905

# EXACT Stage-1 standardiser policy (train_pubchem_streaming.py with
# --no-validate --keep-charges --keep-salts): so a candidate's InChIKey is
# computed identically to how the Stage-1 SeenSet keys were computed, making the
# membership test meaningful.
STAGE1_STD_KWARGS = {
    'canonicalize_tautomer': False,
    'neutralize_charges': False,
    'remove_salts': False,
    'keep_largest_fragment': False,
}

DEFAULT_CORPUS = '/data/chemiker/data/pubchem/pubchem_2026-05-18.smi'
DEFAULT_HOLDOUT = '/data/chemiker/data/pubchem_stage1/holdout_50k.smi'
DEFAULT_SEENSET = '/data/chemiker/data/pubchem_stage1/pubchem_ar_stage1.sampled.pkl'
DEFAULT_BUNDLE = '/data/chemiker/data/pubchem_stage1/pubchem_ar_stage1.bundle.pt'
DEFAULT_OUT_DIR = '/data/chemiker/data/pubchem_stage2'


# ---------------------------------------------------------------------------
# Small helpers (stdlib only; safe at import time).
# ---------------------------------------------------------------------------

def sha256_file(path, _bufsize=1 << 20):
    """Streaming SHA-256 of a file (handles the ~1 GB index without OOM)."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(_bufsize), b''):
            h.update(chunk)
    return h.hexdigest()


def eval_basename(n):
    """Stable output basename for a draw of ``n`` (10000 -> 'stage2_eval_10k')."""
    if n % 1000 == 0:
        return f'stage2_eval_{n // 1000}k'
    return f'stage2_eval_{n}'


def load_holdout_ids(path):
    """Return (set-of-holdout-ids, raw-dict) from the Stage-1 holdout JSON."""
    with open(path) as f:
        data = json.load(f)
    ids = data.get('ids')
    if ids is None:
        raise SystemExit(f'Holdout {path} has no "ids" key -- not a Stage-1 holdout JSON.')
    # ids are stored as strings (raw corpus ids); keep them as-is for exact match.
    return set(str(i) for i in ids), data


def seenset_has_key(seenset, key):
    """Test a PRE-COMPUTED identity key against a SeenSet's raw membership store.

    The Stage-1 SeenSet was populated via ``add_keys`` with InChIKeys computed on
    the loader-standardised (keep_salts/keep_charges) SMILES -- NOT via
    ``SeenSet.__contains__`` (which would re-standardise with the SeenSet's own,
    different kwargs and yield a mismatching key). We compute the candidate key
    the same Stage-1 way and test the raw string against the underlying filter.
    """
    if key is None:
        return False
    if seenset.backend == 'bloom':
        return key in seenset._bloom
    return key in seenset._exact


def read_seenset_attestation(bundle_path):
    """Return the Stage-1 bundle's attested ``(sampled_sha256, sampled_path)``.

    Reads the attestation out of ``state.budget`` (the same place
    ``train_pubchem_streaming`` writes it) WITHOUT the heavy identity/format
    validation of ``load_checkpoint_bundle`` -- so a test can inject a tiny fake
    bundle dict -- but STILL fails loudly if the attestation is absent, because a
    SeenSet with no bundle attestation cannot be proved to be the one Stage-1
    actually produced (Pi #3).
    """
    import torch
    bundle = torch.load(os.fspath(bundle_path), map_location='cpu',
                        weights_only=False)
    if not isinstance(bundle, dict):
        raise SystemExit(f'Bundle {bundle_path}: not a checkpoint bundle dict.')
    budget = (bundle.get('state') or {}).get('budget') or {}
    att_sha = budget.get('sampled_sha256')
    att_path = budget.get('sampled_path')
    if not att_sha:
        raise SystemExit(
            f'Bundle {bundle_path} carries no attested sampled_sha256 in '
            f'state.budget: cannot prove the SeenSet is the one Stage-1 produced.')
    return att_sha, att_path


# ---------------------------------------------------------------------------
# INDEPENDENT InChIKey recompute (Pi #4): a SEPARATE standardise+InChIKey path
# from the selection filter -- fresh loader instances, no reuse of the stored
# selection-time keys nor the trainer's proc_pairs_pool worker globals -- so the
# disjointness proof exercises a genuinely different code path than the exclusion
# filter used during selection.
# ---------------------------------------------------------------------------

_IPROC = {}


def _init_indep(std_kwargs):
    from chemiker.data.loaders import SmilesFileLoader
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _IPROC['loader'] = SmilesFileLoader(
        'x', smiles_col=0, id_col=1, standardize=True, validate=False,
        calculate_properties=False, standardizer_kwargs=std_kwargs)


def _indep_shard(smiles_list):
    from rdkit import Chem
    loader = _IPROC['loader']
    out = []
    for smi in smiles_list:
        md = loader.process_molecule(smi, None)
        if md is None or not md.is_valid or not md.smiles:
            out.append(None)
            continue
        m = Chem.MolFromSmiles(md.smiles)
        out.append(Chem.MolToInchiKey(m) if m is not None else None)
    return out


def independent_inchikeys(smiles_list, std_kwargs, workers=1):
    """Recompute InChIKeys for ``smiles_list`` via a FRESH standardiser path.

    Returns a list aligned with the input (``None`` where a molecule could not be
    re-standardised/keyed). Deliberately does NOT route through
    ``train_pubchem_streaming.proc_pairs_pool`` so the disjointness proof is
    independent of the selection-time exclusion filter.
    """
    if not smiles_list:
        return []
    if workers <= 1 or len(smiles_list) < 4000:
        _init_indep(std_kwargs)
        return _indep_shard(smiles_list)
    from multiprocessing import Pool
    shard = (len(smiles_list) + workers - 1) // workers
    shards = [smiles_list[i:i + shard] for i in range(0, len(smiles_list), shard)]
    with Pool(workers, initializer=_init_indep, initargs=(std_kwargs,)) as pool:
        results = pool.map(_indep_shard, shards)
    out = []
    for r in results:
        out.extend(r)
    return out


def _read_rows(index, idxs):
    """Read ``(smiles, id)`` for corpus row indices ``idxs``, returned in idxs order.

    Seeks are issued in ascending offset order (sequential disk reads) but the
    output preserves the input order so the deterministic permutation walk is not
    perturbed.
    """
    import numpy as np
    idxs = np.asarray(idxs)
    order = np.argsort(idxs, kind='stable')
    out = [None] * len(idxs)
    with open(index.path, 'rb') as f:
        for oi in order:
            i = int(idxs[oi])
            f.seek(int(index.offsets[i]))
            line = f.readline().decode('utf-8', 'ignore')
            out[int(oi)] = index._parse(line)
    return out


# ---------------------------------------------------------------------------
# Core draw.
# ---------------------------------------------------------------------------

def build_eval_set(corpus, holdout_ids, seenset, *, n, seed,
                   max_token_len=190, vocab=None, workers=1,
                   block_size=50000, log=None):
    """Deterministically draw ``n`` eval molecules disjoint from holdout+SeenSet.

    Returns a dict with the kept molecules and all the accounting the manifest
    needs. Pure w.r.t. IO except reading the corpus/index (no writes).
    """
    import numpy as np
    from chemiker.data.smiles_index import SmilesIndex

    # Reuse the EXACT Stage-1 standardise+tokenise+InChIKey pipeline (don't
    # reinvent): proc_pairs_pool drops any row that is not losslessly
    # tokenizer-representable and, with _COMPUTE_IK, attaches p.inchikey computed
    # identically to the Stage-1 SeenSet keys.
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import train_pubchem_streaming as tps

    # Publish worker/module state BEFORE proc_pairs_pool forks its pool.
    tps._COMPUTE_IK = True
    tps._EXCLUDE_IK = None
    tps._FROZEN_SMILES_VOCAB = vocab      # None -> default vocab; else Stage-1 frozen vocab

    def _log(msg):
        if log:
            log(msg)

    # Pi #2: READ-ONLY freshness gate. Verify the offset index is fresh vs the
    # corpus the SAME way the trainer does (size + mtime_ns) and load it
    # read-only -- NEVER load_or_build (which would silently REBUILD + write a
    # sidecar on a stale/missing index). This builder mutates no index sidecar.
    if not SmilesIndex.is_fresh(corpus):
        idx_npy, meta_json, _ = SmilesIndex.paths(corpus)
        raise SystemExit(
            f'Corpus index is STALE or MISSING for {corpus} '
            f'(idx.npy={idx_npy.exists()}, idx.json={meta_json.exists()}). '
            f'Re-index deliberately before building the eval set; this builder '
            f'refuses to (re)write any index sidecar.')
    index = SmilesIndex.load(corpus)
    total = len(index)
    _log(f'Corpus index: {total:,} rows | {corpus}')

    rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)
    perm = rng.permutation(total)

    kept = []                 # list of (smiles, mol_id, inchikey), in perm order
    kept_iks = set()
    n_scanned = 0             # corpus rows read from disk during the draw
    n_excl_holdout = 0        # candidates dropped: id in holdout
    n_excl_seenset = 0        # candidates dropped: InChIKey in Stage-1 SeenSet
    n_intra_dup = 0           # candidates dropped: InChIKey already kept in eval set
    n_unrepresentable = 0     # candidates dropped: not tokenizer-representable / no key

    pos = 0
    while len(kept) < n and pos < total:
        block = perm[pos:pos + block_size]
        pos += len(block)
        rows = _read_rows(index, block)
        n_scanned += len(rows)
        mols, attr = tps.proc_pairs_pool(rows, max_token_len, False,
                                         dict(STAGE1_STD_KWARGS), workers)
        n_unrepresentable += sum(attr[k] for k in tps._ATTR_KEYS)
        for m in mols:
            if len(kept) >= n:
                break
            mid = None if m.mol_id is None else str(m.mol_id)
            ik = m.inchikey
            if ik is None:
                n_unrepresentable += 1
                continue
            if mid in holdout_ids:
                n_excl_holdout += 1
                continue
            if seenset_has_key(seenset, ik):
                n_excl_seenset += 1
                continue
            if ik in kept_iks:
                n_intra_dup += 1
                continue
            kept.append((m.smiles, mid, ik))
            kept_iks.add(ik)
        if pos % (block_size * 10) == 0 or len(kept) >= n:
            _log(f'  scanned {n_scanned:,} | kept {len(kept):,}/{n:,} '
                 f'(excl holdout={n_excl_holdout:,} seenset={n_excl_seenset:,} '
                 f'dup={n_intra_dup:,} unrepr={n_unrepresentable:,})')

    exhausted = len(kept) < n and pos >= total

    # ---- INDEPENDENT zero-collision proof over the KEPT set (Pi #4) ----
    # Recompute each kept molecule's InChIKey FROM SCRATCH via a fresh
    # standardiser (NOT reusing the selection-time m.inchikey, NOT the trainer's
    # worker pool), so the disjointness proof travels a different path than the
    # exclusion filter did during selection. A key we cannot recompute is an
    # unresolved proof (counted, and later fatal).
    _log(f'Independent disjointness proof: recomputing InChIKeys for '
         f'{len(kept):,} kept molecules ...')
    indep_iks = independent_inchikeys([s for (s, _m, _ik) in kept],
                                      dict(STAGE1_STD_KWARGS), workers)
    n_indep_unresolved = sum(1 for k in indep_iks if k is None)
    n_holdout_collisions = sum(1 for (_s, mid, _ik) in kept if mid in holdout_ids)
    n_seenset_collisions = sum(1 for k in indep_iks
                               if k is not None and seenset_has_key(seenset, k))

    return {
        'index': index,
        'corpus_n': total,
        'kept': kept,
        'n_requested': n,
        'n_kept': len(kept),
        'exhausted': exhausted,
        'n_candidates_scanned': n_scanned,
        'n_excluded_holdout': n_excl_holdout,
        'n_excluded_seenset': n_excl_seenset,
        'n_intra_eval_dupes': n_intra_dup,
        'n_unrepresentable': n_unrepresentable,
        'n_indep_unresolved': n_indep_unresolved,
        'n_holdout_collisions': n_holdout_collisions,
        'n_seenset_collisions': n_seenset_collisions,
    }


def assert_disjoint(result):
    """Fail loudly unless the kept set has zero holdout AND zero SeenSet collisions.

    The collision counts are from the INDEPENDENT recompute (Pi #4); an
    unresolved recompute (a kept molecule whose InChIKey could not be
    re-derived) is also fatal, since disjointness then cannot be certified.
    """
    hc = result['n_holdout_collisions']
    sc = result['n_seenset_collisions']
    if hc != 0 or sc != 0:
        raise SystemExit(
            f'DISJOINTNESS VIOLATION: n_holdout_collisions={hc}, '
            f'n_seenset_collisions={sc} (both must be 0). Refusing to write a '
            f'contaminated eval set.')
    unresolved = result.get('n_indep_unresolved', 0)
    if unresolved:
        raise SystemExit(
            f'INDEPENDENT PROOF INCOMPLETE: could not recompute InChIKeys for '
            f'{unresolved} kept molecule(s); cannot certify disjointness. '
            f'Refusing to write.')


def assert_exact(result, require_exact):
    """Pi #1: with ``require_exact`` (default), refuse anything but EXACTLY N kept.

    No warn-and-shorten -- if the permutation scan could not produce exactly the
    requested N (index exhausted first), fail so no short eval set is published.
    """
    if not require_exact:
        return
    if result['n_kept'] != result['n_requested']:
        raise SystemExit(
            f'EXACT-N FAILURE: kept {result["n_kept"]:,} != requested '
            f'{result["n_requested"]:,} (exhausted={result["exhausted"]}). '
            f'Refusing to publish a short eval set (--no-require-exact overrides '
            f'for diagnostics only).')


def build_manifest(result, *, corpus, holdout, seenset_path, seed,
                   eval_path=None, eval_sha256=None, vocab=None, vocab_sha256=None,
                   max_token_len=190, corpus_sha256=None, index_sha256=None,
                   seenset_sha256=None, seenset_attested_sha256=None,
                   bundle_path=None, bundle_sha256=None, require_exact=True):
    import rdkit
    idx_npy = str(corpus) + '.idx.npy'
    manifest = {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script_sha256': sha256_file(os.path.abspath(__file__)),
        'seed': int(seed),
        'require_exact': bool(require_exact),
        'N_requested': result['n_requested'],
        'N_kept': result['n_kept'],
        'exhausted': result['exhausted'],
        'corpus_path': str(corpus),
        'corpus_n': result['corpus_n'],
        'max_token_len': int(max_token_len),
        'rdkit_version': rdkit.__version__,
        'vocab_path': str(vocab) if vocab else None,
        'vocab_sha256': vocab_sha256,
        # sha256 of each input (read-only; corpus + index prove freshness basis).
        'corpus_sha256': (corpus_sha256 if corpus_sha256 is not None
                          else (sha256_file(corpus) if os.path.exists(corpus) else None)),
        'index_path': idx_npy,
        'index_sha256': (index_sha256 if index_sha256 is not None
                         else (sha256_file(idx_npy) if os.path.exists(idx_npy) else None)),
        'holdout_path': str(holdout),
        'holdout_sha256': sha256_file(holdout) if os.path.exists(holdout) else None,
        'seenset_path': str(seenset_path),
        'seenset_sha256': (seenset_sha256 if seenset_sha256 is not None
                           else (sha256_file(seenset_path) if os.path.exists(seenset_path) else None)),
        # Stage-1 SeenSet attestation (Pi #3): the bundle-attested sha MUST equal
        # the on-disk seenset sha (verified before use; recorded here as proof).
        'seenset_attested_sha256': seenset_attested_sha256,
        'bundle_path': str(bundle_path) if bundle_path else None,
        'bundle_sha256': bundle_sha256,
        # eval file (filled once written).
        'eval_path': str(eval_path) if eval_path else None,
        'eval_sha256': eval_sha256,
        # disjointness proof (collision counts from the INDEPENDENT recompute).
        'n_candidates_scanned': result['n_candidates_scanned'],
        'n_excluded_holdout': result['n_excluded_holdout'],
        'n_excluded_seenset': result['n_excluded_seenset'],
        'n_intra_eval_dupes': result['n_intra_eval_dupes'],
        'n_unrepresentable': result['n_unrepresentable'],
        'n_indep_unresolved': result.get('n_indep_unresolved', 0),
        'n_holdout_collisions': result['n_holdout_collisions'],
        'n_seenset_collisions': result['n_seenset_collisions'],
    }
    return manifest


def _fsync_dir(path):
    """fsync the directory containing ``path`` so a rename is durable (Pi #5)."""
    d = os.path.dirname(os.path.abspath(path)) or '.'
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_eval_file(path, kept):
    """Atomically write ``SMILES<TAB>id`` rows for the kept molecules (fsync'd)."""
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        for smi, mid, _ik in kept:
            f.write(f'{smi}\t{"" if mid is None else mid}\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path)


def write_manifest(path, manifest):
    """Atomically write the manifest LAST as the completion marker (fsync'd)."""
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path)


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Build the frozen Stage-2/3 evaluation TEST set (disjoint '
                    'from Stage-1 training + the 50k holdout).')
    p.add_argument('--corpus', default=DEFAULT_CORPUS,
                   help='PubChem .smi corpus (needs a fresh .idx.npy sidecar).')
    p.add_argument('--holdout', default=DEFAULT_HOLDOUT,
                   help='Stage-1 50k holdout JSON; its "ids" are excluded.')
    p.add_argument('--seenset', default=DEFAULT_SEENSET,
                   help='Stage-1 --record-sampled SeenSet (.pkl); any candidate '
                        'whose InChIKey is IN it is excluded (training-disjoint).')
    p.add_argument('--bundle', default=DEFAULT_BUNDLE,
                   help='Stage-1 checkpoint bundle (.bundle.pt). Its attested '
                        'sampled_sha256 MUST equal the on-disk --seenset sha256, '
                        'else the exclusion set is not the one Stage-1 produced.')
    p.add_argument('--require-exact', action=argparse.BooleanOptionalAction,
                   default=True,
                   help='Refuse to publish unless EXACTLY --n molecules kept '
                        '(default ON; --no-require-exact for diagnostics only).')
    p.add_argument('--out-dir', default=DEFAULT_OUT_DIR,
                   help='Fresh output dir (must NOT be a stage1 path).')
    p.add_argument('--n', type=int, default=10000, help='Target eval-set size.')
    p.add_argument('--seed', type=int, default=STAGE2_EVAL_SEED,
                   help=f'Deterministic draw seed (baked default {STAGE2_EVAL_SEED}).')
    p.add_argument('--dry-run', action='store_true',
                   help='Do everything (incl. the zero-collision assertion) but '
                        'write nothing.')
    # Additive, optional (default OFF / conservative) -- do not change the draw
    # unless supplied.
    p.add_argument('--vocab', default=None,
                   help='FROZEN Stage-1 SMILES vocab .json, so representability '
                        'matches training exactly. Default: built-in vocab.')
    p.add_argument('--max-token-len', type=int, default=190,
                   help='Max token length (Stage-1 used 190).')
    p.add_argument('--workers', type=int, default=1,
                   help='CPU processes for standardise+tokenise.')
    p.add_argument('--block-size', type=int, default=50000,
                   help='Candidate rows processed per block during the draw.')
    return p.parse_args(argv)


def main(argv=None):
    from loguru import logger
    args = parse_args(argv)

    # Guard: NEVER write into a stage1 path.
    out_dir = os.path.abspath(args.out_dir)
    if 'stage1' in os.path.basename(out_dir.rstrip('/')) or os.sep + 'pubchem_stage1' in out_dir:
        raise SystemExit(f'Refusing --out-dir {out_dir}: looks like a stage1 path.')

    for label, path in (('corpus', args.corpus), ('holdout', args.holdout),
                        ('seenset', args.seenset), ('bundle', args.bundle)):
        if not os.path.exists(path):
            raise SystemExit(f'{label} not found: {path}')

    # NO-CLOBBER (Pi #6): refuse to overwrite an already-published eval set.
    base = eval_basename(args.n)
    eval_path = os.path.join(out_dir, base + '.smi')
    manifest_path = os.path.join(out_dir, base + '.manifest.json')
    if not args.dry_run:
        for label, path in (('eval file', eval_path), ('manifest', manifest_path)):
            if os.path.exists(path):
                raise SystemExit(
                    f'Refusing to clobber existing {label}: {path}. Choose a '
                    f'fresh --out-dir or remove the prior artefacts deliberately.')

    logger.info('=' * 70)
    logger.info('Stage-2/3 eval TEST-set builder')
    logger.info(f'seed={args.seed} n={args.n} require_exact={args.require_exact} '
                f'dry_run={args.dry_run}')
    logger.info(f'corpus={args.corpus}')
    logger.info(f'holdout={args.holdout}')
    logger.info(f'seenset={args.seenset}')
    logger.info(f'bundle={args.bundle}')

    holdout_ids, _hd = load_holdout_ids(args.holdout)
    logger.info(f'Holdout ids to exclude: {len(holdout_ids):,}')

    # SeenSet attestation (Pi #3): the Stage-1 bundle attests the EXACT SeenSet
    # sha it produced; require the on-disk .pkl to match before trusting it as
    # the training-exclusion set. Compute the on-disk sha ONCE (reused in the
    # manifest to avoid re-hashing the ~144 MB pickle).
    att_sha, att_path = read_seenset_attestation(args.bundle)
    bundle_sha = sha256_file(args.bundle)
    seenset_sha = sha256_file(args.seenset)
    if seenset_sha != att_sha:
        raise SystemExit(
            f'SeenSet ATTESTATION MISMATCH: on-disk {args.seenset} sha256={seenset_sha} '
            f'!= bundle-attested sampled_sha256={att_sha} (attested path={att_path}). '
            f'This is NOT the exclusion set Stage-1 produced; refusing.')
    logger.info(f'SeenSet attestation OK: on-disk sha == bundle-attested '
                f'sampled_sha256={att_sha[:16]}… (bundle sha256={bundle_sha[:16]}…).')

    from chemiker.provenance import SeenSet
    seenset = SeenSet.load(args.seenset)
    logger.info(f'Stage-1 SeenSet loaded: {seenset!r}')

    vocab_sha = sha256_file(args.vocab) if args.vocab and os.path.exists(args.vocab) else None

    t0 = time.time()
    result = build_eval_set(
        args.corpus, holdout_ids, seenset,
        n=args.n, seed=args.seed, max_token_len=args.max_token_len,
        vocab=args.vocab, workers=args.workers, block_size=args.block_size,
        log=logger.info,
    )
    logger.info(f'Draw finished in {time.time() - t0:.1f}s: kept {result["n_kept"]:,}/'
                f'{result["n_requested"]:,} | scanned {result["n_candidates_scanned"]:,} '
                f'| exhausted={result["exhausted"]}')
    logger.info(f'Excluded during draw: holdout={result["n_excluded_holdout"]:,} '
                f'seenset={result["n_excluded_seenset"]:,} '
                f'intra_dup={result["n_intra_eval_dupes"]:,} '
                f'unrepresentable={result["n_unrepresentable"]:,}')
    if result['exhausted']:
        logger.warning(f'SHORTFALL: index exhausted with only {result["n_kept"]:,} kept '
                       f'(< requested {result["n_requested"]:,}).')

    # EXACT-N gate (Pi #1) + zero-collision proof (Pi #4) BEFORE any write.
    assert_exact(result, args.require_exact)
    assert_disjoint(result)
    logger.info(f'Exact-N OK: kept {result["n_kept"]:,} == requested {result["n_requested"]:,}.')
    logger.info(f'Disjointness proof OK: n_holdout_collisions=0, n_seenset_collisions=0, '
                f'n_indep_unresolved=0 (kept set INDEPENDENTLY re-verified).')

    # Common manifest kwargs (input provenance shas computed read-only, once).
    corpus_sha = sha256_file(args.corpus)
    idx_npy = str(args.corpus) + '.idx.npy'
    index_sha = sha256_file(idx_npy) if os.path.exists(idx_npy) else None
    manifest_kw = dict(
        corpus=args.corpus, holdout=args.holdout, seenset_path=args.seenset,
        seed=args.seed, vocab=args.vocab, vocab_sha256=vocab_sha,
        max_token_len=args.max_token_len, corpus_sha256=corpus_sha,
        index_sha256=index_sha, seenset_sha256=seenset_sha,
        seenset_attested_sha256=att_sha, bundle_path=args.bundle,
        bundle_sha256=bundle_sha, require_exact=args.require_exact)

    if args.dry_run:
        manifest = build_manifest(result, **manifest_kw)
        logger.info('DRY-RUN: no files written. Manifest preview:')
        logger.info(json.dumps({k: manifest[k] for k in (
            'seed', 'require_exact', 'N_requested', 'N_kept', 'exhausted',
            'n_candidates_scanned', 'n_excluded_holdout', 'n_excluded_seenset',
            'n_indep_unresolved', 'n_holdout_collisions', 'n_seenset_collisions',
            'corpus_sha256', 'index_sha256', 'seenset_sha256',
            'seenset_attested_sha256')}, indent=2))
        return 0

    os.makedirs(out_dir, exist_ok=True)

    # MANIFEST-LAST publish (Pi #5): write + fsync the eval .smi FIRST, then write
    # the manifest LAST as the completion marker, so a partial/aborted run leaves
    # NO manifest (and never a manifest without its eval file).
    write_eval_file(eval_path, result['kept'])
    eval_sha = sha256_file(eval_path)
    manifest = build_manifest(result, eval_path=eval_path, eval_sha256=eval_sha,
                              **manifest_kw)
    write_manifest(manifest_path, manifest)
    logger.info(f'Wrote {result["n_kept"]:,} molecules -> {eval_path}')
    logger.info(f'eval_sha256={eval_sha}')
    logger.info(f'Wrote manifest (completion marker) -> {manifest_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
