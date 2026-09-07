#!/usr/bin/env python3
"""
Held-out FINAL-vs-BASE evaluation report (wispa-Pi launch-patch items 1-2). REPORTING ONLY —
this is a post-run report, NOT a reward term, NOT efficacy evidence, and it does NOT touch the RL
dataplane (it uses the existing frozen models + the existing generation API).

The FROZEN protocol (pinned here + recorded in every report): draw a fresh, fixed-N, fixed-seed
sample from the FINAL published model AND an identically-configured MATCHED-BASE sample, persist
both, and score each against a disjoint held-out reference:
  * heldout_nn_homing_mean   : mean nearest-neighbour ECFP4 Tanimoto (generated -> held-out)
  * heldout_exact_copy_rate  : fraction of generated whose InChIKey is IN the held-out set
  * training_exact_copy_rate : fraction whose InChIKey is IN the training reference
  * validity, unique_frac, int_diversity
  * (scaffold runs) COMPLETE analyze() evidence for FINAL/BASE/comparator + numeric-only deltas
Records sha256 of: final model+vocab, base model+vocab, training reference, held-out reference,
and BOTH persisted sample files. `delta` = final - base. Contrast sets are scored but marked
contrast-only (Case A: moderate/oral cohorts).

Usage (wired into the launchers post-completion):
  python scripts/case_b_heldout_eval.py --final <pub>.pt --final-vocab <pub>.pt.vocab.json \
      --base BASE.pt --base-vocab BASE.vocab.json --heldout HELD.smi --training-ref TRAIN.smi \
      [--contrast moderate=contact_contrast_bands.smi --contrast oral=oral_strict.smi] \
      --out <pub>.pt.heldout_eval.json --samples-dir <pub_dir>
"""

import argparse
import hashlib
import json
import os
import random
import sys
import traceback
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

# ---- FROZEN evaluation protocol (pinned; recorded in every report) ----
FROZEN_N = 2000
FROZEN_SEED = 20260906
CHUNK = 32                                                   # deterministic generation chunk (bounded memory)
FROZEN_GEN = {'temperature': 1.0, 'top_k': 0, 'top_p': 1.0}   # max_length from the model


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _atomic_write_text(path, text):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, str(path))


def _chunked_generate(model, n, max_len):
    """Generate EXACTLY n SMILES in deterministic CHUNK-sized batches (bounded memory), preserving
    ONE continuous RNG stream (the caller seeds once, before this loop). Pure w.r.t. the model
    object -> fake-model-testable."""
    from chemiker.config import GenerationConfig
    smiles = []
    while len(smiles) < n:
        k = min(CHUNK, n - len(smiles))
        gc = GenerationConfig(num_samples=k, max_length=max_len, **FROZEN_GEN)
        out = model.generate(num_samples=k, generation_config=gc)
        smiles.extend(list(out.sequences)[:k])
    return smiles[:n]


def _read_smiles(path: Path):
    out = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith('#'):
            out.append(ln.split('\t')[0].split()[0])
    return out


# ---- defensive RDKit wrappers (blocker-B root cause) ------------------------------------------
# RDKit 2026.03.3 raises a catchable RuntimeError ("bad bond stereo" / Canon.cpp:362, and related
# invariant/parse/sanitize violations) on some MODEL-GENERATED molecules DURING canonicalization or
# fingerprinting. A single such molecule must NOT abort the whole report — catch it, count it as
# invalid/skipped, and continue. Pi 11:12 item 1: every skip is AUDITED (per-stage reason + a
# deterministic offending identifier), never silently erased. Deterministic + order-independent.
SKIP_AUDIT_CAP = 200                                         # cap the enumerated list; counts are exact


def _ident(smiles):
    return hashlib.sha1((smiles or '').encode('utf-8', 'replace')).hexdigest()[:12]


def _try_mol(smiles):
    """(mol, reason) — reason is None on success, else a stage-specific string."""
    if not smiles:
        return None, 'empty'
    try:
        m = Chem.MolFromSmiles(smiles)
        return (m, None) if m is not None else (None, 'unparseable')
    except Exception as ex:                                  # RDKit parse/sanitize invariant
        return None, f'parse:{type(ex).__name__}: {str(ex)[:120]}'


def _try_canon(mol):
    try:
        return Chem.MolToSmiles(mol), None
    except Exception as ex:                                  # bad bond stereo etc.
        return None, f'canonicalize:{type(ex).__name__}: {str(ex)[:120]}'


def _safe_mol(smiles):
    return _try_mol(smiles)[0]


def _safe_canon(smiles):
    m = _safe_mol(smiles)
    return _try_canon(m)[0] if m is not None else None


def _fp_ik(smiles, audit=None, index=None):
    m, reason = _try_mol(smiles)
    if m is None:
        if audit is not None:
            audit.record('parse', index, smiles, reason)
        return None, None, None
    try:
        return (AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048),
                Chem.MolToInchiKey(m), Chem.MolToSmiles(m))
    except Exception as ex:                                  # fingerprint / InChI-key stage
        if audit is not None:
            audit.record('fingerprint_inchi', index, smiles, f'{type(ex).__name__}: {str(ex)[:120]}')
        return None, None, None


class _SkipAudit:
    """Auditable per-stage skip log (Pi 11:12 item 1): exact per-stage counts + a capped, deterministic
    list of offending (index, identifier, reason). Never silently erases a failure."""
    def __init__(self, cap=SKIP_AUDIT_CAP):
        self.counts = {}
        self.items = []
        self.cap = cap
        self.n = 0

    def record(self, stage, index, smiles, reason):
        self.counts[stage] = self.counts.get(stage, 0) + 1
        self.n += 1
        if len(self.items) < self.cap:
            self.items.append({'index': index, 'stage': stage,
                               'ident_sha1_12': _ident(smiles), 'reason': reason})

    def summary(self):
        return {'n_skipped': self.n, 'stage_counts': dict(self.counts),
                'offending': self.items, 'truncated': self.n > len(self.items)}


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x not in (
        float('inf'), float('-inf'))


def _numeric_delta(a, b):
    """Elementwise a-b over ONLY the numeric metrics common to both (Pi Gate-3: never subtract
    booleans / lists / strings)."""
    return {k: a[k] - b[k] for k in a if _isnum(a.get(k)) and _isnum(b.get(k))}


def _require_comparator(comparator, comparator_vocab):
    """Pi Gate-3 item 1: a requested comparator MUST exist (model AND vocab). Absence is FATAL —
    never a silently recorded null block."""
    if comparator is None:
        return
    if not Path(comparator).exists():
        raise SystemExit(f'FATAL: comparator model required but absent: {comparator}')
    if not comparator_vocab or not Path(comparator_vocab).exists():
        raise SystemExit(f'FATAL: comparator vocab required but absent: {comparator_vocab}')


def _score(gen_smiles, heldout_fps, heldout_keys, train_keys=None):
    """Pure metrics for a generated SMILES list vs a held-out reference (fingerprints + InChIKeys),
    plus the training-set exact-copy rate. No model / GPU — unit-testable. Fingerprint/InChI-stage
    skips are audited (Pi 11:12 item 1) into 'skip_audit'."""
    audit = _SkipAudit()
    valid_fps, valid_keys, canon = [], [], []
    for i, s in enumerate(gen_smiles):
        fp, ik, cn = _fp_ik(s, audit=audit, index=i)
        if fp is not None:
            valid_fps.append(fp)
            valid_keys.append(ik)
            canon.append(cn)
    n_gen, n_valid = len(gen_smiles), len(valid_fps)
    nn = [max(DataStructs.BulkTanimotoSimilarity(fp, heldout_fps)) for fp in valid_fps] if heldout_fps else []
    exact = sum(1 for k in valid_keys if k in heldout_keys)
    train_exact = sum(1 for k in valid_keys if train_keys and k in train_keys)
    uniq = list(dict.fromkeys(canon))
    div_fps = [AllChem.GetMorganFingerprintAsBitVect(_safe_mol(s), 2, 2048)
               for s in uniq if _safe_mol(s) is not None]
    tot, cnt = 0.0, 0
    for i in range(len(div_fps)):
        for sim in DataStructs.BulkTanimotoSimilarity(div_fps[i], div_fps[i + 1:]):
            tot += (1.0 - sim)
            cnt += 1
    return {
        'n_generated': n_gen, 'n_valid': n_valid,
        'validity': (n_valid / n_gen) if n_gen else 0.0,
        'unique_frac': (len(set(canon)) / n_valid) if n_valid else 0.0,
        'int_diversity': (tot / cnt) if cnt else 0.0,
        'heldout_nn_homing_mean': (sum(nn) / len(nn)) if nn else 0.0,
        'heldout_exact_copy_rate': (exact / n_valid) if n_valid else 0.0,
        'training_exact_copy_rate': (train_exact / n_valid) if (n_valid and train_keys) else 0.0,
        'skip_audit': audit.summary(),
    }


def _heldout_fps_keys(path):
    fps, keys = [], set()
    for s in _read_smiles(path):
        fp, ik, _ = _fp_ik(s)
        if fp is not None:
            fps.append(fp)
            keys.add(ik)
    return fps, keys


def _generate(model_path, vocab_path, n, seed, samples_out: Path, device):
    """Fixed-seed/fixed-N chunked generation from a checkpoint pinned to `device`; persists the
    canonical SMILES sample ATOMICALLY. Returns (smiles_list, sample_sha256, max_len, gen_meta)."""
    import torch
    from chemiker.tokenizers import get_tokenizer
    from chemiker.tokenizers.base import Vocabulary
    from chemiker.models.transformer import TransformerGenerator
    tok = get_tokenizer('smiles', canonical=True, isomeric=True)
    tok.vocabulary = Vocabulary.load(str(vocab_path))
    dev = torch.device(device)
    model = TransformerGenerator.load(str(model_path), tok)
    model.to(dev)                                            # pin to the requested device
    max_len = getattr(model, 'max_seq_length', None) or getattr(
        getattr(model, 'config', None), 'max_seq_length', 192)
    # ONE fixed RNG stream for the WHOLE chunked generation (seed once, then chunk)
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    smiles = _chunked_generate(model, n, max_len)
    canon, audit = [], _SkipAudit()                          # per-stage skip audit (parse | canonicalize)
    for i, s in enumerate(smiles):
        m, reason = _try_mol(s)
        if m is None:
            audit.record('parse', i, s, reason)
            canon.append(s or '')                           # keep the raw token for the persisted sample
            continue
        c, reason = _try_canon(m)
        if c is None:                                        # bad-bond-stereo etc. -> skip, never abort
            audit.record('canonicalize', i, s, reason)
            canon.append(s or '')
        else:
            canon.append(c)
    _atomic_write_text(samples_out, '\n'.join(canon) + '\n')
    meta = {'device': str(dev), 'chunk': CHUNK, 'n_requested': n, 'n_generated': len(smiles),
            'skip_audit': audit.summary()}
    return smiles, _sha256(samples_out), max_len, meta


# Every scaffold-evidence key `_scaffold_metrics` must emit (Pi Gate-3 item 2: COMPLETE analyze()).
SCAFFOLD_METRIC_KEYS = (
    'scaffold_mean', 'scaffold_zero_frac', 'scaffold_one_frac', 'mean_sa', 'mean_mw',
    'corr_score_sa', 'corr_score_mw', 'scaffold_uniqueness', 'scaffold_int_diversity',
    'murcko_diversity', 'n_high_score', 'tiny_high_frac', 'gaming_fail', 'gaming_reasons',
    'top_structures',
)


def _scaffold_metrics(smiles, scaffold_set):
    """COMPLETE BRICS-fragment `analyze()` evidence for a sample (Pi Gate-3 item 2); {} when no
    scaffold set is supplied. gaming_fail (bool)/gaming_reasons (list)/top_structures (list) are
    NON-numeric and are excluded from deltas by _numeric_delta."""
    if scaffold_set is None:
        return {}
    from chemiker.rl.scaffold_gaming import analyze
    r = analyze(scaffold_set, smiles)
    return {'scaffold_mean': r.get('mean_score'), 'scaffold_zero_frac': r.get('zero_frac'),
            'scaffold_one_frac': r.get('one_frac'), 'mean_sa': r.get('mean_sa'),
            'mean_mw': r.get('mean_mw'), 'corr_score_sa': r.get('corr_score_sa'),
            'corr_score_mw': r.get('corr_score_mw'), 'scaffold_uniqueness': r.get('uniqueness'),
            'scaffold_int_diversity': r.get('int_diversity'),
            'murcko_diversity': r.get('murcko_diversity'), 'n_high_score': r.get('n_high_score'),
            'tiny_high_frac': r.get('tiny_high_frac'), 'gaming_fail': r.get('gaming_fail'),
            'gaming_reasons': r.get('gaming_reasons'), 'top_structures': r.get('top_structures'),
            'scaffold_skip_audit': r.get('skip_audit')}   # Pi 11:12 item 1: scaffold-stage skips


def evaluate_models(final, final_vocab, base, base_vocab, heldout, training_ref,
                    contrasts, out_json: Path, samples_dir: Path, device='cuda',
                    comparator=None, comparator_vocab=None, scaffolds=None) -> dict:
    samples_dir.mkdir(parents=True, exist_ok=True)
    # Pi Gate-3 item 1: a requested comparator MUST exist (model AND vocab) — FATAL if absent, so
    # a bad --comparator can never silently degrade to a recorded null.
    _require_comparator(comparator, comparator_vocab)
    held_fps, held_keys = _heldout_fps_keys(heldout)
    train_keys = None
    if training_ref and Path(training_ref).exists():
        _, train_keys = _heldout_fps_keys(training_ref)   # InChIKey set for the training copy rate
    scaffold_set = None
    if scaffolds and Path(scaffolds).exists():
        from chemiker.rag.scaffolds import BricsScaffoldSet
        frags = [ln.split('\t')[0].split()[0] for ln in Path(scaffolds).read_text().splitlines()
                 if ln.strip() and not ln.startswith('#')]
        scaffold_set = BricsScaffoldSet.from_scaffolds(frags, mode='overlap', min_frag_atoms=4)

    def _gen(model, vocab, tag):
        smi_path = samples_dir / (Path(out_json).stem + f'.{tag}_sample.smi')
        return _generate(model, vocab, FROZEN_N, FROZEN_SEED, smi_path, device)

    def _metrics(smiles):
        return {**_score(smiles, held_fps, held_keys, train_keys),
                **_scaffold_metrics(smiles, scaffold_set)}

    final_smiles, final_sample_sha, max_len, final_meta = _gen(final, final_vocab, 'final')
    base_smiles, base_sample_sha, _, base_meta = _gen(base, base_vocab, 'base')
    final_m, base_m = _metrics(final_smiles), _metrics(base_smiles)
    delta = _numeric_delta(final_m, base_m)   # numeric-only; never subtracts gaming_fail / lists

    # same-seed COMPARATOR vs the PUBLISHED no-scaffold Stage-2 checkpoint (Pi Gate-3 item 1/2).
    # Mandatory when requested — _require_comparator above already guaranteed both files exist.
    comparator_block = None
    if comparator:
        comp_smiles, comp_sha, _, comp_meta = _gen(comparator, comparator_vocab, 'comparator')
        comp_m = _metrics(comp_smiles)
        comparator_block = {
            'model': str(comparator), 'model_sha256': _sha256(Path(comparator)),
            'vocab': str(comparator_vocab), 'vocab_sha256': _sha256(Path(comparator_vocab)),
            'sample_sha256': comp_sha, 'generation_meta': comp_meta, 'metrics': comp_m,
            'delta_final_minus_comparator': _numeric_delta(final_m, comp_m),
        }

    contrast_out = {}
    for label, path in (contrasts or {}).items():
        c_fps, c_keys = _heldout_fps_keys(path)
        contrast_out[label] = {
            'contrast_only': True, 'reference': str(path), 'reference_sha256': _sha256(Path(path)),
            'final': _score(final_smiles, c_fps, c_keys, train_keys),
            'base': _score(base_smiles, c_fps, c_keys, train_keys),
        }

    report = {
        'report_kind': 'held-out homing FINAL vs BASE (+ same-seed no-scaffold comparator); '
                       'REPORTING ONLY — not a reward/efficacy claim',
        'frozen_protocol': {'n': FROZEN_N, 'seed': FROZEN_SEED, 'chunk': CHUNK,
                            'generation': FROZEN_GEN, 'max_length_used': max_len, 'device': device},
        'generation_meta': {'final': final_meta, 'base': base_meta},
        'sha256': {
            'final_model': _sha256(Path(final)), 'final_vocab': _sha256(Path(final_vocab)),
            'base_model': _sha256(Path(base)), 'base_vocab': _sha256(Path(base_vocab)),
            'training_reference': _sha256(Path(training_ref)) if training_ref else None,
            'heldout_reference': _sha256(Path(heldout)),
            'scaffolds': _sha256(Path(scaffolds)) if (scaffolds and Path(scaffolds).exists()) else None,
            'final_sample': final_sample_sha, 'base_sample': base_sample_sha,
        },
        'heldout_reference': str(heldout), 'training_reference': str(training_ref),
        'final': final_m, 'base': base_m, 'delta_final_minus_base': delta,
        'comparator_no_scaffold': comparator_block,
        'contrast_only': contrast_out,
    }
    _atomic_write_text(out_json, json.dumps(report, indent=2))
    return report


def mark_incomplete(out_json: Path, samples_dir: Path, exc: BaseException):
    """A crashed report is NEVER silently mistaken for a missing/optional one (blocker-B containment
    gap): write a `<out>.INCOMPLETE.json` marker and quarantine whatever partial artifacts exist."""
    out_json = Path(out_json)
    stem = out_json.stem                                     # e.g. rl_uv_scaffold.pt.heldout_eval
    qdir = Path(samples_dir) / ('quarantine_' + stem)
    qdir.mkdir(parents=True, exist_ok=True)
    moved = []
    partials = list(Path(samples_dir).glob(stem + '.*_sample.smi'))
    if out_json.exists():
        partials.append(out_json)
    for f in partials:
        try:
            dest = qdir / f.name
            os.replace(str(f), str(dest))
            moved.append(str(dest))
        except OSError:
            pass
    marker = {'status': 'REPORT_INCOMPLETE', 'error_type': type(exc).__name__,
              'error': str(exc)[:2000], 'traceback': traceback.format_exc()[:4000],
              'quarantined': moved, 'quarantine_dir': str(qdir)}
    _atomic_write_text(str(out_json) + '.INCOMPLETE.json', json.dumps(marker, indent=2))
    return marker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--final', required=True); p.add_argument('--final-vocab', required=True)
    p.add_argument('--base', required=True); p.add_argument('--base-vocab', required=True)
    p.add_argument('--heldout', required=True); p.add_argument('--training-ref', default=None)
    p.add_argument('--contrast', action='append', default=[], help='label=path (contrast-only)')
    p.add_argument('--out', required=True); p.add_argument('--samples-dir', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--comparator', default=None, help='published no-scaffold Stage-2 checkpoint')
    p.add_argument('--comparator-vocab', default=None)
    p.add_argument('--scaffolds', default=None, help='mined BRICS fragments for score distributions')
    args = p.parse_args()
    contrasts = dict(c.split('=', 1) for c in args.contrast)
    samples_dir = Path(args.samples_dir) if args.samples_dir else Path(args.out).parent
    try:
        rep = evaluate_models(args.final, args.final_vocab, args.base, args.base_vocab,
                              args.heldout, args.training_ref, contrasts, Path(args.out), samples_dir,
                              device=args.device, comparator=args.comparator,
                              comparator_vocab=args.comparator_vocab, scaffolds=args.scaffolds)
    except BaseException as exc:                             # report-step crash -> INCOMPLETE + quarantine
        m = mark_incomplete(Path(args.out), samples_dir, exc)
        print(json.dumps({'status': 'REPORT_INCOMPLETE', 'error': m['error'],
                          'quarantine_dir': m['quarantine_dir']}), file=sys.stderr)
        raise SystemExit(70)
    print(json.dumps({'final': rep['final'], 'base': rep['base'],
                      'delta': rep['delta_final_minus_base']}, indent=2))


if __name__ == '__main__':
    main()
