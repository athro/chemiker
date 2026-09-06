#!/usr/bin/env python3
"""
Held-out FINAL-vs-BASE evaluation report (wispa-Pi launch-patch items 1-2). REPORTING ONLY —
this is a post-run report, NOT a reward term, NOT efficacy evidence, and it does NOT touch the RL
dataplane (it uses the existing frozen models + the existing generation API).

The FROZEN protocol (pinned here + recorded in every report): draw a fresh, fixed-N, fixed-seed
sample from the FINAL published model AND an identically-configured MATCHED-BASE sample, persist
both, and score each against a disjoint held-out reference:
  * heldout_nn_homing_mean : mean nearest-neighbour ECFP4 Tanimoto (generated -> held-out)
  * exact_copy_rate        : fraction of generated whose InChIKey is IN the held-out set
  * validity, unique_frac, int_diversity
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


def _fp_ik(smiles):
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None, None, None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), Chem.MolToInchiKey(m), Chem.MolToSmiles(m)


def _score(gen_smiles, heldout_fps, heldout_keys):
    """Pure metrics for a generated SMILES list vs a held-out reference (fingerprints + InChIKeys).
    No model / GPU — unit-testable."""
    valid_fps, valid_keys, canon = [], [], []
    for s in gen_smiles:
        fp, ik, cn = _fp_ik(s)
        if fp is not None:
            valid_fps.append(fp)
            valid_keys.append(ik)
            canon.append(cn)
    n_gen, n_valid = len(gen_smiles), len(valid_fps)
    nn = [max(DataStructs.BulkTanimotoSimilarity(fp, heldout_fps)) for fp in valid_fps] if heldout_fps else []
    exact = sum(1 for k in valid_keys if k in heldout_keys)
    uniq = list(dict.fromkeys(canon))
    div_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in uniq]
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
        'exact_copy_rate': (exact / n_valid) if n_valid else 0.0,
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
    canon = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if s else None
        canon.append(Chem.MolToSmiles(m) if m is not None else (s or ''))
    _atomic_write_text(samples_out, '\n'.join(canon) + '\n')
    meta = {'device': str(dev), 'chunk': CHUNK, 'n_requested': n, 'n_generated': len(smiles)}
    return smiles, _sha256(samples_out), max_len, meta


def _scaffold_metrics(smiles, scaffold_set):
    """BRICS-fragment score distribution + SA + Murcko diversity for a sample (Pi Gate-1 item 3);
    {} when no scaffold set is supplied."""
    if scaffold_set is None:
        return {}
    from chemiker.rl.scaffold_gaming import analyze
    r = analyze(scaffold_set, smiles)
    return {'scaffold_mean': r.get('mean_score'), 'scaffold_zero_frac': r.get('zero_frac'),
            'scaffold_one_frac': r.get('one_frac'), 'mean_sa': r.get('mean_sa'),
            'murcko_diversity': r.get('murcko_diversity'), 'gaming_fail': r.get('gaming_fail')}


def evaluate_models(final, final_vocab, base, base_vocab, heldout, training_ref,
                    contrasts, out_json: Path, samples_dir: Path, device='cuda',
                    comparator=None, comparator_vocab=None, scaffolds=None) -> dict:
    samples_dir.mkdir(parents=True, exist_ok=True)
    held_fps, held_keys = _heldout_fps_keys(heldout)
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
        return {**_score(smiles, held_fps, held_keys), **_scaffold_metrics(smiles, scaffold_set)}

    final_smiles, final_sample_sha, max_len, final_meta = _gen(final, final_vocab, 'final')
    base_smiles, base_sample_sha, _, base_meta = _gen(base, base_vocab, 'base')
    final_m, base_m = _metrics(final_smiles), _metrics(base_smiles)
    delta = {k: final_m[k] - base_m[k] for k in final_m
             if isinstance(final_m.get(k), (int, float)) and isinstance(base_m.get(k), (int, float))}

    # same-seed COMPARATOR vs the PUBLISHED no-scaffold Stage-2 checkpoint (Pi Gate-1 item 3).
    # Optional + graceful: absent until that no-scaffold run is published.
    comparator_block = None
    if comparator and Path(comparator).exists() and comparator_vocab and Path(comparator_vocab).exists():
        comp_smiles, comp_sha, _, comp_meta = _gen(comparator, comparator_vocab, 'comparator')
        comp_m = _metrics(comp_smiles)
        comparator_block = {
            'model': str(comparator), 'model_sha256': _sha256(Path(comparator)),
            'sample_sha256': comp_sha, 'generation_meta': comp_meta, 'metrics': comp_m,
            'delta_final_minus_comparator': {
                k: final_m[k] - comp_m[k] for k in final_m
                if isinstance(final_m.get(k), (int, float)) and isinstance(comp_m.get(k), (int, float))},
        }
    elif comparator:
        comparator_block = {'model': str(comparator), 'status': 'comparator_absent',
                            'note': 'published no-scaffold Stage-2 checkpoint not present yet'}

    contrast_out = {}
    for label, path in (contrasts or {}).items():
        c_fps, c_keys = _heldout_fps_keys(path)
        contrast_out[label] = {
            'contrast_only': True, 'reference': str(path), 'reference_sha256': _sha256(Path(path)),
            'final': _score(final_smiles, c_fps, c_keys),
            'base': _score(base_smiles, c_fps, c_keys),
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
    rep = evaluate_models(args.final, args.final_vocab, args.base, args.base_vocab,
                          args.heldout, args.training_ref, contrasts, Path(args.out), samples_dir,
                          device=args.device, comparator=args.comparator,
                          comparator_vocab=args.comparator_vocab, scaffolds=args.scaffolds)
    print(json.dumps({'final': rep['final'], 'base': rep['base'],
                      'delta': rep['delta_final_minus_base']}, indent=2))


if __name__ == '__main__':
    main()
