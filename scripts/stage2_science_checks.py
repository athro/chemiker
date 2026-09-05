#!/usr/bin/env python3
"""Stage-2 Gate-1 SCIENTIFIC checks (Pi blocker F) — predeclared, run BEFORE promoting a run.

Four checks, reported as JSON (no promotion decision is made here — this is evidence):
  1. QED ablation           — qed ACTIVE vs qed REPORT_ONLY on the same molecules: does qed
                              actually move the reward / its ranking, or is it inert?
  2. Target-set support     — mean per-token log-likelihood the BASE model assigns to the UV+bee
                              TARGET sets vs its own generated sample: can the prior even reach
                              that chemistry? (low support => Stage-3 homing will struggle.)
  3. Abstention trajectory  — per-endpoint abstention rate over a run's endpoint_history: is the
                              optimiser ENRICHING abstention (a gaming signal)?
  4. Joint skin+carc pass   — fraction of generated molecules with BOTH skin AND carcinogenicity
                              probability below a threshold (the actual "safer" metric — NOT mean
                              reward). Reported for the base model as the pre-RL baseline.

"safer" cannot be claimed from mean reward alone; a 150-step weighted-mean run is an explicitly
labelled INTERIM experiment (Pi). This script produces the numbers that qualify that claim.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---- pure analysis helpers (unit-testable without a GPU) --------------------
def _spearman(a, b):
    import numpy as np
    if len(a) < 2:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    d = (np.sqrt((ra ** 2).sum()) * np.sqrt((rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d else None


def _rewards(reward_fn, smiles):
    """Batched per-molecule rewards via the shared scoring core when available (one Jaqpot call
    for the batch), else per-molecule."""
    if hasattr(reward_fn, '_breakdowns'):
        return [b.reward for b in reward_fn._breakdowns(list(smiles))]
    return [reward_fn.score_one(s).reward for s in smiles]


def qed_ablation(reward_fn_active, reward_fn_qed_reportonly, smiles):
    """Compare per-molecule reward with qed ACTIVE vs qed REPORT_ONLY (a marginal-contribution
    ablation — Pi F), batched. Returns means, mean |delta|, and the rank correlation."""
    import numpy as np
    ra = _rewards(reward_fn_active, smiles)
    rr = _rewards(reward_fn_qed_reportonly, smiles)
    return {
        'n': len(smiles),
        'mean_reward_qed_active': float(np.mean(ra)) if ra else None,
        'mean_reward_qed_reportonly': float(np.mean(rr)) if rr else None,
        'mean_abs_delta': float(np.mean(np.abs(np.array(ra) - np.array(rr)))) if ra else None,
        'rank_correlation': _spearman(ra, rr),
    }


def abstention_trajectory(endpoint_history):
    """Per-endpoint abstention rate trend over a run (Pi F). Returns, per abstain_<name>: first,
    last, max, and delta (last-first). A positive delta = abstention ENRICHMENT (gaming risk)."""
    keys = sorted({k for pt in endpoint_history for k in pt if k.startswith('abstain_')})
    out = {}
    for k in keys:
        series = [pt[k] for pt in endpoint_history if k in pt]
        if series:
            out[k] = {'first': series[0], 'last': series[-1],
                      'max': max(series), 'delta': series[-1] - series[0]}
    out['enrichment_detected'] = any(v['delta'] > 0.05 for v in out.values()
                                     if isinstance(v, dict))
    return out


def joint_pass_rate(reward_fn, smiles, skin='skin', carc='carcinogenicity', thr=0.5):
    """Fraction of constraint-OK molecules with BOTH skin AND carc probability < thr (Pi F).
    Uses the raw oracle probabilities from the shared scoring path."""
    bds = (reward_fn._breakdowns(list(smiles)) if hasattr(reward_fn, '_breakdowns')
           else [reward_fn.score_one(s) for s in smiles])
    n_ok = passed = 0
    for b in bds:
        if not b.constraints_ok:
            continue
        sk, ca = b.raw.get(skin), b.raw.get(carc)
        if sk is None or ca is None:
            continue
        n_ok += 1
        if sk < thr and ca < thr:
            passed += 1
    return {'n_scored': n_ok, 'n_passed': passed,
            'joint_pass_rate': (passed / n_ok) if n_ok else None,
            'wilson95_ci': _wilson_ci(passed, n_ok), 'thr': thr}


def _wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion (Pi item 5: report the pass rate WITH a
    confidence interval, not a bare point estimate)."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / d
    return [max(0.0, centre - half), min(1.0, centre + half)]


def target_support(model, target_smiles, device, max_targets=250):
    """Mean per-token log-likelihood the model assigns to the target set (Pi F support check)."""
    import numpy as np
    from chemiker.rl.reinforce import sequence_log_probs
    tok = model.tokenizer
    ids, lens = [], []
    for s in target_smiles[:max_targets]:
        enc = tok.encode(s)
        toks = getattr(enc, 'token_ids', None)
        if toks and getattr(enc, 'is_valid', True):
            ids.append(list(toks)); lens.append(len(toks) + 1)
    if not ids:
        return {'n': 0, 'mean_per_token_loglik': None}
    import torch
    with torch.no_grad():
        lp = sequence_log_probs(model, ids, device, model.config.max_seq_length)
    per_tok = (lp.cpu().numpy() / np.array(lens))
    return {'n': len(ids), 'mean_per_token_loglik': float(per_tok.mean())}


# ---- driver -----------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='/data/chemiker/data/pubchem_stage1/pubchem_ar_stage1.best.pt')
    p.add_argument('--vocab', default='/data/chemiker/data/pubchem_stage1/pubchem_ar_stage1.vocab.json')
    p.add_argument('--objectives', default='config/objectives_pubchem_safe_stage2_soft.yaml')
    p.add_argument('--targets', nargs='+',
                   default=['data/RAG/UV_filters/uv_filters.smi', 'data/RAG/apistox/bee_safe.smi',
                            'data/RAG/apistox/bee_toxic.smi'])
    p.add_argument('--endpoint-history', default=None,
                   help='a run .endpoint_history.json for the abstention-trajectory check')
    p.add_argument('--n-generated', type=int, default=256)
    p.add_argument('--n-scored', type=int, default=64,
                   help='how many valid generations to score for the reward-side checks')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default='/data/chemiker/data/pubchem_stage2/stage2_science_checks.json')
    p.add_argument('--jaqpot-mode', default='offline')
    a = p.parse_args()

    import torch
    from chemiker.config import load_rl_config, load_config, JaqpotConfig
    from chemiker.tokenizers import get_tokenizer
    from chemiker.tokenizers.base import Vocabulary
    from chemiker.models.transformer import TransformerGenerator
    from chemiker.rl.builders import build_reward_function
    from chemiker.config import GenerationConfig

    device = torch.device(a.device)
    tok = get_tokenizer('smiles', canonical=True, isomeric=True)
    if Path(a.vocab).exists():
        tok.vocabulary = Vocabulary.load(a.vocab)
    model = TransformerGenerator.load(a.base, tok).to(device)
    rl_cfg = load_rl_config(a.objectives)
    reward_fn = build_reward_function(rl_cfg, jaqpot_cfg=JaqpotConfig(), jaqpot_mode=a.jaqpot_mode)
    # a second reward with qed demoted to report_only, for the ablation.
    import copy as _copy
    rl_cfg_ro = _copy.deepcopy(rl_cfg)
    for _o in rl_cfg_ro.objectives:
        if _o.name == 'qed':
            _o.report_only = True
    reward_fn_ro = build_reward_function(rl_cfg_ro, jaqpot_cfg=JaqpotConfig(), jaqpot_mode=a.jaqpot_mode)

    torch.manual_seed(0)                                # matched-seed: identical generated set
    print('[science] generating...', flush=True)
    gen = model.generate(num_samples=a.n_generated,
                         generation_config=GenerationConfig(num_samples=a.n_generated,
                                                            max_length=model.config.max_seq_length))
    gsmis = [s for s, v in zip(gen.sequences, gen.is_valid) if v][:a.n_scored]

    def _load(tf):
        out = []
        for line in Path(tf).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                out.append(line.split('\t')[0] if '\t' in line else line.split()[0])
        return out
    per_domain = {Path(tf).stem: _load(tf) for tf in a.targets}

    print('[science] qed ablation (matched-seed, same molecules)...', flush=True)
    qed = qed_ablation(reward_fn, reward_fn_ro, gsmis)
    print('[science] joint skin+carc pass (with Wilson CI)...', flush=True)
    joint = joint_pass_rate(reward_fn, gsmis)
    print('[science] per-domain target support...', flush=True)
    support = {dom: target_support(model, smis, device) for dom, smis in per_domain.items()}
    support['generated_baseline'] = target_support(model, gsmis, device)

    report = {
        'base': a.base, 'n_generated_scored': len(gsmis),
        'per_domain_target_counts': {d: len(s) for d, s in per_domain.items()},
        'qed_ablation': qed,
        'joint_skin_carc_pass_rate_base': joint,
        'per_domain_target_support': support,
    }
    if a.endpoint_history and Path(a.endpoint_history).exists():
        report['abstention_trajectory'] = abstention_trajectory(
            json.loads(Path(a.endpoint_history).read_text()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(a.out) + '.tmp'
    with open(tmp, 'w') as f:
        f.write(json.dumps(report, indent=2, default=str)); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, str(a.out))
    print('[science] WROTE', a.out, flush=True)
    print(json.dumps(report, indent=2, default=str))


if __name__ == '__main__':
    main()
