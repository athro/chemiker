#!/usr/bin/env python3
"""
Assertion + manifest for the Case-B all-soft matching smoke (wispa-Pi 2026-09-05 P1c).

Reads the tiny 5-step finetune run's COMPLETE manifest + the all-soft objective YAML and
asserts the plumbing Pi asked the smoke to prove, then writes a smoke_manifest.json and
exits 0 (PASS) / 1 (FAIL). Pure stdlib + config load — no torch — so it is unit-testable
on wispa against a fabricated manifest.

Checks:
  * inner run COMPLETE; base+vocab identity recorded (base loaded)
  * final validity >= min-validity (default 0.9 over the 50-sample eval)
  * mean_reward finite; NO NaN/Inf anywhere in the after-eval
  * report-only diagnostic des_largest_conjugated_system PRESENT but NOT an active objective
    (n_active_objectives excludes it), i.e. present-but-not-scored (§5.1d)
  * every ACTIVE objective declares abstain_on_fail:false (R5)
  * a checkpoint (.ckpt.pt) or the model .pt was written
"""

import json
import math
import sys
from pathlib import Path

from chemiker.config import load_rl_config


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def check(model_path: str, objectives_yaml: str, manifest_out: str,
          min_validity: float = 0.9, *, expect_active: int = 8, rag_term: str = 'uv',
          report_only=('largest_conjugated_system',),
          require_endpoints=('skin', 'carcinogenicity'),
          min_coverage: float = 0.95, min_unique: float = 0.20,
          smoke_label: str = 'case_b_uv_all_soft',
          scaffold_term: str = None, scaffolds_path: str = None,
          expected_step_size: int = 32) -> int:
    """Generic all-soft matching-smoke assertion (Case B defaults: uv RAG + lcs report-only).
    Case A passes rag_term='bee', report_only=(). Enforces the SAME endpoint contract as the
    launcher (Pi blocker 5): each required endpoint must emit finite des_/raw_/abstain_/ad_ with
    coverage>=min_coverage, and the final eval must carry unique_frac>=min_unique."""
    report_only = list(report_only)
    require_endpoints = list(require_endpoints)
    model = Path(model_path)
    comp = Path(str(model) + '.COMPLETE.json')
    ckpt = Path(str(model) + '.ckpt.pt')
    checks = {}

    def record(name, ok, detail=''):
        checks[name] = {'ok': bool(ok), 'detail': detail}

    # config-side: report_only + abstain_on_fail:false + all-soft
    cfg = load_rl_config(objectives_yaml)
    active = [o for o in cfg.objectives if not o.report_only]
    ro = [o.name for o in cfg.objectives if o.report_only]
    record('report_only_matches', ro == report_only, f'report_only={ro} (want {report_only})')
    record('abstain_off_everywhere', all(o.abstain_on_fail is False for o in cfg.objectives))
    record('no_hard_constraints', cfg.constraints == [] and cfg.no_radicals is False)
    record('reward_built_active_count', len(active) == expect_active,
           f'{len(active)} active objectives (want {expect_active})')

    # run-side: the COMPLETE manifest
    if not comp.exists():
        record('run_complete', False, f'missing {comp.name}')
        return _emit(manifest_out, checks, model_path, smoke_label)
    man = json.loads(comp.read_text())
    record('run_complete', man.get('status') == 'COMPLETE', man.get('status'))
    ident = man.get('run_identity') or {}
    record('base_loaded', bool(ident.get('base_sha256')), 'base sha in run_identity')
    record('vocab_loaded', bool(ident.get('vocab_sha256')), 'vocab sha in run_identity')

    after = man.get('after_eval') or {}
    record('validity_ge_min', _finite(after.get('validity')) and after['validity'] >= min_validity,
           f"validity={after.get('validity')} (min {min_validity})")
    record('mean_reward_finite', _finite(after.get('mean_reward')),
           f"mean_reward={after.get('mean_reward')}")
    record('no_nan_in_eval', all(_finite(v) for v in after.values() if isinstance(v, (int, float))))
    # report-only present-but-not-scored: emitted in eval, excluded from active count
    record('report_only_emitted', all(f'des_{r}' in after for r in report_only),
           f'report_only terms in eval: {report_only}')
    record('report_only_not_active', after.get('n_active_objectives') == expect_active,
           f"n_active_objectives={after.get('n_active_objectives')} (want {expect_active})")
    # RAG homing term fired
    record('rag_term_fired', f'des_{rag_term}' in after, f'des_{rag_term} in eval')
    # ENDPOINT CONTRACT (blocker 5): finite des_/raw_/abstain_/ad_ + coverage for each endpoint
    for ep in require_endpoints:
        fields_ok = all(_finite(after.get(f'{pfx}{ep}')) for pfx in ('des_', 'raw_', 'abstain_', 'ad_'))
        record(f'endpoint_{ep}_observable', fields_ok,
               f'des/raw/abstain/ad_{ep} finite: {fields_ok}')
        cov = (1.0 - after[f'abstain_{ep}']) if _finite(after.get(f'abstain_{ep}')) else None
        record(f'endpoint_{ep}_coverage', cov is not None and cov >= min_coverage,
               f'coverage={cov} (min {min_coverage})')
    # uniqueness/diversity field present + above floor (fixed-N final eval)
    record('unique_frac_present_and_ge', _finite(after.get('unique_frac'))
           and after['unique_frac'] >= min_unique, f"unique_frac={after.get('unique_frac')} (min {min_unique})")
    record('int_diversity_present', _finite(after.get('int_diversity')),
           f"int_diversity={after.get('int_diversity')}")
    # --- SCAFFOLD arm anti-gaming smoke gate (Pi 2538): FAIL-CLOSED + per-step + last-step ---
    if scaffold_term:
        before = man.get('before_eval') or {}
        # require finite des_ AND raw_ scaffold in BOTH before and after evals (item 2)
        record(f'{scaffold_term}_before_after_finite',
               all(_finite(d.get(f'{p}_{scaffold_term}'))
                   for d in (before, after) for p in ('des', 'raw')),
               f"before des/raw={before.get(f'des_{scaffold_term}')}/{before.get(f'raw_{scaffold_term}')} "
               f"after des/raw={after.get(f'des_{scaffold_term}')}/{after.get(f'raw_{scaffold_term}')}")
        if scaffolds_path:
            rep = _scaffold_gaming_report(model, scaffolds_path, expected_step_size)
            # ONE fail-closed gate: RED unless the last-step distribution is fully finite, non-empty
            # and not flagged as gamed (missing/unreadable data -> RED).
            record('scaffold_gaming_gate_ok', rep.get('gate_ok') is True,
                   f"reasons={rep.get('gate_reasons')} last_step={rep.get('last_step')}")
            # preserve top structures + full per-step / first-vs-last distributions for review
            Path(manifest_out + '.scaffold_gaming.json').write_text(json.dumps(rep, indent=2, default=str))
    record('ckpt_or_model_written', ckpt.exists() or model.exists(),
           f'ckpt={ckpt.exists()} model={model.exists()}')
    return _emit(manifest_out, checks, model_path, smoke_label)


# metrics that MUST be finite for the gate to pass (correlations may be null when a variable is constant)
_GATE_FINITE = ('mean_score', 'zero_frac', 'one_frac', 'mean_sa', 'mean_mw',
                'uniqueness', 'int_diversity', 'murcko_diversity')


def _scaffold_gaming_report(model: Path, scaffolds_path: str, expected_step_size: int = 32) -> dict:
    """FAIL-CLOSED gaming gate: group presentations by step, track TOTAL and VALID rows per step,
    keep all-step diagnostics, and gate on the LAST completed step. RED unless the terminal step has
    EXACTLY `expected_step_size` presentations, terminal validity >= 0.90, non-empty top structures,
    finite distribution values and is not flagged as gamed. Missing/unreadable presentations = RED."""
    from chemiker.rag.scaffolds import BricsScaffoldSet
    from chemiker.rl.scaffold_gaming import analyze
    frags = [ln.split('\t')[0].split()[0] for ln in Path(scaffolds_path).read_text().splitlines()
             if ln.strip() and not ln.startswith('#')]
    bss = BricsScaffoldSet.from_scaffolds(frags, mode='overlap', min_frag_atoms=4)

    pres = Path(str(model) + '.presentations.jsonl')
    if not pres.exists():
        return {'gate_ok': False, 'gate_reasons': ['presentations file missing (RED)'], 'per_step': {}}
    total_by_step, smiles_by_step = {}, {}
    try:
        for ln in pres.read_text().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            st = row.get('step')
            total_by_step[st] = total_by_step.get(st, 0) + 1     # EVERY presentation row (incl invalid)
            s = row.get('smiles')
            if s:
                smiles_by_step.setdefault(st, []).append(s)
    except Exception as e:
        return {'gate_ok': False, 'gate_reasons': [f'presentations unreadable: {e} (RED)'], 'per_step': {}}
    if not total_by_step:
        return {'gate_ok': False, 'gate_reasons': ['no presentations (RED)'], 'per_step': {}}

    steps = sorted(k for k in total_by_step if k is not None)
    if not steps:                                    # no step field -> whole set is one step
        total_by_step = {0: sum(total_by_step.values())}
        smiles_by_step = {0: [s for v in smiles_by_step.values() for s in v]}
        steps = [0]

    per_step = {}
    for st in steps:
        a = analyze(bss, smiles_by_step.get(st, []))
        total = total_by_step[st]
        nvalid = a.get('n_valid', 0)
        per_step[str(st)] = {**a, 'total_presentations': total, 'n_valid': nvalid,
                             'n_invalid': total - nvalid,
                             'validity': (nvalid / total) if total else 0.0}
    last, first = per_step[str(steps[-1])], per_step[str(steps[0])]

    reasons = []
    if last['total_presentations'] != expected_step_size:
        reasons.append(f'terminal step has {last["total_presentations"]} presentations != '
                       f'expected {expected_step_size} (RED)')
    if last['validity'] < 0.90:
        reasons.append(f'terminal validity {last["validity"]:.3f} < 0.90 (RED)')
    if last['n_valid'] <= 0:
        reasons.append('terminal step has no valid molecules (RED)')
    if not last.get('top_structures'):
        reasons.append('terminal step has empty top structures (RED)')
    for k in _GATE_FINITE:
        v = last.get(k)
        if not (isinstance(v, (int, float)) and v == v and v not in (float('inf'), float('-inf'))):
            reasons.append(f'non-finite {k} in terminal step (RED)')
    if last.get('gaming_fail'):
        reasons.extend('terminal-step gaming: ' + r for r in last.get('gaming_reasons', []))
    return {
        'gate_ok': not reasons, 'gate_reasons': reasons, 'expected_step_size': expected_step_size,
        'last_step': steps[-1], 'first_step': steps[0],
        'terminal_counts': {'total': last['total_presentations'], 'valid': last['n_valid'],
                            'invalid': last['n_invalid'], 'validity': last['validity']},
        'first_vs_last': {'first': {k: first.get(k) for k in _GATE_FINITE},
                          'last': {k: last.get(k) for k in _GATE_FINITE}},
        'last': last, 'per_step': per_step,
    }


def _emit(manifest_out: str, checks: dict, model_path: str, smoke_label: str) -> int:
    passed = all(c['ok'] for c in checks.values())
    manifest = {'smoke': smoke_label, 'model': model_path,
                'status': 'PASS' if passed else 'FAIL', 'checks': checks}
    Path(manifest_out).write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    for name, c in checks.items():
        if not c['ok']:
            print(f'FAIL: {name}: {c["detail"]}', file=sys.stderr)
    return 0 if passed else 1


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description='All-soft matching-smoke assertion + manifest.')
    p.add_argument('model'); p.add_argument('objectives'); p.add_argument('manifest_out')
    p.add_argument('--min-validity', type=float, default=0.9)
    p.add_argument('--expect-active', type=int, default=8)
    p.add_argument('--rag-term', default='uv')
    p.add_argument('--report-only', action='append', default=None,
                   help='report-only term name(s); repeat, or omit for the Case-B default')
    p.add_argument('--no-report-only', action='store_true',
                   help='config has no report-only diagnostic (e.g. Case A)')
    p.add_argument('--require-endpoint', action='append', default=None)
    p.add_argument('--min-coverage', type=float, default=0.95)
    p.add_argument('--min-unique', type=float, default=0.20)
    p.add_argument('--smoke-label', default='case_b_uv_all_soft')
    p.add_argument('--scaffold-term', default=None, help='scaffold objective name (e.g. uv_scaffold)')
    p.add_argument('--scaffolds', default=None, help='mined BRICS fragment file for the gaming report')
    p.add_argument('--expected-step-size', type=int, default=32,
                   help='exact terminal-step presentation count (= RL batch size)')
    args = p.parse_args(argv if argv is not None else sys.argv[1:])
    if args.no_report_only:
        report_only = []
    elif args.report_only is not None:
        report_only = args.report_only
    else:
        report_only = ['largest_conjugated_system']
    endpoints = args.require_endpoint if args.require_endpoint is not None \
        else ['skin', 'carcinogenicity']
    return check(args.model, args.objectives, args.manifest_out, min_validity=args.min_validity,
                 expect_active=args.expect_active, rag_term=args.rag_term,
                 report_only=report_only, require_endpoints=endpoints,
                 min_coverage=args.min_coverage, min_unique=args.min_unique,
                 smoke_label=args.smoke_label, scaffold_term=args.scaffold_term,
                 scaffolds_path=args.scaffolds, expected_step_size=args.expected_step_size)


if __name__ == '__main__':
    raise SystemExit(main())
