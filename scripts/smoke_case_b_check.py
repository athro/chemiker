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
          report_only=('largest_conjugated_system',)) -> int:
    """Generic all-soft matching-smoke assertion (Case B defaults: uv RAG + lcs report-only).
    Case A passes rag_term='bee', report_only=()."""
    report_only = list(report_only)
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
        return _emit(manifest_out, checks, model_path)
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
    record('ckpt_or_model_written', ckpt.exists() or model.exists(),
           f'ckpt={ckpt.exists()} model={model.exists()}')
    return _emit(manifest_out, checks, model_path)


def _emit(manifest_out: str, checks: dict, model_path: str) -> int:
    passed = all(c['ok'] for c in checks.values())
    manifest = {'smoke': 'case_b_uv_all_soft', 'model': model_path,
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
    args = p.parse_args(argv if argv is not None else sys.argv[1:])
    if args.no_report_only:
        report_only = []
    elif args.report_only is not None:
        report_only = args.report_only
    else:
        report_only = ['largest_conjugated_system']
    return check(args.model, args.objectives, args.manifest_out, min_validity=args.min_validity,
                 expect_active=args.expect_active, rag_term=args.rag_term,
                 report_only=report_only)


if __name__ == '__main__':
    raise SystemExit(main())
