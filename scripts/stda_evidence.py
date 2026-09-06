#!/usr/bin/env python3
"""
sTDA pilot EVIDENCE-PACKAGE assembler (Pi 2856). PURE read-only post-processing of the pilot's 21
per-molecule JSONs + aggregate.json + run_manifest.json. It runs NO sTDA/xtb, changes no input, and
writes only under <pilot>/evidence/. Deterministic; no network.

Produces Pi's list: SHA256SUMS + full aggregate SHA + echoed run-manifest pins; per-molecule/species/
conformer convergence (+ the exact failing stage for the 2 triazones); timing/thermal; per-sigma
spectral quantities (UVA/UVB integrals, absorbance-weighted mean nm, and the DISCRETE f-weighted mean
reported SEPARATELY); and cross-sigma Spearman AND Kendall rank correlations + top-k overlap + rank
reversals over the finite molecules (the 2 nulls EXCLUDED, not imputed).
"""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

SIGMAS = ['0.2', '0.3', '0.4']
# lead spectral quantities to rank molecules by, per sigma (band-ratio led; wavelengths + Sigma-f)
LEAD_METRICS = ['uva_uvb_ratio', 'absorbance_weighted_mean_nm', 'sum_f_above_340', 'lambda_c_nm',
                'uva_integral', 'uvb_integral']
STAGE_KEYS = ['conformer', 'xtb_opt', 'xtb4stda', 'stda']


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _finite(x):
    return isinstance(x, (int, float)) and np.isfinite(x)


def _failing_stage(mol):
    """Exact failing stage from a per-molecule record. species==[] / n_species_attempted==0 means
    NO QM ran -> the failure is at conformer-generation / species enumeration."""
    if mol.get('n_species_attempted', 0) == 0 and not mol.get('species'):
        return {'stage': 'conformer_generation/species_enumeration',
                'detail': 'zero species enumerated (no tautomer/conformer produced; no xtb/xtb4stda/stda ran)',
                'aggregate_failure_reason': mol.get('aggregate_failure_reason')}
    # else identify per-species failing stage from failure_reason text
    stages = []
    for s in mol.get('species', []):
        if not s.get('converged'):
            reason = (s.get('failure_reason') or '').lower()
            stage = next((k for k in STAGE_KEYS if k in reason), 'unknown')
            stages.append({'tautomer': s.get('tautomer_smiles'), 'conformer_id': s.get('conformer_id'),
                           'stage': stage, 'failure_reason': s.get('failure_reason')})
    return {'stage': 'per_species', 'failed_species': stages,
            'aggregate_failure_reason': mol.get('aggregate_failure_reason')}


def _rank_corr(pilot):
    """Cross-sigma Spearman + Kendall + top-k overlap + reversals per lead metric over the molecules
    finite at ALL sigmas (the 2 nulls excluded, not imputed)."""
    out = {}
    for metric in LEAD_METRICS:
        # molecules with a finite value of `metric` at EVERY sigma
        finite = []
        for name, mol in pilot.items():
            ss = mol.get('sigma_sensitivity') or {}
            vals = {sg: (ss.get(sg) or {}).get(metric) for sg in SIGMAS}
            if all(_finite(vals[sg]) for sg in SIGMAS):
                finite.append((name, [vals[sg] for sg in SIGMAS]))
        names = [n for n, _ in finite]
        mat = np.array([v for _, v in finite], dtype=float)   # rows=mols, cols=sigmas
        res = {'n_finite': len(names), 'molecules': names, 'pairs': {}, 'top_k': {}}
        if len(names) >= 3:
            for i, j in combinations(range(len(SIGMAS)), 2):
                a, b = mat[:, i], mat[:, j]
                sp = stats.spearmanr(a, b)
                kt = stats.kendalltau(a, b)
                # rank reversals = discordant ordered pairs between the two sigma columns
                ra, rb = stats.rankdata(a), stats.rankdata(b)
                disc = sum(1 for p, q in combinations(range(len(names)), 2)
                           if (ra[p] - ra[q]) * (rb[p] - rb[q]) < 0)
                res['pairs'][f'{SIGMAS[i]}_vs_{SIGMAS[j]}'] = {
                    'spearman': round(float(sp.statistic), 6), 'spearman_p': float(sp.pvalue),
                    'kendall': round(float(kt.statistic), 6), 'kendall_p': float(kt.pvalue),
                    'n_discordant_pairs': disc}
            # top-k overlap across sigmas (descending metric value)
            order = {sg: [names[k] for k in np.argsort(-mat[:, c])] for c, sg in enumerate(SIGMAS)}
            for k in (3, 5, 10):
                if len(names) >= k:
                    sets = [set(order[sg][:k]) for sg in SIGMAS]
                    common = set.intersection(*sets)
                    res['top_k'][str(k)] = {'per_sigma': {sg: order[sg][:k] for sg in SIGMAS},
                                            'common_all_sigmas': sorted(common),
                                            'overlap_frac': round(len(common) / k, 3)}
        out[metric] = res
    return out


def build(pilot_dir: Path) -> dict:
    evid = pilot_dir / 'evidence'
    evid.mkdir(exist_ok=True)

    agg = json.loads((pilot_dir / 'aggregate.json').read_text())
    man = json.loads((pilot_dir / 'run_manifest.json').read_text())
    mol_files = sorted(pilot_dir.glob('mol_*.json'))
    pilot = {p.stem[4:]: json.loads(p.read_text()) for p in mol_files}

    # 1. SHA256SUMS over EVERY source file
    src = [pilot_dir / 'aggregate.json', pilot_dir / 'run_manifest.json', pilot_dir / 'STATUS'] + mol_files
    src = [p for p in src if p.exists()]
    shasums = {p.name: _sha256(p) for p in src}
    (evid / 'SHA256SUMS').write_text(
        '\n'.join(f'{shasums[p.name]}  {p.name}' for p in src) + '\n')

    # 2. convergence + failures
    convergence = {}
    failures = {}
    for name, mol in pilot.items():
        species = [{'tautomer_smiles': s.get('tautomer_smiles'), 'conformer_id': s.get('conformer_id'),
                    'converged': s.get('converged'), 'failure_reason': s.get('failure_reason'),
                    'boltzmann_weight': s.get('boltzmann_weight'), 'timings': s.get('timings')}
                   for s in mol.get('species', [])]
        convergence[name] = {'n_species_attempted': mol.get('n_species_attempted'),
                             'n_species_converged': mol.get('n_species_converged'),
                             'partial_failure': mol.get('partial_failure'), 'species': species}
        if mol.get('n_species_converged', 0) == 0:
            failures[name] = _failing_stage(mol)

    # 3. per-sigma spectral quantities (f-weighted DISCRETE reported SEPARATELY from absorbance-weighted)
    per_sigma_spectral = {}
    for name, mol in pilot.items():
        ss = mol.get('sigma_sensitivity') or {}
        per_sigma_spectral[name] = {
            sg: {'uva_integral': (ss.get(sg) or {}).get('uva_integral'),
                 'uvb_integral': (ss.get(sg) or {}).get('uvb_integral'),
                 'uva_uvb_ratio': (ss.get(sg) or {}).get('uva_uvb_ratio'),
                 'absorbance_weighted_mean_nm': (ss.get(sg) or {}).get('absorbance_weighted_mean_nm'),
                 'f_weighted_mean_nm_DISCRETE': (ss.get(sg) or {}).get('f_weighted_mean_nm'),
                 'sum_f_above_340': (ss.get(sg) or {}).get('sum_f_above_340'),
                 'lambda_c_nm': (ss.get(sg) or {}).get('lambda_c_nm')}
            for sg in SIGMAS}

    # 4. timing / thermal
    cost = man.get('cost_summary', {})
    timeouts = man.get('params', {}).get('timeouts')
    hit = []
    if timeouts:
        tmap = {'xtb_opt': timeouts[0], 'xtb4stda': timeouts[1], 'stda': timeouts[2]}
        for stage, st in (cost.get('per_stage') or {}).items():
            if stage in tmap and st.get('max_s', 0) >= tmap[stage]:
                hit.append({'stage': stage, 'max_s': st['max_s'], 'timeout_s': tmap[stage]})
    timing = {'wall_seconds': man.get('wall_seconds'), 'status': man.get('status'),
              'aborted': man.get('aborted'), 'cost_summary': cost, 'timeouts_configured': timeouts,
              'timeouts_hit': hit,
              'thermal': {'max_temp_c': man.get('max_temp_c'), 'pause_temp_c': man.get('pause_temp_c'),
                          'thermal_pause_events': 'not recorded in run_manifest; status COMPLETE (not '
                          'ABORTED) implies no thermal ABORT; PAUSE events are logged to stderr only'}}

    # 5. method sensitivity
    sensitivity = _rank_corr(pilot)

    finite_mols = [n for n, m in pilot.items() if m.get('n_species_converged', 0) > 0]
    null_mols = [n for n, m in pilot.items() if m.get('n_species_converged', 0) == 0]
    summary = {
        'pilot_dir': str(pilot_dir), 'status': man.get('status'),
        'n_molecules': len(pilot), 'n_finite': len(finite_mols), 'n_null': len(null_mols),
        'null_molecules': sorted(null_mols),
        'missing_data_policy': 'the {} null molecule(s) are EXCLUDED from all rank correlations / '
                               'top-k (never imputed)'.format(len(null_mols)),
        'aggregate_json_sha256_full': shasums.get('aggregate.json'),
        'run_manifest_pins': {'git_commit': man.get('git_commit'),
                              'frozen_list': man.get('frozen_list'),
                              'frozen_list_sha256': man.get('frozen_list_sha256'),
                              'params': man.get('params'), 'tools': man.get('tools'),
                              'output_sha256': man.get('output_sha256')},
        'sha256sums_file': str(evid / 'SHA256SUMS'),
        'convergence': convergence, 'failures': failures,
        'timing_thermal': timing, 'per_sigma_spectral': per_sigma_spectral,
        'method_sensitivity': sensitivity,
    }
    (evid / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    _write_report(evid / 'report.md', summary)
    summary['evidence_dir'] = str(evid)
    summary['self_sha256'] = {p.name: _sha256(p) for p in
                              (evid / 'SHA256SUMS', evid / 'summary.json', evid / 'report.md')}
    (evid / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    return summary


def _write_report(path: Path, s: dict):
    L = []
    L.append(f"# sTDA pilot evidence package\n")
    L.append(f"- pilot dir: `{s['pilot_dir']}`  status: **{s['status']}**")
    L.append(f"- molecules: {s['n_molecules']}  finite: {s['n_finite']}  null: {s['n_null']} "
             f"({', '.join(s['null_molecules'])})")
    L.append(f"- aggregate.json sha256: `{s['aggregate_json_sha256_full']}`")
    L.append(f"- git_commit: `{s['run_manifest_pins']['git_commit']}`  "
             f"frozen_list_sha256: `{s['run_manifest_pins']['frozen_list_sha256']}`")
    L.append(f"- missing-data policy: {s['missing_data_policy']}\n")
    L.append("## Failures (exact failing stage)")
    for name, f in s['failures'].items():
        L.append(f"- **{name}**: stage=`{f['stage']}` — {f.get('detail', '')} "
                 f"(aggregate_failure_reason: `{f.get('aggregate_failure_reason')}`)")
    L.append("\n## Timing / thermal")
    t = s['timing_thermal']
    L.append(f"- wall {t['wall_seconds']:.1f}s; timeouts hit: {t['timeouts_hit'] or 'none'}; "
             f"thermal: {t['thermal']['thermal_pause_events']}")
    for stage, st in (t['cost_summary'].get('per_stage') or {}).items():
        L.append(f"  - {stage}: n={st['n']} mean={st['mean_s']:.2f}s max={st['max_s']:.2f}s total={st['total_s']:.1f}s")
    L.append("\n## Method sensitivity (cross-sigma rank stability, nulls excluded)")
    for metric, r in s['method_sensitivity'].items():
        L.append(f"### {metric}  (n_finite={r['n_finite']})")
        for pair, c in r.get('pairs', {}).items():
            L.append(f"- {pair}: Spearman={c['spearman']:.4f}  Kendall={c['kendall']:.4f}  "
                     f"discordant_pairs={c['n_discordant_pairs']}")
        for k, tk in r.get('top_k', {}).items():
            L.append(f"- top-{k} overlap across sigmas: {tk['overlap_frac']} "
                     f"(common: {', '.join(tk['common_all_sigmas'])})")
    path.write_text('\n'.join(L) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot-dir', default='/data/chemiker/data/stda_pilot')
    args = p.parse_args()
    s = build(Path(args.pilot_dir))
    print(f"evidence -> {s['evidence_dir']}")
    print(f"aggregate sha256: {s['aggregate_json_sha256_full']}")
    print(f"finite {s['n_finite']}/{s['n_molecules']}; null: {s['null_molecules']}")
    print(f"failures: {list(s['failures'])}")


if __name__ == '__main__':
    main()
