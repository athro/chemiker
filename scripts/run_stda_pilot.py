#!/usr/bin/env python3
"""sTDA 50-100-molecule pilot RUNNER (Case-B physics tier, v0.3 §7 / Phase-1b item 7).

Orchestrates the staged sTDA toolchain over a FROZEN, version-pinned molecule list:
  frozen list -> per molecule: enumerate <=max_tautomers tautomers x n_conformers conformers,
  run the xtb-opt -> xtb4stda -> stda chain per species (per-stage timeouts), Boltzmann-MIXTURE
  aggregate (chemiker.physics.stda_wrapper) -> per-molecule JSON + aggregate + cost table + a
  run manifest (binary + param-file sha256s, versions, commit, frozen-list sha, all params).

CPU-only, embarrassingly parallel across MOLECULES (default 8 workers, nice -n 10). Per-species
failure is recorded (converged flag + failure_reason) and Boltzmann-excluded; a molecule with some
species failed is flagged partial_failure; the pilot HARD-FAILS only if > hard_fail_frac of
molecules end all-species-failed. Writes ONLY to a fresh --out-dir (never stage1/stage2/rl_*).

This is a RUN => it is gated by Pi Gate-3. This script is the runnable design; do NOT launch it
blind. `--dry-run` validates inputs + writes the manifest/plan only (no QM).
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_FROZEN = 'data/RAG/UV_filters/stda_pilot_frozen_v1.smi'
DEFAULT_OUT = '/data/chemiker/data/stda_pilot'
_FORBIDDEN = ('pubchem_stage1', 'pubchem_stage2', 'zinc_stage1', 'diffusion_stage1', 'rl_')


def sha256_file(path):
    if not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_list(path):
    """Return [(smiles, name), ...] from a frozen '.smi' (SMILES<TAB>name), skipping # comments."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t') if '\t' in line else line.split()
        smi = parts[0]
        name = parts[1] if len(parts) > 1 else smi
        out.append((smi, name))
    if not out:
        raise SystemExit(f'frozen list {path} has no molecules')
    return out


def tool_manifest(tools_root='/data/chemiker/tools'):
    """sha256 + version of every binary/param file the run depends on (missing -> null)."""
    stda = Path(tools_root) / 'stda'
    xtb = Path(tools_root) / 'xtb' / 'bin' / 'xtb'
    files = {
        'xtb': xtb, 'xtb4stda': stda / 'xtb4stda', 'stda': stda / 'stda',
        'param_stda1.xtb': stda / '.param_stda1.xtb',
        'param_stda2.xtb': stda / '.param_stda2.xtb',
        'xtb4stdarc': stda / '.xtb4stdarc',
    }
    man = {k: {'path': str(p), 'sha256': sha256_file(p),
               'present': Path(p).exists()} for k, p in files.items()}
    try:
        man['xtb']['version'] = subprocess.run(
            [str(xtb), '--version'], capture_output=True, text=True, timeout=30).stdout.strip()[:200]
    except Exception as e:
        man['xtb']['version'] = f'(unavailable: {e})'
    return man


def _git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return None


def decide_hard_fail(results, hard_fail_frac=0.20):
    """(hard_fail: bool, reason: str). Hard-fail if the fraction of molecules whose species ALL
    failed exceeds the threshold."""
    n = len(results)
    if n == 0:
        return True, 'no molecules'
    all_failed = [r for r in results if r.get('n_species_converged', 0) == 0]
    frac = len(all_failed) / n
    if frac > hard_fail_frac:
        return True, (f'{len(all_failed)}/{n} molecules all-species-failed '
                      f'({frac:.1%} > {hard_fail_frac:.0%})')
    return False, f'{len(all_failed)}/{n} molecules all-species-failed ({frac:.1%})'


def _worker_init(nice):
    try:
        os.nice(nice)
    except Exception:
        pass


def _run_one(args):
    """Worker: run the full pilot pipeline for ONE molecule. Returns the aggregate dict."""
    smi, name, params = args
    from chemiker.physics.stda_wrapper import stda_spectrum, StdaError
    try:
        res = stda_spectrum(smi, n_conformers=params['n_conformers'], tautomers=True,
                            max_tautomers=params['max_tautomers'], sigma_ev=params['sigma_ev'],
                            boltzmann_level='gfn2_opt', timeouts=tuple(params['timeouts']))
    except StdaError as e:
        res = {'input_smiles': smi, 'species': [], 'n_species_attempted': 0,
               'n_species_converged': 0, 'partial_failure': False,
               'aggregate_failure_reason': f'enumerate/setup failed: {e}'}
    res['name'] = name
    return res


def run_pilot(frozen_list, out_dir, *, n_conformers=3, max_tautomers=4, sigma_ev=0.30,
              workers=8, nice=10, species_timeouts=(240.0, 30.0, 30.0),
              hard_fail_frac=0.20, runner=_run_one, dry_run=False):
    out = Path(out_dir)
    for bad in _FORBIDDEN:
        if bad in str(out):
            raise SystemExit(f'refusing to write into a protected path ({bad}): {out}')
    mols = load_frozen_list(frozen_list)
    params = {'n_conformers': n_conformers, 'max_tautomers': max_tautomers,
              'sigma_ev': sigma_ev, 'timeouts': list(species_timeouts)}
    manifest = {
        'frozen_list': str(frozen_list), 'frozen_list_sha256': sha256_file(frozen_list),
        'n_molecules': len(mols), 'params': params, 'workers': workers, 'nice': nice,
        'hard_fail_frac': hard_fail_frac, 'git_commit': _git_commit(),
        'tools': tool_manifest(),
    }
    # fresh-dir no-clobber: refuse pre-existing pilot outputs.
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / 'run_manifest.json'
    agg_path = out / 'aggregate.json'
    if not dry_run:
        for p in (man_path, agg_path):
            if p.exists():
                raise SystemExit(f'output collision (fresh dir required): {p}')
    if dry_run:
        manifest['dry_run'] = True
        man_path.write_text(json.dumps(manifest, indent=2, default=str))
        return manifest

    args = [(smi, name, params) for smi, name in mols]
    results = []
    if workers <= 1:
        stream = (runner(a) for a in args)              # serial (also the unit-test path)
    else:
        ex = cf.ProcessPoolExecutor(max_workers=workers,
                                    initializer=_worker_init, initargs=(nice,))
        stream = ex.map(runner, args)
    try:
        for res in stream:
            results.append(res)
            (out / f'mol_{res["name"]}.json').write_text(json.dumps(res, indent=2, default=str))
    finally:
        if workers > 1:
            ex.shutdown()

    hard_fail, reason = decide_hard_fail(results, hard_fail_frac)
    manifest['n_partial_failure'] = sum(1 for r in results if r.get('partial_failure'))
    manifest['hard_fail'] = hard_fail
    manifest['hard_fail_reason'] = reason
    agg = [{'name': r['name'], 'uva_uvb_ratio': r.get('uva_uvb_ratio'),
            'f_weighted_mean_nm': r.get('f_weighted_mean_nm'),
            'sum_f_above_340': r.get('sum_f_above_340'), 'lambda_c_nm': r.get('lambda_c_nm'),
            'lambda_max_nm': r.get('lambda_max_nm'),
            'n_species_converged': r.get('n_species_converged'),
            'partial_failure': r.get('partial_failure')} for r in results]
    agg_path.write_text(json.dumps(agg, indent=2, default=str))
    man_path.write_text(json.dumps(manifest, indent=2, default=str))
    if hard_fail:
        raise SystemExit(f'sTDA pilot HARD-FAIL: {reason}')
    return manifest


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen-list', default=DEFAULT_FROZEN)
    p.add_argument('--out-dir', default=DEFAULT_OUT)
    p.add_argument('--n-conformers', type=int, default=3)
    p.add_argument('--max-tautomers', type=int, default=4)
    p.add_argument('--sigma-ev', type=float, default=0.30)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--nice', type=int, default=10)
    p.add_argument('--species-timeouts', default='240,30,30',
                   help='per-stage timeouts (s): xtb_opt,xtb4stda,stda (sum <= per-species cap)')
    p.add_argument('--hard-fail-frac', type=float, default=0.20)
    p.add_argument('--dry-run', action='store_true',
                   help='validate inputs + write the manifest/plan only (no QM run)')
    return p.parse_args()


def main():
    a = parse_args()
    to = tuple(float(x) for x in a.species_timeouts.split(','))
    man = run_pilot(a.frozen_list, a.out_dir, n_conformers=a.n_conformers,
                    max_tautomers=a.max_tautomers, sigma_ev=a.sigma_ev, workers=a.workers,
                    nice=a.nice, species_timeouts=to, hard_fail_frac=a.hard_fail_frac,
                    dry_run=a.dry_run)
    print(json.dumps({k: man[k] for k in ('n_molecules', 'params', 'git_commit')
                      if k in man}, indent=2, default=str))


if __name__ == '__main__':
    main()
