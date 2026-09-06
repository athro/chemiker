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
import signal
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger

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
    """Worker: run the full pilot pipeline for ONE molecule + a sigma-SENSITIVITY sweep (Pi item 4:
    re-aggregate the SAME converged species at several broadening widths -> per-metric spread)."""
    smi, name, params = args
    from chemiker.physics.stda_wrapper import stda_spectrum, aggregate_species, StdaError
    try:
        res = stda_spectrum(smi, n_conformers=params['n_conformers'], tautomers=True,
                            max_tautomers=params['max_tautomers'], sigma_ev=params['sigma_ev'],
                            boltzmann_level='gfn2_opt', timeouts=tuple(params['timeouts']))
        sens = {}
        for sg in params.get('sensitivity_sigmas', ()):
            a = aggregate_species([dict(s) for s in res.get('species', [])], sg)  # copies (no mutate)
            sens[str(sg)] = {k: a.get(k) for k in
                             ('uva_integral', 'uvb_integral', 'uva_uvb_ratio', 'f_weighted_mean_nm',
                              'absorbance_weighted_mean_nm', 'sum_f_above_340', 'lambda_c_nm')}
        res['sigma_sensitivity'] = sens
    except StdaError as e:
        res = {'input_smiles': smi, 'species': [], 'n_species_attempted': 0,
               'n_species_converged': 0, 'partial_failure': False,
               'aggregate_failure_reason': f'enumerate/setup failed: {e}'}
    res['name'] = name
    return res


def _atomic_write(path, text):
    """Durable atomic write: temp -> flush+fsync -> rename -> fsync dir (Pi item 3)."""
    path = str(path)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    d = os.open(os.path.dirname(os.path.abspath(path)) or '.', os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def _loadavg1():
    try:
        return os.getloadavg()[0]
    except OSError:
        return 0.0


def _kill_pool_tree(ex):
    """HARD-kill every worker process AND its descendants (xtb/stda) so a deadline/thermal abort
    ACTUALLY stops compute (Pi item 3: a deadline that only stops WAITING, leaving workers burning
    CPU, is worse than none). psutil for a recursive tree kill; else SIGKILL pid + process group."""
    procs = list(getattr(ex, '_processes', {}).values())
    try:
        import psutil
        for p in procs:
            try:
                pr = psutil.Process(p.pid)
                for c in pr.children(recursive=True):
                    try:
                        c.kill()
                    except psutil.Error:
                        pass
                pr.kill()
            except psutil.Error:
                pass
    except ImportError:
        for p in procs:
            for killer in (lambda pid: os.kill(pid, signal.SIGKILL),
                           lambda pid: os.killpg(os.getpgid(pid), signal.SIGKILL)):
                try:
                    killer(p.pid)
                except (ProcessLookupError, PermissionError, OSError):
                    pass


def _max_cpu_temp_c():
    """Hottest CPU/package temperature (deg C) from /sys/class/thermal, or None if unreadable
    (Pi item 3: titan runs warm -> a real thermal monitor)."""
    import glob
    temps = []
    for f in glob.glob('/sys/class/thermal/thermal_zone*/temp'):
        try:
            temps.append(int(open(f).read().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


def _cost_summary(results):
    """Aggregate per-stage timings across all converged species (Pi item 4)."""
    stages = {'xtb_opt': [], 'xtb4stda': [], 'stda': []}
    n_species = 0
    for r in results:
        for s in r.get('species', []):
            t = s.get('timings') or {}
            if t:
                n_species += 1
            for k in stages:
                if k in t:
                    stages[k].append(t[k])
    def _stat(v):
        return None if not v else {'n': len(v), 'mean_s': sum(v) / len(v),
                                   'max_s': max(v), 'total_s': sum(v)}
    return {'n_species_timed': n_species, 'per_stage': {k: _stat(v) for k, v in stages.items()}}


def run_pilot(frozen_list, out_dir, *, n_conformers=3, max_tautomers=4, sigma_ev=0.30,
              workers=8, nice=10, species_timeouts=(240.0, 30.0, 30.0),
              hard_fail_frac=0.20, global_wall_seconds=3600.0, max_loadavg=None,
              max_temp_c=90.0, pause_temp_c=85.0, pause_seconds=30.0,
              temp_reader=_max_cpu_temp_c, sensitivity_sigmas=(0.20, 0.30, 0.40),
              runner=_run_one, dry_run=False):
    out = Path(out_dir)
    for bad in _FORBIDDEN:
        if bad in str(out):
            raise SystemExit(f'refusing to write into a protected path ({bad}): {out}')
    mols = load_frozen_list(frozen_list)
    params = {'n_conformers': n_conformers, 'max_tautomers': max_tautomers,
              'sigma_ev': sigma_ev, 'timeouts': list(species_timeouts),
              'sensitivity_sigmas': list(sensitivity_sigmas)}
    manifest = {
        'frozen_list': str(frozen_list), 'frozen_list_sha256': sha256_file(frozen_list),
        'n_molecules': len(mols), 'params': params, 'workers': workers, 'nice': nice,
        'hard_fail_frac': hard_fail_frac, 'global_wall_seconds': global_wall_seconds,
        'max_loadavg': max_loadavg, 'git_commit': _git_commit(), 'tools': tool_manifest(),
    }
    manifest['max_temp_c'] = max_temp_c
    manifest['pause_temp_c'] = pause_temp_c
    # startup gates: refuse on an overloaded (Pi item 2) or already-too-hot (Pi item 3) host.
    if max_loadavg is not None and _loadavg1() > max_loadavg:
        raise SystemExit(f'loadavg {_loadavg1():.2f} > max_loadavg {max_loadavg}')
    _t0temp = temp_reader() if temp_reader else None
    if _t0temp is not None and _t0temp > max_temp_c:
        raise SystemExit(f'CPU temp {_t0temp:.1f}C > max_temp_c {max_temp_c}C at start')

    out.mkdir(parents=True, exist_ok=True)
    man_path = out / 'run_manifest.json'      # written LAST = completion marker (Pi item 3)
    agg_path = out / 'aggregate.json'
    status_path = out / 'STATUS'
    # fresh-dir no-clobber.
    for p in (man_path, agg_path, status_path):
        if p.exists():
            raise SystemExit(f'output collision (fresh dir required): {p}')
    if dry_run:
        manifest['dry_run'] = True
        manifest['status'] = 'DRY_RUN'
        _atomic_write(man_path, json.dumps(manifest, indent=2, default=str))
        return manifest

    args = [(smi, name, params) for smi, name in mols]
    results, t0, aborted = [], time.time(), None

    def _thermal_gate():
        """Return an abort-reason if too hot; PAUSE (sleep) while merely warm. (Pi item 3)"""
        if temp_reader is None:
            return None
        t = temp_reader()
        while t is not None and t > pause_temp_c and t <= max_temp_c:
            logger.warning(f'thermal PAUSE: CPU {t:.1f}C > {pause_temp_c}C — sleeping {pause_seconds}s')
            time.sleep(pause_seconds)
            t = temp_reader()
        if t is not None and t > max_temp_c:
            return f'thermal ABORT: CPU {t:.1f}C > {max_temp_c}C'
        return None

    def _record(res):
        results.append(res)
        _atomic_write(out / f'mol_{res["name"]}.json', json.dumps(res, indent=2, default=str))

    if workers <= 1:
        for a in args:                                   # serial (also the unit-test path)
            if global_wall_seconds and (time.time() - t0) > global_wall_seconds:
                aborted = f'global wall {global_wall_seconds}s exceeded'; break
            aborted = _thermal_gate()
            if aborted:
                break
            _record(runner(a))
    else:
        ex = cf.ProcessPoolExecutor(max_workers=workers,
                                    initializer=_worker_init, initargs=(nice,))
        fut2arg = {ex.submit(runner, a): a for a in args}
        try:
            # REAL wall-clock cap (Pi item 2): as_completed enforces the deadline over the WHOLE
            # run — if the batch does not finish within global_wall_seconds it raises, rather than
            # only checking between completed results (which a hang could evade).
            for fut in cf.as_completed(fut2arg, timeout=global_wall_seconds):
                _record(fut.result())
                aborted = _thermal_gate()
                if aborted:
                    break
        except cf.TimeoutError:
            aborted = f'global wall {global_wall_seconds}s exceeded (real deadline)'
        except BaseException as e:                        # structured: any failure -> clean teardown
            aborted = f'{type(e).__name__}: {e}'
        finally:
            for fut in fut2arg:
                if not fut.done():
                    fut.cancel()
            if aborted:
                # deadline or thermal abort -> HARD-kill workers + their xtb/stda trees so compute
                # actually STOPS now (the deadline FIRES), not just stops waiting.
                _kill_pool_tree(ex)
            ex.shutdown(wait=False, cancel_futures=True)

    hard_fail, reason = (False, 'aborted') if aborted else decide_hard_fail(results, hard_fail_frac)
    agg = [{'name': r['name'], 'uva_integral': r.get('uva_integral'),
            'uvb_integral': r.get('uvb_integral'), 'uva_uvb_ratio': r.get('uva_uvb_ratio'),
            'f_weighted_mean_nm': r.get('f_weighted_mean_nm'),
            'absorbance_weighted_mean_nm': r.get('absorbance_weighted_mean_nm'),
            'sum_f_above_340': r.get('sum_f_above_340'), 'lambda_c_nm': r.get('lambda_c_nm'),
            'lambda_max_nm': r.get('lambda_max_nm'), 'sigma_sensitivity': r.get('sigma_sensitivity'),
            'n_species_converged': r.get('n_species_converged'),
            'partial_failure': r.get('partial_failure')} for r in results]
    _atomic_write(agg_path, json.dumps(agg, indent=2, default=str))

    status = 'ABORTED' if aborted else ('HARD_FAIL' if hard_fail else 'COMPLETE')
    manifest.update({'status': status, 'aborted': aborted, 'wall_seconds': time.time() - t0,
                     'n_completed': len(results),
                     'n_partial_failure': sum(1 for r in results if r.get('partial_failure')),
                     'hard_fail': hard_fail, 'hard_fail_reason': reason,
                     'cost_summary': _cost_summary(results),
                     'output_sha256': {'aggregate.json': sha256_file(agg_path)}})
    _atomic_write(status_path, status + '\n')
    _atomic_write(man_path, json.dumps(manifest, indent=2, default=str))   # LAST = marker
    if hard_fail:
        raise SystemExit(f'sTDA pilot HARD-FAIL: {reason}')
    if aborted:
        raise SystemExit(f'sTDA pilot ABORTED: {aborted}')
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
    p.add_argument('--global-wall-seconds', type=float, default=3600.0,
                   help='GLOBAL pilot wall cap (s); exceeding it aborts NEW work (Pi item 2)')
    p.add_argument('--max-loadavg', type=float, default=None,
                   help='refuse to start if the 1-min loadavg exceeds this (load gate)')
    p.add_argument('--max-temp-c', type=float, default=90.0,
                   help='CPU temperature ABORT threshold (deg C) — real thermal monitor (Pi item 3)')
    p.add_argument('--pause-temp-c', type=float, default=85.0,
                   help='CPU temperature PAUSE threshold (deg C): sleep while above it')
    p.add_argument('--pause-seconds', type=float, default=30.0,
                   help='sleep this long each time the pause temperature is exceeded')
    p.add_argument('--sensitivity-sigmas', default='0.20,0.30,0.40',
                   help='broadening widths for the per-metric sigma-sensitivity sweep (Pi item 4)')
    p.add_argument('--dry-run', action='store_true',
                   help='validate inputs + write the manifest/plan only (no QM run)')
    return p.parse_args()


def main():
    a = parse_args()
    to = tuple(float(x) for x in a.species_timeouts.split(','))
    sig = tuple(float(x) for x in a.sensitivity_sigmas.split(','))
    man = run_pilot(a.frozen_list, a.out_dir, n_conformers=a.n_conformers,
                    max_tautomers=a.max_tautomers, sigma_ev=a.sigma_ev, workers=a.workers,
                    nice=a.nice, species_timeouts=to, hard_fail_frac=a.hard_fail_frac,
                    global_wall_seconds=a.global_wall_seconds, max_loadavg=a.max_loadavg,
                    max_temp_c=a.max_temp_c, pause_temp_c=a.pause_temp_c,
                    pause_seconds=a.pause_seconds, sensitivity_sigmas=sig, dry_run=a.dry_run)
    print(json.dumps({k: man[k] for k in ('status', 'n_molecules', 'params', 'git_commit')
                      if k in man}, indent=2, default=str))


if __name__ == '__main__':
    main()
