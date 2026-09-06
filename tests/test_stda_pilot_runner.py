"""sTDA pilot RUNNER (task b): frozen-list load, hard-fail policy, manifest + outputs, path guard.
No real QM toolchain is invoked — _run_one is replaced by a fake so the orchestration is testable
offline."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import run_stda_pilot as R


def test_frozen_list_is_21_organic():
    mols = R.load_frozen_list('data/RAG/UV_filters/stda_pilot_frozen_v1.smi')
    assert len(mols) == 21                                  # 24 approved - 3 salts
    names = {n for _s, n in mols}
    assert 'homosalate' in names
    assert 'benzophenone-5' not in names                    # excluded salt
    for smi, _n in mols:
        assert '.' not in smi                               # no disconnected salt fragments


def test_sha256_file_and_missing(tmp_path):
    f = tmp_path / 'x.bin'
    f.write_bytes(b'abc')
    assert len(R.sha256_file(str(f))) == 64
    assert R.sha256_file(str(tmp_path / 'nope')) is None


def test_decide_hard_fail_threshold():
    good = [{'n_species_converged': 2}] * 4 + [{'n_species_converged': 0}]   # 20% failed
    hf, _ = R.decide_hard_fail(good, hard_fail_frac=0.20)
    assert hf is False
    bad = [{'n_species_converged': 0}] * 2 + [{'n_species_converged': 3}] * 2  # 50% failed
    hf2, reason = R.decide_hard_fail(bad, hard_fail_frac=0.20)
    assert hf2 is True and '50' in reason.replace('.0', '')


def test_tool_manifest_structure():
    man = R.tool_manifest()
    assert {'xtb', 'xtb4stda', 'stda', 'param_stda1.xtb'} <= set(man)
    for v in man.values():
        assert 'path' in v and 'present' in v and 'sha256' in v


def _fake_runner(args):
    smi, name, params = args
    # deterministic fake aggregate; 'FAILME' molecules model all-species failure.
    conv = 0 if name == 'FAILME' else 2
    return {'input_smiles': smi, 'name': name, 'n_species_attempted': 2,
            'n_species_converged': conv, 'partial_failure': conv == 1,
            'uva_integral': 2.0, 'uvb_integral': 1.0, 'uva_uvb_ratio': 2.0,
            'f_weighted_mean_nm': 345.0, 'absorbance_weighted_mean_nm': 312.0,
            'sum_f_above_340': 0.8,
            'lambda_c_nm': 360.0, 'lambda_max_nm': 350.0,
            'sigma_sensitivity': {'0.2': {'uva_uvb_ratio': 1.9}, '0.4': {'uva_uvb_ratio': 2.1}},
            'species': [{'timings': {'xtb_opt': 2.5, 'xtb4stda': 0.2, 'stda': 0.5}}]}


def _mini_frozen(tmp_path):
    f = tmp_path / 'frozen.smi'
    f.write_text('# header\nc1ccccc1\tbenzene\nCCO\tethanol\nCC\tmethane\n')  # all converge
    return str(f)


def test_run_pilot_writes_outputs_and_manifest(tmp_path):
    out = tmp_path / 'stda_pilot'
    man = R.run_pilot(_mini_frozen(tmp_path), str(out), workers=1, runner=_fake_runner,
                      n_conformers=3, max_tautomers=4)
    assert man['n_molecules'] == 3
    assert man['frozen_list_sha256'] and man['params']['max_tautomers'] == 4
    assert (out / 'run_manifest.json').exists()
    agg = json.loads((out / 'aggregate.json').read_text())
    assert len(agg) == 3
    assert (out / 'mol_benzene.json').exists()
    assert man['hard_fail'] is False                        # 0 all-failed
    assert man['n_partial_failure'] == 0


def test_run_pilot_hard_fail_raises_when_over_threshold(tmp_path):
    f = tmp_path / 'f.smi'
    f.write_text('CC\tFAILME\nCCO\tok\n')                    # 50% all-failed
    with pytest.raises(SystemExit):
        R.run_pilot(str(f), str(tmp_path / 'p'), workers=1, runner=_fake_runner)


def test_run_pilot_refuses_protected_path(tmp_path):
    with pytest.raises(SystemExit):
        R.run_pilot(_mini_frozen(tmp_path), '/data/chemiker/data/pubchem_stage1/x',
                    workers=1, runner=_fake_runner)


def test_dry_run_writes_only_manifest(tmp_path):
    out = tmp_path / 'dry'
    R.run_pilot(_mini_frozen(tmp_path), str(out), workers=1, runner=_fake_runner, dry_run=True)
    assert (out / 'run_manifest.json').exists()
    assert not (out / 'aggregate.json').exists()


# --- items 2/3/4: global wall, marker-last, cost + sensitivity, output hashes ---------
def test_manifest_is_marker_last_with_cost_sensitivity_and_hashes(tmp_path):
    import json
    out = tmp_path / 'p'
    man = R.run_pilot(_mini_frozen(tmp_path), str(out), workers=1, runner=_fake_runner)
    assert man['status'] == 'COMPLETE'
    assert man['cost_summary']['per_stage']['xtb_opt']['n'] == 3      # one species/mol x3 mols
    assert man['output_sha256']['aggregate.json'] and len(man['output_sha256']['aggregate.json']) == 64
    agg = json.loads((out / 'aggregate.json').read_text())
    assert all('sigma_sensitivity' in row and 'uva_integral' in row for row in agg)
    # run_manifest.json is the completion marker (contains a final status).
    assert json.loads((out / 'run_manifest.json').read_text())['status'] == 'COMPLETE'
    assert (out / 'STATUS').read_text().strip() == 'COMPLETE'


def test_global_wall_aborts_and_records_status(tmp_path):
    import json
    out = tmp_path / 'p'
    with pytest.raises(SystemExit):
        R.run_pilot(_mini_frozen(tmp_path), str(out), workers=1, runner=_fake_runner,
                    global_wall_seconds=1e-9)                       # trips after the first molecule
    man = json.loads((out / 'run_manifest.json').read_text())        # marker still written
    assert man['status'] == 'ABORTED' and 'global wall' in (man['aborted'] or '')


def test_max_loadavg_gate_refuses_start(tmp_path):
    with pytest.raises(SystemExit):
        R.run_pilot(_mini_frozen(tmp_path), str(tmp_path / 'p'), workers=1, runner=_fake_runner,
                    max_loadavg=-1.0)                               # impossible threshold -> refuse


# --- 3rd NO-GO: real wall cap (pool deadline) + thermal monitor ----------------------
import time as _time


def _sleep_runner(args):
    import os as _os
    smi, name, params = args
    _time.sleep(3.0)                                     # simulate a slow molecule
    d = _os.environ.get('STDA_TEST_MARKER_DIR')          # written ONLY if the worker survived
    if d:
        open(_os.path.join(d, f'done_{name}'), 'w').write('x')
    return _fake_runner(args)


def test_real_global_wall_cap_kills_workers(tmp_path):
    """The deadline must FIRE — actually kill the workers so compute stops (Pi item 3: a deadline
    that leaves workers burning CPU is worse than none)."""
    import json
    import os as _os
    mk = tmp_path / 'mk'; mk.mkdir()
    _os.environ['STDA_TEST_MARKER_DIR'] = str(mk)
    try:
        out = tmp_path / 'p'
        with pytest.raises(SystemExit):
            R.run_pilot(_mini_frozen(tmp_path), str(out), workers=2, runner=_sleep_runner,
                        global_wall_seconds=0.5)         # deadline << the 3s sleepers
        man = json.loads((out / 'run_manifest.json').read_text())
        assert man['status'] == 'ABORTED' and 'real deadline' in (man['aborted'] or '')
        _time.sleep(4.0)                                 # > 3s: survivors WOULD have written markers
        assert list(mk.iterdir()) == [], 'workers were NOT killed at the deadline (compute continued)'
    finally:
        _os.environ.pop('STDA_TEST_MARKER_DIR', None)


def test_thermal_startup_gate_refuses_when_hot(tmp_path):
    with pytest.raises(SystemExit):
        R.run_pilot(_mini_frozen(tmp_path), str(tmp_path / 'p'), workers=1, runner=_fake_runner,
                    temp_reader=lambda: 999.0, max_temp_c=90.0)


def test_thermal_mid_run_abort(tmp_path):
    import json
    calls = {'n': 0}
    def _reader():
        calls['n'] += 1
        return 50.0 if calls['n'] == 1 else 999.0       # cool at startup, hot once running
    out = tmp_path / 'p'
    with pytest.raises(SystemExit):
        R.run_pilot(_mini_frozen(tmp_path), str(out), workers=1, runner=_fake_runner,
                    temp_reader=_reader, max_temp_c=90.0)
    man = json.loads((out / 'run_manifest.json').read_text())
    assert man['status'] == 'ABORTED' and 'thermal' in (man['aborted'] or '')


def test_max_cpu_temp_reader_returns_float_or_none():
    t = R._max_cpu_temp_c()
    assert t is None or isinstance(t, float)


def test_thermal_warm_then_cool_pauses_then_resumes(tmp_path):
    # Pi Gate-3: warm (pause_temp_c < T <= max_temp_c) must PAUSE (logging must be DEFINED, not
    # crash on an undefined logger) then RESUME when it cools -> the run COMPLETES.
    import json
    calls = {'n': 0}

    def _reader():
        calls['n'] += 1
        return 87.0 if calls['n'] == 2 else 50.0     # startup cool; warm once (pause); then cool
    out = tmp_path / 'p'
    man = R.run_pilot(_mini_frozen(tmp_path), str(out), workers=1, runner=_fake_runner,
                      temp_reader=_reader, max_temp_c=90.0, pause_temp_c=85.0, pause_seconds=0.01)
    assert man['status'] == 'COMPLETE'               # paused (logger.warning fired) then resumed
    assert calls['n'] >= 3                            # startup + warm + cool = the pause loop ran
    assert man['n_completed'] == 3


def test_aggregate_carries_absorbance_weighted_mean(tmp_path):
    # Pi Gate-3 item 1: absorbance_weighted_mean_nm added to aggregate.json (discrete f_weighted kept)
    import json
    out = tmp_path / 'p'
    R.run_pilot(_mini_frozen(tmp_path), str(out), workers=1, runner=_fake_runner)
    agg = json.loads((out / 'aggregate.json').read_text())
    assert all('absorbance_weighted_mean_nm' in row for row in agg)
    assert agg[0]['absorbance_weighted_mean_nm'] == 312.0
    assert 'f_weighted_mean_nm' in agg[0]            # discrete metric kept
    assert 'uva_integral' in agg[0] and 'uvb_integral' in agg[0]
