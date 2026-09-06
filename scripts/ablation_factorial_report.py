#!/usr/bin/env python3
"""
Scaffold×SA 2×2 FACTORIAL aggregator (Pi Gate-1 21:59; blueprint claude_ablation_blueprint.md).
REPORTING ONLY — post-run; consumes the FROZEN cell artifacts, verifies them fail-closed, and emits
seed-conditional factorial contrasts. It does NOT train, launch, or touch the RL dataplane.

Cells (Pi #3):  y00 = S off / A baseline · y10 = S on / A baseline · y01 = S off / A raised ·
y11 = both.  These are FACTORIAL cells, NOT the evaluator's Stage-1 BASE sample.

Fail-closed integrity (Pi #7): every cell is validated against the EXPECTED protocol before any
number is reported — wrong training seed / base checkpoint / steps·batch·σ·lr / generation N /
cell→objectives mapping / model-or-sample SHA256 all raise. No number survives a mismatch.

Analysis (Pi #4,#5,#6), per SEED, per outcome:
  * simple effects  S|A=base = y10-y00 · S|A=raise = y11-y01 · A|S=off = y01-y00 · A|S=on = y11-y10
  * interaction     y11 - y10 - y01 + y00
  * averaged main effects, IF shown, are labelled "average of the two simple effects"; NO unique
    %-split of the combined gain to S vs A when interaction != 0.
  * primary outcomes with direction: scaffold_mean (HIGHER favorable), raw mean_sa (LOWER favorable).
  * molecule-level BOOTSTRAP intervals = SAMPLE-estimation uncertainty ONLY (not training-seed).
  * replicated Case B: each seed's cells/contrasts reported SEPARATELY + sign agreement + range;
    the 4000 molecules are NEVER pooled as if independent training replicates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

# ---- FROZEN expected protocol (all ablation cells share it; mismatch = fatal) ----
BASE_SHA_EXPECTED = 'c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902'
N_EXPECTED = 2000                       # evaluator FROZEN_N
OPT_EXPECTED = {'steps': 300, 'batch_size': 32, 'sigma': 80.0, 'learning_rate': 0.0001}
SEED1, SEED2 = 20260905, 20260908       # matched seed / second-seed (Case B only)
BOOTSTRAP_SEED = 20260908               # PREDECLARED (no Date/random); reproducible CIs
N_BOOT = 2000
CI = (2.5, 97.5)
CELLS = ('y00', 'y10', 'y01', 'y11')

# cell -> committed objectives config (ties run identity to the exact reviewed one-knob config).
CELL_CONFIG = {
    ('B', 'y00'): 'config/objectives_case_b_uv_soft.yaml',
    ('B', 'y10'): 'config/objectives_case_b_uv_scaffoldonly_soft.yaml',
    ('B', 'y01'): 'config/objectives_case_b_uv_saonly_soft.yaml',
    ('B', 'y11'): 'config/objectives_case_b_uv_scaffold_soft.yaml',
    ('A', 'y00'): 'config/objectives_case_a_bee_soft.yaml',
    ('A', 'y10'): 'config/objectives_case_a_bee_scaffoldonly_soft.yaml',
    ('A', 'y01'): 'config/objectives_case_a_bee_saonly_soft.yaml',
    ('A', 'y11'): 'config/objectives_case_a_bee_scaffold_soft.yaml',
}
PRIMARY = {'scaffold_mean': 'higher_favorable', 'mean_sa': 'lower_favorable'}
DIAGNOSTICS = ('validity', 'unique_frac', 'int_diversity', 'murcko_diversity', 'mean_mw',
               'scaffold_zero_frac', 'scaffold_one_frac', 'n_high_score', 'tiny_high_frac',
               'corr_score_sa', 'corr_score_mw', 'heldout_nn_homing_mean',
               'heldout_exact_copy_rate', 'training_exact_copy_rate', 'gaming_fail')


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _obj_sha(case, cell):
    return _sha256(REPO / CELL_CONFIG[(case, cell)])


# ---------------------------------------------------------------- fail-closed validation (Pi #7)
def validate_cell(case, cell, seed, complete, heldout, model_sha_disk, sample_sha_disk,
                  expected_model_sha, expected_sample_sha):
    """Raise ValueError on ANY protocol / seed / base / N / cell-map / hash mismatch."""
    ri = complete.get('run_identity', {})
    fp = heldout.get('frozen_protocol', {})
    errs = []
    if model_sha_disk != expected_model_sha:
        errs.append(f'model sha {model_sha_disk} != expected {expected_model_sha}')
    if sample_sha_disk != expected_sample_sha:
        errs.append(f'final-sample sha {sample_sha_disk} != expected {expected_sample_sha}')
    if ri.get('seed') != seed:
        errs.append(f'training seed {ri.get("seed")} != expected {seed}')
    if ri.get('base_sha256') != BASE_SHA_EXPECTED:
        errs.append(f'base sha {ri.get("base_sha256")} != expected {BASE_SHA_EXPECTED}')
    got_obj, exp_obj = ri.get('objectives_sha256'), _obj_sha(case, cell)
    if got_obj != exp_obj:
        errs.append(f'cell-map: objectives sha {got_obj} != expected {exp_obj} for {case}/{cell}')
    opt = ri.get('opt', {})
    for k, v in OPT_EXPECTED.items():
        if opt.get(k) != v:
            errs.append(f'opt.{k} {opt.get(k)} != expected {v}')
    if fp.get('n') != N_EXPECTED:
        errs.append(f'generation N {fp.get("n")} != expected {N_EXPECTED}')
    if errs:
        raise ValueError(f'FATAL cell integrity [{case}/{cell} seed {seed}]: ' + '; '.join(errs))
    return True


# ---------------------------------------------------------------- factorial arithmetic (Pi #4)
def simple_effects(cell_vals):
    """cell_vals: {y00,y10,y01,y11} -> simple effects, interaction, and (labelled) averaged mains."""
    y00, y10, y01, y11 = (cell_vals[c] for c in CELLS)
    s_base, s_raise = y10 - y00, y11 - y01
    a_soff, a_son = y01 - y00, y11 - y10
    return {
        'simple_effect_S_at_A_baseline': s_base,      # y10 - y00
        'simple_effect_S_at_A_raised': s_raise,       # y11 - y01
        'simple_effect_A_at_S_off': a_soff,           # y01 - y00
        'simple_effect_A_at_S_on': a_son,             # y11 - y10
        'interaction': y11 - y10 - y01 + y00,
        'main_effect_S_avg_of_simple_effects': (s_base + s_raise) / 2.0,
        'main_effect_A_avg_of_simple_effects': (a_soff + a_son) / 2.0,
        '_label': 'main effects are the AVERAGE of the two simple effects; no unique %-split of the '
                  'combined gain to S vs A when interaction != 0',
    }


# ---------------------------------------------------------------- molecule-level bootstrap (Pi #6)
def _rng(seed):
    return np.random.default_rng(seed)


def bootstrap_mean(values, n_boot=N_BOOT, seed=BOOTSTRAP_SEED):
    v = np.asarray([x for x in values if x == x], dtype=float)   # drop NaN
    if v.size == 0:
        return {'mean': None, 'ci_lo': None, 'ci_hi': None, 'n': 0}
    rng = _rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, CI)
    return {'mean': float(v.mean()), 'ci_lo': float(lo), 'ci_hi': float(hi), 'n': int(v.size)}


def bootstrap_diff(a, b, n_boot=N_BOOT, seed=BOOTSTRAP_SEED):
    """CI of mean(a) - mean(b) by INDEPENDENT resampling (a,b are separate cell samples)."""
    a = np.asarray([x for x in a if x == x], dtype=float)
    b = np.asarray([x for x in b if x == x], dtype=float)
    if a.size == 0 or b.size == 0:
        return {'diff': None, 'ci_lo': None, 'ci_hi': None}
    rng = _rng(seed)
    da = a[rng.integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    db = b[rng.integers(0, b.size, size=(n_boot, b.size))].mean(axis=1)
    d = da - db
    lo, hi = np.percentile(d, CI)
    return {'diff': float(a.mean() - b.mean()), 'ci_lo': float(lo), 'ci_hi': float(hi)}


def bootstrap_interaction(arrays, n_boot=N_BOOT, seed=BOOTSTRAP_SEED):
    """CI of y11 - y10 - y01 + y00 by independent per-cell resampling. arrays: {cell: values}."""
    a = {c: np.asarray([x for x in arrays[c] if x == x], dtype=float) for c in CELLS}
    if any(a[c].size == 0 for c in CELLS):
        return {'interaction': None, 'ci_lo': None, 'ci_hi': None}
    rng = _rng(seed)
    m = {c: a[c][rng.integers(0, a[c].size, size=(n_boot, a[c].size))].mean(axis=1) for c in CELLS}
    inter = m['y11'] - m['y10'] - m['y01'] + m['y00']
    lo, hi = np.percentile(inter, CI)
    point = a['y11'].mean() - a['y10'].mean() - a['y01'].mean() + a['y00'].mean()
    return {'interaction': float(point), 'ci_lo': float(lo), 'ci_hi': float(hi)}


# ---------------------------------------------------------------- per-molecule re-scoring
def percell_arrays(sample_smiles, panel_frags):
    """Per-molecule (scaffold_score, sa) reusing the SAME scorers the evaluator/analyze use, so the
    bootstrap arrays are consistent with the reported means."""
    from rdkit import Chem
    from chemiker.rag.scaffolds import BricsScaffoldSet
    from chemiker.rl.scaffold_gaming import _ORACLE
    bss = BricsScaffoldSet.from_scaffolds(panel_frags, mode='overlap', min_frag_atoms=4)
    scores, sas = [], []
    for s in sample_smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        scores.append(float(bss.match(m)))
        sa = _ORACLE.compute('sa', s, mol=m)
        sas.append(float(sa) if sa is not None else float('nan'))
    return {'scaffold_mean': scores, 'mean_sa': sas}


def _read_smiles(path):
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def _panel_frags(path):
    return [ln.split('\t')[0].split()[0] for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.startswith('#')]


# ---------------------------------------------------------------- driver
def _cell_metric(heldout, key):
    """Absolute FINAL-cell outcome for `key` from a cell's heldout_eval.json (FINAL block)."""
    return (heldout.get('final') or {}).get(key)


def build_seed_report(case, seed, cells_spec, do_bootstrap=True):
    """cells_spec[cell] = {complete, heldout, model, sample, panel, model_sha, sample_sha}."""
    loaded, arrays = {}, {}
    for cell in CELLS:
        c = cells_spec[cell]
        complete = json.loads(Path(c['complete']).read_text())
        heldout = json.loads(Path(c['heldout']).read_text())
        validate_cell(case, cell, seed, complete, heldout,
                      _sha256(c['model']), _sha256(c['sample']), c['model_sha'], c['sample_sha'])
        loaded[cell] = heldout
        if do_bootstrap:
            arrays[cell] = percell_arrays(_read_smiles(c['sample']), _panel_frags(c['panel']))
    out = {'case': case, 'seed': seed, 'absolute_cells': {}, 'contrasts': {}, 'bootstrap': {}}
    for cell in CELLS:
        out['absolute_cells'][cell] = {
            **{k: _cell_metric(loaded[cell], k) for k in PRIMARY},
            'diagnostics': {k: _cell_metric(loaded[cell], k) for k in DIAGNOSTICS}}
    for outcome in PRIMARY:
        vals = {c: _cell_metric(loaded[c], outcome) for c in CELLS}
        out['contrasts'][outcome] = {'direction': PRIMARY[outcome], **simple_effects(vals)}
        if do_bootstrap:
            arr = {c: arrays[c][outcome] for c in CELLS}
            out['bootstrap'][outcome] = {
                'cells': {c: bootstrap_mean(arr[c]) for c in CELLS},
                'simple_effect_S_at_A_baseline': bootstrap_diff(arr['y10'], arr['y00']),
                'simple_effect_S_at_A_raised': bootstrap_diff(arr['y11'], arr['y01']),
                'simple_effect_A_at_S_off': bootstrap_diff(arr['y01'], arr['y00']),
                'simple_effect_A_at_S_on': bootstrap_diff(arr['y11'], arr['y10']),
                'interaction': bootstrap_interaction(arr),
                '_note': 'molecule-level bootstrap = SAMPLE-estimation uncertainty only; NOT '
                         'training-seed uncertainty.'}
    return out


def cross_seed_consistency(seed_reports):
    """Case-B two-seed SIGN-AGREEMENT + range per outcome/contrast — NEVER pool molecules."""
    if len(seed_reports) < 2:
        return {}
    out = {}
    keys = ('simple_effect_S_at_A_baseline', 'simple_effect_S_at_A_raised',
            'simple_effect_A_at_S_off', 'simple_effect_A_at_S_on', 'interaction')
    for outcome in PRIMARY:
        out[outcome] = {}
        for k in keys:
            vals = [r['contrasts'][outcome][k] for r in seed_reports]
            signs = {(1 if v > 0 else -1 if v < 0 else 0) for v in vals}
            out[outcome][k] = {'per_seed': vals, 'sign_agreement': len(signs) == 1,
                               'range': [min(vals), max(vals)]}
    out['_scope'] = ('two-seed SENSITIVITY / sign-consistency only — NOT robustness; molecules are '
                     'never pooled across seeds.')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', required=True, help='JSON: {case, seeds:{<seed>:{cell:{...}}}}')
    p.add_argument('--out', required=True)
    p.add_argument('--no-bootstrap', action='store_true', help='skip molecule re-scoring (fast)')
    args = p.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    case = spec['case']
    seed_reports = [build_seed_report(case, int(seed), cells, do_bootstrap=not args.no_bootstrap)
                    for seed, cells in spec['seeds'].items()]
    report = {'report_kind': 'scaffold×SA 2×2 factorial (seed-conditional; REPORTING ONLY)',
              'case': case, 'protocol': {'base_sha256': BASE_SHA_EXPECTED, 'n': N_EXPECTED,
                                         'opt': OPT_EXPECTED, 'bootstrap_seed': BOOTSTRAP_SEED,
                                         'n_boot': N_BOOT},
              'per_seed': seed_reports,
              'cross_seed_consistency': cross_seed_consistency(seed_reports),
              'scope': 'seed-conditional factorial contrasts; NOT general causal attribution.'}
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({'case': case, 'seeds': [r['seed'] for r in seed_reports]}, indent=2))


if __name__ == '__main__':
    main()
