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
import yaml

REPO = Path(__file__).resolve().parent.parent

# ---- FROZEN expected protocol (all ablation cells share it; mismatch = fatal) ----
BASE_SHA_EXPECTED = 'c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902'
VOCAB_SHA_EXPECTED = '46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96'  # pinned Stage-1 vocab
N_EXPECTED = 2000                       # evaluator FROZEN_N
OPT_EXPECTED = {'steps': 300, 'batch_size': 32, 'sigma': 80.0, 'learning_rate': 0.0001}
SEED1, SEED2 = 20260905, 20260908       # matched seed / second-seed (Case B only)
BOOTSTRAP_SEED = 20260908               # PREDECLARED (no Date/random); reproducible CIs
N_BOOT = 2000
CI = (2.5, 97.5)
CELLS = ('y00', 'y10', 'y01', 'y11')

# ---- FROZEN generation protocol recorded in every held-out report (evaluator constants) ----
GEN_SEED_EXPECTED = 20260906            # eval/generation seed (distinct from the TRAINING seed)
CHUNK_EXPECTED = 32
GEN_PROTOCOL_EXPECTED = {'temperature': 1.0, 'top_k': 0, 'top_p': 1.0}

# ---- per-case PINNED reference/panel/comparator hashes (the aggregator does not trust the spec) ----
PINS = {
    'B': {'panel_sha': '3119ac5027f34972c89c98d6b0d815fc8a24d18ae7c25b39cae81f66c75a3189',
          'ref_sha': 'e813670b1e1ffe1228e926700f887d150c5def614043a4e4a660ecb22e3be591',
          'comp_model_sha': '7abf30be30fa604ea8219b986a97f3af3b9a75ee9032d3c595a55952d82049b3',
          'comp_vocab_sha': '46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96'},
    'A': {'panel_sha': 'ce57204453f51107cd52fde7f8754a7a1deb7ed14a6db3c534a4b0c9b9ed5d1b',
          'ref_sha': 'c46d81f849312163b85263824c681bd9efb48cee955868b9df97d7beacb37712',
          'comp_model_sha': '50378a6bd189abd203c84bf2caa1114fb18276acd6a0a99dec13bbc08ca2fc9b',
          'comp_vocab_sha': '46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96'},
}
# every final/base/comparator metric block must carry these before a cell is averaged (completeness).
REQUIRED_METRIC_KEYS = ('scaffold_mean', 'mean_sa', 'validity', 'unique_frac', 'int_diversity',
                        'murcko_diversity', 'mean_mw', 'scaffold_zero_frac', 'scaffold_one_frac',
                        'n_high_score', 'tiny_high_frac', 'corr_score_sa', 'corr_score_mw',
                        'heldout_nn_homing_mean', 'heldout_exact_copy_rate',
                        'training_exact_copy_rate', 'gaming_fail')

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


# ---------------------------------------------------------------- fail-closed cross-linking (Pi 22:27)
def _load(path):
    return json.loads(Path(path).read_text())


def _config_has_scaffold(case, cell):
    names = {o['name'] for o in yaml.safe_load((REPO / CELL_CONFIG[(case, cell)]).read_text())['objectives']}
    return ('uv_scaffold' in names) or ('bee_scaffold' in names)


def crosslink_cell(spec):
    """Independently cross-link ONE cell's on-disk artifacts to its COMPLETE / PUBLISHED / launch-
    manifest / held-out evidence and to the PINNED protocol — NOT to spec-supplied hashes (Pi 22:27).
    Returns the loaded held-out report; raises ValueError naming EVERY failing link (fail-closed).

    spec keys: case, cell, seed, expected_commit, expected_tag, model, final_sample, base_sample,
               comparator_sample, complete, published, launch_manifest, heldout.
    """
    case, cell, seed = spec['case'], spec['cell'], spec['seed']
    pins = PINS[case]
    complete, published = _load(spec['complete']), _load(spec['published'])
    lm, he = _load(spec['launch_manifest']), _load(spec['heldout'])
    rsha = he.get('sha256') or {}
    csha = complete.get('sha256') or {}
    comp_block = he.get('comparator_no_scaffold') or {}
    ri = complete.get('run_identity') or {}
    fp = he.get('frozen_protocol') or {}
    e = []

    # (5) COMPLETENESS — status + all required metric keys; a REPORT_INCOMPLETE/partial cell is rejected.
    if complete.get('status') != 'COMPLETE':
        e.append(f'completeness: COMPLETE.status={complete.get("status")!r} != COMPLETE')
    if published.get('status') != 'PUBLISHED':
        e.append(f'completeness: PUBLISHED.status={published.get("status")!r} != PUBLISHED')
    for name, blk in (('final', he.get('final')), ('base', he.get('base')),
                      ('comparator', comp_block.get('metrics'))):
        miss = [k for k in REQUIRED_METRIC_KEYS if k not in (blk or {})]
        if not blk or miss:
            e.append(f'completeness: {name} block missing {miss or "entirely"}')

    # (1) ON-DISK HASH MATCH + (2) EVIDENCE CROSS-LINK — model .pt and its vocab.
    disk_model = _sha256(spec['model'])
    if disk_model != rsha.get('final_model'):
        e.append(f'ondisk-model: disk {disk_model[:12]} != report.final_model {str(rsha.get("final_model"))[:12]}')
    if disk_model != csha.get('model_pt'):
        e.append(f'evidence-model: disk {disk_model[:12]} != COMPLETE.sha256.model_pt {str(csha.get("model_pt"))[:12]}')
    if not spec.get('vocab'):
        e.append('ondisk-vocab: FINAL vocab path required but not supplied')
    else:
        disk_vocab = _sha256(spec['vocab'])
        if disk_vocab != rsha.get('final_vocab'):
            e.append('ondisk-vocab: disk vocab != report.sha256.final_vocab')
        if disk_vocab != csha.get('vocab_json'):
            e.append('evidence-vocab: disk vocab != COMPLETE.sha256.vocab_json')

    # ALL THREE samples are REQUIRED (Pi 3556 #2) — each on-disk hash cross-linked to the report.
    for key, recorded, label in (('final_sample', rsha.get('final_sample'), 'final'),
                                 ('base_sample', rsha.get('base_sample'), 'base'),
                                 ('comparator_sample', comp_block.get('sample_sha256'), 'comparator')):
        path = spec.get(key)
        if not path:
            e.append(f'ondisk-sample: {label} sample path REQUIRED but not supplied')
        elif _sha256(path) != recorded:
            e.append(f'ondisk-sample: {label}-sample disk != recorded report hash')

    # (2) BASE model+vocab in the report must be the PINNED Stage-1 objects; comparator = PINNED no-scaffold.
    if rsha.get('base_model') != BASE_SHA_EXPECTED:
        e.append('evidence: report base_model != pinned Stage-1 base')
    if rsha.get('base_vocab') != VOCAB_SHA_EXPECTED:
        e.append('evidence: report base_vocab != pinned Stage-1 vocab')
    if comp_block.get('model_sha256') != pins['comp_model_sha']:
        e.append('comparator: model sha != pinned no-scaffold comparator')
    if comp_block.get('vocab_sha256') != pins['comp_vocab_sha']:
        e.append('comparator: vocab sha != pinned comparator vocab')

    # (1) LAUNCH-MANIFEST cross-link — on-disk manifest hash must equal PUBLISHED.launch_manifest_sha256.
    if _sha256(spec['launch_manifest']) != published.get('launch_manifest_sha256'):
        e.append('evidence: on-disk launch_manifest sha != PUBLISHED.launch_manifest_sha256')

    # (3) PROTOCOL — eval seed / N / chunk / sampling + reference + panel hashes (all vs PINNED).
    if fp.get('seed') != GEN_SEED_EXPECTED:
        e.append(f'protocol: eval seed {fp.get("seed")} != {GEN_SEED_EXPECTED}')
    if fp.get('n') != N_EXPECTED:
        e.append(f'protocol: N {fp.get("n")} != {N_EXPECTED}')
    if fp.get('chunk') != CHUNK_EXPECTED:
        e.append(f'protocol: chunk {fp.get("chunk")} != {CHUNK_EXPECTED}')
    if fp.get('generation') != GEN_PROTOCOL_EXPECTED:
        e.append('protocol: generation sampling != frozen {temperature:1.0,top_k:0,top_p:1.0}')
    if rsha.get('scaffolds') != pins['panel_sha']:
        e.append('protocol: BRICS panel sha != pinned frozen panel')
    if rsha.get('training_reference') != pins['ref_sha']:
        e.append('protocol: RAG reference sha != pinned reference')

    # (4) IDENTITY — training seed / base / commit / tag + cell-label ↔ config ↔ manifest.
    if ri.get('seed') != seed:
        e.append(f'identity: training seed {ri.get("seed")} != declared {seed}')
    if ri.get('base_sha256') != BASE_SHA_EXPECTED:
        e.append('identity: base sha != pinned Stage-1 base')
    for k, v in OPT_EXPECTED.items():
        if (ri.get('opt') or {}).get(k) != v:
            e.append(f'protocol: opt.{k} {(ri.get("opt") or {}).get(k)} != {v}')
    if ri.get('objectives_sha256') != _obj_sha(case, cell):
        e.append(f'cellmap: COMPLETE objectives sha != committed {case}/{cell} config')
    # TRUST ANCHOR (Pi 3556 #3): the commit is trusted only when THREE independent records agree —
    # COMPLETE.git_commit, manifest.commit, manifest.tag_commit — tested SEPARATELY (not spec-blessed).
    if ri.get('git_commit') != lm.get('commit'):
        e.append('identity: launch-manifest commit != COMPLETE.git_commit')
    if ri.get('git_commit') != lm.get('tag_commit'):
        e.append('identity: launch-manifest tag_commit != COMPLETE.git_commit')
    exp_commit = spec.get('expected_commit')
    if exp_commit and ri.get('git_commit') != exp_commit:
        e.append('identity: git_commit != expected anchor')
    if spec.get('expected_tag') and lm.get('authorized_tag') != spec['expected_tag']:
        e.append(f'identity: manifest authorized_tag {lm.get("authorized_tag")!r} != expected')
    # NEW cells MUST carry manifest ablation_cell == cell (reject None). The seed-1 y00/y11 comparators
    # predate the ablation namespace and are the ONLY legacy exception (their commit/tag/model are pinned).
    legacy = (seed == SEED1 and cell in ('y00', 'y11'))
    amc = lm.get('ablation_cell')
    if legacy:
        if amc not in (None, cell):
            e.append(f'cellmap: legacy manifest ablation_cell {amc!r} != {cell}')
    elif amc != cell:
        e.append(f'cellmap: manifest ablation_cell {amc!r} != declared {cell} (required for new cells)')
    s_on = cell in ('y10', 'y11')
    if _config_has_scaffold(case, cell) != s_on:
        e.append(f'cellmap: cell {cell} S-on={s_on} but its config scaffold-objective={not s_on}')

    if e:
        raise ValueError(f'FATAL cell integrity [{case}/{cell} seed {seed}]: ' + '; '.join(e))
    return he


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
    """cells_spec[cell] = full crosslink spec (see crosslink_cell) + 'panel' path for bootstrap.
    Every cell is cross-linked to its on-disk + COMPLETE/PUBLISHED/manifest evidence BEFORE any
    number is read; a failing cell raises (fail-closed) and no contrasts are emitted for the seed."""
    loaded, arrays = {}, {}
    for cell in CELLS:
        c = {**cells_spec[cell], 'case': case, 'cell': cell, 'seed': seed}
        loaded[cell] = crosslink_cell(c)
        if do_bootstrap:
            arrays[cell] = percell_arrays(_read_smiles(c['final_sample']), _panel_frags(c['panel']))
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
