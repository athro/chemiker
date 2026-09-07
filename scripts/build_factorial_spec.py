#!/usr/bin/env python3
"""
Build the hash-addressed 12-cell factorial spec and drive the aggregator (Part 3, Pi aggregator
build-gate). Runs on titan AFTER the read-only re-score/re-emit (scripts/rescore_factorial_cells.sh),
at the reviewed eval commit. Every cell is cross-linked by ablation_factorial_report.crosslink_cell
(on-disk↔COMPLETE/PUBLISHED↔report, comparator/panel/reference pins, identity, completeness) BEFORE
any contrast is emitted; if ANY cell fails, this STOPS and names the failing link — no partial output.

12 cells:
  seed 20260905 Case B: y00(rescored) y10 y01 y11 ; Case A: y00(rescored) y10 y01 y11
  seed 20260908 Case B: y00 y10(re-emitted) y01 y11(re-emitted)
y00 (both cases) + seed-2 y10/y11 read their held-out report from checkpoints/factorial_rescore/;
all other artifacts (model/vocab/COMPLETE/PUBLISHED/launch_manifest) come from the training dir.
"""
import argparse
import json
from pathlib import Path

try:                                    # run from scripts/ (titan) or imported as scripts.build_factorial_spec
    import ablation_factorial_report as afr
except ImportError:
    from scripts import ablation_factorial_report as afr

CKPTS = Path('/home/karwath/dev_new/chemiker/checkpoints')
RESCORE = CKPTS / 'factorial_rescore'
UV_PANEL = '/data/chemiker/data/RAG/uv/uv_brics_scaffolds.smi'
A_PANEL = '/data/chemiker/data/RAG/apistox/contact_strict_brics_scaffolds.smi'

# authorized training commits (anchor whitelist — a cell whose COMPLETE.git_commit is not one of
# these STOPS the build; NOT self-blessed by the spec).
AUTHORIZED_COMMITS = {
    'cfbd125a5911cd75284498f06ed36f54a766113f',   # seed-1 y00 (no-scaffold Stage-2)
    'd19750f5b22f965e4ca14b94fadb62c1bc97a472',   # seed-1 y11 (combined scaffold Gate-3)
    '6b9aa2b83c3c8e2f31eac8f18b0a7d4ace1bb9be',   # Wave-1 seed-1 y10/y01 + all seed-2
}
# cell -> authorized tag (derived from the authorization scheme, not read from the manifest).
TAGS = {
    ('B', 20260905, 'y00'): 'case_b_authorized', ('B', 20260905, 'y11'): 'case_b_scaffold_authorized',
    ('B', 20260905, 'y10'): 'case_b_scaffoldonly_authorized', ('B', 20260905, 'y01'): 'case_b_saonly_authorized',
    ('A', 20260905, 'y00'): 'case_a_authorized', ('A', 20260905, 'y11'): 'case_a_scaffold_authorized',
    ('A', 20260905, 'y10'): 'case_a_scaffoldonly_authorized', ('A', 20260905, 'y01'): 'case_a_saonly_authorized',
    ('B', 20260908, 'y00'): 'case_b_seed2_y00_authorized', ('B', 20260908, 'y10'): 'case_b_seed2_y10_authorized',
    ('B', 20260908, 'y01'): 'case_b_seed2_y01_authorized', ('B', 20260908, 'y11'): 'case_b_seed2_y11_authorized',
}
# cell -> (training subdir, model filename, rescore subdir or None). rescore=None => report lives with model.
LAYOUT = {
    ('B', 20260905, 'y00'): ('case_b_uv', 'rl_uv_nontoxic.pt', 'case_b_y00'),
    ('B', 20260905, 'y10'): ('case_b_scaffoldonly', 'rl_uv_scaffoldonly.pt', None),
    ('B', 20260905, 'y01'): ('case_b_saonly', 'rl_uv_saonly.pt', None),
    ('B', 20260905, 'y11'): ('case_b_scaffold', 'rl_uv_scaffold.pt', None),
    ('A', 20260905, 'y00'): ('case_a_bee', 'rl_bee_safe_demo.pt', 'case_a_y00'),
    ('A', 20260905, 'y10'): ('case_a_scaffoldonly', 'rl_bee_scaffoldonly_demo.pt', None),
    ('A', 20260905, 'y01'): ('case_a_saonly', 'rl_bee_saonly_demo.pt', None),
    ('A', 20260905, 'y11'): ('case_a_scaffold', 'rl_bee_scaffold_demo.pt', None),
    ('B', 20260908, 'y00'): ('case_b_seed2_y00', 'rl_uv_seed2_y00.pt', None),
    ('B', 20260908, 'y10'): ('case_b_seed2_y10', 'rl_uv_seed2_y10.pt', 'case_b_seed2_y10'),
    ('B', 20260908, 'y01'): ('case_b_seed2_y01', 'rl_uv_seed2_y01.pt', None),
    ('B', 20260908, 'y11'): ('case_b_seed2_y11', 'rl_uv_seed2_y11.pt', 'case_b_seed2_y11'),
}


def _cell_spec(case, seed, cell):
    sub, model, rescore = LAYOUT[(case, seed, cell)]
    tdir = CKPTS / sub
    mpath = tdir / model
    rdir = (RESCORE / rescore) if rescore else tdir
    rstem = model + '.heldout_eval'
    complete = json.loads((tdir / (model + '.COMPLETE.json')).read_text())
    commit = complete.get('run_identity', {}).get('git_commit')
    if commit not in AUTHORIZED_COMMITS:
        raise ValueError(f'{case}/{seed}/{cell}: training commit {commit} NOT in the authorized whitelist')
    return {
        'model': str(mpath), 'vocab': str(mpath) + '.vocab.json',
        'complete': str(tdir / (model + '.COMPLETE.json')),
        'published': str(tdir / (model + '.PUBLISHED.json')),
        'launch_manifest': str(tdir / (model + '.launch_manifest.json')),
        'heldout': str(rdir / (rstem + '.json')),
        'final_sample': str(rdir / (rstem + '.final_sample.smi')),
        'base_sample': str(rdir / (rstem + '.base_sample.smi')),
        'comparator_sample': str(rdir / (rstem + '.comparator_sample.smi')),
        'panel': UV_PANEL if case == 'B' else A_PANEL,
        'expected_commit': commit, 'expected_tag': TAGS[(case, seed, cell)],
    }


def build_case(case, seeds):
    seeds_spec = {seed: {c: _cell_spec(case, seed, c) for c in afr.CELLS} for seed in seeds}
    reports = [afr.build_seed_report(case, seed, cells) for seed, cells in seeds_spec.items()]
    out = {'case': case, 'per_seed': reports}
    if len(reports) > 1:
        out['cross_seed_consistency'] = afr.cross_seed_consistency(reports)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    report = {
        'report_kind': 'scaffold×SA 2×2 factorial over 12 crosslinked cells (seed-conditional; REPORTING ONLY)',
        'scope': 'seed-conditional factorial contrasts; NOT general causal attribution. 2nd Case-B seed = '
                 'sensitivity / sign-consistency, NOT robustness. Case A exploratory / no safety/efficacy claim.',
        'protocol': {'base_sha256': afr.BASE_SHA_EXPECTED, 'n': afr.N_EXPECTED, 'opt': afr.OPT_EXPECTED,
                     'gen_seed': afr.GEN_SEED_EXPECTED, 'bootstrap_seed': afr.BOOTSTRAP_SEED, 'n_boot': afr.N_BOOT},
        'case_B': build_case('B', [20260905, 20260908]),
        'case_A': build_case('A', [20260905]),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print('WROTE', args.out, '— all 12 cells crosslinked; contrasts emitted per seed.')


if __name__ == '__main__':
    main()
