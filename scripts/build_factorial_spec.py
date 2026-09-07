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
REPO_ROOT = CKPTS.parent
RESCORE = CKPTS / 'factorial_rescore'
RESCORE_TAG = 'factorial_rescore_authorized'         # the annotated authorization tag for the re-score
UV_PANEL = '/data/chemiker/data/RAG/uv/uv_brics_scaffolds.smi'
A_PANEL = '/data/chemiker/data/RAG/apistox/contact_strict_brics_scaffolds.smi'


def _git(args):
    import subprocess
    return subprocess.check_output(['git'] + args, cwd=str(REPO_ROOT), text=True).strip()


def _resolve_trusted_eval_commit(tag=RESCORE_TAG, run=_git):
    """Pi 3940: derive the trusted eval commit from the ANNOTATED authorization tag and require the
    working tree to be exactly on it — an exact Git object identity, not byte-hash equality. Raises
    ValueError if the tag is unresolvable or HEAD != its peeled commit."""
    try:
        tag_commit = run(['rev-parse', f'{tag}^{{commit}}'])
    except Exception as ex:
        raise ValueError(f'authorization tag {tag!r} not resolvable: {ex}')
    head = run(['rev-parse', 'HEAD'])
    if not tag_commit or head != tag_commit:
        raise ValueError(f'HEAD {head!r} != {tag!r} peeled commit {tag_commit!r} — refuse to build spec')
    return tag_commit

# EXACT (case,seed,cell) -> training commit (Pi 11:12 item 4). NOT a broad whitelist: one authorized
# commit cannot be substituted into the wrong cell — each cell must have been trained at exactly this
# commit (cfbd125a = seed-1 y00 no-scaffold; d19750f = seed-1 y11 combined; 6b9aa2b = Wave-1 y10/y01
# + all seed-2).
_C_Y00 = 'cfbd125a5911cd75284498f06ed36f54a766113f'
_C_Y11 = 'd19750f5b22f965e4ca14b94fadb62c1bc97a472'
_C_WV1 = '6b9aa2b83c3c8e2f31eac8f18b0a7d4ace1bb9be'
TRAINING_COMMIT = {
    ('B', 20260905, 'y00'): _C_Y00, ('B', 20260905, 'y10'): _C_WV1,
    ('B', 20260905, 'y01'): _C_WV1, ('B', 20260905, 'y11'): _C_Y11,
    ('A', 20260905, 'y00'): _C_Y00, ('A', 20260905, 'y10'): _C_WV1,
    ('A', 20260905, 'y01'): _C_WV1, ('A', 20260905, 'y11'): _C_Y11,
    ('B', 20260908, 'y00'): _C_WV1, ('B', 20260908, 'y10'): _C_WV1,
    ('B', 20260908, 'y01'): _C_WV1, ('B', 20260908, 'y11'): _C_WV1,
}
# the reviewed eval code (build-gate commit): re-scored cells must carry EXACTLY these helper hashes
# in their eval_provenance.json (hash-linked, Pi 11:12 item 4).
EXPECTED_EVAL_SHA = '73fb0af9b335ef24024013d7f5ee640dfb5a7a58c37ff13c99490257c604d479'
EXPECTED_SG_SHA = '9e06725bc38e619a29012f0456ce7e1feb9499e3fa128e6b12c39cf911121fdf'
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


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _validate_rescore_provenance(case, seed, cell, rdir, rstem, trusted_eval_commit):
    """Rescored cells (y00 both cases + seed-2 y10/y11) must carry a hash-linked eval_provenance.json
    written by rescore_support.write_provenance: the reviewed evaluator + scaffold-helper hashes,
    report/sample hashes that match what is on disk (Pi 11:12 item 4), AND a nonempty eval_commit that
    equals the trusted, tag-derived authorization commit (Pi 3940 — exact Git identity, not byte hash)."""
    prov_p = rdir / 'eval_provenance.json'
    if not prov_p.exists():
        raise ValueError(f'{case}/{seed}/{cell}: missing eval_provenance.json in {rdir}')
    prov = json.loads(prov_p.read_text())
    e = []
    if prov.get('evaluator_sha256') != EXPECTED_EVAL_SHA:
        e.append('evaluator_sha256 != reviewed eval code')
    if prov.get('scaffold_gaming_sha256') != EXPECTED_SG_SHA:
        e.append('scaffold_gaming_sha256 != reviewed helper')
    ec = prov.get('eval_commit')
    if not ec:
        e.append('eval_commit missing/empty (byte-hash match is NOT an authorization identity)')
    elif ec != trusted_eval_commit:
        e.append(f'eval_commit {ec} != trusted authorized commit {trusted_eval_commit}')
    psha = prov.get('sha256') or {}
    checks = {'heldout_eval': rdir / (rstem + '.json'),
              'final_sample': rdir / (rstem + '.final_sample.smi'),
              'base_sample': rdir / (rstem + '.base_sample.smi'),
              'comparator_sample': rdir / (rstem + '.comparator_sample.smi')}
    for k, f in checks.items():
        if not f.exists() or psha.get(k) != _sha256(f):
            e.append(f'{k} hash in provenance != on-disk')
    if e:
        raise ValueError(f'{case}/{seed}/{cell}: eval_provenance mismatch: ' + '; '.join(e))
    return ec


def _cell_spec(case, seed, cell, trusted_eval_commit):
    sub, model, rescore = LAYOUT[(case, seed, cell)]
    tdir = CKPTS / sub
    mpath = tdir / model
    rdir = (RESCORE / rescore) if rescore else tdir
    rstem = model + '.heldout_eval'
    complete = json.loads((tdir / (model + '.COMPLETE.json')).read_text())
    commit = complete.get('run_identity', {}).get('git_commit')
    expected = TRAINING_COMMIT[(case, seed, cell)]
    if commit != expected:
        raise ValueError(f'{case}/{seed}/{cell}: training commit {commit} != exact expected {expected}')
    if rescore is not None:                                  # y00 + seed-2 y10/y11: validate hash-link + identity
        _validate_rescore_provenance(case, seed, cell, rdir, rstem, trusted_eval_commit)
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


def build_case(case, seeds, trusted_eval_commit):
    seeds_spec = {seed: {c: _cell_spec(case, seed, c, trusted_eval_commit) for c in afr.CELLS}
                  for seed in seeds}
    reports = [afr.build_seed_report(case, seed, cells) for seed, cells in seeds_spec.items()]
    out = {'case': case, 'per_seed': reports}
    if len(reports) > 1:
        out['cross_seed_consistency'] = afr.cross_seed_consistency(reports)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    # Pi 3940 — trusted eval identity from the annotated tag; HEAD must be exactly on it.
    trusted = _resolve_trusted_eval_commit()
    report = {
        'report_kind': 'scaffold×SA 2×2 factorial over 12 crosslinked cells (seed-conditional; REPORTING ONLY)',
        'scope': 'seed-conditional factorial contrasts; NOT general causal attribution. 2nd Case-B seed = '
                 'sensitivity / sign-consistency, NOT robustness. Case A exploratory / no safety/efficacy claim.',
        'trusted_eval_commit': trusted, 'authorization_tag': RESCORE_TAG,
        'protocol': {'base_sha256': afr.BASE_SHA_EXPECTED, 'n': afr.N_EXPECTED, 'opt': afr.OPT_EXPECTED,
                     'gen_seed': afr.GEN_SEED_EXPECTED, 'bootstrap_seed': afr.BOOTSTRAP_SEED, 'n_boot': afr.N_BOOT},
        'case_B': build_case('B', [20260905, 20260908], trusted),
        'case_A': build_case('A', [20260905], trusted),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print('WROTE', args.out, '— all 12 cells crosslinked; contrasts emitted per seed.')


if __name__ == '__main__':
    main()
