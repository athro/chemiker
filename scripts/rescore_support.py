#!/usr/bin/env python3
"""
Support helpers for the read-only re-score/re-emit launcher (Pi 11:12 items 2-4). Pure, unit-tested
functions + a small CLI the launcher shells out to:

  preflight    — items 3: ALL four target output dirs must be ABSENT, and every source model's
                 vocab / COMPLETE (status + model hash) / PUBLISHED (status + launch-manifest hash)
                 must verify, proving the "read-only over PUBLISHED+COMPLETE models" premise BEFORE
                 spending the N=2000 report runs.
  quarantine   — item 2: shell-level fallback for timeout/SIGKILL (when main()'s Python handler could
                 not run). If NO evaluator marker exists, write a fail-closed INCOMPLETE record and
                 move the whole partial cell dir to a FRESH quarantine location; the caller preserves
                 the original exit status.
  provenance   — item 4: after a successful re-score, hash-link the artifacts — evaluator + scaffold
                 helper hashes, full report + final/base/comparator sample hashes, eval commit —
                 into eval_provenance.json, which build_factorial_spec.py then validates.
"""
import argparse
import hashlib
import json
from pathlib import Path

VOCAB_SHA = '46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96'
# (output-dir name, training subdir, model filename, pinned model sha256) for the 4 re-scored cells.
MODELS = [
    ('case_b_y00', 'case_b_uv', 'rl_uv_nontoxic.pt',
     '7abf30be30fa604ea8219b986a97f3af3b9a75ee9032d3c595a55952d82049b3'),
    ('case_a_y00', 'case_a_bee', 'rl_bee_safe_demo.pt',
     '50378a6bd189abd203c84bf2caa1114fb18276acd6a0a99dec13bbc08ca2fc9b'),
    ('case_b_seed2_y10', 'case_b_seed2_y10', 'rl_uv_seed2_y10.pt',
     '9e66b861ebd7e5c5920c2a74f092142d9f1746cf89f79fbf103dce5008a48b29'),
    ('case_b_seed2_y11', 'case_b_seed2_y11', 'rl_uv_seed2_y11.pt',
     '4bf3415a84d7586b1fb7d6dc451f3db6f535c7987827d2e46884bcec8e4dcce1'),
]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---- item 3: preflight -------------------------------------------------------------------------
def preflight(ckpts_root, outroot, models=MODELS, vocab_sha=VOCAB_SHA):
    """Raise ValueError (naming EVERY failing check) unless: all 4 output dirs absent, and each source
    model's vocab/COMPLETE(status+hash)/PUBLISHED(status+manifest-hash) verify."""
    ckpts_root, outroot = Path(ckpts_root), Path(outroot)
    e = []
    for name, _sub, _m, _s in models:
        if (outroot / name).exists():
            e.append(f'preflight: output dir already exists (fresh mode): {outroot / name}')
    for name, sub, mfile, msha in models:
        d = ckpts_root / sub
        model, vocab = d / mfile, d / (mfile + '.vocab.json')
        comp_p, pub_p, man_p = (d / (mfile + '.COMPLETE.json'), d / (mfile + '.PUBLISHED.json'),
                                d / (mfile + '.launch_manifest.json'))
        for p in (model, vocab, comp_p, pub_p, man_p):
            if not p.exists():
                e.append(f'preflight[{name}]: missing {p.name}')
        if not (model.exists() and vocab.exists() and comp_p.exists() and pub_p.exists() and man_p.exists()):
            continue
        if _sha256(model) != msha:
            e.append(f'preflight[{name}]: model sha != pinned')
        if _sha256(vocab) != vocab_sha:
            e.append(f'preflight[{name}]: vocab sha != pinned Stage-1 vocab')
        comp, pub = json.loads(comp_p.read_text()), json.loads(pub_p.read_text())
        if comp.get('status') != 'COMPLETE':
            e.append(f'preflight[{name}]: COMPLETE.status != COMPLETE')
        if (comp.get('sha256') or {}).get('model_pt') != msha:
            e.append(f'preflight[{name}]: COMPLETE.model_pt != pinned/disk model sha')
        if pub.get('status') != 'PUBLISHED':
            e.append(f'preflight[{name}]: PUBLISHED.status != PUBLISHED')
        if pub.get('launch_manifest_sha256') != _sha256(man_p):
            e.append(f'preflight[{name}]: PUBLISHED.launch_manifest_sha256 != on-disk manifest hash')
    if e:
        raise ValueError('FATAL rescore preflight: ' + '; '.join(e))
    return True


# ---- item 2: shell-level timeout/SIGKILL fallback ----------------------------------------------
def quarantine_incomplete(cell_dir, out_json, rc, reason, quarantine_root):
    """If the evaluator did NOT already mark this report INCOMPLETE (e.g. timeout/SIGKILL killed the
    Python handler), write a fail-closed shell INCOMPLETE record and MOVE the partial cell dir to a
    fresh quarantine location. Returns a dict describing the action."""
    cell_dir, quarantine_root = Path(cell_dir), Path(quarantine_root)
    if list(cell_dir.glob('*.INCOMPLETE.json')):
        return {'action': 'evaluator_marker_present', 'moved': False}
    (cell_dir / 'SHELL_INCOMPLETE.json').write_text(json.dumps({
        'status': 'REPORT_INCOMPLETE_SHELL_FALLBACK', 'rc': rc, 'reason': reason,
        'out_json': str(out_json),
        'note': 'evaluator Python handler did not run (timeout/SIGKILL); shell fallback fired'}, indent=2))
    quarantine_root.mkdir(parents=True, exist_ok=True)
    base = quarantine_root / f'{cell_dir.name}_rc{rc}'
    dest, i = base, 0
    while dest.exists():                                     # deterministic fresh name (no clock/rng)
        i += 1
        dest = quarantine_root / f'{cell_dir.name}_rc{rc}_{i}'
    cell_dir.rename(dest)
    return {'action': 'quarantined', 'moved': True, 'dest': str(dest)}


# ---- item 4: hash-linked provenance ------------------------------------------------------------
def write_provenance(cell_dir, out_json, eval_commit, eval_sha, sg_sha):
    cell_dir, out_json = Path(cell_dir), Path(out_json)
    stem = out_json.stem                                     # <model>.heldout_eval
    sha = {'heldout_eval': _sha256(out_json)}
    for role in ('final', 'base', 'comparator'):
        f = cell_dir / f'{stem}.{role}_sample.smi'
        sha[f'{role}_sample'] = _sha256(f) if f.exists() else None
    prov = {'cell': cell_dir.name, 'eval_commit': eval_commit,
            'evaluator_sha256': eval_sha, 'scaffold_gaming_sha256': sg_sha,
            'sha256': sha, 'training_commit_unchanged': True}
    (cell_dir / 'eval_provenance.json').write_text(json.dumps(prov, indent=2))
    return prov


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('preflight'); a.add_argument('--ckpts', required=True); a.add_argument('--outroot', required=True)
    b = sub.add_parser('quarantine')
    b.add_argument('--dir', required=True); b.add_argument('--out', required=True)
    b.add_argument('--rc', required=True); b.add_argument('--reason', default=''); b.add_argument('--quarantine-root', required=True)
    c = sub.add_parser('provenance')
    c.add_argument('--dir', required=True); c.add_argument('--out', required=True)
    c.add_argument('--eval-commit', required=True); c.add_argument('--eval-sha', required=True); c.add_argument('--sg-sha', required=True)
    args = p.parse_args()
    if args.cmd == 'preflight':
        preflight(args.ckpts, args.outroot); print('preflight OK')
    elif args.cmd == 'quarantine':
        print(json.dumps(quarantine_incomplete(args.dir, args.out, args.rc, args.reason, args.quarantine_root)))
    elif args.cmd == 'provenance':
        write_provenance(args.dir, args.out, args.eval_commit, args.eval_sha, args.sg_sha)
        print('provenance written')


if __name__ == '__main__':
    main()
