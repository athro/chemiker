"""Scaffold×SA factorial ablation build (Pi Gate-1 21:59) — cell-equivalence, anti-leakage, aggregator.

BUILD-ONLY guards: the 4 new configs each differ from their baseline by EXACTLY one knob; the S-off
cell launchers/smokes carry NO scaffold objective and NEVER pass --scaffolds to training (Pi #2),
while every cell is evaluator-scored on the same frozen panel; and the factorial aggregator is
fail-closed on seed/base/N/cell-map and correct on interaction + bootstrap determinism.
"""
import re
from pathlib import Path

import pytest
import yaml

import hashlib
import json

from scripts.ablation_factorial_report import (
    simple_effects, bootstrap_diff, bootstrap_interaction, crosslink_cell,
    BASE_SHA_EXPECTED, VOCAB_SHA_EXPECTED, OPT_EXPECTED, N_EXPECTED, GEN_SEED_EXPECTED,
    CHUNK_EXPECTED, GEN_PROTOCOL_EXPECTED, PINS, REQUIRED_METRIC_KEYS, _obj_sha,
)

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / 'config'

# new config -> (baseline, sa_from, sa_to, scaffold_obj_expected)
CELL_CONFIGS = {
    'objectives_case_b_uv_scaffoldonly_soft.yaml': ('objectives_case_b_uv_scaffold_soft.yaml', 0.5, 0.2, True),
    'objectives_case_a_bee_scaffoldonly_soft.yaml': ('objectives_case_a_bee_scaffold_soft.yaml', 0.5, 0.2, True),
    'objectives_case_b_uv_saonly_soft.yaml': ('objectives_case_b_uv_soft.yaml', 0.2, 0.5, False),
    'objectives_case_a_bee_saonly_soft.yaml': ('objectives_case_a_bee_soft.yaml', 0.2, 0.5, False),
}

# launcher -> S-on (passes --scaffolds to training)
LAUNCHERS = {
    'launch_case_b_uv_scaffoldonly.sh': True, 'launch_case_b_uv_saonly.sh': False,
    'launch_case_a_bee_scaffoldonly.sh': True, 'launch_case_a_bee_saonly.sh': False,
    'launch_case_b_uv_seed2_y00.sh': False, 'launch_case_b_uv_seed2_y10.sh': True,
    'launch_case_b_uv_seed2_y01.sh': False, 'launch_case_b_uv_seed2_y11.sh': True,
}
SMOKES = {'smoke_case_b_uv_scaffoldonly.sh': True, 'smoke_case_a_bee_scaffoldonly.sh': True,
          'smoke_case_b_uv_saonly.sh': False, 'smoke_case_a_bee_saonly.sh': False}


def _objs(rel):
    return {o['name']: o for o in yaml.safe_load((CFG / rel).read_text())['objectives']}


# ---- cell-equivalence: EXACTLY one knob vs baseline (Pi task #4) --------------------------------
@pytest.mark.parametrize('new', sorted(CELL_CONFIGS))
def test_config_differs_from_baseline_by_only_sa_weight(new):
    base, sa_from, sa_to, _ = CELL_CONFIGS[new]
    dn, db = yaml.safe_load((CFG / new).read_text()), yaml.safe_load((CFG / base).read_text())
    on, ob = _objs(new), _objs(base)
    assert set(on) == set(ob), 'objective set changed'
    diffs = [k for k in on if on[k] != ob[k]]
    assert diffs == ['sa'], f'expected only sa to differ, got {diffs}'
    assert ob['sa']['weight'] == sa_from and on['sa']['weight'] == sa_to
    # everything outside `objectives` byte-identical after parse
    assert {k: v for k, v in dn.items() if k != 'objectives'} == \
           {k: v for k, v in db.items() if k != 'objectives'}


@pytest.mark.parametrize('new', sorted(CELL_CONFIGS))
def test_active_objectives_keep_abstain_false(new):
    for name, o in _objs(new).items():
        if not o.get('report_only'):
            assert o.get('abstain_on_fail') is False, f'{new}:{name} must keep abstain_on_fail:false'


# ---- anti-leakage: S-off cells never train on scaffolds; all cells evaluator-scored (Pi #2) -----
def _training_block(text):
    return text.split('scripts/finetune_rl.py')[-1].split('--output')[0]


def _eval_block(text):
    return text.split('scripts/case_b_heldout_eval.py')[-1].split('--out ')[0]


@pytest.mark.parametrize('launcher', sorted(LAUNCHERS))
def test_launcher_training_scaffolds_matches_cell(launcher):
    text = (ROOT / 'scripts' / launcher).read_text()
    s_on = LAUNCHERS[launcher]
    assert ('--scaffolds' in _training_block(text)) is s_on, \
        f'{launcher}: training --scaffolds must be {"present" if s_on else "ABSENT"} (Pi #2)'
    # every cell — S-on AND S-off — is scored on the SAME frozen panel by the evaluator.
    assert '--scaffolds' in _eval_block(text), f'{launcher}: evaluator must score on the panel'
    # mandatory SHA-pinned comparator retained for every cell.
    assert '_check_sha "$COMPARATOR"' in text and 'COMPARATOR_SHA=' in text


@pytest.mark.parametrize('launcher', sorted(LAUNCHERS))
def test_soff_launcher_config_has_no_scaffold_objective(launcher):
    if LAUNCHERS[launcher]:
        return
    m = re.search(r'^OBJ=config/(\S+)$', (ROOT / 'scripts' / launcher).read_text(), re.M)
    assert m, f'{launcher}: no OBJ= line'
    names = set(_objs(m.group(1)))
    assert 'uv_scaffold' not in names and 'bee_scaffold' not in names, \
        f'{launcher}: S-off cell config must have NO scaffold objective'


@pytest.mark.parametrize('smoke', sorted(SMOKES))
def test_smoke_training_scaffolds_matches_cell(smoke):
    text = (ROOT / 'scripts' / smoke).read_text()
    s_on = SMOKES[smoke]
    train = text.split('scripts/finetune_rl.py')[-1].split('scripts/smoke_case_b_check.py')[0]
    assert ('--scaffolds' in train) is s_on, f'{smoke}: training --scaffolds must match S={s_on}'
    assert ('--scaffold-term' in text) is s_on, f'{smoke}: checker scaffold-term must match S={s_on}'


# ---- aggregator: arithmetic, fail-closed, bootstrap determinism (Pi #4,#6,#7) -------------------
def test_simple_effects_and_interaction_arithmetic():
    se = simple_effects({'y00': 1.0, 'y10': 3.0, 'y01': 2.0, 'y11': 5.0})
    assert se['simple_effect_S_at_A_baseline'] == 2.0     # y10 - y00
    assert se['simple_effect_S_at_A_raised'] == 3.0       # y11 - y01
    assert se['simple_effect_A_at_S_off'] == 1.0          # y01 - y00
    assert se['simple_effect_A_at_S_on'] == 2.0           # y11 - y10
    assert se['interaction'] == 1.0                       # 5 - 3 - 2 + 1
    assert se['main_effect_S_avg_of_simple_effects'] == 2.5
    assert 'no unique %-split' in se['_label']


def test_bootstrap_is_deterministic_for_fixed_seed():
    a, b = [0.1, 0.5, 0.9, 0.3, 0.7] * 20, [0.2, 0.2, 0.4] * 20
    assert bootstrap_diff(a, b, seed=42) == bootstrap_diff(a, b, seed=42)
    assert bootstrap_diff(a, b, seed=42) != bootstrap_diff(a, b, seed=7)
    bi = bootstrap_interaction({'y00': a, 'y10': b, 'y01': a, 'y11': b}, seed=3)
    assert bi == bootstrap_interaction({'y00': a, 'y10': b, 'y01': a, 'y11': b}, seed=3)


# ---- cross-linking fixture: a fully-consistent Case-B y10 (S-on) cell on disk ------------------
COMMIT = 'a' * 40
TAG = 'case_b_scaffoldonly_authorized'
SEED_TRAIN = 20260905


def _metric_block():
    return {k: (False if k == 'gaming_fail' else 0.5) for k in REQUIRED_METRIC_KEYS}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_cell(tmp, case='B', cell='y10', seed=SEED_TRAIN):
    """Write a valid, internally cross-linked cell; return (spec, paths) for later mutation."""
    p = {n: tmp / n for n in ('model.pt', 'vocab.json', 'final.smi', 'base.smi', 'comp.smi',
                              'complete.json', 'published.json', 'manifest.json', 'heldout.json')}
    p['model.pt'].write_bytes(b'MODEL-' + cell.encode())
    p['vocab.json'].write_bytes(b'VOCAB-' + cell.encode())
    p['final.smi'].write_text('CCO\nc1ccccc1\n')
    p['base.smi'].write_text('CCN\nCCC\n')
    p['comp.smi'].write_text('CCCO\nCCOC\n')
    hm, hv = _sha(p['model.pt']), _sha(p['vocab.json'])
    hf, hb, hc = _sha(p['final.smi']), _sha(p['base.smi']), _sha(p['comp.smi'])
    pins = PINS[case]
    p['complete.json'].write_text(json.dumps({
        'status': 'COMPLETE', 'sha256': {'model_pt': hm, 'vocab_json': hv},
        'run_identity': {'seed': seed, 'base_sha256': BASE_SHA_EXPECTED,
                         'objectives_sha256': _obj_sha(case, cell), 'git_commit': COMMIT,
                         'opt': dict(OPT_EXPECTED)}}))
    p['manifest.json'].write_text(json.dumps({
        'commit': COMMIT, 'tag_commit': COMMIT, 'authorized_tag': TAG, 'ablation_cell': cell}))
    # PUBLISHED records the TRUE on-disk launch-manifest hash (Pi 3556 #1) — written after the manifest.
    p['published.json'].write_text(json.dumps(
        {'status': 'PUBLISHED', 'launch_manifest_sha256': _sha(p['manifest.json'])}))
    p['heldout.json'].write_text(json.dumps({
        'frozen_protocol': {'n': N_EXPECTED, 'seed': GEN_SEED_EXPECTED, 'chunk': CHUNK_EXPECTED,
                            'generation': dict(GEN_PROTOCOL_EXPECTED)},
        'sha256': {'final_model': hm, 'final_vocab': hv, 'base_model': BASE_SHA_EXPECTED,
                   'base_vocab': VOCAB_SHA_EXPECTED, 'final_sample': hf, 'base_sample': hb,
                   'scaffolds': pins['panel_sha'], 'training_reference': pins['ref_sha']},
        'final': _metric_block(), 'base': _metric_block(),
        'comparator_no_scaffold': {'model_sha256': pins['comp_model_sha'],
                                   'vocab_sha256': pins['comp_vocab_sha'], 'sample_sha256': hc,
                                   'metrics': _metric_block()}}))
    spec = {'case': case, 'cell': cell, 'seed': seed,
            'expected_commit': COMMIT, 'expected_tag': TAG,
            'model': str(p['model.pt']), 'vocab': str(p['vocab.json']),
            'final_sample': str(p['final.smi']), 'base_sample': str(p['base.smi']),
            'comparator_sample': str(p['comp.smi']),
            'complete': str(p['complete.json']), 'published': str(p['published.json']),
            'launch_manifest': str(p['manifest.json']), 'heldout': str(p['heldout.json'])}
    return spec, p


def _edit(path, fn):
    d = json.loads(Path(path).read_text())
    fn(d)
    Path(path).write_text(json.dumps(d))


def _edit_manifest(p, fn):
    """Edit the launch manifest AND refresh PUBLISHED.launch_manifest_sha256 so only the INTENDED
    identity link trips (not the item-1 manifest-hash link)."""
    _edit(p['manifest.json'], fn)
    _edit(p['published.json'], lambda d: d.update(launch_manifest_sha256=_sha(p['manifest.json'])))


def test_crosslink_happy_path(tmp_path):
    spec, _ = make_cell(tmp_path)
    he = crosslink_cell(spec)                    # returns the loaded report, no raise
    assert he['final']['scaffold_mean'] == 0.5


# one mutation per cross-link (Pi 22:27: "mutation tests for each link")
def _m_ondisk_model(spec, p):
    p['model.pt'].write_bytes(b'TAMPERED')                                    # disk != recorded


def _m_ondisk_final_sample(spec, p):
    p['final.smi'].write_text('CCO\nCCO\nDIFFERENT\n')                         # disk != report


def _m_evidence_model(spec, p):
    _edit(p['complete.json'], lambda d: d['sha256'].update(model_pt='b' * 64))  # COMPLETE != disk


def _m_comparator_model(spec, p):
    _edit(p['heldout.json'], lambda d: d['comparator_no_scaffold'].update(model_sha256='b' * 64))


def _m_comparator_vocab(spec, p):
    _edit(p['heldout.json'], lambda d: d['comparator_no_scaffold'].update(vocab_sha256='b' * 64))


def _m_eval_seed(spec, p):
    _edit(p['heldout.json'], lambda d: d['frozen_protocol'].update(seed=111))


def _m_wrong_N(spec, p):
    _edit(p['heldout.json'], lambda d: d['frozen_protocol'].update(n=1000))


def _m_protocol_sampling(spec, p):
    _edit(p['heldout.json'], lambda d: d['frozen_protocol']['generation'].update(temperature=0.7))


def _m_panel_sha(spec, p):
    _edit(p['heldout.json'], lambda d: d['sha256'].update(scaffolds='b' * 64))


def _m_reference_sha(spec, p):
    _edit(p['heldout.json'], lambda d: d['sha256'].update(training_reference='b' * 64))


def _m_commit(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(git_commit='c' * 40))


def _m_tag(spec, p):
    _edit_manifest(p, lambda d: d.update(authorized_tag='wrong_tag'))


def _m_manifest_cell(spec, p):
    _edit_manifest(p, lambda d: d.update(ablation_cell='y00'))


def _m_manifest_commit(spec, p):          # manifest.commit disagrees with COMPLETE.git_commit
    _edit_manifest(p, lambda d: d.update(commit='e' * 40))


def _m_manifest_tag_commit(spec, p):      # manifest.tag_commit disagrees (tested SEPARATELY, Pi #3)
    _edit_manifest(p, lambda d: d.update(tag_commit='f' * 40))


def _m_ablation_cell_none(spec, p):       # a NEW cell (y10) must carry ablation_cell (None rejected)
    _edit_manifest(p, lambda d: d.update(ablation_cell=None))


def _m_published_manifest_hash(spec, p):  # item 1: PUBLISHED.launch_manifest_sha256 != on-disk manifest
    _edit(p['published.json'], lambda d: d.update(launch_manifest_sha256='b' * 64))


def _m_chunk(spec, p):                     # frozen generation chunk != 32
    _edit(p['heldout.json'], lambda d: d['frozen_protocol'].update(chunk=64))


def _m_tamper_base_sample(spec, p):
    p['base.smi'].write_text('CCN\nCCN\nDIFFERENT\n')


def _m_tamper_comparator_sample(spec, p):
    p['comp.smi'].write_text('CCCO\nCCCO\nDIFFERENT\n')


def _m_ondisk_vocab(spec, p):
    p['vocab.json'].write_bytes(b'TAMPERED-VOCAB')


def _m_evidence_vocab(spec, p):
    _edit(p['complete.json'], lambda d: d['sha256'].update(vocab_json='b' * 64))


def _m_report_base_model(spec, p):
    _edit(p['heldout.json'], lambda d: d['sha256'].update(base_model='b' * 64))


def _m_report_base_vocab(spec, p):
    _edit(p['heldout.json'], lambda d: d['sha256'].update(base_vocab='b' * 64))


def _m_omit_base_sample(spec, p):
    spec.pop('base_sample')


def _m_omit_comparator_sample(spec, p):
    spec.pop('comparator_sample')


def _m_omit_vocab(spec, p):
    spec.pop('vocab')


def _m_training_seed(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(seed=20991231))


def _m_base_sha(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(base_sha256='d' * 64))


def _m_opt(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity']['opt'].update(steps=150))


def _m_cellmap_objsha(spec, p):
    _edit(p['complete.json'], lambda d: d['run_identity'].update(objectives_sha256=_obj_sha('B', 'y11')))


def _m_status_incomplete(spec, p):
    _edit(p['complete.json'], lambda d: d.update(status='RUNNING'))


def _m_published_status(spec, p):
    _edit(p['published.json'], lambda d: d.update(status='ROLLED_BACK'))


def _m_missing_metric(spec, p):
    _edit(p['heldout.json'], lambda d: d['final'].pop('scaffold_mean'))


MUTATIONS = [
    _m_ondisk_model, _m_ondisk_final_sample, _m_evidence_model, _m_comparator_model,
    _m_comparator_vocab, _m_eval_seed, _m_wrong_N, _m_protocol_sampling, _m_panel_sha,
    _m_reference_sha, _m_commit, _m_tag, _m_manifest_cell, _m_training_seed, _m_base_sha,
    _m_opt, _m_cellmap_objsha, _m_status_incomplete, _m_published_status, _m_missing_metric,
    # Pi 3556 additions
    _m_manifest_commit, _m_manifest_tag_commit, _m_ablation_cell_none, _m_published_manifest_hash,
    _m_chunk, _m_tamper_base_sample, _m_tamper_comparator_sample, _m_ondisk_vocab, _m_evidence_vocab,
    _m_report_base_model, _m_report_base_vocab, _m_omit_base_sample, _m_omit_comparator_sample,
    _m_omit_vocab,
]


@pytest.mark.parametrize('mutate', MUTATIONS, ids=[m.__name__[3:] for m in MUTATIONS])
def test_crosslink_rejects_each_broken_link(tmp_path, mutate):
    spec, p = make_cell(tmp_path)
    mutate(spec, p)
    with pytest.raises(ValueError):
        crosslink_cell(spec)


def test_legacy_seed1_y00_allows_missing_ablation_cell(tmp_path):
    # seed-1 y00/y11 predate the ablation namespace: missing ablation_cell is the ONLY exception.
    spec, p = make_cell(tmp_path, cell='y00', seed=SEED_TRAIN)
    _edit_manifest(p, lambda d: d.pop('ablation_cell'))
    crosslink_cell(spec)                                        # must NOT raise


def test_new_cell_rejects_missing_ablation_cell(tmp_path):
    # y10 is a NEW cell — a missing/None ablation_cell must be rejected (no legacy exception).
    spec, p = make_cell(tmp_path, cell='y10', seed=SEED_TRAIN)
    _edit_manifest(p, lambda d: d.pop('ablation_cell'))
    with pytest.raises(ValueError):
        crosslink_cell(spec)


# ---- Part 3 spec-builder static consistency (12-cell layout / tags / anchor whitelist) ----------
def test_spec_builder_maps_cover_all_12_cells():
    from scripts import build_factorial_spec as bfs
    expected = {(case, seed, cell)
                for case, seeds in (('B', (20260905, 20260908)), ('A', (20260905,)))
                for seed in seeds for cell in ('y00', 'y10', 'y01', 'y11')}
    assert set(bfs.LAYOUT) == expected, 'LAYOUT must cover exactly the 12 cells'
    assert set(bfs.TAGS) == expected, 'TAGS must cover exactly the 12 cells'
    # exact per-cell training-commit map (Pi 11:12 item 4) — no broad whitelist.
    assert set(bfs.TRAINING_COMMIT) == expected, 'TRAINING_COMMIT must be per-cell, all 12'
    assert all(len(v) == 40 for v in bfs.TRAINING_COMMIT.values())
    assert bfs.TRAINING_COMMIT[('B', 20260905, 'y00')] != bfs.TRAINING_COMMIT[('B', 20260905, 'y11')]
    assert len(bfs.EXPECTED_EVAL_SHA) == 64 and len(bfs.EXPECTED_SG_SHA) == 64
    # y00/y11 map to a rescore report dir or a training dir; y10/y01 seed-1 live with the model.
    assert bfs.LAYOUT[('B', 20260905, 'y00')][2] == 'case_b_y00'
    assert bfs.LAYOUT[('B', 20260908, 'y10')][2] == 'case_b_seed2_y10'
    assert bfs.LAYOUT[('B', 20260905, 'y10')][2] is None


# ---- Pi 3940: exact eval-commit identity for rescored cells ------------------------------------
def _valid_rescore_dir(tmp, eval_commit):
    from scripts.rescore_support import write_provenance
    from scripts import build_factorial_spec as bfs
    rdir = tmp / 'case_b_y00'; rdir.mkdir()
    stem = 'm.pt.heldout_eval'
    out = rdir / f'{stem}.json'; out.write_text('{"final":{}}')
    for role in ('final', 'base', 'comparator'):
        (rdir / f'{stem}.{role}_sample.smi').write_text(role)
    write_provenance(rdir, out, eval_commit, bfs.EXPECTED_EVAL_SHA, bfs.EXPECTED_SG_SHA)
    return rdir, stem


def test_rescore_provenance_accepts_matching_eval_commit(tmp_path):
    from scripts import build_factorial_spec as bfs
    rdir, stem = _valid_rescore_dir(tmp_path, 'COMMIT123')
    assert bfs._validate_rescore_provenance('B', 20260905, 'y00', rdir, stem, 'COMMIT123') == 'COMMIT123'


def test_rescore_provenance_rejects_missing_eval_commit(tmp_path):
    import json as _json
    from scripts import build_factorial_spec as bfs
    rdir, stem = _valid_rescore_dir(tmp_path, 'COMMIT123')
    p = rdir / 'eval_provenance.json'
    d = _json.loads(p.read_text()); d['eval_commit'] = ''; p.write_text(_json.dumps(d))
    with pytest.raises(ValueError, match='eval_commit missing'):
        bfs._validate_rescore_provenance('B', 20260905, 'y00', rdir, stem, 'COMMIT123')


def test_rescore_provenance_rejects_wrong_eval_commit(tmp_path):
    from scripts import build_factorial_spec as bfs
    rdir, stem = _valid_rescore_dir(tmp_path, 'WRONGCOMMIT')
    with pytest.raises(ValueError, match='eval_commit'):
        bfs._validate_rescore_provenance('B', 20260905, 'y00', rdir, stem, 'COMMIT123')


def test_resolve_trusted_commit_requires_head_on_tag():
    from scripts import build_factorial_spec as bfs
    # matching HEAD == peeled tag commit -> returns it
    assert bfs._resolve_trusted_eval_commit(run=lambda a: 'abc123') == 'abc123'

    def _mismatch(args):                                      # tag peels to one commit, HEAD is elsewhere
        return 'TAGCOMMIT' if args[-1].endswith('^{commit}') else 'HEADCOMMIT'
    with pytest.raises(ValueError, match='HEAD'):
        bfs._resolve_trusted_eval_commit(run=_mismatch)

    def _missing(args):                                       # tag not resolvable
        if args[-1].endswith('^{commit}'):
            raise RuntimeError('unknown revision')
        return 'x'
    with pytest.raises(ValueError, match='not resolvable'):
        bfs._resolve_trusted_eval_commit(run=_missing)
