"""Pi 11:12 items 2-3: rescore preflight + shell-level timeout/SIGKILL fallback (unit-tested pure
helpers behind scripts/rescore_factorial_cells.sh) + item 4 provenance hash-linking."""
import json
from pathlib import Path

import pytest

from scripts.rescore_support import (
    preflight, quarantine_incomplete, write_provenance, VOCAB_SHA,
)

# a minimal 1-model table for the fixture (name, subdir, model filename, model sha256)
MSHA = 'a' * 64


def _make_published(ckpts, name='c', sub='case_x', model='m.pt', msha=MSHA):
    d = ckpts / sub
    d.mkdir(parents=True)
    (d / model).write_bytes(b'')                          # empty file -> sha256 of b''
    real_msha = __import__('hashlib').sha256(b'').hexdigest()
    (d / (model + '.vocab.json')).write_bytes(b'')
    # make the vocab hash match VOCAB_SHA by writing the sentinel through a monkeypatch-free trick:
    # instead, this fixture uses its OWN model/vocab sha via a custom models table.
    (d / (model + '.COMPLETE.json')).write_text(json.dumps(
        {'status': 'COMPLETE', 'sha256': {'model_pt': real_msha}}))
    man = d / (model + '.launch_manifest.json')
    man.write_text(json.dumps({'tag': 'x'}))
    man_sha = __import__('hashlib').sha256(man.read_bytes()).hexdigest()
    (d / (model + '.PUBLISHED.json')).write_text(json.dumps(
        {'status': 'PUBLISHED', 'launch_manifest_sha256': man_sha}))
    vocab_sha = __import__('hashlib').sha256(b'').hexdigest()
    return [(name, sub, model, real_msha)], vocab_sha


# ---- item 3: preflight -------------------------------------------------------------------------
def test_preflight_passes_on_clean_published_tree(tmp_path):
    ckpts, out = tmp_path / 'ckpts', tmp_path / 'out'
    models, vocab_sha = _make_published(ckpts)
    assert preflight(ckpts, out, models=models, vocab_sha=vocab_sha) is True


def test_preflight_rejects_existing_output_dir(tmp_path):
    ckpts, out = tmp_path / 'ckpts', tmp_path / 'out'
    models, vocab_sha = _make_published(ckpts)
    (out / 'c').mkdir(parents=True)                       # stale output dir present
    with pytest.raises(ValueError, match='output dir already exists'):
        preflight(ckpts, out, models=models, vocab_sha=vocab_sha)


def test_preflight_rejects_not_published(tmp_path):
    ckpts, out = tmp_path / 'ckpts', tmp_path / 'out'
    models, vocab_sha = _make_published(ckpts)
    p = ckpts / 'case_x' / 'm.pt.PUBLISHED.json'
    p.write_text(json.dumps({'status': 'ROLLED_BACK', 'launch_manifest_sha256': 'x'}))
    with pytest.raises(ValueError, match='PUBLISHED.status'):
        preflight(ckpts, out, models=models, vocab_sha=vocab_sha)


def test_preflight_rejects_manifest_hash_mismatch(tmp_path):
    ckpts, out = tmp_path / 'ckpts', tmp_path / 'out'
    models, vocab_sha = _make_published(ckpts)
    p = ckpts / 'case_x' / 'm.pt.PUBLISHED.json'
    d = json.loads(p.read_text()); d['launch_manifest_sha256'] = 'b' * 64; p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match='launch_manifest_sha256'):
        preflight(ckpts, out, models=models, vocab_sha=vocab_sha)


# ---- item 2: shell-level timeout/SIGKILL fallback ----------------------------------------------
def test_quarantine_fires_when_no_evaluator_marker(tmp_path):
    cell = tmp_path / 'out' / 'case_b_y00'
    cell.mkdir(parents=True)
    (cell / 'm.pt.heldout_eval.final_sample.smi').write_text('CCO\n')   # partial artifact
    qroot = tmp_path / 'out' / 'quarantine'
    res = quarantine_incomplete(cell, cell / 'm.pt.heldout_eval.json', 137, 'SIGKILL', qroot)
    assert res['action'] == 'quarantined' and res['moved']
    assert not cell.exists()                                  # whole partial dir moved away
    dest = Path(res['dest'])
    assert (dest / 'SHELL_INCOMPLETE.json').exists()
    assert (dest / 'm.pt.heldout_eval.final_sample.smi').exists()
    marker = json.loads((dest / 'SHELL_INCOMPLETE.json').read_text())
    assert marker['status'] == 'REPORT_INCOMPLETE_SHELL_FALLBACK' and marker['rc'] == 137


def test_quarantine_noop_when_evaluator_already_marked(tmp_path):
    cell = tmp_path / 'out' / 'case_b_y00'
    cell.mkdir(parents=True)
    (cell / 'm.pt.heldout_eval.json.INCOMPLETE.json').write_text('{}')   # evaluator handled it
    qroot = tmp_path / 'out' / 'quarantine'
    res = quarantine_incomplete(cell, cell / 'm.pt.heldout_eval.json', 70, 'x', qroot)
    assert res['action'] == 'evaluator_marker_present' and not res['moved']
    assert cell.exists()                                      # left in place; evaluator owns it


def test_quarantine_dest_is_fresh_on_collision(tmp_path):
    qroot = tmp_path / 'q'
    for _ in range(2):
        cell = tmp_path / 'case_b_y00'
        cell.mkdir()
        (cell / 'x.smi').write_text('a')
        quarantine_incomplete(cell, cell / 'o.json', 137, 'k', qroot)
    assert (qroot / 'case_b_y00_rc137').exists() and (qroot / 'case_b_y00_rc137_1').exists()


# ---- item 4: provenance hash-linking -----------------------------------------------------------
def test_write_provenance_records_report_and_sample_hashes(tmp_path):
    cell = tmp_path / 'case_b_y00'; cell.mkdir()
    stem = 'm.pt.heldout_eval'
    out = cell / f'{stem}.json'; out.write_text('{"final":{}}')
    for role in ('final', 'base', 'comparator'):
        (cell / f'{stem}.{role}_sample.smi').write_text(role)
    prov = write_provenance(cell, out, 'COMMIT', 'EVALSHA', 'SGSHA')
    assert prov['eval_commit'] == 'COMMIT' and prov['evaluator_sha256'] == 'EVALSHA'
    assert prov['scaffold_gaming_sha256'] == 'SGSHA'
    import hashlib
    assert prov['sha256']['final_sample'] == hashlib.sha256(b'final').hexdigest()
    assert prov['sha256']['heldout_eval'] == hashlib.sha256(b'{"final":{}}').hexdigest()
    assert json.loads((cell / 'eval_provenance.json').read_text()) == prov
