"""
Injected-failure tests for the outer launch containment (wispa-Pi 2026-09-05 S2).

Drives chemiker.rl.launch_contain.run_contained with stub training commands that
simulate each failure mode — timeout, CUDA-OOM, nonzero exit, and a valid exit whose
artifacts fail validation — plus a happy path, asserting:
  * every failure QUARANTINES the whole attempt and NEVER writes a PUBLISHED marker;
  * only a validated exit-0 run PUBLISHES, with the PUBLISHED marker written LAST;
  * publication is no-clobber.
Also unit-tests the real endpoint-coverage / inner-manifest validators, and a real
tiny-model reload validator.
"""

import json
import sys
import time
from pathlib import Path

import pytest

from chemiker.rl.launch_contain import (
    run_contained, build_publication_validators, validate_endpoint_coverage,
    validate_inner_complete_and_hash, validate_model_reload_finite, _named,
)

NAME = 'rl_test.pt'


def _cmd(code: str):
    """A stub training command: python -c <code>."""
    return [sys.executable, '-c', code]


def _ok_validator(err=None):
    return _named('stub', lambda ad, nm: err)


# --------------------------------------------------------------- injected failures
def test_timeout_quarantines(tmp_path):
    outcome, loc = run_contained(
        _cmd('import time; time.sleep(30)'),
        tmp_path / 'attempt', tmp_path / 'pub' / NAME, timeout_seconds=1.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:timeout'
    assert not (tmp_path / 'pub' / NAME).exists()
    assert not list(tmp_path.glob('**/*.PUBLISHED.json'))
    assert (loc / 'QUARANTINE.json').exists()


def test_oom_quarantines(tmp_path):
    outcome, loc = run_contained(
        _cmd('import sys; sys.stderr.write("CUDA out of memory\\n"); sys.exit(1)'),
        tmp_path / 'attempt', tmp_path / 'pub' / NAME, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:oom'
    assert not (tmp_path / 'pub' / NAME).exists()
    assert not list(tmp_path.glob('**/*.PUBLISHED.json'))


def test_nonzero_exit_quarantines(tmp_path):
    outcome, loc = run_contained(
        _cmd('import sys; sys.exit(3)'),
        tmp_path / 'attempt', tmp_path / 'pub' / NAME, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:nonzero-exit:3'
    assert not (tmp_path / 'pub' / NAME).exists()
    assert not list(tmp_path.glob('**/*.PUBLISHED.json'))


def test_incomplete_exit75_quarantines(tmp_path):
    # finetune_rl raises SystemExit(75) on INCOMPLETE (signal/wall/stop-trigger) -> quarantine
    outcome, loc = run_contained(
        _cmd('import sys; sys.exit(75)'),
        tmp_path / 'attempt', tmp_path / 'pub' / NAME, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:nonzero-exit:75'
    assert not (tmp_path / 'pub' / NAME).exists()


def test_invalid_final_quarantines(tmp_path):
    # child exits 0 but a validator rejects the artifacts -> quarantine, never published
    outcome, loc = run_contained(
        _cmd('print("done ok")'),
        tmp_path / 'attempt', tmp_path / 'pub' / NAME, timeout_seconds=30.0,
        validators=[_ok_validator('model failed finite check')],
        quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:invalid-final'
    assert not (tmp_path / 'pub' / NAME).exists()
    assert not list(tmp_path.glob('**/*.PUBLISHED.json'))
    assert (loc / 'VALIDATION_ERRORS.json').exists()


def test_happy_path_publishes_marker_last(tmp_path):
    attempt = tmp_path / 'attempt'
    pub = tmp_path / 'pub' / NAME
    # stub writes the model + a sidecar into the attempt dir, then exits 0
    code = (f'import os,pathlib; d=pathlib.Path({str(attempt)!r}); d.mkdir(parents=True,exist_ok=True);'
            f'(d/{NAME!r}).write_text("weights");'
            f'(d/({NAME!r}+".vocab.json")).write_text("{{}}")')
    outcome, loc = run_contained(
        _cmd(code), attempt, pub, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'published'
    assert pub.exists()
    marker = pub.parent / (NAME + '.PUBLISHED.json')
    assert marker.exists()
    # marker is the LAST thing written (>= model mtime)
    assert marker.stat().st_mtime >= pub.stat().st_mtime
    rec = json.loads(marker.read_text())
    assert rec['status'] == 'PUBLISHED' and rec['model'] == NAME


def test_publish_is_no_clobber(tmp_path):
    pub = tmp_path / 'pub' / NAME
    pub.parent.mkdir(parents=True)
    pub.write_text('pre-existing')            # a prior model already at the target
    attempt = tmp_path / 'attempt'
    code = (f'import pathlib; d=pathlib.Path({str(attempt)!r}); d.mkdir(parents=True,exist_ok=True);'
            f'(d/{NAME!r}).write_text("weights")')
    outcome, loc = run_contained(
        _cmd(code), attempt, pub, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:publish-clobber'
    assert pub.read_text() == 'pre-existing'   # untouched
    assert not (pub.parent / (NAME + '.PUBLISHED.json')).exists()


def test_mid_publication_io_failure_rolls_back_and_quarantines(tmp_path, monkeypatch):
    # inject an I/O failure on the 2nd move (into the publish dir); the publish must roll back
    # every moved file and quarantine — never leaving a partial in the canonical publish dir.
    import chemiker.rl.launch_contain as lc
    real_move = lc.shutil.move
    calls = {'n': 0}

    def flaky_move(src, dst):
        calls['n'] += 1
        if calls['n'] == 2:                    # 2nd move = 2nd published artifact
            raise OSError('injected disk failure mid-publish')
        return real_move(src, dst)
    monkeypatch.setattr(lc.shutil, 'move', flaky_move)

    attempt = tmp_path / 'attempt'
    pub = tmp_path / 'pub' / NAME
    # stub writes TWO artifacts so the 2nd move fails
    code = (f'import pathlib; d=pathlib.Path({str(attempt)!r}); d.mkdir(parents=True,exist_ok=True);'
            f'(d/{NAME!r}).write_text("w");'
            f'(d/({NAME!r}+".vocab.json")).write_text("{{}}")')
    outcome, loc = run_contained(
        _cmd(code), attempt, pub, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:publish-io'
    assert not pub.parent.exists() or not any(pub.parent.iterdir())   # publish dir empty/absent
    assert not list(tmp_path.glob('**/*.PUBLISHED.json'))
    assert (loc / 'PUBLISH_ERROR.json').exists()


def test_marker_write_failure_rolls_back(tmp_path, monkeypatch):
    # inject a failure when writing the PUBLISHED.json marker; the whole publish must roll back
    # (moved artifacts + copied manifest + partial marker) and quarantine — NO canonical prefix left.
    import chemiker.rl.launch_contain as lc
    real_write = lc._atomic_write_json

    def flaky_write(path, obj):
        if str(path).endswith('.PUBLISHED.json'):
            raise OSError('injected marker write failure')
        return real_write(path, obj)
    monkeypatch.setattr(lc, '_atomic_write_json', flaky_write)

    attempt = tmp_path / 'attempt'
    pub = tmp_path / 'pub' / NAME
    code = (f'import pathlib; d=pathlib.Path({str(attempt)!r}); d.mkdir(parents=True,exist_ok=True);'
            f'(d/{NAME!r}).write_text("w");'
            f'(d/"launch_manifest.json").write_text(\'{{"case":"B"}}\')')
    outcome, loc = run_contained(
        _cmd(code), attempt, pub, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'quarantined:publish-io'
    # NO canonical published prefix remains: no model, no manifest copy, no marker
    assert not pub.exists()
    assert not (pub.parent / (NAME + '.launch_manifest.json')).exists()
    assert not list(tmp_path.glob('**/*.PUBLISHED.json'))
    assert not list((pub.parent).glob(NAME + '*')) if pub.parent.exists() else True


def test_no_retry_single_invocation(tmp_path):
    # the child records how many times it ran; containment must invoke it exactly once
    counter = tmp_path / 'runs.txt'
    code = (f'import pathlib; p=pathlib.Path({str(counter)!r});'
            f'p.write_text(str(int(p.read_text()) + 1) if p.exists() else "1"); import sys; sys.exit(2)')
    run_contained(_cmd(code), tmp_path / 'attempt', tmp_path / 'pub' / NAME,
                  timeout_seconds=30.0, validators=[_ok_validator()],
                  quarantine_root=tmp_path / 'quar')
    assert counter.read_text() == '1'          # NO retry


# --------------------------------------------------------------- real validators
def _write_complete(attempt: Path, *, after, model_bytes=b'stub', status='COMPLETE',
                    endpoint_history=None):
    attempt.mkdir(parents=True, exist_ok=True)
    (attempt / NAME).write_bytes(model_bytes)
    from chemiker.training.checkpoint import sha256_file
    man = {'status': status, 'after_eval': after,
           'sha256': {'model_pt': sha256_file(str(attempt / NAME))}}
    (attempt / (NAME + '.COMPLETE.json')).write_text(json.dumps(man))
    if endpoint_history is not None:
        (attempt / (NAME + '.endpoint_history.json')).write_text(json.dumps(endpoint_history))


def _ep(name, des, raw, abstain, ad):
    return {f'des_{name}': des, f'raw_{name}': raw, f'abstain_{name}': abstain, f'ad_{name}': ad}


def _healthy_after():
    after = {'validity': 0.97, 'unique_frac': 0.6, 'int_diversity': 0.8,
             'des_largest_conjugated_system': 0.3}
    after.update(_ep('skin', 0.4, 0.6, 0.02, 0.9))
    after.update(_ep('carcinogenicity', 0.5, 0.5, 0.03, 0.88))
    return after


def test_endpoint_coverage_accepts_healthy(tmp_path):
    a = tmp_path / 'a'
    _write_complete(a, after=_healthy_after())
    err = validate_endpoint_coverage(
        a, NAME, require_endpoints=['skin', 'carcinogenicity'], min_coverage=0.95,
        min_validity=0.90, min_unique_frac=0.20,
        require_report_only=['largest_conjugated_system'])
    assert err is None


def test_endpoint_coverage_rejects_missing_endpoint(tmp_path):
    a = tmp_path / 'a'
    after = {'validity': 0.97, 'unique_frac': 0.6, 'des_largest_conjugated_system': 0.3}
    after.update(_ep('skin', 0.4, 0.6, 0.02, 0.9))       # carcinogenicity entirely absent
    _write_complete(a, after=after)
    err = validate_endpoint_coverage(
        a, NAME, require_endpoints=['skin', 'carcinogenicity'], min_coverage=0.95,
        min_validity=0.90, min_unique_frac=0.20,
        require_report_only=['largest_conjugated_system'])
    assert err and 'carcinogenicity' in err


def test_endpoint_coverage_rejects_missing_raw_or_ad(tmp_path):
    a = tmp_path / 'a'
    after = _healthy_after()
    del after['ad_skin']                                 # AD diagnostic missing -> fail-open guard
    _write_complete(a, after=after)
    err = validate_endpoint_coverage(
        a, NAME, require_endpoints=['skin', 'carcinogenicity'], min_coverage=0.95,
        min_validity=0.90, min_unique_frac=0.20, require_report_only=[])
    assert err and 'ad_skin' in err


def test_endpoint_coverage_rejects_missing_uniqueness(tmp_path):
    a = tmp_path / 'a'
    after = _healthy_after()
    del after['unique_frac']                             # gate cannot fire -> reject
    _write_complete(a, after=after)
    err = validate_endpoint_coverage(
        a, NAME, require_endpoints=['skin'], min_coverage=0.95, min_validity=0.90,
        min_unique_frac=0.20, require_report_only=[])
    assert err and 'unique_frac' in err


def test_endpoint_coverage_rejects_low_validity(tmp_path):
    a = tmp_path / 'a'
    after = _healthy_after(); after['validity'] = 0.5
    _write_complete(a, after=after)
    err = validate_endpoint_coverage(
        a, NAME, require_endpoints=['skin', 'carcinogenicity'], min_coverage=0.95,
        min_validity=0.90, min_unique_frac=0.20, require_report_only=[])
    assert err and 'validity' in err


def test_endpoint_coverage_rejects_low_coverage(tmp_path):
    a = tmp_path / 'a'
    after = _healthy_after()
    after['abstain_skin'] = 0.10                         # coverage 0.90 < 0.95 -> reject
    _write_complete(a, after=after)
    err = validate_endpoint_coverage(
        a, NAME, require_endpoints=['skin'], min_coverage=0.95, min_validity=0.90,
        min_unique_frac=0.20, require_report_only=[])
    assert err and 'coverage' in err


def test_inner_complete_hash_mismatch_rejected(tmp_path):
    a = tmp_path / 'a'
    _write_complete(a, after={'validity': 0.9})
    # corrupt the model AFTER the manifest recorded its hash
    (a / NAME).write_bytes(b'tampered')
    assert validate_inner_complete_and_hash(a, NAME) is not None


def test_inner_complete_unknown_hash_key_rejected(tmp_path):
    # a recorded non-null hash key we cannot map must be REJECTED, not silently skipped (patch 3)
    a = tmp_path / 'a'
    a.mkdir()
    (a / NAME).write_bytes(b'stub')
    from chemiker.training.checkpoint import sha256_file
    man = {'status': 'COMPLETE',
           'sha256': {'model_pt': sha256_file(str(a / NAME)), 'mystery_blob': 'deadbeef' * 8}}
    (a / (NAME + '.COMPLETE.json')).write_text(json.dumps(man))
    err = validate_inner_complete_and_hash(a, NAME)
    assert err and 'unknown' in err.lower()


def test_publish_copies_immutable_launch_manifest(tmp_path):
    attempt = tmp_path / 'attempt'
    pub = tmp_path / 'pub' / NAME
    code = (f'import pathlib; d=pathlib.Path({str(attempt)!r}); d.mkdir(parents=True,exist_ok=True);'
            f'(d/{NAME!r}).write_text("w");'
            f'(d/"launch_manifest.json").write_text(\'{{"case":"B","commit":"abc"}}\')')
    outcome, loc = run_contained(
        _cmd(code), attempt, pub, timeout_seconds=30.0,
        validators=[_ok_validator()], quarantine_root=tmp_path / 'quar')
    assert outcome == 'published'
    published_manifest = pub.parent / (NAME + '.launch_manifest.json')
    assert published_manifest.exists()                        # immutable copy under published prefix
    import hashlib
    rec = json.loads((pub.parent / (NAME + '.PUBLISHED.json')).read_text())
    assert rec['launch_manifest'] == NAME + '.launch_manifest.json'
    assert rec['launch_manifest_sha256'] == hashlib.sha256(published_manifest.read_bytes()).hexdigest()


def test_inner_complete_missing_rejected(tmp_path):
    a = tmp_path / 'a'
    a.mkdir()
    (a / NAME).write_bytes(b'stub')            # model but no COMPLETE manifest
    err = validate_inner_complete_and_hash(a, NAME)
    assert err and 'COMPLETE' in err


def test_model_reload_finite_on_real_tiny_model(tmp_path):
    # a genuine (tiny) trained-shape model round-trips through the reload validator
    import torch
    from chemiker.config import ModelConfig
    from chemiker.tokenizers import get_tokenizer
    from chemiker.models import get_model
    tok = get_tokenizer('smiles')
    m = get_model('transformer', ModelConfig(model_type='transformer', hidden_dim=32,
                  num_layers=2, num_heads=2, dropout=0.0, max_seq_length=40), tok)
    a = tmp_path / 'a'
    a.mkdir()
    m.save(str(a / NAME))
    tok.vocabulary.save(str(a / (NAME + '.vocab.json')))
    assert validate_model_reload_finite(a, NAME) is None
