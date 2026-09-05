"""
Outer containment + validated publication for a signed RL launch (Case B / Case A).

wispa-Pi 2026-09-05 S2 requires this to be *implemented and tested*, not prose. It runs
exactly ONE training attempt in an isolated attempt directory, with NO resume and NO
retry, then either PUBLISHES the result (only after INDEPENDENT validation) or QUARANTINES
the whole attempt:

  * timeout            -> kill the child process group, quarantine
  * OOM                -> quarantine (CUDA-OOM markers in the captured log, or the child's
                          own INCOMPLETE exit)
  * nonzero exit       -> quarantine (includes finetune_rl's exit 75 = INCOMPLETE)
  * exit 0 but the produced artifacts FAIL independent validation -> quarantine
  * exit 0 AND every validator passes -> write the outer COMPLETE/PUBLISHED marker LAST,
    then the run is published

"Independent" means the validators re-open the produced model + vocab from disk in THIS
process (not trusting the trainer's own COMPLETE marker), check finite parameters, schema,
per-objective endpoint coverage and hashes, and only then is the atomic PUBLISHED marker
written as the very last step. A quarantined attempt never produces a PUBLISHED marker.

The state machine (`run_contained`) is deliberately free of torch/RDKit so it can be
unit-tested with injected failures and stub validators; the real validators
(`build_publication_validators`) import their heavy deps lazily.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

# A validator inspects the finished attempt dir and returns an error string (reject) or None (ok).
Validator = Callable[[Path, str], Optional[str]]


class PublishError(RuntimeError):
    """Raised on a mid-publication I/O failure AFTER a fail-closed rollback."""


def _isnum(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x not in (
        float('inf'), float('-inf'))

_OOM_MARKERS = (
    'CUDA out of memory', 'CUBLAS_STATUS_ALLOC_FAILED', 'torch.cuda.OutOfMemoryError',
    'RuntimeError: CUDA error: out of memory', 'DefaultCPUAllocator: not enough memory',
)


def _atomic_write_json(path: Path, obj) -> None:
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, str(path))
    d = os.open(os.path.dirname(os.path.abspath(str(path))) or '.', os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def _scan_for_oom(log_path: Path) -> bool:
    try:
        text = log_path.read_text(errors='replace')
    except OSError:
        return False
    return any(m in text for m in _OOM_MARKERS)


def _run_child(cmd: Sequence[str], log_path: Path, timeout_seconds: float,
               env=None) -> Tuple[Optional[int], bool]:
    """Run the training child in its own session/process-group so a timeout kills the whole
    tree. Returns (returncode, timed_out). returncode is None iff timed_out."""
    with open(log_path, 'wb') as logf:
        proc = subprocess.Popen(list(cmd), stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        try:
            proc.wait(timeout=timeout_seconds if timeout_seconds and timeout_seconds > 0 else None)
            return proc.returncode, False
        except subprocess.TimeoutExpired:
            # escalate SIGTERM -> SIGKILL to the whole group
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            return None, True


def _quarantine(attempt_dir: Path, quarantine_root: Path, reason: str) -> Path:
    quarantine_root.mkdir(parents=True, exist_ok=True)
    dest = quarantine_root / f'{attempt_dir.name}__{reason.replace(":", "_").replace("/", "_")}'
    # never clobber a prior quarantine record
    suffix = 0
    base = dest
    while dest.exists():
        suffix += 1
        dest = Path(f'{base}_{suffix}')
    shutil.move(str(attempt_dir), str(dest))
    _atomic_write_json(dest / 'QUARANTINE.json',
                       {'status': 'QUARANTINED', 'reason': reason})
    return dest


def _publish(attempt_dir: Path, publish_base: Path, validator_report: dict) -> None:
    """Move every `<attempt>/<name>.*` artifact to the publish dir, then write the PUBLISHED marker
    LAST. Fails closed: no-clobber every target first; on ANY mid-move I/O failure, roll every
    already-moved file BACK to the attempt dir and raise PublishError so the caller quarantines
    (Pi blocker 4 — never leave partial files in the canonical publish dir)."""
    from chemiker.training.checkpoint import sha256_file
    publish_dir = publish_base.parent
    publish_dir.mkdir(parents=True, exist_ok=True)
    name = publish_base.name
    produced = sorted(p for p in attempt_dir.iterdir()
                      if p.name == name or p.name.startswith(name + '.'))
    # an IMMUTABLE copy of the launch manifest is published under the canonical prefix (Pi
    # launch-patch 3): <name>.launch_manifest.json, hashed + verified in the PUBLISHED record.
    lm = attempt_dir / 'launch_manifest.json'
    published_lm_name = (name + '.launch_manifest.json') if lm.exists() else None
    targets = [publish_dir / p.name for p in produced]
    if published_lm_name:
        targets.append(publish_dir / published_lm_name)
    for t in targets:                              # no-clobber ALL targets BEFORE touching anything
        if t.exists():
            raise FileExistsError(f'publish target already exists (no-clobber): {t}')
    marker = publish_dir / (name + '.PUBLISHED.json')
    moved, copied = [], []
    try:
        for p in produced:
            dest = publish_dir / p.name
            shutil.move(str(p), str(dest))
            moved.append((dest, attempt_dir / p.name))
        lm_sha = None
        if lm.exists():
            lm_sha = sha256_file(str(lm))
            dest_lm = publish_dir / published_lm_name
            shutil.copy2(str(lm), str(dest_lm))
            copied.append(dest_lm)
            if sha256_file(str(dest_lm)) != lm_sha:
                raise OSError('published launch-manifest hash mismatch after copy')
        # PUBLISHED marker written LAST — INSIDE the try so a marker write/fsync/replace failure
        # ALSO rolls everything back (Pi launch-patch-v2 item 2): no canonical prefix may remain.
        _atomic_write_json(marker,
                           {'status': 'PUBLISHED', 'model': name,
                            'validated': validator_report,
                            'published_files': [p.name for p in produced],
                            'launch_manifest': published_lm_name,
                            'launch_manifest_sha256': lm_sha})
    except Exception as e:
        for stray in (marker, Path(str(marker) + '.tmp')):   # remove any partial marker
            try:
                stray.unlink()
            except Exception:
                pass
        for c in copied:                           # ROLLBACK — fail closed
            try:
                c.unlink()
            except Exception:
                pass
        for dest, orig in reversed(moved):
            try:
                shutil.move(str(dest), str(orig))
            except Exception:
                pass
        raise PublishError(f'mid-publication failure, rolled back {len(moved)} moved + '
                           f'{len(copied)} copied: {e}')


def run_contained(cmd: Sequence[str], attempt_dir: Path, publish_base: Path,
                  timeout_seconds: float, validators: List[Validator],
                  quarantine_root: Path, env=None) -> Tuple[str, Optional[Path]]:
    """
    Run one contained attempt. Returns (outcome, location):
      * ('published', publish_base.parent)
      * ('quarantined:<reason>', quarantine_dir)

    NO resume, NO retry: exactly one child invocation. Any failure quarantines the whole
    attempt dir; only a validated exit-0 run is published.
    """
    attempt_dir = Path(attempt_dir)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    publish_base = Path(publish_base)
    quarantine_root = Path(quarantine_root)
    log_path = attempt_dir / 'attempt.log'

    rc, timed_out = _run_child(cmd, log_path, timeout_seconds, env=env)

    if timed_out:
        q = _quarantine(attempt_dir, quarantine_root, 'timeout')
        return 'quarantined:timeout', q
    if rc != 0:
        reason = 'oom' if _scan_for_oom(log_path) else f'nonzero-exit:{rc}'
        q = _quarantine(attempt_dir, quarantine_root, reason)
        return f'quarantined:{reason}', q

    # exit 0 -> INDEPENDENT validation before publication
    errors: List[str] = []
    report = {}
    for v in validators:
        try:
            err = v(attempt_dir, publish_base.name)
        except Exception as e:                       # a throwing validator is a rejection
            err = f'{type(e).__name__}: {e}'
        report[getattr(v, 'validator_name', getattr(v, '__name__', 'validator'))] = err or 'ok'
        if err:
            errors.append(err)
    if errors:
        q = _quarantine(attempt_dir, quarantine_root, 'invalid-final')
        _atomic_write_json(q / 'VALIDATION_ERRORS.json', {'errors': errors, 'report': report})
        return 'quarantined:invalid-final', q

    try:
        _publish(attempt_dir, publish_base, report)
    except FileExistsError as e:
        q = _quarantine(attempt_dir, quarantine_root, 'publish-clobber')
        _atomic_write_json(q / 'PUBLISH_ERROR.json', {'error': str(e)})
        return 'quarantined:publish-clobber', q
    except PublishError as e:                       # mid-publish I/O failure (already rolled back)
        q = _quarantine(attempt_dir, quarantine_root, 'publish-io')
        _atomic_write_json(q / 'PUBLISH_ERROR.json', {'error': str(e)})
        return 'quarantined:publish-io', q
    return 'published', publish_base.parent


# --------------------------------------------------------------------------- real validators
def _named(name: str, fn: Validator) -> Validator:
    fn.validator_name = name          # type: ignore[attr-defined]
    return fn


_INNER_HASH_FILES = {                      # inner-manifest sha256 key -> sidecar suffix
    'model_pt': '',
    'vocab_json': '.vocab.json',
    'presentations_jsonl': '.presentations.jsonl',
    'endpoint_history_json': '.endpoint_history.json',
    'checkpoint_pt': '.ckpt.pt',
}


def validate_inner_complete_and_hash(attempt_dir: Path, name: str) -> Optional[str]:
    """The trainer's COMPLETE manifest must exist, say COMPLETE, and EVERY hash it records must
    match the file on disk (Pi blocker 4 — not just model_pt), plus a schema/count check that the
    persisted presentations count equals the actual JSONL line count."""
    from chemiker.training.checkpoint import sha256_file
    comp = attempt_dir / (name + '.COMPLETE.json')
    if not comp.exists():
        return f'inner COMPLETE manifest missing: {comp.name} (run did not finish clean)'
    try:
        man = json.loads(comp.read_text())
    except Exception as e:
        return f'inner COMPLETE manifest unreadable: {e}'
    if man.get('status') != 'COMPLETE':
        return f"inner status != COMPLETE: {man.get('status')}"
    shas = man.get('sha256') or {}
    if not shas.get('model_pt'):
        return 'inner manifest has no model_pt hash'
    verified = 0
    for key, recorded in shas.items():
        if recorded is None:
            continue
        if key not in _INNER_HASH_FILES:
            # do NOT silently skip a recorded non-null hash we cannot map/verify (Pi launch-patch 3)
            return f'inner manifest has an unknown non-null hash key: {key!r}'
        f = attempt_dir / (name + _INNER_HASH_FILES[key])
        if not f.exists():
            return f'inner manifest records {key} but file is missing: {f.name}'
        if sha256_file(str(f)) != recorded:
            return f'{key} hash mismatch vs inner manifest'
        verified += 1
    if verified == 0:
        return 'no inner artifact hashes could be verified'
    # schema/count: persisted presentation count must equal the JSONL line count
    npres = man.get('n_presentations')
    pj = attempt_dir / (name + '.presentations.jsonl')
    if npres is not None and pj.exists():
        actual = sum(1 for ln in pj.read_text().splitlines() if ln.strip())
        if actual != npres:
            return f'presentations count mismatch: manifest {npres} != file {actual}'
    return None


def validate_model_reload_finite(attempt_dir: Path, name: str) -> Optional[str]:
    """INDEPENDENTLY reload the model + vocab and confirm finite parameters + it can generate."""
    import torch
    from chemiker.tokenizers import get_tokenizer
    from chemiker.tokenizers.base import Vocabulary
    from chemiker.models.transformer import TransformerGenerator
    model_path = attempt_dir / name
    vocab_path = attempt_dir / (name + '.vocab.json')
    if not model_path.exists():
        return f'model file missing: {name}'
    if not vocab_path.exists():
        return f'vocab file missing: {name}.vocab.json'
    tok = get_tokenizer('smiles', canonical=True, isomeric=True)
    tok.vocabulary = Vocabulary.load(str(vocab_path))
    model = TransformerGenerator.load(str(model_path), tok)
    nfinite = 0
    for p in model.state_dict().values():
        if torch.is_tensor(p) and p.is_floating_point():
            if not torch.isfinite(p).all():
                return 'model has non-finite parameters (NaN/Inf)'
            nfinite += 1
    if nfinite == 0:
        return 'model has no floating-point parameters (schema check failed)'
    try:
        sm = model.generate(num_samples=4)
    except Exception as e:
        return f'reloaded model cannot generate: {type(e).__name__}: {e}'
    if not sm:
        return 'reloaded model generated nothing'
    return None


def validate_endpoint_coverage(attempt_dir: Path, name: str, *,
                               require_endpoints: Sequence[str],
                               min_coverage: float, min_validity: float,
                               min_unique_frac: float,
                               require_report_only: Sequence[str]) -> Optional[str]:
    """Predeclared endpoint stop criteria enforced on the FINAL artifacts (§ S2-endpoint).

    From the trainer's COMPLETE manifest `after_eval` (which emits `validity`, `des_<name>`
    and `abstain_<name>` per active objective — see RewardFunction.aggregate_breakdowns):
      * final validity >= min_validity;
      * each required active endpoint FIRED (coverage = 1 - abstain_<ep> >= min_coverage) and
        produced a finite desirability — a missing/collapsed active endpoint QUARANTINES rather
        than silently depressing reward;
      * the report_only diagnostic(s) present.
    (Diversity/collapse are additionally guarded at RUNTIME by DEFAULT_STOP_CRITERIA; the
    optional min_unique_frac floor here fires only if the eval carries a uniqueness field.)"""
    comp = attempt_dir / (name + '.COMPLETE.json')
    if not comp.exists():
        return f'COMPLETE manifest missing for endpoint check: {comp.name}'
    man = json.loads(comp.read_text())
    after = man.get('after_eval') or {}

    validity = after.get('validity')
    if not _isnum(validity) or validity < min_validity:
        return f'final validity {validity} < {min_validity}'
    # REQUIRED (Pi blocker 2): the fixed-N uniqueness field must exist so the gate can fire.
    uniq = after.get('unique_frac')
    if not _isnum(uniq):
        return 'final eval has no finite unique_frac — the diversity gate cannot fire (fail-open)'
    if uniq < min_unique_frac:
        return f'final unique_frac {uniq} < {min_unique_frac}'

    for ep in require_endpoints:
        # REQUIRE des_/raw_/abstain_/ad_ all present and finite (no silent accept on missing keys)
        for pfx in ('des_', 'raw_', 'abstain_', 'ad_'):
            key = f'{pfx}{ep}'
            if key not in after:
                return f'required endpoint "{ep}" missing {key} in final eval (fail-open) — quarantine'
            if not _isnum(after[key]):
                return f'endpoint "{ep}" {key} is non-finite: {after[key]}'
        coverage = 1.0 - float(after[f'abstain_{ep}'])
        if coverage < min_coverage:
            return (f'endpoint "{ep}" coverage {coverage:.3f} < {min_coverage} '
                    f'(abstained on {after[f"abstain_{ep}"]:.3f} of molecules)')
    for ro in require_report_only:
        if f'des_{ro}' not in after:
            return f'report_only diagnostic "{ro}" absent from final eval'
    return None


def build_publication_validators(*, require_endpoints: Sequence[str], min_coverage: float,
                                 min_validity: float, min_unique_frac: float,
                                 require_report_only: Sequence[str]) -> List[Validator]:
    """The real Case-B/Case-A publication validators, in order."""
    def _endpoints(attempt_dir: Path, name: str) -> Optional[str]:
        return validate_endpoint_coverage(
            attempt_dir, name, require_endpoints=require_endpoints, min_coverage=min_coverage,
            min_validity=min_validity, min_unique_frac=min_unique_frac,
            require_report_only=require_report_only)
    return [
        _named('inner_complete_and_hash', validate_inner_complete_and_hash),
        _named('model_reload_finite', validate_model_reload_finite),
        _named('endpoint_coverage', _endpoints),
    ]


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description='Contained RL launch: run once, validate, publish/quarantine.')
    p.add_argument('--attempt-dir', required=True)
    p.add_argument('--publish-base', required=True,
                   help='canonical published model path, e.g. checkpoints/case_b_uv/rl_uv_nontoxic.pt')
    p.add_argument('--quarantine-root', required=True)
    p.add_argument('--timeout-seconds', type=float, required=True)
    p.add_argument('--require-endpoint', action='append', default=[])
    p.add_argument('--require-report-only', action='append', default=[])
    p.add_argument('--min-endpoint-coverage', type=float, default=0.5)
    p.add_argument('--min-validity', type=float, default=0.5)
    p.add_argument('--min-unique-frac', type=float, default=0.1)
    p.add_argument('cmd', nargs=argparse.REMAINDER,
                   help='the training command, after a `--` separator')
    args = p.parse_args(argv)
    cmd = args.cmd
    if cmd and cmd[0] == '--':
        cmd = cmd[1:]
    if not cmd:
        print('no training command given (put it after --)', file=sys.stderr)
        return 2
    validators = build_publication_validators(
        require_endpoints=args.require_endpoint, min_coverage=args.min_endpoint_coverage,
        min_validity=args.min_validity, min_unique_frac=args.min_unique_frac,
        require_report_only=args.require_report_only)
    outcome, loc = run_contained(
        cmd, Path(args.attempt_dir), Path(args.publish_base), args.timeout_seconds,
        validators, Path(args.quarantine_root))
    print(f'CONTAINMENT OUTCOME: {outcome}  ({loc})')
    return 0 if outcome == 'published' else 1


if __name__ == '__main__':
    raise SystemExit(main())
