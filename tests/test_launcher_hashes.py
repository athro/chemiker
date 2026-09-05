"""Pi Stage-2 4th NO-GO item 1: the signed launchers must be able to pass their OWN sha256
preflight. This asserts every pinned hash equals the sha256 of the in-repo file it verifies, so a
launcher can never again ship stale pins that would fail at launch. (Data/model files under /data
are checked only when present locally.)"""
import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# launcher variable -> repo-relative path it pins
CODE_PINS = {
    'FINETUNE_SHA': 'scripts/finetune_rl.py',
    'REWARD_SHA': 'chemiker/rl/reward.py',
    'REINFORCE_SHA': 'chemiker/rl/reinforce.py',
    'OBJ_SHA': 'config/objectives_pubchem_safe_stage2_soft.yaml',
    'RUNNER_SHA': 'scripts/run_stda_pilot.py',
    'WRAPPER_SHA': 'chemiker/physics/stda_wrapper.py',
    'FROZEN_SHA': 'data/RAG/UV_filters/stda_pilot_frozen_v1.smi',
}
LAUNCHERS = ['scripts/launch_pubchem_stage2.sh', 'scripts/resume_pubchem_stage2.sh',
             'scripts/launch_stda_pilot.sh']


def _sha(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def _pins(launcher_text):
    return dict(re.findall(r'^([A-Z0-9_]+_SHA)=([0-9a-f]{64})\s*$', launcher_text, re.M))


@pytest.mark.parametrize('launcher', LAUNCHERS)
def test_launcher_code_pins_match_repo_files(launcher):
    lp = ROOT / launcher
    if not lp.exists():
        pytest.skip(f'{launcher} absent')
    pins = _pins(lp.read_text())
    checked = 0
    for var, rel in CODE_PINS.items():
        if var not in pins:
            continue
        f = ROOT / rel
        if not f.exists():
            continue
        assert pins[var] == _sha(f), f'{launcher}: {var} pins a stale hash for {rel}'
        checked += 1
    assert checked > 0, f'{launcher}: no in-repo pins verified (regex/format drift?)'
