"""The Case-A/Case-B signed launchers must pass their OWN sha256 preflight: every pinned CODE /
config hash must equal the sha256 of the in-repo file it verifies (S2-7). Titan-only data/model
pins (base/vocab/reference/jaqpot pkls) are not checked here — they live off-repo and are verified
on titan at launch."""
import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# pins that map to reproducible in-repo files, per launcher
COMMON_CODE_PINS = {
    'FINETUNE_SHA': 'scripts/finetune_rl.py',
    'REWARD_SHA': 'chemiker/rl/reward.py',
    'REINFORCE_SHA': 'chemiker/rl/reinforce.py',
    'CONFIG_PY_SHA': 'chemiker/config.py',
    'BUILDERS_SHA': 'chemiker/rl/builders.py',
    'TOKENIZER_SHA': 'chemiker/tokenizers/smiles.py',
    'CONTAIN_SHA': 'chemiker/rl/launch_contain.py',
}
LAUNCHERS = {
    'scripts/launch_case_b_uv.sh': {**COMMON_CODE_PINS,
                                    'OBJ_SHA': 'config/objectives_case_b_uv_soft.yaml'},
    'scripts/launch_case_a_bee.sh': {**COMMON_CODE_PINS,
                                     'OBJ_SHA': 'config/objectives_case_a_bee_soft.yaml'},
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pins(text):
    return dict(re.findall(r'^([A-Z0-9_]+_SHA)=([0-9a-f]{64})\s*$', text, re.M))


@pytest.mark.parametrize('launcher', sorted(LAUNCHERS))
def test_case_launcher_code_pins_match_repo(launcher):
    pins = _pins((ROOT / launcher).read_text())
    checked = 0
    for var, rel in LAUNCHERS[launcher].items():
        assert var in pins, f'{launcher}: missing pin {var}'
        assert pins[var] == _sha(ROOT / rel), f'{launcher}: {var} stale for {rel}'
        checked += 1
    assert checked >= 8               # 7 code files + the case-specific objectives config
