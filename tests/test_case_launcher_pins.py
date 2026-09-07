"""The Case-A/Case-B signed launchers and matching smokes must pass their OWN sha256 preflight:
every pinned CODE/config hash must equal the sha256 of the in-repo file it verifies (S2-7 / blocker 3).
Data/model pins under /data are checked only when the file is present locally (gitignored cohort/
reference bytes may be absent in a fresh checkout); titan-only base/vocab/pkl pins are not checked."""
import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_CODE = {
    'FINETUNE_SHA': 'scripts/finetune_rl.py',
    'REWARD_SHA': 'chemiker/rl/reward.py',
    'REINFORCE_SHA': 'chemiker/rl/reinforce.py',
    'CONFIG_PY_SHA': 'chemiker/config.py',
    'BUILDERS_SHA': 'chemiker/rl/builders.py',
    'TOKENIZER_SHA': 'chemiker/tokenizers/smiles.py',
    'CONTAIN_SHA': 'chemiker/rl/launch_contain.py',
}
# per-script pin -> in-repo file (data files checked only if present locally)
SCRIPTS = {
    'scripts/launch_case_b_uv.sh': {
        **_CODE,
        'EVAL_SHA': 'scripts/case_b_heldout_eval.py',
        'OBJ_SHA': 'config/objectives_case_b_uv_soft.yaml',
        'HELDOUT_SHA': 'data/RAG/UV_filters/stda_pilot_frozen_v1.smi',
        'HELDOUT_MANIFEST_SHA': 'config/case_b_heldout_eval_manifest.json',
    },
    'scripts/launch_case_a_bee.sh': {
        **_CODE,
        'EVAL_SHA': 'scripts/case_b_heldout_eval.py',
        'OBJ_SHA': 'config/objectives_case_a_bee_soft.yaml',
        'REF_SHA': 'data/RAG/apistox/contact_strict_train.smi',
        'CSV_SHA': 'data/RAG/apistox/apistox.csv',
        'PROV_SHA': 'data/RAG/apistox/case_a_split_provenance.json',
        'HELDOUT_SHA': 'data/RAG/apistox/contact_strict_heldout.smi',
        'MODERATE_SHA': 'data/RAG/apistox/contact_contrast_bands.smi',
        'ORAL_SHA': 'data/RAG/apistox/oral_strict.smi',
    },
    'scripts/launch_case_b_uv_scaffold.sh': {
        **_CODE,
        'EVAL_SHA': 'scripts/case_b_heldout_eval.py',
        'OBJ_SHA': 'config/objectives_case_b_uv_scaffold_soft.yaml',
        'HELDOUT_SHA': 'data/RAG/UV_filters/stda_pilot_frozen_v1.smi',
        'HELDOUT_MANIFEST_SHA': 'config/case_b_heldout_eval_manifest.json',
        'SCAFFOLD_SHA': 'data/RAG/uv/uv_brics_scaffolds.smi',
        'MINING_MANIFEST_SHA': 'config/brics_scaffold_mining_manifest.json',
    },
    'scripts/launch_case_a_bee_scaffold.sh': {
        **_CODE,
        'EVAL_SHA': 'scripts/case_b_heldout_eval.py',
        'OBJ_SHA': 'config/objectives_case_a_bee_scaffold_soft.yaml',
        'REF_SHA': 'data/RAG/apistox/contact_strict_train.smi',
        'CSV_SHA': 'data/RAG/apistox/apistox.csv',
        'PROV_SHA': 'data/RAG/apistox/case_a_split_provenance.json',
        'HELDOUT_SHA': 'data/RAG/apistox/contact_strict_heldout.smi',
        'MODERATE_SHA': 'data/RAG/apistox/contact_contrast_bands.smi',
        'ORAL_SHA': 'data/RAG/apistox/oral_strict.smi',
        'SCAFFOLD_SHA': 'data/RAG/apistox/contact_strict_brics_scaffolds.smi',
        'MINING_MANIFEST_SHA': 'config/brics_scaffold_mining_manifest.json',
    },
    'scripts/smoke_case_b_uv.sh': {'OBJ_SHA': 'config/objectives_case_b_uv_soft.yaml'},
    'scripts/smoke_case_a_bee.sh': {
        'OBJ_SHA': 'config/objectives_case_a_bee_soft.yaml',
        'REF_SHA': 'data/RAG/apistox/contact_strict_train.smi',
    },
}
# ---- scaffold×SA factorial ablation cell launchers (Pi Gate-1 21:59) — derived from the reviewed
# scaffold launchers; every cell (S-on AND S-off) pins the frozen panel (evaluator scores on it).
_B_SCAFF = {**_CODE, 'EVAL_SHA': 'scripts/case_b_heldout_eval.py',
            'HELDOUT_SHA': 'data/RAG/UV_filters/stda_pilot_frozen_v1.smi',
            'HELDOUT_MANIFEST_SHA': 'config/case_b_heldout_eval_manifest.json',
            'SCAFFOLD_SHA': 'data/RAG/uv/uv_brics_scaffolds.smi',
            'MINING_MANIFEST_SHA': 'config/brics_scaffold_mining_manifest.json'}
_A_SCAFF = {**_CODE, 'EVAL_SHA': 'scripts/case_b_heldout_eval.py',
            'REF_SHA': 'data/RAG/apistox/contact_strict_train.smi',
            'CSV_SHA': 'data/RAG/apistox/apistox.csv',
            'PROV_SHA': 'data/RAG/apistox/case_a_split_provenance.json',
            'HELDOUT_SHA': 'data/RAG/apistox/contact_strict_heldout.smi',
            'MODERATE_SHA': 'data/RAG/apistox/contact_contrast_bands.smi',
            'ORAL_SHA': 'data/RAG/apistox/oral_strict.smi',
            'SCAFFOLD_SHA': 'data/RAG/apistox/contact_strict_brics_scaffolds.smi',
            'MINING_MANIFEST_SHA': 'config/brics_scaffold_mining_manifest.json'}
for _lnch, _tmpl, _obj in [
    ('launch_case_b_uv_scaffoldonly.sh', _B_SCAFF, 'config/objectives_case_b_uv_scaffoldonly_soft.yaml'),
    ('launch_case_b_uv_saonly.sh', _B_SCAFF, 'config/objectives_case_b_uv_saonly_soft.yaml'),
    ('launch_case_a_bee_scaffoldonly.sh', _A_SCAFF, 'config/objectives_case_a_bee_scaffoldonly_soft.yaml'),
    ('launch_case_a_bee_saonly.sh', _A_SCAFF, 'config/objectives_case_a_bee_saonly_soft.yaml'),
    ('launch_case_b_uv_seed2_y00.sh', _B_SCAFF, 'config/objectives_case_b_uv_soft.yaml'),
    ('launch_case_b_uv_seed2_y10.sh', _B_SCAFF, 'config/objectives_case_b_uv_scaffoldonly_soft.yaml'),
    ('launch_case_b_uv_seed2_y01.sh', _B_SCAFF, 'config/objectives_case_b_uv_saonly_soft.yaml'),
    ('launch_case_b_uv_seed2_y11.sh', _B_SCAFF, 'config/objectives_case_b_uv_scaffold_soft.yaml'),
]:
    SCRIPTS['scripts/' + _lnch] = {**_tmpl, 'OBJ_SHA': _obj}

# read-only re-score/re-emit launcher (Part 2) — guard its two in-repo code pins stay fresh.
SCRIPTS['scripts/rescore_factorial_cells.sh'] = {
    'EVAL_SHA': 'scripts/case_b_heldout_eval.py',
    'SCAFFOLD_GAMING_SHA': 'chemiker/rl/scaffold_gaming.py',
}

_DATA_PREFIXES = ('data/',)                      # checked only if present locally


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pins(text):
    return dict(re.findall(r'^([A-Z0-9_]+_SHA)=([0-9a-f]{64})\s*$', text, re.M))


@pytest.mark.parametrize('script', sorted(SCRIPTS))
def test_script_pins_match_repo(script):
    pins = _pins((ROOT / script).read_text())
    checked = 0
    for var, rel in SCRIPTS[script].items():
        assert var in pins, f'{script}: missing pin {var}'
        f = ROOT / rel
        if rel.startswith(_DATA_PREFIXES) and not f.exists():
            continue                             # gitignored data absent in a fresh checkout
        assert pins[var] == _sha(f), f'{script}: {var} stale for {rel}'
        checked += 1
    assert checked >= 1
