"""
wispa-runnable Case-B checks (the GPU smoke itself runs on titan):
  * scripts/smoke_case_b_check.py against fabricated COMPLETE manifests (PASS + FAIL);
  * the REAL config's reward arithmetic — UV-RAG store builds, reward builds, the report_only
    largest_conjugated_system diagnostic is emitted but NOT scored, abstain stays off — using a
    tiny local RAG store + a stub Jaqpot oracle (no network, no base model).
"""

import json
import sys
from pathlib import Path

import pytest

from chemiker.config import load_rl_config
from chemiker.rl.reward import RewardFunction

CONFIG = 'config/objectives_case_b_uv_soft.yaml'
UV_SMILES = [
    'CCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1',       # octinoxate
    'CC(C)(C)c1ccc(cc1)C(=O)CC(=O)c1ccc(OC)cc1',  # avobenzone
    'O=C(O)c1ccc(cc1)N(CC)CC',                  # padimate-ish
    'Cc1ccc(cc1)C(=O)c1ccccc1',                 # benzophenone-ish
    'c1ccc2c(c1)ccc1ccccc12',                   # phenanthrene
]
PROBES = ['CC(=O)Oc1ccccc1C(=O)O', 'c1ccccc1', UV_SMILES[0], 'CCCCCCCC']


class _StubJaqpot:
    """Minimal offline stand-in for JaqpotOracle so the reward builds with no network."""
    def predict_batch(self, model_id, smiles, output_key=None, input_key=None):
        return [0.3] * len(smiles)

    def predict_batch_doa(self, model_id, smiles, output_key=None, input_key=None):
        return [(0.3, {'in_domain': True, 'confidence': 0.9}) for _ in smiles]

    def predict(self, model_id, smiles, output_key=None, input_key=None):
        return 0.3


def _tiny_rag_store(tmp_path):
    ref = tmp_path / 'uv_ref.smi'
    ref.write_text('\n'.join(UV_SMILES) + '\n')
    from chemiker.data.loaders import get_loader_for_file
    from chemiker.embeddings import get_embedder
    from chemiker.rag import MoleculeStore
    cfg = load_rl_config(CONFIG)
    fp = cfg.rag_fingerprint
    loader = get_loader_for_file(str(ref), limit=100, sample='head',
                                 standardize=False, validate=False, calculate_properties=False)
    embedder = get_embedder('fingerprint', fingerprint_type=fp.method, n_bits=fp.n_bits,
                            radius=fp.radius, use_features=fp.use_features,
                            use_chirality=fp.use_chirality)
    store = MoleculeStore(embedder, metric=fp.metric)
    store.add_molecules(list(loader.load()))
    return store


def _reward(tmp_path):
    cfg = load_rl_config(CONFIG)
    return cfg, RewardFunction(cfg, jaqpot=_StubJaqpot(), rag_store=_tiny_rag_store(tmp_path))


def test_reward_builds_and_report_only_not_scored(tmp_path):
    cfg, rf = _reward(tmp_path)
    ev = rf.evaluate(PROBES)
    # UV-RAG + jaqpot + report-only diagnostic all emitted
    assert 'des_uv' in ev and 'des_skin' in ev and 'des_carcinogenicity' in ev
    assert 'des_largest_conjugated_system' in ev          # report-only PRESENT
    assert ev['n_active_objectives'] == 8                 # ... but NOT active
    # mean reward finite and in range
    assert ev['mean_reward'] is not None and 0.0 <= ev['mean_reward'] <= 1.0


def test_report_only_changes_no_reward_value(tmp_path):
    cfg, rf = _reward(tmp_path)
    # a clone WITHOUT the report-only term must give identical rewards
    cfg2 = load_rl_config(CONFIG)
    cfg2.objectives = [o for o in cfg2.objectives if not o.report_only]
    rf2 = RewardFunction(cfg2, jaqpot=_StubJaqpot(), rag_store=_tiny_rag_store(tmp_path))
    import numpy as np
    r_with = rf.score_batch(PROBES)
    r_without = rf2.score_batch(PROBES)
    assert list(r_with) == pytest.approx(list(r_without))
    assert np.all(np.isfinite(r_with))


def test_abstain_off_everywhere(tmp_path):
    cfg = load_rl_config(CONFIG)
    assert all(o.abstain_on_fail is False for o in cfg.objectives)


@pytest.mark.parametrize('cfg_path,scaf_name', [
    ('config/objectives_case_b_uv_scaffold_soft.yaml', 'uv_scaffold'),
    ('config/objectives_case_a_bee_scaffold_soft.yaml', 'bee_scaffold'),
])
def test_scaffold_config_all_soft_9_active(cfg_path, scaf_name):
    from chemiker.rl.constraints_migration import hard_constraint_leakage
    cfg = load_rl_config(cfg_path)
    active = [o for o in cfg.objectives if not o.report_only]
    assert cfg.constraints == [] and cfg.no_radicals is False
    assert hard_constraint_leakage(cfg) == []
    assert all(o.abstain_on_fail is False for o in cfg.objectives)
    assert len(active) == 9                                  # +1 vs the non-scaffold config
    scaf = [o for o in cfg.objectives if o.name == scaf_name]
    assert scaf and scaf[0].source == 'scaffold' and scaf[0].scaffold_type == 'brics'
    assert scaf[0].min_frag_atoms == 4 and scaf[0].abstain_on_fail is False
    sa = [o for o in cfg.objectives if o.name == 'sa'][0]
    assert sa.weight == 0.5                                  # synthesizability raised (0.2 -> 0.5)


def test_brics_scaffold_anti_gaming():
    # reuse the 2026-06-29 discipline: numbered BRICS dummy labels -> a bare capped fragment scores 0
    from rdkit import Chem
    from chemiker.rag.scaffolds import BricsScaffoldSet
    uv = ['CCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1', 'O=C(OCC(CC)CCCC)C=Cc1ccc(OC)cc1',
          'CC(C)(C)c1ccc(cc1)C(=O)CC(=O)c1ccc(OC)cc1']
    bss = BricsScaffoldSet([Chem.MolFromSmiles(s) for s in uv], mode='overlap', min_frag_atoms=4)
    assert len(bss) > 0
    for bare in ('Clc1ccccc1', 'c1ccccc1', 'CCO', 'CCCCCCCC'):   # standalone capped fragments/molecules
        assert bss.match(Chem.MolFromSmiles(bare)) == 0.0


_FRAGS = '[16*]c1ccc([16*])cc1\n[14*]c1ccc([14*])s1\n[7*]C(C#N)C(=O)O\n'
_DIVERSE = ['CCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1', 'O=C(O)c1ccccc1', 'c1ccc2ccccc2c1',
            'CC(=O)Oc1ccccc1C(=O)O', 'c1ccc(-c2ccccc2)cc1', 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
            'CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'O=C(OCC(CC)CCCC)c1ccccc1O']
# 32 distinct, scaffold-diverse (8 Murcko cores), non-tiny (heavy>=10) valid molecules
_HEALTHY32 = [ch + c for c in ('c1ccccc1', 'c1ccncc1', 'c1ccc2ccccc2c1', 'c1ccc(-c2ccccc2)cc1',
                               'c1ccc2[nH]ccc2c1', 'c1ccc2ncccc2c1', 'c1ccc2sccc2c1', 'c1ccc2occc2c1')
              for ch in ('CCCC', 'CCCCC', 'CCCCCC', 'CCCCCCC')]


def _write_pres(tmp_path, rows):
    model = tmp_path / 'm.pt'
    (tmp_path / 'm.pt.presentations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    scaf = tmp_path / 's.smi'
    scaf.write_text(_FRAGS)
    return model, str(scaf)


def test_scaffold_gate_red_when_presentations_missing(tmp_path):
    from scripts.smoke_case_b_check import _scaffold_gaming_report
    scaf = tmp_path / 's.smi'; scaf.write_text(_FRAGS)
    rep = _scaffold_gaming_report(tmp_path / 'nomodel.pt', str(scaf))    # no presentations file
    assert rep['gate_ok'] is False and any('missing' in r for r in rep['gate_reasons'])


def test_scaffold_gate_applies_to_last_step_not_diluted(tmp_path):
    # step 0 healthy, LAST step = 32 rows collapsed to one molecule -> gate RED (collapse, not diluted)
    from scripts.smoke_case_b_check import _scaffold_gaming_report
    rows = ([{'step': 0, 'smiles': s} for s in _DIVERSE * 4] +
            [{'step': 1, 'smiles': 'CCO'}] * 32)         # 32 valid but 1 distinct -> collapse
    model, scaf = _write_pres(tmp_path, rows)
    rep = _scaffold_gaming_report(model, scaf)
    assert rep['last_step'] == 1
    assert rep['gate_ok'] is False                      # last-step collapse caught
    assert 'first_vs_last' in rep and rep['per_step']


def test_scaffold_gate_red_wrong_terminal_size(tmp_path):
    # terminal step has 20 (not 32) presentations -> RED even if diverse/valid
    from scripts.smoke_case_b_check import _scaffold_gaming_report
    rows = [{'step': 0, 'smiles': s} for s in _DIVERSE * 4] + [{'step': 1, 'smiles': s}
                                                               for s in (_DIVERSE * 3)[:20]]
    model, scaf = _write_pres(tmp_path, rows)
    rep = _scaffold_gaming_report(model, scaf, expected_step_size=32)
    assert rep['gate_ok'] is False and any('!= expected 32' in r for r in rep['gate_reasons'])


def test_scaffold_gate_red_one_valid_of_32(tmp_path):
    # terminal step = 32 presentations, only 1 valid -> terminal validity 0.03 < 0.90 -> RED
    from scripts.smoke_case_b_check import _scaffold_gaming_report
    rows = ([{'step': 0, 'smiles': s} for s in _DIVERSE * 4] +
            [{'step': 1, 'smiles': _DIVERSE[0]}] + [{'step': 1, 'smiles': 'not_a_mol'}] * 31)
    model, scaf = _write_pres(tmp_path, rows)
    rep = _scaffold_gaming_report(model, scaf, expected_step_size=32)
    assert rep['gate_ok'] is False
    assert rep['terminal_counts']['total'] == 32 and rep['terminal_counts']['valid'] == 1
    assert any('validity' in r for r in rep['gate_reasons'])


def test_scaffold_gate_ok_on_healthy_per_step(tmp_path):
    from scripts.smoke_case_b_check import _scaffold_gaming_report
    assert len(_HEALTHY32) == 32
    rows = [{'step': 0, 'smiles': s} for s in _HEALTHY32] + \
           [{'step': 1, 'smiles': s} for s in _HEALTHY32]        # 32 distinct/step, 8 Murcko -> div 0.25
    model, scaf = _write_pres(tmp_path, rows)
    rep = _scaffold_gaming_report(model, scaf, expected_step_size=32)
    assert rep['gate_ok'] is True and rep['gate_reasons'] == []
    assert rep['terminal_counts'] == {'total': 32, 'valid': 32, 'invalid': 0, 'validity': 1.0}


def test_chunked_generate_exact_n_and_chunking():
    # a fake model proves the report generation is CHUNKED (32) and yields EXACTLY N (patch-v2 item 1)
    from scripts.case_b_heldout_eval import _chunked_generate, CHUNK

    class _Out:
        def __init__(self, seqs):
            self.sequences = seqs

    class _FakeModel:
        def __init__(self):
            self.calls = []

        def generate(self, num_samples, generation_config=None):
            self.calls.append(num_samples)
            return _Out(['C' * ((i % 5) + 1) for i in range(num_samples)])

    fm = _FakeModel()
    out = _chunked_generate(fm, 70, max_len=40)
    assert len(out) == 70                      # EXACT N
    assert fm.calls == [CHUNK, CHUNK, 70 - 2 * CHUNK]   # 32 + 32 + 6, deterministic chunks
    assert all(k <= CHUNK for k in fm.calls)   # never one 2000-wide batch


def test_heldout_scorer_pure(tmp_path):
    # pure held-out scorer (no model/GPU): exact-copy + validity + homing
    from scripts.case_b_heldout_eval import _score, _heldout_fps_keys
    held = tmp_path / 'held.smi'
    held.write_text('c1ccc(-c2ccccc2)cc1\nCCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1\n')
    fps, keys = _heldout_fps_keys(held)
    # 1 exact held-out copy, 1 novel, 1 invalid; also count it as a training copy via train_keys.
    m = _score(['c1ccc(-c2ccccc2)cc1', 'CCO', 'bad'], fps, keys, train_keys=keys)
    assert m['n_valid'] == 2
    assert m['heldout_exact_copy_rate'] == pytest.approx(0.5)
    assert m['training_exact_copy_rate'] == pytest.approx(0.5)
    assert 0.0 <= m['heldout_nn_homing_mean'] <= 1.0
    assert m['validity'] == pytest.approx(2 / 3)


# ------------------------------------------------- checker (fabricated manifest)
def _good_after():
    a = {'validity': 0.96, 'mean_reward': 0.42, 'n_active_objectives': 8,
         'unique_frac': 0.6, 'int_diversity': 0.8,
         'des_uv': 0.5, 'des_largest_conjugated_system': 0.3}
    for ep in ('skin', 'carcinogenicity'):
        a.update({f'des_{ep}': 0.6, f'raw_{ep}': 0.2, f'abstain_{ep}': 0.02, f'ad_{ep}': 0.9})
    return a


def _write_run(tmp_path, after):
    model = tmp_path / 'rl_uv_smoke.pt'
    model.write_bytes(b'stub')
    (Path(str(model) + '.ckpt.pt')).write_bytes(b'ckpt')
    man = {'status': 'COMPLETE',
           'run_identity': {'base_sha256': 'abc', 'vocab_sha256': 'def'},
           'after_eval': after}
    Path(str(model) + '.COMPLETE.json').write_text(json.dumps(man))
    return model


def test_checker_pass(tmp_path):
    from scripts.smoke_case_b_check import check
    model = _write_run(tmp_path, _good_after())
    rc = check(str(model), CONFIG, str(tmp_path / 'm.json'), min_validity=0.9)
    assert rc == 0
    assert json.loads((tmp_path / 'm.json').read_text())['status'] == 'PASS'


def test_checker_fail_low_validity(tmp_path):
    from scripts.smoke_case_b_check import check
    after = _good_after(); after['validity'] = 0.5
    model = _write_run(tmp_path, after)
    rc = check(str(model), CONFIG, str(tmp_path / 'm.json'), min_validity=0.9)
    assert rc == 1
    assert json.loads((tmp_path / 'm.json').read_text())['status'] == 'FAIL'


def test_checker_fail_report_only_scored(tmp_path):
    # if the diagnostic were counted active (n_active_objectives==9), the checker must FAIL
    from scripts.smoke_case_b_check import check
    after = _good_after(); after['n_active_objectives'] = 9
    model = _write_run(tmp_path, after)
    rc = check(str(model), CONFIG, str(tmp_path / 'm.json'), min_validity=0.9)
    assert rc == 1
