"""Tests for Stage-3 RAG-as-reward (source='rag') and the reference store."""

import pytest

from chemiker.config import RLConfig, ObjectiveSpec
from chemiker.data.loaders import MoleculeData
from chemiker.embeddings import get_embedder
from chemiker.rag import MoleculeStore
from chemiker.rl.reward import RewardFunction


REFERENCE = [
    'CC(=O)Oc1ccccc1C(=O)O',          # aspirin
    'OC(=O)c1ccccc1O',                 # salicylic acid
    'CC(=O)Nc1ccc(O)cc1',             # paracetamol
    'O=C(O)c1ccccc1',                  # benzoic acid
]


def _store():
    s = MoleculeStore(get_embedder('morgan'), metric='tanimoto')
    s.add_molecules([MoleculeData(smiles=smi, mol_id=str(i)) for i, smi in enumerate(REFERENCE)])
    return s


def test_topk_similarity_self_is_high():
    s = _store()
    # a reference member is maximally similar to the set
    assert s.topk_similarity('CC(=O)Oc1ccccc1C(=O)O', k=1, agg='max') == pytest.approx(1.0)
    # an unrelated molecule is much less similar
    near = s.topk_similarity('OC(=O)c1ccccc1O', k=2, agg='mean')
    far = s.topk_similarity('CCCCCCCCCC', k=2, agg='mean')
    assert near > far


def test_batch_topk_similarity():
    s = _store()
    vals = s.batch_topk_similarity(['CC(=O)Oc1ccccc1C(=O)O', 'CCCCCCCCCC'], k=2)
    assert len(vals) == 2 and vals[0] > vals[1]


def test_rag_reward_objective_steers_toward_reference():
    cfg = RLConfig(objectives=[ObjectiveSpec(
        name='rag', source='rag', goal='maximize', low=0.0, high=1.0,
        rag_k=2, rag_agg='mean', weight=1.0)])
    rf = RewardFunction(cfg, rag_store=_store())
    r = rf.score_batch(['OC(=O)c1ccccc1O', 'CCCCCCCCCC'])
    assert r[0] > r[1]                 # salicylic acid (near aspirin) > decane


def test_rag_reward_without_store_raises():
    cfg = RLConfig(objectives=[ObjectiveSpec(name='rag', source='rag')])
    with pytest.raises(RuntimeError):
        RewardFunction(cfg).score_batch(['CCO'])


def test_rag_combined_with_rdkit_objective():
    cfg = RLConfig(objectives=[
        ObjectiveSpec(name='rag', source='rag', goal='maximize', low=0, high=1, weight=1.0),
        ObjectiveSpec(name='qed', source='rdkit', goal='maximize', low=0, high=1, weight=1.0),
    ])
    rf = RewardFunction(cfg, rag_store=_store())
    r = rf.score_batch(['CC(=O)Oc1ccccc1C(=O)O'])
    assert 0.0 < r[0] <= 1.0
