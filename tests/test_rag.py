"""Tests for the embedding & RAG system (Task 2)."""

import numpy as np
import pytest
from rdkit import Chem

from chemiker.data.loaders import MoleculeData
from chemiker.embeddings import get_embedder, EmbedderRegistry, FingerprintEmbedder
from chemiker.rag import MoleculeStore, Retriever, ScaffoldSet, murcko_scaffold


MOLECULES = [
    ('CC(=O)Oc1ccccc1C(=O)O', 'Aspirin'),
    ('CC(C)Cc1ccc(cc1)C(C)C(O)=O', 'Ibuprofen'),
    ('CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'Caffeine'),
    ('c1ccccc1', 'Benzene'),
    ('CCO', 'Ethanol'),
    ('OC(=O)c1ccccc1O', 'Salicylic acid'),
]


@pytest.fixture
def molecules():
    return [MoleculeData(smiles=s, mol_id=str(i), name=n)
            for i, (s, n) in enumerate(MOLECULES)]


# ------------------------------------------------------------------ embedder

def test_embedder_registered():
    assert 'morgan' in EmbedderRegistry.list_available()


def test_fingerprint_embedder_shape():
    emb = get_embedder('morgan', n_bits=1024)
    assert isinstance(emb, FingerprintEmbedder)
    assert emb.dim == 1024
    assert emb.is_binary
    res = emb.embed('CCO')
    assert res.is_valid
    assert res.vector.shape == (1024,)
    assert set(np.unique(res.vector)).issubset({0.0, 1.0})


def test_embedder_invalid_smiles():
    emb = get_embedder('morgan', n_bits=256)
    res = emb.embed('not_a_smiles')
    assert not res.is_valid
    assert res.vector.shape == (256,)


def test_maccs_fixed_dim():
    emb = get_embedder('morgan', fingerprint_type='maccs')
    # RDKit emits a 167-bit MACCS vector (bit 0 unused); declared dim must match
    # the actual embedded vector, else batch embedding broadcasts wrong.
    assert emb.dim == 167
    res = emb.embed_mol(Chem.MolFromSmiles('O=C(O)c1ccccc1OC(C)=O'))
    assert res.vector.shape == (emb.dim,)


def test_embed_batch(molecules):
    emb = get_embedder('morgan', n_bits=512)
    mat = emb.embed_batch([m.smiles for m in molecules])
    assert mat.shape == (len(molecules), 512)


# --------------------------------------------------------------------- store

def test_store_self_retrieval(molecules):
    """A molecule should retrieve itself first with similarity ~1.0."""
    store = MoleculeStore(get_embedder('morgan'), metric='tanimoto')
    store.add_molecules(molecules)
    assert len(store) == len(molecules)

    hits = store.search('CN1C=NC2=C1C(=O)N(C(=O)N2C)C', k=3)  # Caffeine
    assert hits[0].molecule.name == 'Caffeine'
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[0].rank == 0
    # scores must be sorted descending
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_store_similar_more_than_dissimilar(molecules):
    """Aspirin should be closer to salicylic acid than to ethanol."""
    retriever = Retriever.from_molecules(molecules)
    hits = retriever.retrieve('CC(=O)Oc1ccccc1C(=O)O', k=len(molecules))  # Aspirin
    by_name = {h.molecule.name: h.score for h in hits}
    assert by_name['Salicylic acid'] > by_name['Ethanol']


def test_cosine_metric(molecules):
    store = MoleculeStore(get_embedder('morgan'), metric='cosine')
    store.add_molecules(molecules)
    hits = store.search('CCO', k=2)
    assert hits[0].molecule.name == 'Ethanol'


def test_tanimoto_requires_binary():
    class DummyEmbedder(FingerprintEmbedder):
        @property
        def is_binary(self):
            return False
    with pytest.raises(ValueError):
        MoleculeStore(DummyEmbedder(), metric='tanimoto')


def test_save_load_roundtrip(tmp_path, molecules):
    emb = get_embedder('morgan')
    store = MoleculeStore(emb, metric='tanimoto')
    store.add_molecules(molecules)
    path = tmp_path / 'store'
    store.save(path)

    reloaded = MoleculeStore.load(path, emb)
    assert len(reloaded) == len(molecules)
    assert np.allclose(reloaded.embeddings, store.embeddings)
    hits = reloaded.search('CCO', k=1)
    assert hits[0].molecule.name == 'Ethanol'


def test_empty_store_returns_nothing():
    store = MoleculeStore(get_embedder('morgan'), metric='tanimoto')
    assert store.search('CCO', k=5) == []


# ----------------------------------------------------------------- retriever

def test_format_context(molecules):
    retriever = Retriever.from_molecules(molecules)
    hits = retriever.retrieve('CCO', k=2)
    ctx = retriever.format_context(hits)
    assert 'Retrieved similar molecules' in ctx
    assert 'CCO' in ctx


# ----------------------------------------------------------------- scaffolds

def test_murcko_scaffold_acyclic_is_none():
    assert murcko_scaffold(Chem.MolFromSmiles('CCO')) is None        # no rings
    assert murcko_scaffold(Chem.MolFromSmiles('c1ccccc1')) is not None


def test_scaffold_set_exact_match():
    # three benzoic-acid-scaffold molecules + one pyridine
    ref = [Chem.MolFromSmiles(s) for s in
           ['O=C(O)c1ccccc1', 'O=C(O)c1ccccc1C', 'O=C(O)c1ccc(N)cc1', 'c1ccncc1']]
    ss = ScaffoldSet(ref, mode='exact', top_k=10, min_count=2)
    assert len(ss) >= 1                                   # benzene scaffold repeats 3x
    # a new benzene-ring molecule matches the common (benzene) scaffold; ethane doesn't
    assert ss.match(Chem.MolFromSmiles('O=C(O)c1ccccc1Cl')) == 1.0
    assert ss.match(Chem.MolFromSmiles('CCO')) == 0.0


def test_scaffold_set_similarity_is_graded():
    ref = [Chem.MolFromSmiles(s) for s in
           ['O=C(O)c1ccccc1', 'O=C(O)c1ccccc1C', 'O=C(O)c1ccc(N)cc1']]
    ss = ScaffoldSet(ref, mode='similarity', top_k=10, min_count=1)
    s = ss.match(Chem.MolFromSmiles('c1ccc2ccccc2c1'))   # naphthalene: related but not equal
    assert 0.0 < s <= 1.0


def test_scaffold_set_from_supplied_scaffolds():
    # supply scaffolds directly (no reference dataset); decorated input still matches the core
    ss = ScaffoldSet.from_scaffolds(['c1ccncc1', 'c1ccc2[nH]ccc2c1'], mode='exact')
    assert len(ss) == 2
    assert ss.match(Chem.MolFromSmiles('Cc1ccncc1C(=O)O')) == 1.0   # decorated pyridine
    assert ss.match(Chem.MolFromSmiles('c1ccccc1')) == 0.0          # benzene not in set


def test_build_reward_scaffold_only_no_reference():
    from chemiker.config import RLConfig, ObjectiveSpec
    from chemiker.rl.builders import build_reward_function
    cfg = RLConfig(objectives=[ObjectiveSpec(
        name='scaffold', source='scaffold', scaffold_mode='similarity',
        goal='maximize', low=0.0, high=1.0, weight=1.0,
        scaffold_smiles=['c1ccncc1', 'c1ccc2ncccc2c1'])])
    rf = build_reward_function(cfg)          # no reference_path / scaffolds_path
    assert rf.scaffold_set is not None and len(rf.scaffold_set) == 2
    scores = rf.score_batch(['c1ccncc1C(=O)O', 'CCCCCC'])
    assert scores[0] > scores[1]
