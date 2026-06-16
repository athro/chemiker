"""Tests for the embedding & RAG system (Task 2)."""

import numpy as np
import pytest

from chemiker.data.loaders import MoleculeData
from chemiker.embeddings import get_embedder, EmbedderRegistry, FingerprintEmbedder
from chemiker.rag import MoleculeStore, Retriever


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
    assert emb.dim == 166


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
