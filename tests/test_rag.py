"""Tests for the embedding & RAG system (Task 2)."""

import numpy as np
import pytest
from rdkit import Chem

from chemiker.data.loaders import MoleculeData
from chemiker.embeddings import get_embedder, EmbedderRegistry, FingerprintEmbedder
from chemiker.rag import (
    MoleculeStore, Retriever, ScaffoldSet, BricsScaffoldSet,
    CombinedScaffoldSet, murcko_scaffold,
)
from rdkit.Chem import BRICS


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


# ----------------------------------------------------------------- BRICS scaffolds

# A biaryl amide: BRICS splits it into the amide carbonyl, the biphenyl core,
# the aniline N and the terminal phenyls.
BIARYL_AMIDE = 'O=C(Nc1ccccc1)c1ccc(-c2ccccc2)cc1'


def test_brics_decompose_yields_multiple_fragments():
    m = Chem.MolFromSmiles(BIARYL_AMIDE)
    frags = BRICS.BRICSDecompose(m)
    assert len(frags) >= 2


def test_brics_overlap_scores_shared_block_and_zeroes_alkane():
    # Target set mined from two biaryl molecules sharing the biphenyl core.
    ref = [Chem.MolFromSmiles(s) for s in
           [BIARYL_AMIDE, 'c1ccc(-c2ccc(-c3ccccc3)cc2)cc1']]
    bs = BricsScaffoldSet.from_scaffolds([Chem.MolToSmiles(m) for m in ref], mode='overlap')
    assert len(bs) >= 1
    # candidate that shares a non-trivial building block scores > 0
    assert bs.match(Chem.MolFromSmiles(BIARYL_AMIDE)) > 0.0
    # an unrelated alkane shares nothing -> 0
    assert bs.match(Chem.MolFromSmiles('CCCCCCCC')) == 0.0


def test_brics_anti_gaming_lone_phenyl():
    # anisole decomposes into {lone phenyl, methoxy}; the lone phenyl is stop-listed
    # and the methoxy is below min_frag_atoms, so it must NOT score high against a
    # biaryl-derived target set.
    ref = [Chem.MolFromSmiles(s) for s in
           [BIARYL_AMIDE, 'c1ccc(-c2ccc(-c3ccccc3)cc2)cc1']]
    bs = BricsScaffoldSet.from_scaffolds([Chem.MolToSmiles(m) for m in ref], mode='overlap')
    assert bs.match(Chem.MolFromSmiles('COc1ccccc1')) < 0.5     # anisole


def test_brics_binary_mode():
    bs = BricsScaffoldSet.from_scaffolds([BIARYL_AMIDE], mode='binary')
    assert bs.match(Chem.MolFromSmiles(BIARYL_AMIDE)) == 1.0
    assert bs.match(Chem.MolFromSmiles('CCCCCCCC')) == 0.0


def test_brics_mining_is_deterministic():
    # Building T twice from the same reference yields identical fragment sets.
    ref = [Chem.MolFromSmiles(s) for s in
           [BIARYL_AMIDE, 'O=C(Nc1ccccc1)c1ccncc1',
            'c1ccc(-c2ccc(-c3ccccc3)cc2)cc1', 'O=S(=O)(Nc1ccccc1)c1ccccc1']]
    a = BricsScaffoldSet(ref, mode='overlap', top_k=10, min_count=1)
    b = BricsScaffoldSet(ref, mode='overlap', top_k=10, min_count=1)
    assert a.fragments == b.fragments


def test_brics_undecomposable_whole_molecule_matches():
    # An undecomposable mol (octane) decomposes to {itself}; a target of the same
    # whole molecule must match it (no acyclic->0 special-casing).
    bs = BricsScaffoldSet.from_scaffolds(['CCCCCCCC'], mode='overlap', min_frag_atoms=1)
    assert bs.match(Chem.MolFromSmiles('CCCCCCCC')) == 1.0


def test_combined_scaffold_set_is_max_of_members():
    # murcko member matches pyridine cores; brics member matches the biphenyl block.
    murcko = ScaffoldSet.from_scaffolds(['c1ccncc1'], mode='exact')
    brics = BricsScaffoldSet.from_scaffolds([BIARYL_AMIDE], mode='overlap')
    combined = CombinedScaffoldSet([murcko, brics])
    assert len(combined) == len(murcko) + len(brics)

    pyridine = Chem.MolFromSmiles('Cc1ccncc1C(=O)O')   # matches murcko, not brics
    biaryl = Chem.MolFromSmiles(BIARYL_AMIDE)           # matches brics
    assert combined.match(pyridine) == max(murcko.match(pyridine), brics.match(pyridine))
    assert combined.match(biaryl) == max(murcko.match(biaryl), brics.match(biaryl))
    assert combined.match(pyridine) == 1.0              # murcko exact hit dominates


def test_combined_objective_config_loads():
    import tempfile, os
    from chemiker.config import load_rl_config
    yaml_text = (
        'objectives:\n'
        '  - name: scaffold\n'
        '    source: scaffold\n'
        '    scaffold_type: combined\n'
        '    scaffold_types: [murcko, brics]\n'
        '    scaffold_mode: overlap\n'
        '    goal: maximize\n'
        '    low: 0.0\n'
        '    high: 1.0\n'
        '    weight: 1.0\n'
        '    scaffold_smiles: ["c1ccc(-c2ccccc2)cc1"]\n'
    )
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
        f.write(yaml_text)
        path = f.name
    try:
        cfg = load_rl_config(path)
        obj = cfg.objectives[0]
        assert obj.scaffold_type == 'combined'
        assert obj.scaffold_types == ['murcko', 'brics']
        assert obj.scaffold_mode == 'overlap'
    finally:
        os.unlink(path)


def test_combined_brics_config_loads_through_loader():
    from chemiker.config import load_rl_config
    cfg = load_rl_config('config/objectives_scaffold_brics.yaml')
    obj = next(o for o in cfg.objectives if o.source == 'scaffold')
    assert obj.scaffold_type == 'brics'
    assert obj.scaffold_mode == 'overlap'


def test_build_reward_brics_supplied():
    from chemiker.config import RLConfig, ObjectiveSpec
    from chemiker.rl.builders import build_reward_function
    cfg = RLConfig(objectives=[ObjectiveSpec(
        name='scaffold', source='scaffold', scaffold_type='brics',
        scaffold_mode='overlap', goal='maximize', low=0.0, high=1.0, weight=1.0,
        scaffold_smiles=[BIARYL_AMIDE, 'c1ccc(-c2ccc(-c3ccccc3)cc2)cc1'])])
    rf = build_reward_function(cfg)
    assert rf.scaffold_set is not None and len(rf.scaffold_set) >= 1
    scores = rf.score_batch([BIARYL_AMIDE, 'CCCCCC'])
    assert scores[0] > scores[1]


def test_build_reward_combined_empty_types_raises():
    from chemiker.config import RLConfig, ObjectiveSpec
    from chemiker.rl.builders import build_reward_function
    cfg = RLConfig(objectives=[ObjectiveSpec(
        name='scaffold', source='scaffold', scaffold_type='combined',
        scaffold_mode='overlap', goal='maximize', low=0.0, high=1.0, weight=1.0,
        scaffold_smiles=['c1ccc(-c2ccccc2)cc1'])])   # scaffold_types is None
    with pytest.raises(ValueError):
        build_reward_function(cfg)
