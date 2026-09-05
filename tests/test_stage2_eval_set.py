"""Tests for scripts/build_stage2_eval_set.py -- the frozen Stage-2/3 eval set.

Runs entirely against a TINY synthetic corpus, a mock holdout JSON, and a small
SeenSet built in a tmp dir. NEVER touches the real 120M-row corpus.
"""

import json
import os
import sys

import pytest

# Import the script as a module (it lives in scripts/, alongside the trainer it
# reuses; put scripts/ on sys.path so both import).
_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts')
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import build_stage2_eval_set as bse  # noqa: E402
from chemiker.data.smiles_index import SmilesIndex  # noqa: E402
from chemiker.provenance import SeenSet  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures: a tiny synthetic corpus of distinct, valid, tokenizer-representable
# molecules (linear alcohols of increasing length -> distinct InChIKeys).
# ---------------------------------------------------------------------------

N_ROWS = 300
MAX_TOK = 200


def _synthetic_smiles(i):
    """A distinct, valid, neutral, salt-free SMILES for row i (linear alcohol)."""
    return 'C' * (i + 1) + 'O'      # CO, CCO, CCCO, ...


@pytest.fixture
def corpus(tmp_path):
    """Write a tiny .smi corpus (SMILES<TAB>id) and build its offset index."""
    path = tmp_path / 'tiny.smi'
    with open(path, 'w') as f:
        for i in range(N_ROWS):
            f.write(f'{_synthetic_smiles(i)}\tc{i}\n')
    SmilesIndex.build(str(path), smiles_col=0, id_col=1)   # writes .idx.npy sidecar
    return str(path)


def _ik_of(smiles):
    """Compute the candidate InChIKey exactly as the script's pipeline does."""
    import train_pubchem_streaming as tps
    tps._COMPUTE_IK = True
    tps._EXCLUDE_IK = None
    tps._FROZEN_SMILES_VOCAB = None
    mols, _attr = tps.proc_pairs_pool([(smiles, 'probe')], MAX_TOK, False,
                                      dict(bse.STAGE1_STD_KWARGS), 1)
    assert mols, f'{smiles} not representable'
    return mols[0].inchikey


def _empty_seenset():
    return SeenSet(backend='exact', key='inchikey')


def _run(corpus, holdout_ids, seenset, n, seed=bse.STAGE2_EVAL_SEED):
    return bse.build_eval_set(
        corpus, holdout_ids, seenset, n=n, seed=seed,
        max_token_len=MAX_TOK, vocab=None, workers=1, block_size=64)


# ---------------------------------------------------------------------------
# (a) determinism
# ---------------------------------------------------------------------------

def test_determinism_same_seed_identical_ids(corpus):
    ss = _empty_seenset()
    r1 = _run(corpus, set(), ss, n=50, seed=123)
    r2 = _run(corpus, set(), ss, n=50, seed=123)
    ids1 = [mid for (_s, mid, _ik) in r1['kept']]
    ids2 = [mid for (_s, mid, _ik) in r2['kept']]
    assert ids1 == ids2
    assert len(ids1) == 50
    # A different seed should (with overwhelming probability) reorder the draw.
    r3 = _run(corpus, set(), ss, n=50, seed=999)
    ids3 = [mid for (_s, mid, _ik) in r3['kept']]
    assert ids3 != ids1


# ---------------------------------------------------------------------------
# (b) zero overlap with holdout ids
# ---------------------------------------------------------------------------

def test_zero_overlap_with_holdout(corpus):
    # Exclude the first 100 corpus ids via the holdout.
    holdout_ids = {f'c{i}' for i in range(100)}
    ss = _empty_seenset()
    r = _run(corpus, holdout_ids, ss, n=80)
    kept_ids = {mid for (_s, mid, _ik) in r['kept']}
    assert kept_ids.isdisjoint(holdout_ids)
    assert r['n_holdout_collisions'] == 0
    assert r['n_excluded_holdout'] > 0        # some candidates hit the holdout
    bse.assert_disjoint(r)                     # must not raise


# ---------------------------------------------------------------------------
# (c) + (f) drawn InChIKeys are NOT in the seeded SeenSet; a seeded-in collision
#     (same molecule in both corpus and SeenSet) is excluded from the output.
# ---------------------------------------------------------------------------

def test_seenset_molecules_excluded(corpus):
    # Seed the SeenSet with the FIRST 100 corpus molecules' InChIKeys (computed
    # via the exact same pipeline the script uses), so they must be excluded.
    seeded_smiles = [_synthetic_smiles(i) for i in range(100)]
    seeded_iks = {_ik_of(s) for s in seeded_smiles}
    ss = _empty_seenset()
    ss.add_keys(seeded_iks)

    r = _run(corpus, set(), ss, n=80)
    kept_iks = {ik for (_s, _mid, ik) in r['kept']}
    # (c): no drawn InChIKey is in the seeded SeenSet.
    assert kept_iks.isdisjoint(seeded_iks)
    # (f): the deliberately seeded-in molecules never appear in the output.
    kept_ids = {mid for (_s, mid, _ik) in r['kept']}
    assert kept_ids.isdisjoint({f'c{i}' for i in range(100)})
    assert r['n_excluded_seenset'] > 0
    assert r['n_seenset_collisions'] == 0
    bse.assert_disjoint(r)


def test_assert_disjoint_raises_on_violation():
    # A hand-built result with a nonzero collision count must fail loudly.
    bad = {'n_holdout_collisions': 1, 'n_seenset_collisions': 0}
    with pytest.raises(SystemExit):
        bse.assert_disjoint(bad)
    bad2 = {'n_holdout_collisions': 0, 'n_seenset_collisions': 3}
    with pytest.raises(SystemExit):
        bse.assert_disjoint(bad2)


# ---------------------------------------------------------------------------
# (d) N respected, and shortfall reported when the index is exhausted.
# ---------------------------------------------------------------------------

def test_n_respected(corpus):
    ss = _empty_seenset()
    r = _run(corpus, set(), ss, n=50)
    assert r['n_kept'] == 50
    assert r['exhausted'] is False


def test_shortfall_reported(corpus):
    # Ask for more than the corpus can supply -> shortfall, no fabrication.
    ss = _empty_seenset()
    r = _run(corpus, set(), ss, n=10_000)
    assert r['n_kept'] < 10_000
    assert r['n_kept'] <= N_ROWS
    assert r['exhausted'] is True
    bse.assert_disjoint(r)


# ---------------------------------------------------------------------------
# (e) manifest has the eval sha256 + input shas + zero collision counts, and the
#     end-to-end write path produces the expected files.
# ---------------------------------------------------------------------------

def test_manifest_and_write(tmp_path, corpus):
    # Build a real holdout JSON + a real SeenSet .pkl on disk so their shas hash.
    holdout_path = tmp_path / 'holdout.json'
    holdout_path.write_text(json.dumps({
        'val_seed': 0, 'val_size': 3, 'source': corpus,
        'ids': ['c0', 'c1', 'c2'], 'smiles': [],
    }))
    seenset_path = tmp_path / 'seen.pkl'
    ss = _empty_seenset()
    ss.add_keys({_ik_of(_synthetic_smiles(i)) for i in range(3, 8)})
    ss.save(seenset_path)

    out_dir = tmp_path / 'pubchem_stage2'
    rc = bse.main([
        '--corpus', corpus,
        '--holdout', str(holdout_path),
        '--seenset', str(seenset_path),
        '--out-dir', str(out_dir),
        '--n', '40',
        '--seed', '7',
        '--max-token-len', str(MAX_TOK),
        '--block-size', '64',
    ])
    assert rc == 0

    eval_path = out_dir / 'stage2_eval_40.smi'
    manifest_path = out_dir / 'stage2_eval_40.manifest.json'
    assert eval_path.exists()
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text())
    # eval sha256 matches the actual file.
    assert manifest['eval_sha256'] == bse.sha256_file(str(eval_path))
    # input shas present + correct.
    assert manifest['holdout_sha256'] == bse.sha256_file(str(holdout_path))
    assert manifest['seenset_sha256'] == bse.sha256_file(str(seenset_path))
    idx_npy = corpus + '.idx.npy'
    assert manifest['index_sha256'] == bse.sha256_file(idx_npy)
    # zero collision counts + provenance.
    assert manifest['n_holdout_collisions'] == 0
    assert manifest['n_seenset_collisions'] == 0
    assert manifest['seed'] == 7
    assert manifest['N_requested'] == 40
    assert manifest['N_kept'] == 40
    assert manifest['corpus_path'] == corpus
    assert manifest['n_candidates_scanned'] >= manifest['N_kept']

    # eval file: N_kept rows, none from holdout, none from the seeded SeenSet.
    rows = [ln for ln in eval_path.read_text().splitlines() if ln.strip()]
    assert len(rows) == manifest['N_kept']
    kept_ids = {ln.split('\t')[1] for ln in rows}
    assert kept_ids.isdisjoint({'c0', 'c1', 'c2'})


def test_dry_run_writes_nothing(tmp_path, corpus):
    holdout_path = tmp_path / 'holdout.json'
    holdout_path.write_text(json.dumps({'ids': ['c0'], 'smiles': []}))
    seenset_path = tmp_path / 'seen.pkl'
    _empty_seenset().save(seenset_path)
    out_dir = tmp_path / 'pubchem_stage2'

    rc = bse.main([
        '--corpus', corpus, '--holdout', str(holdout_path),
        '--seenset', str(seenset_path), '--out-dir', str(out_dir),
        '--n', '20', '--seed', '1', '--max-token-len', str(MAX_TOK),
        '--block-size', '64', '--dry-run',
    ])
    assert rc == 0
    assert not out_dir.exists()      # nothing written on a dry run


def test_out_dir_stage1_guard(tmp_path, corpus):
    holdout_path = tmp_path / 'holdout.json'
    holdout_path.write_text(json.dumps({'ids': [], 'smiles': []}))
    seenset_path = tmp_path / 'seen.pkl'
    _empty_seenset().save(seenset_path)
    with pytest.raises(SystemExit):
        bse.main([
            '--corpus', corpus, '--holdout', str(holdout_path),
            '--seenset', str(seenset_path),
            '--out-dir', str(tmp_path / 'pubchem_stage1'),
            '--n', '5', '--max-token-len', str(MAX_TOK), '--block-size', '64',
        ])
