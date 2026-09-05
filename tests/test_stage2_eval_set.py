"""Tests for scripts/build_stage2_eval_set.py -- the frozen Stage-2/3 eval set.

Runs entirely against a TINY synthetic corpus, a mock holdout JSON, a small
SeenSet, and a tiny FAKE Stage-1 bundle, all built in a tmp dir. NEVER touches
the real 120M-row corpus / 1.4 GB bundle.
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
    SmilesIndex.build(str(path), smiles_col=0, id_col=1)   # writes .idx.npy + .idx.json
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


def _write_bundle(path, sampled_sha256, sampled_path='seen.pkl'):
    """Write a TINY fake Stage-1 checkpoint bundle attesting a sampled_sha256.

    Mirrors where train_pubchem_streaming stores the attestation
    (``state.budget.sampled_sha256`` / ``sampled_path``); read via torch.load.
    """
    import torch
    torch.save({'state': {'budget': {'sampled_sha256': sampled_sha256,
                                     'sampled_path': str(sampled_path)}}}, str(path))


def _stage1_inputs(tmp_path, holdout_ids=(), seeded_iks=()):
    """Build a holdout JSON + SeenSet .pkl + matching fake bundle on disk.

    The fake bundle attests the sha256 of the SeenSet .pkl AS WRITTEN, so the
    attestation gate passes for the correct pair.
    """
    holdout_path = tmp_path / 'holdout.json'
    holdout_path.write_text(json.dumps({'ids': list(holdout_ids), 'smiles': []}))
    seenset_path = tmp_path / 'seen.pkl'
    ss = _empty_seenset()
    if seeded_iks:
        ss.add_keys(set(seeded_iks))
    ss.save(seenset_path)
    bundle_path = tmp_path / 'stage1.bundle.pt'
    _write_bundle(bundle_path, bse.sha256_file(str(seenset_path)), seenset_path)
    return holdout_path, seenset_path, bundle_path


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
#     The collision counts come from the INDEPENDENT recompute (Pi #4).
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
    assert r['n_indep_unresolved'] == 0        # every kept mol re-keyed cleanly
    bse.assert_disjoint(r)


def test_assert_disjoint_raises_on_violation():
    # A hand-built result with a nonzero collision count must fail loudly.
    bad = {'n_holdout_collisions': 1, 'n_seenset_collisions': 0}
    with pytest.raises(SystemExit):
        bse.assert_disjoint(bad)
    bad2 = {'n_holdout_collisions': 0, 'n_seenset_collisions': 3}
    with pytest.raises(SystemExit):
        bse.assert_disjoint(bad2)
    # An unresolved independent recompute is also fatal (cannot certify).
    bad3 = {'n_holdout_collisions': 0, 'n_seenset_collisions': 0,
            'n_indep_unresolved': 2}
    with pytest.raises(SystemExit):
        bse.assert_disjoint(bad3)


# ---------------------------------------------------------------------------
# (d) N respected exactly; shortfall reported (build_eval_set never fabricates),
#     and --require-exact turns a shortfall into a hard failure (Pi #1).
# ---------------------------------------------------------------------------

def test_n_respected(corpus):
    ss = _empty_seenset()
    r = _run(corpus, set(), ss, n=50)
    assert r['n_kept'] == 50
    assert r['exhausted'] is False


def test_shortfall_reported(corpus):
    # build_eval_set itself reports (never fabricates); the exact-N gate lives in
    # main() / assert_exact, so the low-level draw simply returns exhausted.
    ss = _empty_seenset()
    r = _run(corpus, set(), ss, n=10_000)
    assert r['n_kept'] < 10_000
    assert r['n_kept'] <= N_ROWS
    assert r['exhausted'] is True
    bse.assert_disjoint(r)
    # The exact-N gate refuses this shortfall (Pi #1), but allows it when off.
    with pytest.raises(SystemExit):
        bse.assert_exact(r, require_exact=True)
    bse.assert_exact(r, require_exact=False)   # must not raise


def test_exact_n_shortfall_raises(tmp_path, corpus):
    # End-to-end: request more than the corpus can supply -> main() FAILS with
    # --require-exact (default), writing nothing; --no-require-exact publishes.
    holdout_path, seenset_path, bundle_path = _stage1_inputs(tmp_path)
    out_dir = tmp_path / 'pubchem_stage2'
    argv = ['--corpus', corpus, '--holdout', str(holdout_path),
            '--seenset', str(seenset_path), '--bundle', str(bundle_path),
            '--out-dir', str(out_dir), '--n', '100000',
            '--max-token-len', str(MAX_TOK), '--block-size', '64']
    with pytest.raises(SystemExit):
        bse.main(argv)
    assert not out_dir.exists()                # exact-N failure -> nothing written

    rc = bse.main(argv + ['--no-require-exact'])
    assert rc == 0
    smi = out_dir / 'stage2_eval_100k.smi'
    manifest = json.loads((out_dir / 'stage2_eval_100k.manifest.json').read_text())
    assert smi.exists()
    rows = [ln for ln in smi.read_text().splitlines() if ln.strip()]
    # Kept everything representable (no fabrication); short of the ask, exhausted.
    assert 0 < len(rows) == manifest['N_kept'] < 100000
    assert manifest['exhausted'] is True


# ---------------------------------------------------------------------------
# (Pi #3) SeenSet attestation: an on-disk .pkl whose sha != the bundle-attested
#         sampled_sha256 must abort (the exclusion set is not Stage-1's).
# ---------------------------------------------------------------------------

def test_seenset_attestation_mismatch_raises(tmp_path, corpus):
    holdout_path, seenset_path, bundle_path = _stage1_inputs(tmp_path)
    # Tamper the on-disk SeenSet AFTER the bundle attested the original sha.
    ss = _empty_seenset()
    ss.add_keys({_ik_of(_synthetic_smiles(0))})
    ss.save(seenset_path)                        # different bytes -> sha changes
    out_dir = tmp_path / 'pubchem_stage2'
    with pytest.raises(SystemExit):
        bse.main(['--corpus', corpus, '--holdout', str(holdout_path),
                  '--seenset', str(seenset_path), '--bundle', str(bundle_path),
                  '--out-dir', str(out_dir), '--n', '20',
                  '--max-token-len', str(MAX_TOK), '--block-size', '64'])
    assert not out_dir.exists()


def test_bundle_without_attestation_raises(tmp_path, corpus):
    holdout_path, seenset_path, _ = _stage1_inputs(tmp_path)
    # A bundle whose state.budget carries NO sampled_sha256 cannot attest.
    bad_bundle = tmp_path / 'no_att.bundle.pt'
    import torch
    torch.save({'state': {'budget': {}}}, str(bad_bundle))
    with pytest.raises(SystemExit):
        bse.read_seenset_attestation(str(bad_bundle))


# ---------------------------------------------------------------------------
# (Pi #4) The INDEPENDENT recompute catches a collision the selection-time key
#         hid: a kept row carries a wrong/stale stored key, yet its FRESH
#         InChIKey is in the SeenSet -> the proof must flag it.
# ---------------------------------------------------------------------------

def test_independent_proof_catches_planted_collision(corpus):
    x_smiles = _synthetic_smiles(5)             # CCCCCCO
    x_ik = _ik_of(x_smiles)
    ss = _empty_seenset()
    ss.add_keys({x_ik})
    # Simulate selection having kept X with a WRONG (non-colliding) stored key.
    kept = [(x_smiles, 'cX', 'AAAAAAAAAAAAAA-BBBBBBBBBB-C')]
    # Independent recompute (Pi #4) IGNORES the stored key and re-derives it.
    iks = bse.independent_inchikeys([s for (s, _m, _k) in kept],
                                    dict(bse.STAGE1_STD_KWARGS), 1)
    assert iks[0] == x_ik
    n_seenset = sum(1 for k in iks if k is not None and bse.seenset_has_key(ss, k))
    assert n_seenset == 1
    # A result carrying that independently-found collision is refused.
    with pytest.raises(SystemExit):
        bse.assert_disjoint({'n_holdout_collisions': 0,
                             'n_seenset_collisions': n_seenset,
                             'n_indep_unresolved': 0})


# ---------------------------------------------------------------------------
# (e) manifest has the eval sha256 + input shas + attestation + zero collision
#     counts, and the end-to-end write path produces the expected files.
# ---------------------------------------------------------------------------

def test_manifest_and_write(tmp_path, corpus):
    # Real holdout JSON + SeenSet .pkl + matching fake bundle on disk.
    seeded = {_ik_of(_synthetic_smiles(i)) for i in range(3, 8)}
    holdout_path, seenset_path, bundle_path = _stage1_inputs(
        tmp_path, holdout_ids=['c0', 'c1', 'c2'], seeded_iks=seeded)

    out_dir = tmp_path / 'pubchem_stage2'
    rc = bse.main([
        '--corpus', corpus,
        '--holdout', str(holdout_path),
        '--seenset', str(seenset_path),
        '--bundle', str(bundle_path),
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
    assert manifest['corpus_sha256'] == bse.sha256_file(corpus)
    idx_npy = corpus + '.idx.npy'
    assert manifest['index_sha256'] == bse.sha256_file(idx_npy)
    # attestation recorded + equal to the on-disk seenset sha.
    assert manifest['seenset_attested_sha256'] == manifest['seenset_sha256']
    assert manifest['bundle_path'] == str(bundle_path)
    assert manifest['bundle_sha256'] == bse.sha256_file(str(bundle_path))
    # zero collision counts + provenance.
    assert manifest['n_holdout_collisions'] == 0
    assert manifest['n_seenset_collisions'] == 0
    assert manifest['n_indep_unresolved'] == 0
    assert manifest['require_exact'] is True
    assert manifest['seed'] == 7
    assert manifest['N_requested'] == 40
    assert manifest['N_kept'] == 40
    assert manifest['corpus_path'] == corpus
    assert manifest['n_candidates_scanned'] >= manifest['N_kept']

    # eval file: exactly N_kept rows, none from holdout, none from the SeenSet.
    rows = [ln for ln in eval_path.read_text().splitlines() if ln.strip()]
    assert len(rows) == manifest['N_kept'] == 40
    kept_ids = {ln.split('\t')[1] for ln in rows}
    assert kept_ids.isdisjoint({'c0', 'c1', 'c2'})


def test_manifest_written_last(tmp_path, corpus, monkeypatch):
    # The manifest is the completion marker: if the run dies after the eval file
    # but before the manifest, the eval file exists and NO manifest does (Pi #5).
    holdout_path, seenset_path, bundle_path = _stage1_inputs(tmp_path)
    out_dir = tmp_path / 'pubchem_stage2'

    def _boom(*_a, **_k):
        raise RuntimeError('crash before manifest')
    monkeypatch.setattr(bse, 'write_manifest', _boom)

    with pytest.raises(RuntimeError):
        bse.main(['--corpus', corpus, '--holdout', str(holdout_path),
                  '--seenset', str(seenset_path), '--bundle', str(bundle_path),
                  '--out-dir', str(out_dir), '--n', '40',
                  '--max-token-len', str(MAX_TOK), '--block-size', '64'])
    assert (out_dir / 'stage2_eval_40.smi').exists()          # eval written first
    assert not (out_dir / 'stage2_eval_40.manifest.json').exists()   # marker absent


def test_dry_run_writes_nothing(tmp_path, corpus):
    holdout_path, seenset_path, bundle_path = _stage1_inputs(tmp_path)
    out_dir = tmp_path / 'pubchem_stage2'

    rc = bse.main([
        '--corpus', corpus, '--holdout', str(holdout_path),
        '--seenset', str(seenset_path), '--bundle', str(bundle_path),
        '--out-dir', str(out_dir),
        '--n', '20', '--seed', '1', '--max-token-len', str(MAX_TOK),
        '--block-size', '64', '--dry-run',
    ])
    assert rc == 0
    assert not out_dir.exists()      # nothing written on a dry run


def test_out_dir_stage1_guard(tmp_path, corpus):
    holdout_path, seenset_path, bundle_path = _stage1_inputs(tmp_path)
    with pytest.raises(SystemExit):
        bse.main([
            '--corpus', corpus, '--holdout', str(holdout_path),
            '--seenset', str(seenset_path), '--bundle', str(bundle_path),
            '--out-dir', str(tmp_path / 'pubchem_stage1'),
            '--n', '5', '--max-token-len', str(MAX_TOK), '--block-size', '64',
        ])


def test_out_dir_no_clobber(tmp_path, corpus):
    # A second run into a dir already holding the target eval file is refused.
    holdout_path, seenset_path, bundle_path = _stage1_inputs(tmp_path)
    out_dir = tmp_path / 'pubchem_stage2'
    argv = ['--corpus', corpus, '--holdout', str(holdout_path),
            '--seenset', str(seenset_path), '--bundle', str(bundle_path),
            '--out-dir', str(out_dir), '--n', '40', '--seed', '7',
            '--max-token-len', str(MAX_TOK), '--block-size', '64']
    assert bse.main(argv) == 0
    with pytest.raises(SystemExit):
        bse.main(argv)                            # eval + manifest already present
