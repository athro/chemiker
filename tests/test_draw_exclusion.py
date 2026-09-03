"""Draw-time InChIKey target-exclusion (human 2026-09-03): a drawn molecule whose
InChIKey is in the target set is dropped at draw time and counted in
attrition['target_excluded']; the computed key is reused for the novelty record.

Fixtures use >=5-heavy-atom neutral single-fragment molecules (the standardiser drops
fragments smaller than min_fragment_size=5)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from rdkit import Chem
import train_pubchem_streaming as T
from chemiker.provenance import SeenSet

BENZENE = 'c1ccccc1'          # target
TOLUENE = 'Cc1ccccc1'        # keep
HEXANOL = 'CCCCCCO'          # keep


def _ik(smi):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))


def _run(pairs, std_kwargs=None):
    T._init_proc(False, std_kwargs or {'canonicalize_tautomer': False}, 190)
    return T._proc_pairs(pairs)


def test_target_inchikey_dropped_at_draw(monkeypatch):
    monkeypatch.setattr(T, '_COMPUTE_IK', True)
    monkeypatch.setattr(T, '_EXCLUDE_IK', frozenset({_ik(BENZENE)}))
    mols, attr = _run([(BENZENE, '1'), (TOLUENE, '2'), (BENZENE, '3'), (HEXANOL, '4')])
    assert attr['target_excluded'] == 2                 # both benzene draws dropped
    kept_ik = {m.inchikey for m in mols}
    assert _ik(BENZENE) not in kept_ik                  # target never kept
    assert _ik(TOLUENE) in kept_ik and _ik(HEXANOL) in kept_ik
    assert all(m.inchikey for m in mols)                # key attached for novelty record


def test_no_exclusion_when_set_empty(monkeypatch):
    monkeypatch.setattr(T, '_COMPUTE_IK', True)         # record-sampled on, no exclusion
    monkeypatch.setattr(T, '_EXCLUDE_IK', None)
    mols, attr = _run([(BENZENE, '1'), (TOLUENE, '2')])
    assert attr['target_excluded'] == 0
    assert len(mols) == 2 and all(m.inchikey for m in mols)


def test_compute_ik_off_leaves_no_keys(monkeypatch):
    monkeypatch.setattr(T, '_COMPUTE_IK', False)
    monkeypatch.setattr(T, '_EXCLUDE_IK', None)
    mols, attr = _run([(BENZENE, '1')])
    assert attr['target_excluded'] == 0
    assert len(mols) == 1 and mols[0].inchikey is None  # not computed when off (no cost)


def test_seenset_add_keys_matches_add_many():
    a = SeenSet(backend='exact', key='inchikey')
    a.add_many([BENZENE, TOLUENE])
    b = SeenSet(backend='exact', key='inchikey')
    b.add_keys([_ik(BENZENE), _ik(TOLUENE)])
    assert BENZENE in a and BENZENE in b                # __contains__ keys by SMILES
    assert a._exact == b._exact                          # identical key sets
