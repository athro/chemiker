"""Blocker-B regression: the held-out report must never hard-abort on a single malformed molecule,
and a crashed report must self-mark INCOMPLETE + quarantine its partial artifacts.

Root cause (verified, RDKit 2026.03.3): a model-generated molecule tripped a catchable RDKit
RuntimeError ("bad bond stereo", Canon.cpp:362) DURING report canonicalization for seed-2 y10/y11,
after the model was PUBLISHED, and the process died leaving no INCOMPLETE marker.
"""
import json
import sys
from pathlib import Path

import pytest
from rdkit import Chem

import scripts.case_b_heldout_eval as cbe
import chemiker.rl.scaffold_gaming as sg


# ---- (1) a raising canonicalization is caught per-molecule, run continues ----------------------
def test_safe_canon_catches_rdkit_invariant(monkeypatch):
    def boom(mol, *a, **k):
        raise RuntimeError('bad bond stereo (Canon.cpp:362)')
    monkeypatch.setattr(cbe.Chem, 'MolToSmiles', boom)
    assert cbe._safe_canon('CCO') is None          # caught, not raised
    assert cbe._safe_mol('CCO') is not None         # parsing still works


def test_fp_ik_catches_invariant(monkeypatch):
    def boom(mol, *a, **k):
        raise RuntimeError('bad bond stereo')
    monkeypatch.setattr(cbe.Chem, 'MolToInchiKey', boom)
    assert cbe._fp_ik('c1ccccc1') == (None, None, None)


def test_safe_canon_handles_unparseable_and_empty():
    assert cbe._safe_canon('') is None
    assert cbe._safe_canon('not a molecule') is None
    assert cbe._safe_canon('c1ccccc1') == 'c1ccccc1'


def test_analyze_skips_one_raising_molecule_and_completes(monkeypatch):
    from chemiker.rag.scaffolds import BricsScaffoldSet
    bss = BricsScaffoldSet.from_scaffolds(['[16*]c1ccccc1', '[3*]OC'], mode='overlap', min_frag_atoms=4)
    orig = sg.Chem.MolToSmiles

    def selective(mol, *a, **k):
        if mol is not None and mol.GetNumAtoms() == 6:        # trip on the benzene ring only
            raise RuntimeError('bad bond stereo (Canon.cpp:362)')
        return orig(mol, *a, **k)
    monkeypatch.setattr(sg.Chem, 'MolToSmiles', selective)
    r = sg.analyze(bss, ['CCO', 'c1ccccc1', 'CC(=O)Nc1ccccc1CCO'])   # benzene tripped, others survive
    assert r['n_valid'] >= 1                                  # completed, did not abort
    assert 'mean_score' in r and 'gaming_fail' in r


def test_real_rdkit_bad_bond_stereo_is_catchable():
    # sanity: the real invariant surfaces as a catchable Python exception (not a hard abort),
    # so try/except is the correct fix. Build a double bond with stereo but no stereo atoms.
    rw = Chem.RWMol(Chem.MolFromSmiles('CC=CC'))
    raised = False
    try:
        for b in rw.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                b.SetStereo(Chem.BondStereo.STEREOCIS)
        Chem.MolToSmiles(rw.GetMol())
    except Exception:
        raised = True
    assert raised


# ---- (2) a crashed report writes INCOMPLETE + quarantines partial artifacts ---------------------
def test_mark_incomplete_writes_marker_and_quarantines(tmp_path):
    stem = 'rl_x.pt.heldout_eval'
    (tmp_path / f'{stem}.final_sample.smi').write_text('CCO\n')
    (tmp_path / f'{stem}.base_sample.smi').write_text('CCN\n')
    out = tmp_path / f'{stem}.json'
    m = cbe.mark_incomplete(out, tmp_path, RuntimeError('bad bond stereo'))
    marker = json.loads((tmp_path / f'{stem}.json.INCOMPLETE.json').read_text())
    assert marker['status'] == 'REPORT_INCOMPLETE'
    assert 'bad bond stereo' in marker['error']
    # partial samples were MOVED into quarantine (not left where a complete report would put them).
    assert not (tmp_path / f'{stem}.final_sample.smi').exists()
    qdir = tmp_path / f'quarantine_{stem}'
    assert (qdir / f'{stem}.final_sample.smi').exists()
    assert (qdir / f'{stem}.base_sample.smi').exists()
    assert m['quarantine_dir'] == str(qdir)


def test_main_crash_marks_incomplete_and_exits_70(tmp_path, monkeypatch):
    out = tmp_path / 'rep.heldout_eval.json'
    (tmp_path / 'rep.heldout_eval.final_sample.smi').write_text('CCO\n')

    def boom(*a, **k):
        raise RuntimeError('bad bond stereo (Canon.cpp:362)')
    monkeypatch.setattr(cbe, 'evaluate_models', boom)
    monkeypatch.setattr(sys, 'argv', [
        'case_b_heldout_eval.py', '--final', 'F.pt', '--final-vocab', 'F.json',
        '--base', 'B.pt', '--base-vocab', 'B.json', '--heldout', 'H.smi',
        '--out', str(out), '--samples-dir', str(tmp_path)])
    with pytest.raises(SystemExit) as ei:
        cbe.main()
    assert ei.value.code == 70
    assert (tmp_path / 'rep.heldout_eval.json.INCOMPLETE.json').exists()
