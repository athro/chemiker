"""Tests for Phase-2 ②a: the corpus SeenSet builder script."""

import gzip
import importlib.util
import sys
from pathlib import Path

import pytest
from rdkit import Chem

from chemiker.provenance import SeenSet


_SCRIPT = Path(__file__).resolve().parent.parent / 'scripts' / 'build_corpus_seen_set.py'
_spec = importlib.util.spec_from_file_location('build_corpus_seen_set', _SCRIPT)
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)


# Valid SMILES that survive the project standardiser (>= 5 heavy atoms / single frag).
IN_CORPUS = [
    'CC(=O)Oc1ccccc1C(=O)O',           # aspirin
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',    # caffeine
    'c1ccccc1',                        # benzene
    'Oc1ccccc1',                       # phenol
]
NOT_IN_CORPUS = ['c1ccc2ccccc2c1', 'CC(=O)Nc1ccc(O)cc1']  # naphthalene, paracetamol


def _write_corpus(tmp_path):
    smi = tmp_path / 'tiny.smi'
    with open(smi, 'w') as f:
        for i, m in enumerate(IN_CORPUS):
            f.write(f'{m}\t{i}\n')
    return smi


def _run(argv):
    old = sys.argv
    sys.argv = ['build_corpus_seen_set.py'] + argv
    try:
        builder.main()
    finally:
        sys.argv = old


def test_iter_smiles_reads_column(tmp_path):
    smi = _write_corpus(tmp_path)
    got = list(builder._iter_smiles(str(smi), 0, None, None))
    assert got == IN_CORPUS


def test_builder_membership_matches_input_exact(tmp_path):
    smi = _write_corpus(tmp_path)
    out = tmp_path / 'tiny.seen.pkl'
    _run(['--file', str(smi), '--out', str(out), '--backend', 'exact'])
    assert out.exists()

    seen = SeenSet.load(out)
    assert seen.key == 'inchikey'
    for m in IN_CORPUS:
        assert m in seen          # every input is present
    for m in NOT_IN_CORPUS:
        assert m not in seen      # exact backend: no false positives
    assert len(seen) == len(IN_CORPUS)


def test_builder_bloom_no_false_negatives(tmp_path):
    smi = _write_corpus(tmp_path)
    out = tmp_path / 'tiny_bloom.seen.pkl'
    _run(['--file', str(smi), '--out', str(out), '--backend', 'bloom',
          '--expected-n', '1000'])
    seen = SeenSet.load(out)
    assert seen.backend == 'bloom'
    for m in IN_CORPUS:
        assert m in seen          # bloom: no false negatives


def test_builder_limit(tmp_path):
    smi = _write_corpus(tmp_path)
    out = tmp_path / 'lim.seen.pkl'
    _run(['--file', str(smi), '--out', str(out), '--backend', 'exact', '--limit', '2'])
    seen = SeenSet.load(out)
    assert len(seen) == 2
    assert IN_CORPUS[0] in seen and IN_CORPUS[1] in seen
    assert IN_CORPUS[3] not in seen


# --- SDF.gz + directory / multi-file support -------------------------------

def _write_sdf_gz(path, smiles_list):
    """Write a gzip-compressed SDF with the given SMILES (2D-embedded mols)."""
    with gzip.open(path, 'wt') as fh:
        writer = Chem.SDWriter(fh)
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None, smi
            writer.write(mol)
        writer.close()
    return path


def test_builder_sdf_gz_membership(tmp_path):
    sdf = tmp_path / 'tiny.sdf.gz'
    mols = IN_CORPUS[:3]
    _write_sdf_gz(sdf, mols)
    out = tmp_path / 'sdf.seen.pkl'
    _run(['--file', str(sdf), '--out', str(out), '--backend', 'exact'])

    seen = SeenSet.load(out)
    for m in mols:
        assert m in seen                  # every mol in the .sdf.gz is present
    assert NOT_IN_CORPUS[0] not in seen   # an unrelated mol is absent
    assert len(seen) == len(mols)


def test_builder_directory_is_union(tmp_path):
    corpus_dir = tmp_path / 'corpus'
    corpus_dir.mkdir()
    _write_sdf_gz(corpus_dir / 'a.sdf.gz', IN_CORPUS[:2])
    _write_sdf_gz(corpus_dir / 'b.sdf.gz', IN_CORPUS[2:])
    out = tmp_path / 'dir.seen.pkl'
    _run(['--file', str(corpus_dir), '--glob', '*.sdf.gz',
          '--out', str(out), '--backend', 'exact'])

    seen = SeenSet.load(out)
    for m in IN_CORPUS:                    # union of both shard files
        assert m in seen
    assert len(seen) == len(IN_CORPUS)
    assert NOT_IN_CORPUS[0] not in seen


def test_builder_empty_input_errors(tmp_path):
    empty = tmp_path / 'empty'
    empty.mkdir()
    out = tmp_path / 'never.seen.pkl'
    with pytest.raises(SystemExit):
        _run(['--file', str(empty), '--glob', '*.sdf.gz', '--out', str(out)])
    assert not out.exists()
