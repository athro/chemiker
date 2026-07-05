"""Tests for multi-file (ZINC .txt) consolidation + aligned metadata sidecar.

Covers the Gate-1 blueprint test list:
  * multi-file consolidation counts (total == sum per-file valid rows)
  * consolidated .smi is exactly ``SMILES\\tzinc_id``
  * N(offsets) == N(fp) == N(meta) == lines(.smi)
  * trailing-empty ``features`` preserved (a naive .strip() would drop it)
  * header is never emitted as a molecule / meta row
  * an injected invalid SMILES drops from ALL sidecars, keeping a known
    mwt / inchikey aligned
  * header-name keying survives column reordering across files
  * CRLF stripped
  * backward-compat: single-file .smi build byte-identical offsets
"""

import numpy as np
import pytest

from chemiker.data.smiles_index import SmilesIndex
from chemiker.data.meta_columns import MetaColumns
from chemiker.representations.packed_fp import PackedFingerprints

HEADER = 'smiles\tzinc_id\tinchikey\tmwt\tlogp\treactive\tpurchasable\ttranche_name\tfeatures'
META_COLS = ['inchikey', 'mwt', 'logp', 'reactive', 'purchasable', 'tranche_name', 'features']


def _row(smi, zid, inchikey, mwt, logp, reactive, purch, tranche, features):
    return '\t'.join([smi, zid, inchikey, mwt, logp, reactive, purch, tranche, features])


# Two ZINC-like tranche files, CRLF line endings, header present.
FILE_A_ROWS = [
    _row('CCO', '1001', 'LFQSCWFLJHTTHZ-UHFFFAOYSA-N', '46.070', '-0.001', '0', '50', 'AAAA', 'in-vitro'),
    # trailing empty features (the naked .strip() bug case):
    _row('CO[C@H]1OC[C@@H](O)[C@H](O)[C@H]1O', '1002', 'ZBDGHWFPLXXWRD-MOJAZDJTSA-N',
         '164.157', '-1.928', '0', '50', 'AAAA', ''),
    _row('c1ccccc1', '1003', 'UHOVQNZJYSORNB-UHFFFAOYSA-N', '78.110', '1.690', '0', '50', 'AAAA', 'in-vitro'),
]

FILE_B_ROWS = [
    _row('OCCO', '2001', 'LYCAIKOWRPUZTN-UHFFFAOYSA-N', '62.070', '-1.360', '0', '50', 'AABA', 'reactive'),
    _row('CCN(CC)CC', '2002', 'ZMANZCXQSJIPKH-UHFFFAOYSA-N', '101.190', '1.320', '0', '50', 'AABA', 'in-vitro'),
]


def _write_crlf(path, header, rows):
    with open(path, 'wb') as f:
        f.write((header + '\r\n').encode())
        for r in rows:
            f.write((r + '\r\n').encode())


@pytest.fixture
def two_files(tmp_path):
    a = tmp_path / 'AAAA.txt'
    b = tmp_path / 'AABA.txt'
    _write_crlf(a, HEADER, FILE_A_ROWS)
    _write_crlf(b, HEADER, FILE_B_ROWS)
    return tmp_path, a, b


# --------------------------------------------------------------------------
def test_consolidate_counts_and_smi_format(two_files):
    tmp_path, a, b = two_files
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, glob='**/*.txt', has_header=True,
                                  meta_cols=META_COLS, fingerprints=True)
    # total == sum of per-file valid rows
    assert len(idx) == len(FILE_A_ROWS) + len(FILE_B_ROWS)
    lines = out.read_text().splitlines()
    assert len(lines) == len(idx)
    # each line is exactly SMILES\tzinc_id (2 tab-separated fields)
    for ln in lines:
        parts = ln.split('\t')
        assert len(parts) == 2
    # sorted-file order: file A (AAAA) rows come before file B (AABA) rows
    ids = [ln.split('\t')[1] for ln in lines]
    assert ids == ['1001', '1002', '1003', '2001', '2002']


def test_alignment_n_equality(two_files):
    tmp_path, a, b = two_files
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, has_header=True,
                                  meta_cols=META_COLS, fingerprints=True)
    n = len(idx)
    fps = PackedFingerprints.load(out)
    meta = MetaColumns.load(out)
    lines = out.read_text().splitlines()
    assert n == len(fps) == len(meta) == len(lines)
    assert idx.offsets.shape[0] == n


def test_trailing_empty_features_preserved(two_files):
    tmp_path, a, b = two_files
    out = tmp_path / 'all.smi'
    SmilesIndex.build_multi(tmp_path, out, has_header=True, meta_cols=META_COLS)
    meta = MetaColumns.load(out)
    # row index 1 (zinc_id 1002) had an EMPTY features column; a naive .strip()
    # on the raw line would have shifted columns and dropped it.
    assert meta.value(1, 'features') == ''
    # and its inchikey/mwt are still correctly aligned:
    assert meta.value(1, 'inchikey') == 'ZBDGHWFPLXXWRD-MOJAZDJTSA-N'
    assert abs(meta.value(1, 'mwt') - 164.157) < 1e-3
    # a non-empty features row is intact too
    assert meta.value(0, 'features') == 'in-vitro'


def test_header_never_a_row(two_files):
    tmp_path, a, b = two_files
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, has_header=True, meta_cols=META_COLS)
    lines = out.read_text().splitlines()
    for ln in lines:
        assert not ln.startswith('smiles\t')     # literal header never emitted
    meta = MetaColumns.load(out)
    # 'inchikey' (a header token) is never a stored inchikey value
    inchikeys = [meta.value(i, 'inchikey') for i in range(len(meta))]
    assert 'inchikey' not in inchikeys


def test_injected_invalid_drops_from_all_sidecars(tmp_path):
    # File with one invalid SMILES sandwiched between valid known rows.
    rows = [
        _row('CCO', '3001', 'AAAAAAAAAAAAAA-AAAAAAAAAA-A', '46.070', '-0.001', '0', '50', 'AAAA', 'x'),
        _row('this_is_not_a_smiles((', '3002', 'BADBADBADBADBA-BADBADBADB-B',
             '999.999', '9.999', '1', '0', 'AAAA', 'y'),
        _row('c1ccccc1', '3003', 'UHOVQNZJYSORNB-UHFFFAOYSA-N', '78.110', '1.690', '0', '50', 'AAAA', 'z'),
    ]
    f = tmp_path / 'AAAA.txt'
    _write_crlf(f, HEADER, rows)
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, has_header=True,
                                  meta_cols=META_COLS, fingerprints=True)
    assert len(idx) == 2                        # invalid dropped
    lines = out.read_text().splitlines()
    assert [ln.split('\t')[1] for ln in lines] == ['3001', '3003']
    fps = PackedFingerprints.load(out)
    meta = MetaColumns.load(out)
    assert len(fps) == len(meta) == 2
    # the surviving known rows keep their mwt / inchikey aligned (no shift)
    assert meta.value(0, 'inchikey') == 'AAAAAAAAAAAAAA-AAAAAAAAAA-A'
    assert abs(meta.value(1, 'mwt') - 78.110) < 1e-3
    assert meta.value(1, 'inchikey') == 'UHOVQNZJYSORNB-UHFFFAOYSA-N'


def test_header_name_keying_survives_reordered_columns(tmp_path):
    # File A: canonical order. File B: columns REORDERED. Keying by header name
    # must still extract the right smiles/id/meta from each.
    a = tmp_path / 'AAAA.txt'
    _write_crlf(a, HEADER, [
        _row('CCO', '4001', 'AAAAAAAAAAAAAA-AAAAAAAAAA-A', '46.070', '-0.001', '0', '50', 'AAAA', 'p'),
    ])
    reordered_header = 'zinc_id\tsmiles\tmwt\tinchikey\tlogp\ttranche_name\treactive\tpurchasable\tfeatures'
    b = tmp_path / 'AABA.txt'
    with open(b, 'wb') as f:
        f.write((reordered_header + '\r\n').encode())
        # zinc_id, smiles, mwt, inchikey, logp, tranche, reactive, purchasable, features
        f.write(('4002\tOCCO\t62.070\tBBBBBBBBBBBBBB-BBBBBBBBBB-B\t-1.360\tAABA\t0\t50\treactive\r\n').encode())
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, has_header=True, meta_cols=META_COLS)
    lines = out.read_text().splitlines()
    assert lines[0] == 'CCO\t4001'
    assert lines[1] == 'OCCO\t4002'             # smiles/id pulled by NAME despite reorder
    meta = MetaColumns.load(out)
    assert meta.value(1, 'inchikey') == 'BBBBBBBBBBBBBB-BBBBBBBBBB-B'
    assert abs(meta.value(1, 'mwt') - 62.070) < 1e-3
    assert meta.value(1, 'tranche_name') == 'AABA'
    assert meta.value(1, 'features') == 'reactive'


def test_crlf_stripped(two_files):
    tmp_path, a, b = two_files
    out = tmp_path / 'all.smi'
    SmilesIndex.build_multi(tmp_path, out, has_header=True, meta_cols=META_COLS)
    raw = out.read_bytes()
    assert b'\r' not in raw                      # no CR leaked into the consolidated corpus
    meta = MetaColumns.load(out)
    # no trailing CR sneaked into the last meta column
    for i in range(len(meta)):
        assert not meta.value(i, 'features').endswith('\r')


def test_metadata_types(two_files):
    tmp_path, a, b = two_files
    out = tmp_path / 'all.smi'
    SmilesIndex.build_multi(tmp_path, out, has_header=True, meta_cols=META_COLS)
    meta = MetaColumns.load(out)
    assert meta.column('mwt').dtype == np.float32
    assert meta.column('logp').dtype == np.float32
    assert meta.column('reactive').dtype == np.int32
    assert meta.column('purchasable').dtype == np.int32
    # inchikey stored as fixed-width bytes (S-dtype), memmap-able, not object
    assert meta.column('inchikey').dtype.kind == 'S'
    assert meta.column('features').dtype.kind == 'S'
    # tranche_name is low-cardinality -> int32 codes + categories
    assert meta.column('tranche_name').dtype == np.int32
    tranche_spec = meta.schema.col('tranche_name')
    assert set(tranche_spec.categories) == {'AAAA', 'AABA'}


def test_index_load_and_sample_roundtrip(two_files):
    tmp_path, a, b = two_files
    out = tmp_path / 'all.smi'
    SmilesIndex.build_multi(tmp_path, out, has_header=True,
                            meta_cols=META_COLS, fingerprints=True)
    idx = SmilesIndex.load(out)
    assert len(idx) == 5
    assert idx.meta.meta_cols == META_COLS
    assert idx.meta.n_files == 2
    assert idx.meta.source_files and len(idx.meta.source_files) == 2
    # sample uses the consolidated TAB delimiter to parse SMILES/id
    got = idx.sample(5, seed=0)
    assert len(got) == 5
    for s, i in got:
        assert s and i


def test_gzip_source(tmp_path):
    import gzip
    f = tmp_path / 'AAAA.txt.gz'
    with gzip.open(f, 'wt', newline='') as fh:
        fh.write(HEADER + '\r\n')
        for r in FILE_A_ROWS:
            fh.write(r + '\r\n')
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, glob='**/*.txt.gz',
                                  has_header=True, meta_cols=META_COLS)
    assert len(idx) == len(FILE_A_ROWS)
    meta = MetaColumns.load(out)
    assert meta.value(0, 'inchikey') == 'LFQSCWFLJHTTHZ-UHFFFAOYSA-N'


def _consolidate_and_snapshot(src_dir, glob):
    """Build a consolidated corpus from src_dir and return (smi_lines, meta_rows)
    so two runs can be compared for byte-for-byte identical results."""
    out = src_dir / 'all.smi'
    idx = SmilesIndex.build_multi(src_dir, out, glob=glob, has_header=True,
                                  meta_cols=META_COLS, fingerprints=True)
    lines = out.read_text().splitlines()
    meta = MetaColumns.load(out)
    fps = PackedFingerprints.load(out)
    rows = [tuple(meta.value(i, c) for c in META_COLS) for i in range(len(meta))]
    return len(idx), lines, rows, np.asarray(fps.packed)


def test_gz_read_identical_to_plain(tmp_path):
    """Reading a .txt.gz sample yields the SAME consolidated result (rows, meta,
    alignment, fingerprints) as the equivalent plain .txt."""
    # plain .txt (tab + header + CRLF) in one dir
    plain_dir = tmp_path / 'plain'
    plain_dir.mkdir()
    _write_crlf(plain_dir / 'AAAA.txt', HEADER, FILE_A_ROWS)
    # gzip an EXACT copy of the same bytes in another dir
    import gzip
    gz_dir = tmp_path / 'gz'
    gz_dir.mkdir()
    raw = (HEADER + '\r\n').encode() + b''.join((r + '\r\n').encode() for r in FILE_A_ROWS)
    with gzip.open(gz_dir / 'AAAA.txt.gz', 'wb') as fh:
        fh.write(raw)

    n_p, lines_p, rows_p, fp_p = _consolidate_and_snapshot(plain_dir, '**/*.txt')
    n_g, lines_g, rows_g, fp_g = _consolidate_and_snapshot(gz_dir, '**/*.txt.gz')

    assert n_p == n_g == len(FILE_A_ROWS)
    assert lines_p == lines_g                     # identical SMILES\tid rows
    assert rows_p == rows_g                       # identical metadata + alignment
    assert np.array_equal(fp_p, fp_g)             # identical fingerprints


def test_glob_matches_both_txt_and_gz_and_dedups(tmp_path, caplog):
    """--glob '**/*.txt' picks up BOTH .txt and .txt.gz; when both exist for the
    SAME base, the plain .txt is kept and a warning is emitted."""
    import gzip
    from chemiker.data.multifile import resolve_sources

    # Distinct bases: one plain, one gz-only -> both should be picked up.
    _write_crlf(tmp_path / 'AAAA.txt', HEADER, FILE_A_ROWS)
    with gzip.open(tmp_path / 'AABA.txt.gz', 'wt', newline='') as fh:
        fh.write(HEADER + '\r\n')
        for r in FILE_B_ROWS:
            fh.write(r + '\r\n')
    # A duplicate base: BOTH DUP.txt and DUP.txt.gz exist -> keep plain, warn.
    _write_crlf(tmp_path / 'DUP.txt', HEADER, FILE_A_ROWS)
    with gzip.open(tmp_path / 'DUP.txt.gz', 'wt', newline='') as fh:
        fh.write(HEADER + '\r\n')
        for r in FILE_A_ROWS:
            fh.write(r + '\r\n')

    paths = resolve_sources(tmp_path, glob='**/*.txt')
    names = sorted(p.name for p in paths)
    # AAAA.txt (plain), AABA.txt.gz (gz-only), DUP.txt (plain wins over DUP.txt.gz)
    assert names == ['AAAA.txt', 'AABA.txt.gz', 'DUP.txt']
    assert not any(p.name == 'DUP.txt.gz' for p in paths)

    # and it consolidates end-to-end across the mixed .txt/.txt.gz set
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, glob='**/*.txt',
                                  has_header=True, meta_cols=META_COLS)
    # AAAA(3) + AABA(2) + DUP(3) = 8 rows (DUP.txt.gz ignored, not double counted)
    assert len(idx) == len(FILE_A_ROWS) + len(FILE_B_ROWS) + len(FILE_A_ROWS)


def test_gzip_after_gzips_sources_nonblocking(tmp_path):
    """--gzip-after: after the run each source .txt is now .txt.gz (original gone),
    the run's outputs are unaffected, and it did not block (spawn + final reap).
    Only files inside tmp_path are touched."""
    src = tmp_path / 'tree'
    src.mkdir()
    a = src / 'AAAA.txt'
    b = src / 'AABA.txt'
    _write_crlf(a, HEADER, FILE_A_ROWS)
    _write_crlf(b, HEADER, FILE_B_ROWS)
    out = tmp_path / 'all.smi'

    idx = SmilesIndex.build_multi(src, out, glob='**/*.txt', has_header=True,
                                  meta_cols=META_COLS, fingerprints=True,
                                  gzip_after=True)
    # outputs unaffected
    assert len(idx) == len(FILE_A_ROWS) + len(FILE_B_ROWS)
    assert len(out.read_text().splitlines()) == len(idx)

    # sources were replaced in place: X.txt -> X.txt.gz, original removed
    assert not a.exists() and not b.exists()
    assert (src / 'AAAA.txt.gz').exists()
    assert (src / 'AABA.txt.gz').exists()
    # and the gzips are valid + hold the original content
    import gzip
    with gzip.open(src / 'AAAA.txt.gz', 'rt', newline='') as fh:
        body = fh.read()
    assert body.startswith(HEADER)
    assert '1001' in body


def test_gzip_after_skips_already_gz(tmp_path):
    """A source that is already .gz is not re-gzipped (no X.txt.gz.gz)."""
    import gzip
    src = tmp_path / 'tree'
    src.mkdir()
    gzf = src / 'AAAA.txt.gz'
    with gzip.open(gzf, 'wt', newline='') as fh:
        fh.write(HEADER + '\r\n')
        for r in FILE_A_ROWS:
            fh.write(r + '\r\n')
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(src, out, glob='**/*.txt.gz', has_header=True,
                                  meta_cols=META_COLS, gzip_after=True)
    assert len(idx) == len(FILE_A_ROWS)
    assert gzf.exists()                           # untouched
    assert not (src / 'AAAA.txt.gz.gz').exists()  # not double-gzipped


# ------------------------------------------------ backward-compat
BC_CONTENT = """\
CCO 1
CC(=O)Oc1ccccc1C(=O)O 2
c1ccccc1 3
CCN(CC)CC 4
"""


def test_backward_compat_single_smi_byte_identical(tmp_path):
    """A plain whitespace 2-col .smi built via the single-file path must produce
    identical offsets whether or not the multi-file code is imported."""
    p = tmp_path / 'corpus.smi'
    p.write_text(BC_CONTENT)
    idx = SmilesIndex.build(p)                   # existing fast offset-only path
    # offsets are the byte position of each line start
    expected = []
    pos = 0
    for line in BC_CONTENT.splitlines(keepends=True):
        expected.append(pos)
        pos += len(line.encode())
    assert list(idx.offsets) == expected
    assert len(idx) == 4


def test_backward_compat_no_meta_multi_smi(tmp_path):
    """Multi-file over whitespace .smi (no header, no meta) still consolidates."""
    (tmp_path / 'a.smi').write_text('CCO 1\nc1ccccc1 2\n')
    (tmp_path / 'b.smi').write_text('OCCO 3\nCCN(CC)CC 4\n')
    out = tmp_path / 'all.smi'
    idx = SmilesIndex.build_multi(tmp_path, out, glob='**/*.smi',
                                  smiles_col=0, id_col=1, has_header=False)
    assert len(idx) == 4
    lines = out.read_text().splitlines()
    assert lines[0] == 'CCO\t1'
    # no metadata schema written when meta_cols is empty
    from chemiker.data.meta_columns import has_meta
    assert not has_meta(out)
