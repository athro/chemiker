"""
SMILES tokenizer — bracket-atom hardening (task_tokenizer_bracket_hardening).

The tokenizer uses vocab-gated greedy 2-char matching. With the trained 128-token
vocab loaded it segments bracket metals correctly (``[Na+]`` -> ``[ Na + ]``), but a
bare ``SMILESTokenizer()`` (52-token default, no metals) used to mis-segment them
(``[ N a + ]``). The fix recognises an uppercase-led bracket element symbol
independently of vocab membership, gated by a built-in table that is a SUBSET of the
trained vocab so the frozen corpus tokenizes byte-identically.

This file encodes Pi's asked-for guards:
  * persisted vocab: ``[Na+]``/``[Zn]``/``[Cu]`` are a single element token, non-UNK;
  * byte-identical corpus property (embedded old tokenizer vs new), always-on inline
    plus a stronger real-corpus/real-vocab check when the data files are present;
  * subset-vocab bracket correctness (the repair) and the regression guards;
  * the subset invariant that makes byte-identical provable.
"""

import json
from pathlib import Path

import pytest

from chemiker.tokenizers.smiles import SMILESTokenizer, _BRACKET_ELEMENTS_2CHAR
from chemiker.tokenizers.base import Vocabulary

VOCAB_PATH = Path('/data/chemiker/data/pubchem_stage1/pubchem_ar_stage1.vocab.json')
CORPUS_PATH = Path('/data/chemiker/data/pubchem/pubchem_2026-05-18.smi')
UV_HIGH = Path('data/RAG/uv/uv_high.smi')
UV_LOW = Path('data/RAG/uv/uv_low.smi')
APISTOX = Path('data/RAG/apistox/apistox.csv')


def _old_tokenize(smiles, vocabulary):
    """Verbatim copy of the pre-hardening greedy tokenizer (the byte-identical oracle)."""
    tokens, i = [], 0
    while i < len(smiles):
        if i < len(smiles) - 1:
            two = smiles[i:i + 2]
            if two in vocabulary:
                tokens.append(two)
                i += 2
                continue
        tokens.append(smiles[i])
        i += 1
    return tokens


# --------------------------------------------------------------------------- #
# 1. Repair under the DEFAULT (subset) vocab — the named metals segment as units
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('smiles,expected', [
    ('[Na+]', ['[', 'Na', '+', ']']),
    ('[Zn]', ['[', 'Zn', ']']),
    ('[Cu]', ['[', 'Cu', ']']),
    ('[Fe+2]', ['[', 'Fe', '+', '2', ']']),
    ('[Hg]', ['[', 'Hg', ']']),
    ('[Cl-]', ['[', 'Cl', '-', ']']),
    ('[Si]', ['[', 'Si', ']']),
])
def test_subset_vocab_bracket_metals_segment_as_units(smiles, expected):
    # DEFAULT 52-token vocab has none of these metals, yet they now segment correctly.
    assert SMILESTokenizer().tokenize(smiles) == expected


# --------------------------------------------------------------------------- #
# 2. Regression guards — isotope / chirality / H-count / charge stay byte-identical
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('smiles,expected', [
    ('[13C]', ['[', '1', '3', 'C', ']']),
    ('[C@@H]', ['[', 'C', '@@', 'H', ']']),
    ('[C@H]', ['[', 'C', '@', 'H', ']']),
    ('[nH]', ['[', 'n', 'H', ']']),
    ('[N+]', ['[', 'N', '+', ']']),
    ('[O-]', ['[', 'O', '-', ']']),
    ('[2H]', ['[', '2', 'H', ']']),
    ('[NH4+]', ['[', 'N', 'H', '4', '+', ']']),
])
def test_bracket_non_element_segmentation_unchanged(smiles, expected):
    assert SMILESTokenizer().tokenize(smiles) == expected


def test_outside_bracket_behaviour_untouched():
    # No brackets involved -> identical to the greedy oracle under the default vocab.
    tok = SMILESTokenizer()
    for s in ('CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'ClCCBr', 'C1CCCCC1',
              'O=C(O)C(=O)O', 'CN1CCC[C@H]1c1cccnc1'):
        assert tok.tokenize(s) == _old_tokenize(s, tok.vocabulary)


# --------------------------------------------------------------------------- #
# 3. Byte-identical property, always-on inline (no external data needed)
# --------------------------------------------------------------------------- #
def test_byte_identical_inline_against_old_tokenizer():
    """Under a vocab that contains an element, new == old; under a subset vocab the
    ONLY change is joining an element the subset lacks (the intended repair)."""
    tok = SMILESTokenizer()
    vocab = tok.vocabulary
    # Molecules whose bracket elements are all OUTSIDE the built-in table AND the
    # default vocab -> new must equal old (these must NOT be hardened).
    exotic = ['[Kr]', '[Xe]', '[Ne]', '[He]', '[Rn]', '[Np]', '[Pu]', '[Am]', 'O[Xe]O']
    for s in exotic:
        assert tok.tokenize(s) == _old_tokenize(s, vocab), s
    # Molecules with no bracket at all -> always identical.
    for s in ['CCO', 'c1ccc(Cl)cc1', 'OCC(=O)[O-]', 'C/C=C/C']:
        assert tok.tokenize(s) == _old_tokenize(s, vocab), s


# --------------------------------------------------------------------------- #
# 4. Subset invariant — this is what makes the corpus byte-identical provable
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not VOCAB_PATH.exists(), reason='trained vocab not present')
def test_builtin_table_is_subset_of_trained_vocab():
    trained = set(json.load(open(VOCAB_PATH)))
    missing = _BRACKET_ELEMENTS_2CHAR - trained
    assert not missing, (
        f'built-in bracket-element table has symbols absent from the trained vocab '
        f'{sorted(missing)} — this would break byte-identical tokenization of the frozen '
        f'corpus. Remove them or retrain.')


# --------------------------------------------------------------------------- #
# 5. Persisted vocab — bracket metals are a single element token AND non-UNK
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not VOCAB_PATH.exists(), reason='trained vocab not present')
def test_persisted_vocab_bracket_metals_non_unk_and_unit():
    tok = SMILESTokenizer()
    tok.vocabulary = Vocabulary.load(VOCAB_PATH)
    unk = tok.vocabulary.unk_id
    cases = {'[Na+]': 'Na', '[Zn]': 'Zn', '[Cu]': 'Cu'}
    for smiles, elem in cases.items():
        toks = tok.tokenize(smiles)
        assert elem in toks, f'{smiles} did not segment {elem} as a unit: {toks}'
        assert tok.vocabulary.encode_token(elem) != unk, f'{elem} is UNK in the trained vocab'


# --------------------------------------------------------------------------- #
# 6. Byte-identical over the REAL corpus + uv + apistox under the frozen vocab
# --------------------------------------------------------------------------- #
def _iter_corpus(limit):
    with open(CORPUS_PATH) as f:
        for k, line in enumerate(f):
            if k >= limit:
                break
            s = line.split('\t', 1)[0].strip()
            if s:
                yield s


def _iter_smi(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield line.split()[0]


def _iter_apistox():
    import csv
    with open(APISTOX) as f:
        for row in csv.DictReader(f):
            s = row['SMILES'].strip()
            if s:
                yield s


@pytest.mark.skipif(not (VOCAB_PATH.exists() and CORPUS_PATH.exists()),
                    reason='trained vocab / corpus not present')
def test_byte_identical_on_trained_corpus_sample():
    tok = SMILESTokenizer()
    tok.vocabulary = Vocabulary.load(VOCAB_PATH)
    vocab = tok.vocabulary
    diffs = 0
    for s in _iter_corpus(120_000):          # >= 100k rows of the training corpus
        if tok.tokenize(s) != _old_tokenize(s, vocab):
            diffs += 1
    assert diffs == 0, f'{diffs} corpus molecules changed tokenization under the frozen vocab'


@pytest.mark.skipif(not (VOCAB_PATH.exists() and UV_HIGH.exists()
                         and UV_LOW.exists() and APISTOX.exists()),
                    reason='trained vocab / uv / apistox not present')
def test_byte_identical_on_uv_and_apistox():
    tok = SMILESTokenizer()
    tok.vocabulary = Vocabulary.load(VOCAB_PATH)
    vocab = tok.vocabulary
    n = diffs = 0
    for it in (_iter_smi(UV_HIGH), _iter_smi(UV_LOW), _iter_apistox()):
        for s in it:
            n += 1
            if tok.tokenize(s) != _old_tokenize(s, vocab):
                diffs += 1
    assert n >= 1765 + 2467 + 1035
    assert diffs == 0, f'{diffs} uv/apistox molecules changed tokenization under the frozen vocab'
