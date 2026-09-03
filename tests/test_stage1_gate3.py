"""Gate-3 guards: exact-architecture param count (#1) + holdout load-or-draw validation (#3)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))


def _vocab_128():
    from chemiker.tokenizers import get_tokenizer
    t = get_tokenizer('smiles', canonical=True, isomeric=True)
    i = 0
    while t.vocab_size < 128:                 # base 52 -> pad to exactly 128
        t.vocabulary.add_token(f'<x{i}>'); i += 1
    assert t.vocab_size == 128
    return t


def test_exact_architecture_param_count():
    """The signed Gate-3 arch (hidden 768 / layers 14 / heads 12 / max_seq 192 / vocab
    128) MUST be 99,477,504 params -- guards against the 3.24M default model (#1)."""
    from chemiker.config import ModelConfig
    from chemiker.models import get_model
    t = _vocab_128()
    cfg = ModelConfig(model_type='transformer', hidden_dim=768, num_layers=14,
                      num_heads=12, dropout=0.1, max_seq_length=192)
    m = get_model('transformer', cfg, t)
    assert m.num_parameters == 99_477_504


def test_default_arch_is_the_wrong_size():
    """Sanity: the CLI DEFAULTS (256/4/8) build a ~3.24M model -- exactly the trap #1
    guards against, so the signed command MUST pass --hidden-dim/--num-layers/--num-heads."""
    from chemiker.config import ModelConfig
    from chemiker.models import get_model
    t = _vocab_128()
    cfg = ModelConfig(model_type='transformer', hidden_dim=256, num_layers=4,
                      num_heads=8, dropout=0.1, max_seq_length=192)
    m = get_model('transformer', cfg, t)
    assert m.num_parameters < 5_000_000
    assert m.num_parameters != 99_477_504


# ---- #3 holdout load-or-draw validation ----
import train_pubchem_streaming as T


def _holdout(seed=0, size=100, source='/c.smi', ids=(1, 2, 3)):
    return {'val_seed': seed, 'val_size': size, 'source': source,
            'ids': list(ids), 'smiles': ['CCO']}


def test_validate_holdout_accepts_matching():
    h = _holdout()
    assert T.validate_holdout(h, 0, 100, '/c.smi', {1, 2, 3}) is h


@pytest.mark.parametrize('kw', [
    dict(seed=9),                    # stored seed != run seed
    dict(size=999),                  # stored size != run size
    dict(source='/other.smi'),       # stored source != run source
])
def test_validate_holdout_rejects_arg_mismatch(kw):
    # run args = (seed 0, size 100, source /c.smi, ids {1,2,3}); a holdout whose stored
    # field differs is refused even though its ids match the draw.
    h = _holdout(**kw)
    with pytest.raises(SystemExit):
        T.validate_holdout(h, 0, 100, '/c.smi', {1, 2, 3})


def test_validate_holdout_rejects_tampered_ids():
    h = _holdout(ids=(1, 2, 3))
    with pytest.raises(SystemExit):            # stored ids != deterministic draw
        T.validate_holdout(h, 0, 100, '/c.smi', {1, 2, 99})


def test_validate_holdout_accepts_matching_smiles():
    # ids AND smiles both match the deterministic draw (order-insensitive).
    h = _holdout(ids=(1, 2, 3))
    h['smiles'] = ['CCO', 'c1ccccc1']
    assert T.validate_holdout(h, 0, 100, '/c.smi', {1, 2, 3},
                              expected_smiles=['c1ccccc1', 'CCO']) is h


def test_validate_holdout_rejects_tampered_smiles():
    # ids match but a stored SMILES was swapped -- the validation DATA would silently change;
    # binding stored smiles to the re-derived draw (#2c) catches it.
    h = _holdout(ids=(1, 2, 3))
    h['smiles'] = ['CCO', 'c1ccccc1']
    with pytest.raises(SystemExit):
        T.validate_holdout(h, 0, 100, '/c.smi', {1, 2, 3},
                           expected_smiles=['CCO', 'CCC'])
