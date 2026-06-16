"""Tests for model save/load reuse."""

import torch

from chemiker.tokenizers import get_tokenizer
from chemiker.config import ModelConfig, GenerationConfig
from chemiker.models import get_model
from chemiker.models.transformer import TransformerGenerator


def _tiny_model():
    tok = get_tokenizer('smiles')
    cfg = ModelConfig(model_type='transformer', hidden_dim=32, num_layers=2,
                      num_heads=2, dropout=0.0, max_seq_length=40)
    return get_model('transformer', cfg, tok), tok


def test_save_load_roundtrip(tmp_path):
    model, tok = _tiny_model()
    path = tmp_path / 'm.pt'
    model.save(str(path))

    loaded = TransformerGenerator.load(str(path), tok)
    # config preserved
    assert loaded.config.hidden_dim == model.config.hidden_dim
    assert loaded.config.max_seq_length == model.config.max_seq_length
    assert loaded.num_parameters == model.num_parameters
    # weights identical
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(),
                                  loaded.state_dict().items()):
        assert k1 == k2
        assert torch.allclose(v1, v2)


def test_loaded_model_generates(tmp_path):
    model, tok = _tiny_model()
    path = tmp_path / 'm.pt'
    model.save(str(path))
    loaded = TransformerGenerator.load(str(path), tok)

    gen = loaded.generate(
        num_samples=5,
        generation_config=GenerationConfig(max_length=40, num_samples=5),
    )
    assert len(gen.sequences) == 5
    assert len(gen.is_valid) == 5


def test_vocab_save_load(tmp_path):
    from chemiker.tokenizers.base import Vocabulary
    _, tok = _tiny_model()
    vpath = tmp_path / 'v.json'
    tok.vocabulary.save(vpath)
    v = Vocabulary.load(vpath)
    assert len(v) == tok.vocab_size
    assert v.pad_id == tok.vocabulary.pad_id
    assert v.start_id == tok.vocabulary.start_id
