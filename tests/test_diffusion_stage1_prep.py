"""
Tests for the diffusion-vs-AR Stage-1 PREP (non-GPU, additive):

  1. MDLM absorbing-state sampler: no residual <MASK>, non-degenerate output,
     and a toy-train distribution shift toward the training data.
  2. Pre-encode tooling: FROZEN-vocab determinism + no lazy vocab growth.
  3. Trainer support helpers: model/tokenizer/representation wiring + param
     counts reportable for both arms (param-match helper).
  4. Property-distribution proxy (FCD stand-in): MW/LogP KS + Wasserstein.

All CPU, tiny, fast. The SMILES-AR default path is not touched here.
"""

import pytest
import torch
from torch.utils.data import DataLoader

from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary
from chemiker.config import ModelConfig, GenerationConfig, TrainingConfig
from chemiker.models import get_model
from chemiker.training.trainer import Trainer


# --------------------------------------------------------------------------- #
# shared toy fixtures
# --------------------------------------------------------------------------- #

TOY_MOLS = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN', 'O=C(O)c1ccccc1',
            'CCCC', 'CCOCC', 'c1ccncc1', 'CCC', 'CCCCO']


def _diffusion_model(max_seq=24, steps=100):
    tok = get_tokenizer('selfies')
    for m in TOY_MOLS:
        tok.encode(m)
    cfg = ModelConfig(model_type='diffusion', hidden_dim=32, num_layers=2,
                      num_heads=2, dropout=0.0, max_seq_length=max_seq,
                      num_diffusion_steps=steps)
    return get_model('diffusion', cfg, tok), tok


def _toy_loader(tok, T=20, batch_size=4):
    def row(m):
        ids = tok.encode(m).token_ids
        ids = [tok.vocabulary.start_id] + ids + [tok.vocabulary.end_id]
        ids = ids[:T] + [tok.vocabulary.pad_id] * (T - len(ids))
        ii = torch.tensor(ids[:T])
        am = (ii != tok.vocabulary.pad_id).long()
        return {'input_ids': ii, 'attention_mask': am, 'labels': ii.clone()}
    data = [row(m) for m in TOY_MOLS]

    def coll(b):
        return {k: torch.stack([x[k] for x in b])
                for k in ('input_ids', 'attention_mask', 'labels')}
    return DataLoader(data, batch_size=batch_size, shuffle=True, collate_fn=coll)


def _train_toy(model, tok, epochs=40, lr=1e-2):
    tc = TrainingConfig(epochs=epochs, warmup_steps=0, use_amp=False, batch_size=4,
                        learning_rate=lr, log_every_n_steps=10_000)
    tr = Trainer(config=tc, callbacks=[])
    return tr.train(model, _toy_loader(tok), epochs=epochs, device=torch.device('cpu'))


# --------------------------------------------------------------------------- #
# 1. MDLM sampler: no residual MASK + non-degeneracy + toy-train shift
# --------------------------------------------------------------------------- #

def test_sampler_leaves_no_residual_mask():
    """Every sampled sequence is MASK-free (id and decoded)."""
    model, tok = _diffusion_model()
    gen = model.generate(
        num_samples=16,
        generation_config=GenerationConfig(max_length=20, num_samples=16),
        num_sampling_steps=32,
    )
    mask_id = tok.vocabulary.mask_id
    for ids in gen.token_ids:
        assert mask_id not in ids
    for s in gen.sequences:
        assert '<MASK>' not in s


def test_sampler_respects_step_count_and_is_maskfree_at_low_steps():
    """Even a very small step budget must terminate MASK-free (cleanup safety net)."""
    model, tok = _diffusion_model()
    for steps in (1, 2, 8):
        gen = model.generate(
            num_samples=8,
            generation_config=GenerationConfig(max_length=16, num_samples=8),
            num_sampling_steps=steps,
        )
        mask_id = tok.vocabulary.mask_id
        assert all(mask_id not in ids for ids in gen.token_ids)


def test_sampler_output_is_non_degenerate_after_training():
    """Trained sampler is diverse: not all-identical, not collapsed to one token."""
    torch.manual_seed(0)
    model, tok = _diffusion_model()
    _train_toy(model, tok)
    torch.manual_seed(1)
    gen = model.generate(
        num_samples=40,
        generation_config=GenerationConfig(max_length=20, num_samples=40),
        num_sampling_steps=64,
    )
    # (a) not all identical: more than a handful of distinct sequences.
    assert len(set(gen.sequences)) >= 5
    # (b) not collapsed to a single token: sampled ids span > 1 distinct value.
    all_ids = [t for ids in gen.token_ids for t in ids]
    assert len(set(all_ids)) >= 3
    # (c) no single sequence dominates the whole batch.
    from collections import Counter
    top = Counter(gen.sequences).most_common(1)[0][1]
    assert top < len(gen.sequences)


def test_sampler_shows_toy_train_distribution_shift():
    """Training shifts the output distribution toward the toy training molecules."""
    from rdkit import Chem
    torch.manual_seed(0)
    model, tok = _diffusion_model()

    train_canon = set()
    for m in TOY_MOLS:
        mm = Chem.MolFromSmiles(m)
        if mm:
            train_canon.add(Chem.MolToSmiles(mm))

    def frac_in_train(gen):
        hit = tot = 0
        for s in gen.sequences:
            if not s:
                continue
            mm = Chem.MolFromSmiles(s)
            if mm is None:
                continue
            tot += 1
            if Chem.MolToSmiles(mm) in train_canon:
                hit += 1
        return hit / max(tot, 1)

    gcfg = GenerationConfig(max_length=20, num_samples=40)
    torch.manual_seed(1)
    before = frac_in_train(model.generate(num_samples=40, generation_config=gcfg,
                                          num_sampling_steps=64))
    _train_toy(model, tok)
    torch.manual_seed(1)
    after = frac_in_train(model.generate(num_samples=40, generation_config=gcfg,
                                         num_sampling_steps=64))
    # The trained model reproduces the toy training molecules more often than the
    # untrained one (which essentially never does).
    assert after > before
    assert after > 0.0


# --------------------------------------------------------------------------- #
# 2. Pre-encode tooling: frozen-vocab determinism, no lazy growth
# --------------------------------------------------------------------------- #

def _write_smi(path, mols):
    with open(path, 'w') as f:
        for i, m in enumerate(mols):
            f.write(f'{m}\t{1000 + i}\n')


def test_build_selfies_subset_is_deterministic(tmp_path):
    """Same source + n + seed => identical corpus bytes AND identical frozen vocab."""
    from scripts.build_selfies_subset import build_selfies_subset

    src = tmp_path / 'src.smi'
    _write_smi(src, TOY_MOLS)

    out1 = tmp_path / 'a' / 'sub.smi'
    out2 = tmp_path / 'b' / 'sub.smi'
    s1 = build_selfies_subset(str(src), n=8, seed=0, output=str(out1),
                              add_mask_token=True)
    s2 = build_selfies_subset(str(src), n=8, seed=0, output=str(out2),
                              add_mask_token=True)

    assert out1.read_bytes() == out2.read_bytes()
    v1 = (tmp_path / 'a' / 'sub.smi.vocab.json').read_text()
    v2 = (tmp_path / 'b' / 'sub.smi.vocab.json').read_text()
    assert v1 == v2
    assert s1['vocab_size'] == s2['vocab_size']
    assert s1['has_mask_token'] and s2['has_mask_token']


def test_frozen_vocab_no_lazy_growth_on_reencode(tmp_path):
    """Re-tokenising the fixed corpus against the frozen vocab never grows it."""
    from scripts.build_selfies_subset import build_selfies_subset
    from chemiker.data.selfies_subset import (
        load_frozen_vocab, load_selfies_subset_chunk,
    )

    src = tmp_path / 'src.smi'
    _write_smi(src, TOY_MOLS)
    out = tmp_path / 'sub.smi'
    build_selfies_subset(str(src), n=10, seed=0, output=str(out),
                         add_mask_token=True)

    vocab = load_frozen_vocab(str(out))
    size_before = len(vocab)
    chunk = load_selfies_subset_chunk(str(out), vocab, n=10, seed=0,
                                      max_token_len=90)
    # Vocab did NOT grow during re-encode (frozen).
    assert len(vocab) == size_before
    assert chunk, 'expected some molecules re-encoded'
    # Every produced id is within the frozen vocab range (no phantom ids).
    for mol in chunk:
        assert mol.selfies_token_ids is not None
        assert all(0 <= i < size_before for i in mol.selfies_token_ids)
        # smiles decoded for downstream eval / novelty.
        assert isinstance(mol.smiles, str) and mol.smiles


def test_frozen_vocab_specials_are_canonical(tmp_path):
    """The frozen vocab keeps PAD/START/END/UNK at their canonical ids."""
    from scripts.build_selfies_subset import build_selfies_subset
    from chemiker.data.selfies_subset import load_frozen_vocab

    src = tmp_path / 'src.smi'
    _write_smi(src, TOY_MOLS)
    out = tmp_path / 'sub.smi'
    build_selfies_subset(str(src), n=10, seed=0, output=str(out))
    v = load_frozen_vocab(str(out))
    assert (v.pad_id, v.start_id, v.end_id, v.unk_id) == (0, 1, 2, 3)


# --------------------------------------------------------------------------- #
# 3. Trainer support: model/tokenizer dispatch + param-count helper (both arms)
# --------------------------------------------------------------------------- #

def test_param_count_helper_reports_both_arms(tmp_path):
    """model_param_count reports total+trainable params for AR and diffusion."""
    from scripts.build_selfies_subset import build_selfies_subset
    from scripts.model_param_count import count_params

    src = tmp_path / 'src.smi'
    _write_smi(src, TOY_MOLS)
    out = tmp_path / 'sub.smi'
    build_selfies_subset(str(src), n=10, seed=0, output=str(out),
                         add_mask_token=True)

    common = dict(tokenizer_name='selfies', selfies_corpus=str(out),
                  hidden_dim=32, num_layers=2, num_heads=2, max_seq_length=32)
    ar = count_params(None, model_name='transformer', **common)
    diff = count_params(None, model_name='diffusion', **common)

    for s in (ar, diff):
        assert s['total_parameters'] > 0
        assert s['trainable_parameters'] == s['total_parameters']
        assert 'submodules' in s and s['submodules']
    # Same width, but diffusion has an untied head + timestep MLP => more params.
    assert diff['total_parameters'] != ar['total_parameters']


def test_selfies_dataset_wiring_produces_batches(tmp_path):
    """MolecularDataset(..., 'selfies', ...) yields input_ids from the frozen ids."""
    from scripts.build_selfies_subset import build_selfies_subset
    from chemiker.data.selfies_subset import (
        load_frozen_vocab, load_selfies_subset_chunk,
    )
    from chemiker.data.dataset import MolecularDataset, collate_fn

    src = tmp_path / 'src.smi'
    _write_smi(src, TOY_MOLS)
    out = tmp_path / 'sub.smi'
    build_selfies_subset(str(src), n=10, seed=0, output=str(out))
    vocab = load_frozen_vocab(str(out))
    chunk = load_selfies_subset_chunk(str(out), vocab, n=10, seed=0)

    ds = MolecularDataset(chunk, 'selfies', max_length=32)
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn)
    batch = next(iter(loader))
    assert 'input_ids' in batch and 'attention_mask' in batch and 'labels' in batch
    assert batch['input_ids'].shape[0] <= 4
    assert batch['input_ids'].max().item() < len(vocab)


# --------------------------------------------------------------------------- #
# 4. Property-distribution proxy (FCD stand-in)
# --------------------------------------------------------------------------- #

def test_property_distance_zero_for_identical_sets():
    """Identical generated/reference sets => ~0 KS and Wasserstein."""
    from chemiker.evaluation.property_distance import property_distance
    mols = TOY_MOLS * 3
    d = property_distance(mols, mols)
    for name in ('mw', 'logp'):
        assert d[name]['ks'] == pytest.approx(0.0, abs=1e-9)
        assert d[name]['wasserstein'] == pytest.approx(0.0, abs=1e-9)


def test_property_distance_larger_for_shifted_sets():
    """A clearly heavier set has larger MW distance than a matched set."""
    from chemiker.evaluation.property_distance import property_distance
    light = ['C', 'CC', 'CCC', 'CCO', 'CCN', 'CCCC']
    heavy = ['O=C(O)c1ccccc1', 'c1ccc2ccccc2c1', 'C1CCCCC1C1CCCCC1',
             'O=C(O)c1ccc(cc1)C(=O)O', 'c1ccc(cc1)c1ccccc1']
    same = property_distance(light, light)['mw']['wasserstein']
    shifted = property_distance(light, heavy)['mw']['wasserstein']
    assert shifted > same
    assert shifted > 0.0


def test_property_distance_handles_empty_gracefully():
    """Too-few-valid inputs return NaN distances rather than raising."""
    from chemiker.evaluation.property_distance import property_distance
    d = property_distance(['not_a_smiles'], TOY_MOLS)
    assert d['mw']['ks'] != d['mw']['ks']  # NaN
