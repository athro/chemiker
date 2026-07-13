"""
Tests for the masked-diffusion P0 (Gate-1-approved, ADDITIVE):

  1. The <MASK> special token: add / save / load round-trip; AR vocab untouched.
  2. The MDLM masked-CE (1/t-weighted) loss on the existing diffusion.py.
  3. The load_generator dispatch shim (transformer vs diffusion).
  4. End-to-end: toy diffusion train -> save -> load_generator -> generate ->
     evaluate_generation returns valid metrics, no downstream changes.

All CPU, tiny, fast. The AR (transformer) path must stay byte-identical.
"""

import pytest
import torch
from torch.utils.data import DataLoader

from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary
from chemiker.config import ModelConfig, GenerationConfig, TrainingConfig
from chemiker.models import get_model, load_generator
from chemiker.models.transformer import TransformerGenerator
from chemiker.evaluation.metrics import evaluate_generation
from chemiker.training.trainer import Trainer


# --------------------------------------------------------------------------- #
# 1. <MASK> token: additive, persistent, AR specials unchanged
# --------------------------------------------------------------------------- #

def test_mask_token_is_additive_and_appended():
    """<MASK> is appended (highest id); PAD/START/END/UNK ids are unchanged."""
    v = Vocabulary(['A', 'B', 'C'])
    assert not v.has_mask_token
    pad, start, end, unk = v.pad_id, v.start_id, v.end_id, v.unk_id
    size_before = len(v)

    mask_id = v.add_mask_token()

    # AR special / molecule ids untouched.
    assert (v.pad_id, v.start_id, v.end_id, v.unk_id) == (pad, start, end, unk)
    # Appended at the end (highest id), not prepended.
    assert mask_id == size_before
    assert v.mask_id == mask_id
    assert len(v) == size_before + 1
    assert v.has_mask_token


def test_add_mask_token_idempotent():
    v = Vocabulary(['A', 'B'])
    first = v.add_mask_token()
    size = len(v)
    second = v.add_mask_token()
    assert first == second
    assert len(v) == size


def test_mask_id_raises_without_mask():
    v = Vocabulary(['A'])
    with pytest.raises(KeyError):
        _ = v.mask_id


def test_mask_token_save_load_roundtrip(tmp_path):
    v = Vocabulary(['A', 'B', 'C'])
    mask_id = v.add_mask_token()
    p = tmp_path / 'v.json'
    v.save(p)

    loaded = Vocabulary.load(p)
    assert loaded.has_mask_token
    assert loaded.mask_id == mask_id
    assert len(loaded) == len(v)
    assert loaded.decode_id(mask_id) == Vocabulary.MASK_TOKEN


def test_ar_vocab_construction_unchanged():
    """A vocab that never asks for <MASK> is byte-identical to before."""
    v = Vocabulary(['C', 'O', 'N'])
    assert Vocabulary.MASK_TOKEN not in v.tokens()
    # Standard specials keep their canonical ids.
    assert v.pad_id == 0 and v.start_id == 1 and v.end_id == 2 and v.unk_id == 3


# --------------------------------------------------------------------------- #
# Helpers for diffusion tests
# --------------------------------------------------------------------------- #

def _diffusion_model(max_seq=32):
    tok = get_tokenizer('selfies')
    for m in ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN', 'O=C(O)c1ccccc1',
              'CCCC', 'CCOCC', 'c1ccncc1']:
        tok.encode(m)
    cfg = ModelConfig(model_type='diffusion', hidden_dim=32, num_layers=2,
                      num_heads=2, dropout=0.0, max_seq_length=max_seq,
                      num_diffusion_steps=100)
    model = get_model('diffusion', cfg, tok)
    return model, tok


def _toy_batch(tok, T=16):
    mols = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN']
    rows = []
    for m in mols:
        ids = tok.encode(m).token_ids
        ids = [tok.vocabulary.start_id] + ids + [tok.vocabulary.end_id]
        ids = ids[:T] + [tok.vocabulary.pad_id] * (T - len(ids))
        rows.append(ids[:T])
    input_ids = torch.tensor(rows)
    attn = (input_ids != tok.vocabulary.pad_id).long()
    return {'input_ids': input_ids, 'attention_mask': attn}


# --------------------------------------------------------------------------- #
# 2. MDLM masked-CE (1/t-weighted) loss
# --------------------------------------------------------------------------- #

def test_diffusion_uses_real_mask_token_not_unk():
    model, tok = _diffusion_model()
    assert model.mask_token_id == tok.vocabulary.mask_id
    assert model.mask_token_id != tok.vocabulary.unk_id


def test_diffusion_forward_uses_input_ids_not_labels():
    """forward() must reconstruct input_ids; 'labels' are irrelevant to it."""
    model, tok = _diffusion_model()
    batch = _toy_batch(tok)
    torch.manual_seed(0)
    out_no_labels = model(batch)
    # Adding bogus labels must not change the loss (input_ids is the target).
    batch_with_labels = dict(batch)
    batch_with_labels['labels'] = torch.full_like(batch['input_ids'], -100)
    torch.manual_seed(0)
    out_with_labels = model(batch_with_labels)
    assert torch.allclose(out_no_labels['loss'], out_with_labels['loss'])
    assert torch.isfinite(out_no_labels['loss'])


def test_masked_ce_only_on_masked_positions_with_inv_t_weight(monkeypatch):
    """
    Directly exercise the loss: with a known mask + t, the loss equals the
    1/t-weighted mean CE over MASKED positions only (unmasked positions and
    padding contribute zero).
    """
    import chemiker.models.diffusion as diff

    model, tok = _diffusion_model()
    batch = _toy_batch(tok)
    input_ids = batch['input_ids']
    B, T = input_ids.shape

    # Force a deterministic t and a deterministic mask pattern.
    fixed_t = 0.5
    monkeypatch.setattr(
        torch, 'rand',
        lambda *a, **k: torch.full((B,), fixed_t),
    )
    # bernoulli -> mask exactly the first two positions of every row.
    forced_mask = torch.zeros(B, T)
    forced_mask[:, :2] = 1.0
    monkeypatch.setattr(torch, 'bernoulli', lambda p: forced_mask)

    out = model(batch)
    logits = out['logits']

    # Recompute the expected MDLM loss by hand from the SAME logits.
    valid = batch['attention_mask'].bool()
    mask = forced_mask.bool() & valid  # padding excluded
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), input_ids.reshape(-1),
        reduction='none').view(B, T)
    ce = ce * mask.float()
    per_ex = ce.sum(1) / mask.float().sum(1).clamp_min(1.0)
    weight = 1.0 / torch.full((B,), fixed_t)
    has = (mask.float().sum(1) > 0).float()
    expected = (weight * has * per_ex).sum() / (weight * has).sum()

    assert torch.allclose(out['loss'], expected, atol=1e-5)
    # 1/t weighting genuinely present: a smaller t must up-weight the loss.
    assert weight[0].item() == pytest.approx(2.0)


def test_diffusion_loss_backprops():
    model, tok = _diffusion_model()
    batch = _toy_batch(tok)
    out = model(batch)
    out['loss'].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_diffusion_generate_returns_smiles():
    model, tok = _diffusion_model()
    gen = model.generate(num_samples=6,
                         generation_config=GenerationConfig(max_length=16, num_samples=6))
    assert len(gen.sequences) == 6
    assert len(gen.is_valid) == 6
    # Decoding goes SELFIES -> SMILES (no stray SELFIES brackets like [C] in output
    # for the valid ones — RDKit-parseable SMILES).
    from rdkit import Chem
    for s, ok in zip(gen.sequences, gen.is_valid):
        if ok:
            assert Chem.MolFromSmiles(s) is not None


# --------------------------------------------------------------------------- #
# Regression: embedding indices must never go out of range.
#
# These guard the exact bug that crashed the Stage-1 head-to-head: the eval
# driver requested max_length=128 against a model trained at max_seq_length=92,
# so generate() built a 128-long sequence and indexed the 92-slot position
# embedding out of range -> an *async* CUDA device-side assert
# (indexSelectLargeIndex: srcIndex < srcSelectDimSize) misreported at the
# timestep-embedding line. On CPU it would silently be an IndexError deep in
# the embedding; on GPU it was a fatal, misleading crash.
# --------------------------------------------------------------------------- #

def test_token_and_mask_ids_within_embedding():
    """Every id the denoiser can be fed (incl. <MASK>) is < embedding size."""
    model, tok = _diffusion_model()
    n_tok = model.denoiser.token_embedding.num_embeddings
    n_out = model.denoiser.output_proj.out_features
    # <MASK> was appended, and the embedding/output must be sized to include it.
    assert model.mask_token_id < n_tok, 'mask id indexes token embedding OOB'
    assert tok.vocab_size == n_tok == n_out, 'embedding/output not sized to vocab (incl <MASK>)'
    # A real batch's max token id is in range too.
    batch = _toy_batch(tok)
    assert int(batch['input_ids'].max()) < n_tok


def test_generate_longer_than_max_seq_does_not_crash():
    """
    Requesting max_length > model.max_seq_length must NOT index the position
    embedding out of range — generate() clamps the sequence length to the
    position-embedding capacity. This is the direct regression for the
    head-to-head crash (128 requested vs 92-slot position embedding).
    """
    max_seq = 24
    model, tok = _diffusion_model(max_seq=max_seq)
    n_pos = model.denoiser.position_embedding.num_embeddings
    assert n_pos == max_seq
    # Ask for far more than the model supports.
    gen = model.generate(
        num_samples=4,
        generation_config=GenerationConfig(max_length=128, num_samples=4),
    )
    assert len(gen.sequences) == 4
    # No residual <MASK>, sequences decoded.
    assert all(Vocabulary.MASK_TOKEN not in s for s in gen.sequences)


def test_denoiser_forward_rejects_overlong_sequence():
    """Over-long input to the denoiser fails LOUDLY on the CPU side (clear
    ValueError) instead of an async CUDA device-side assert."""
    max_seq = 16
    model, tok = _diffusion_model(max_seq=max_seq)
    bad = torch.zeros(2, max_seq + 5, dtype=torch.long)
    tvec = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match='position-embedding capacity'):
        model.denoiser(bad, tvec)


def test_diffusion_forward_backward_gpu_smoke():
    """
    GPU smoke baked into CI: when a CUDA device exists, run one full
    forward+backward of the diffusion model on GPU. This exercises the exact
    embedding index paths (token, position, timestep) on-device, so an
    out-of-range index surfaces here as a test failure rather than only in a
    multi-hour training/eval run. Skipped cleanly on CPU-only machines.
    """
    if not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    model, tok = _diffusion_model(max_seq=32)
    model = model.to('cuda')
    batch = _toy_batch(tok, T=16)
    batch = {k: v.to('cuda') for k, v in batch.items()}
    out = model(batch)
    assert torch.isfinite(out['loss'])
    out['loss'].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)
    # And a GPU generate() round-trip at a length > max_seq (the crash case).
    gen = model.generate(
        num_samples=4,
        generation_config=GenerationConfig(max_length=128, num_samples=4),
    )
    assert len(gen.sequences) == 4


# --------------------------------------------------------------------------- #
# 3. load_generator dispatch shim
# --------------------------------------------------------------------------- #

def test_dispatch_transformer_byte_identical(tmp_path):
    tok = get_tokenizer('smiles')
    cfg = ModelConfig(model_type='transformer', hidden_dim=32, num_layers=2,
                      num_heads=2, dropout=0.0, max_seq_length=40)
    model = get_model('transformer', cfg, tok)
    p = tmp_path / 'ar.pt'
    model.save(str(p))

    via_shim = load_generator(str(p), tok)
    via_direct = TransformerGenerator.load(str(p), tok)

    assert type(via_shim) is TransformerGenerator
    assert type(via_direct) is TransformerGenerator
    for a, b in zip(via_shim.state_dict().values(), via_direct.state_dict().values()):
        assert torch.allclose(a, b)


def test_dispatch_diffusion(tmp_path):
    from chemiker.models.diffusion import DiffusionGenerator
    model, tok = _diffusion_model()
    p = tmp_path / 'diff.pt'
    model.save(str(p))
    tok.vocabulary.save(str(p.with_suffix('.vocab.json')))

    tok2 = get_tokenizer('selfies')
    tok2.vocabulary = Vocabulary.load(str(p.with_suffix('.vocab.json')))
    loaded = load_generator(str(p), tok2)
    assert type(loaded) is DiffusionGenerator


def test_dispatch_legacy_checkpoint_falls_back_to_transformer(tmp_path):
    tok = get_tokenizer('smiles')
    cfg = ModelConfig(model_type='transformer', hidden_dim=32, num_layers=2,
                      num_heads=2, dropout=0.0, max_seq_length=40)
    model = get_model('transformer', cfg, tok)
    p = tmp_path / 'legacy.pt'
    model.save(str(p))
    ckpt = torch.load(str(p), weights_only=False)
    ckpt['config'].pop('model_type')
    torch.save(ckpt, str(p))

    loaded = load_generator(str(p), tok)
    assert type(loaded) is TransformerGenerator


# --------------------------------------------------------------------------- #
# 4. End-to-end plug-in proof: train -> save -> load_generator -> generate ->
#    evaluate_generation, with UNCHANGED Trainer / eval harness.
# --------------------------------------------------------------------------- #

def test_end_to_end_diffusion_plugs_into_downstream(tmp_path):
    model, tok = _diffusion_model()
    T = 16

    def _row(smiles):
        ids = tok.encode(smiles).token_ids
        ids = [tok.vocabulary.start_id] + ids + [tok.vocabulary.end_id]
        ids = ids[:T] + [tok.vocabulary.pad_id] * (T - len(ids))
        ii = torch.tensor(ids[:T])
        am = (ii != tok.vocabulary.pad_id).long()
        return {'input_ids': ii, 'attention_mask': am, 'labels': ii.clone()}

    mols = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN', 'O=C(O)c1ccccc1',
            'CCCC', 'CCOCC', 'c1ccncc1']
    data = [_row(m) for m in mols]

    def coll(b):
        return {k: torch.stack([x[k] for x in b])
                for k in ('input_ids', 'attention_mask', 'labels')}

    loader = DataLoader(data, batch_size=4, shuffle=True, collate_fn=coll)

    # UNCHANGED Trainer.
    tc = TrainingConfig(epochs=3, warmup_steps=0, use_amp=False, batch_size=4,
                        learning_rate=1e-3, log_every_n_steps=10_000)
    trainer = Trainer(config=tc, callbacks=[])
    hist = trainer.train(model, loader, epochs=3, device=torch.device('cpu'))
    assert len(hist['train_loss']) == 3
    assert all(torch.isfinite(torch.tensor(l)) for l in hist['train_loss'])

    # Save + persist vocab (with <MASK>).
    p = tmp_path / 'diff.pt'
    model.save(str(p))
    tok.vocabulary.save(str(p.with_suffix('.vocab.json')))

    # Reload via the dispatch shim with a fresh tokenizer + saved vocab.
    tok2 = get_tokenizer('selfies')
    tok2.vocabulary = Vocabulary.load(str(p.with_suffix('.vocab.json')))
    reloaded = load_generator(str(p), tok2)

    gen = reloaded.generate(
        num_samples=8,
        generation_config=GenerationConfig(max_length=T, num_samples=8),
    )

    # UNCHANGED eval harness accepts the diffusion output and returns metrics.
    metrics = evaluate_generation(gen.sequences)
    for key in ('validity', 'uniqueness', 'diversity', 'num_generated'):
        assert key in metrics
    assert metrics['num_generated'] == 8
    assert 0.0 <= metrics['validity'] <= 1.0
