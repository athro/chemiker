"""Pi FINAL item 1: prove RNG-EXACT resume through the PRODUCTION CLI (scripts/finetune_rl.py),
not the trainer object — a fresh run interrupted by the wall cap and resumed must yield a model
BITWISE-identical to the uninterrupted run. CPU + a tiny base so it is deterministic and fast."""
import subprocess
import sys
from pathlib import Path

import torch

from chemiker.config import ModelConfig
from chemiker.models import get_model
from chemiker.tokenizers import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent


def _cli(base, vocab, obj, out, steps, resume=None, wall=None):
    cmd = [sys.executable, 'scripts/finetune_rl.py', '--base', str(base), '--vocab', str(vocab),
           '--objectives', str(obj), '--device', 'cpu', '--steps', str(steps), '--seed', '7',
           '--eval-samples', '8', '--checkpoint-every', '1', '--output', str(out)]
    if wall is not None:
        cmd += ['--max-wall-seconds', str(wall)]
    if resume:
        cmd += ['--resume', resume]
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)


def test_cli_resume_bitwise_identical(tmp_path):
    tok = get_tokenizer('smiles')
    cfg = ModelConfig(model_type='transformer', hidden_dim=32, num_layers=2, num_heads=2,
                      dropout=0.0, max_seq_length=40)
    base = tmp_path / 'base.pt'
    get_model('transformer', cfg, tok).save(str(base))
    vocab = tmp_path / 'base.vocab.json'
    tok.vocabulary.save(str(vocab))
    obj = tmp_path / 'obj.yaml'
    obj.write_text(
        "objectives:\n"
        "  - {name: qed, source: rdkit, goal: maximize, low: 0.0, high: 1.0, weight: 1.0}\n"
        "optimization: {algorithm: reinvent, steps: 4, batch_size: 8, learning_rate: 0.0001, "
        "sigma: 60, temperature: 1.0, log_every: 1}\n")

    # reference: uninterrupted 4 steps -> COMPLETE (rc 0).
    ref = tmp_path / 'ref.pt'
    r = _cli(base, vocab, obj, ref, steps=4)
    assert r.returncode == 0, r.stderr[-3000:]

    # source: SAME identity (steps 4) but wall-interrupted early -> INCOMPLETE (rc 75) + ckpt.
    src = tmp_path / 'src.pt'
    r = _cli(base, vocab, obj, src, steps=4, wall=1e-6)
    assert r.returncode == 75, f'expected INCOMPLETE(75), got {r.returncode}\n{r.stderr[-3000:]}'
    ckpt = tmp_path / 'src.pt.ckpt.pt'
    assert ckpt.exists()

    # resume from the ckpt to 4 -> COMPLETE (rc 0). Identity matches (same base/vocab/obj/opt/seed).
    res = tmp_path / 'res.pt'
    r = _cli(base, vocab, obj, res, steps=4, resume=str(ckpt))
    assert r.returncode == 0, r.stderr[-3000:]

    a = torch.load(str(ref), map_location='cpu', weights_only=False)['model_state_dict']
    b = torch.load(str(res), map_location='cpu', weights_only=False)['model_state_dict']
    assert set(a) == set(b)
    assert all(torch.equal(a[k], b[k]) for k in a), 'CLI resume is not bitwise-identical'


def test_cli_resume_refuses_mismatched_identity(tmp_path):
    # A resume whose effective optimization identity differs (changed --sigma) must be refused
    # (Pi item 2: complete identity catches CLI overrides the YAML sha would miss).
    tok = get_tokenizer('smiles')
    cfg = ModelConfig(model_type='transformer', hidden_dim=32, num_layers=2, num_heads=2,
                      dropout=0.0, max_seq_length=40)
    base = tmp_path / 'base.pt'; get_model('transformer', cfg, tok).save(str(base))
    vocab = tmp_path / 'base.vocab.json'; tok.vocabulary.save(str(vocab))
    obj = tmp_path / 'obj.yaml'
    obj.write_text("objectives:\n  - {name: qed, source: rdkit, goal: maximize, low: 0.0, "
                   "high: 1.0, weight: 1.0}\noptimization: {algorithm: reinvent, steps: 4, "
                   "batch_size: 8, learning_rate: 0.0001, sigma: 60, log_every: 1}\n")
    src = tmp_path / 'src.pt'
    assert _cli(base, vocab, obj, src, steps=4, wall=1e-6).returncode == 75
    ckpt = str(tmp_path / 'src.pt.ckpt.pt')
    res = tmp_path / 'res.pt'
    cmd = [sys.executable, 'scripts/finetune_rl.py', '--base', str(base), '--vocab', str(vocab),
           '--objectives', str(obj), '--device', 'cpu', '--steps', '4', '--seed', '7',
           '--sigma', '999', '--eval-samples', '8', '--resume', ckpt, '--output', str(res)]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode != 0 and 'identity' in (r.stderr + r.stdout).lower()
