"""
Discrete diffusion model scaffold for molecular sequence generation.

This is a structural scaffold. The core diffusion process
(noise schedule, forward/reverse) is defined but requires
further development and tuning for production use.
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from chemiker.config import ModelConfig, GenerationConfig
from chemiker.tokenizers.base import BaseTokenizer
from chemiker.models.base import BaseGenerator, GenerationOutput, ModelRegistry


class DiscreteNoiseSchedule:
    """Linear noise schedule for discrete (token) diffusion."""

    def __init__(self, num_steps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.num_steps = num_steps
        betas = torch.linspace(beta_start, beta_end, num_steps)
        self.register = {
            'betas': betas,
            'alphas': 1.0 - betas,
            'alpha_cumprod': torch.cumprod(1.0 - betas, dim=0),
        }

    def get_alpha_cumprod(self, t: torch.Tensor) -> torch.Tensor:
        return self.register['alpha_cumprod'].to(t.device)[t]


class DenoisingTransformer(nn.Module):
    """Simple transformer that predicts clean tokens from noised input + timestep."""

    def __init__(self, vocab_size: int, hidden_dim: int, num_layers: int,
                 num_heads: int, max_seq_length: int, dropout: float):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.position_embedding = nn.Embedding(max_seq_length, hidden_dim)
        self.timestep_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=4 * hidden_dim, dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, noised_ids: torch.Tensor, timesteps: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = noised_ids.shape
        device = noised_ids.device

        tok_emb = self.token_embedding(noised_ids)
        pos = torch.arange(T, device=device).unsqueeze(0)
        pos_emb = self.position_embedding(pos)

        t_emb = self.timestep_embedding(timesteps.float().unsqueeze(-1) / 1000.0)
        t_emb = t_emb.unsqueeze(1).expand(-1, T, -1)

        x = tok_emb + pos_emb + t_emb

        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        return self.output_proj(x)


@ModelRegistry.register('diffusion')
class DiffusionGenerator(BaseGenerator):
    """
    Discrete diffusion model for molecular sequence generation.

    Forward process: progressively mask/corrupt tokens
    Reverse process: predict clean tokens from noised input

    Status: Scaffold with basic absorbing-state diffusion.
    """

    def __init__(self, config: ModelConfig, tokenizer: BaseTokenizer):
        super().__init__(config, tokenizer)

        # Dedicated absorbing <MASK> token (additive; appended to the vocab so
        # existing special / molecule ids stay byte-identical). This replaces
        # the previous "UNK as mask" hack, which conflated the absorbing state
        # with a real (unknown-token) vocabulary entry.
        self.mask_token_id = tokenizer.vocabulary.add_mask_token()
        # vocab_size is read AFTER adding <MASK> so the denoiser can embed /
        # predict it.
        vocab_size = tokenizer.vocab_size
        self.noise_schedule = DiscreteNoiseSchedule(num_steps=config.num_diffusion_steps)

        self.denoiser = DenoisingTransformer(
            vocab_size=vocab_size,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            max_seq_length=config.max_seq_length,
            dropout=config.dropout,
        )

        logger.info(
            f'DiffusionGenerator: {self.num_parameters:,} parameters, '
            f'vocab={vocab_size}, steps={config.num_diffusion_steps}'
        )

    def _forward_process(
        self, input_ids: torch.Tensor, mask_ratio: torch.Tensor
    ) -> torch.Tensor:
        """
        Absorbing-state corruption: replace each token with ``<MASK>`` with
        per-example probability ``mask_ratio`` (t), independently per position.

        Args:
            input_ids: (B, T) clean token ids.
            mask_ratio: (B,) per-example mask probability t in (0, 1].

        Returns:
            (noised_ids, mask) where ``mask`` is a (B, T) bool tensor that is
            True at the masked positions.
        """
        p_mask = mask_ratio.unsqueeze(1).expand_as(input_ids)
        mask = torch.bernoulli(p_mask).bool()
        noised = input_ids.clone()
        noised[mask] = self.mask_token_id
        return noised, mask

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # MDLM (masked/absorbing discrete diffusion) training objective.
        # The reconstruction TARGET is input_ids (NOT the AR teacher-forcing
        # `labels` the dataset emits) — diffusion denoises the sequence in place.
        input_ids = batch['input_ids']
        attention_mask = batch.get('attention_mask')
        B, T = input_ids.shape
        device = input_ids.device

        # Continuous per-example mask ratio t ~ U(0, 1], clamped away from 0.
        t_frac = torch.rand(B, device=device).clamp_min(1.0 / self.noise_schedule.num_steps)
        # Integer timestep index for the denoiser's timestep embedding.
        t_idx = (t_frac * (self.noise_schedule.num_steps - 1)).long()

        # Forward process: absorbing-mask corruption at ratio t.
        noised_ids, mask = self._forward_process(input_ids, t_frac)

        # Never supervise / never mask padding positions.
        pad_id = self.tokenizer.vocabulary.pad_id
        if attention_mask is not None:
            valid = attention_mask.bool()
        else:
            valid = input_ids != pad_id
        # Keep padding intact in the denoiser input, and exclude it from the loss.
        pad_masked = mask & (~valid)
        if pad_masked.any():
            noised_ids[pad_masked] = input_ids[pad_masked]
        mask = mask & valid

        # Predict clean tokens from the noised sequence + timestep.
        logits = self.denoiser(noised_ids, t_idx, attention_mask)

        # MDLM loss: cross-entropy on MASKED positions ONLY, weighted by 1/t.
        # Per-token CE, then per-example mean over that example's masked
        # positions, scaled by 1/t, then averaged over the batch.
        ce = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            input_ids.view(-1),
            reduction='none',
        ).view(B, T)
        ce = ce * mask.float()
        masked_per_ex = mask.float().sum(dim=1)                 # (B,)
        # Mean CE over masked tokens for each example (guard empty masks).
        ce_per_ex = ce.sum(dim=1) / masked_per_ex.clamp_min(1.0)
        weight = 1.0 / t_frac                                   # 1/t weighting
        # Zero-out examples that happened to get no masked (valid) token.
        has_mask = (masked_per_ex > 0).float()
        denom = (weight * has_mask).sum().clamp_min(1e-8)
        loss = (weight * has_mask * ce_per_ex).sum() / denom

        return {'loss': loss, 'logits': logits}

    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        generation_config: Optional[GenerationConfig] = None,
        **kwargs,
    ) -> GenerationOutput:
        """Generate via iterative denoising from fully masked sequences."""
        cfg = generation_config or GenerationConfig()
        device = self.device
        self.eval()

        seq_len = cfg.max_length
        end_id = self.tokenizer.vocabulary.end_id
        pad_id = self.tokenizer.vocabulary.pad_id

        # Start fully masked
        x = torch.full((num_samples, seq_len), self.mask_token_id, dtype=torch.long, device=device)

        num_steps = self.noise_schedule.num_steps
        # Iterative denoising: step from T down to 0
        for step in reversed(range(0, num_steps, max(1, num_steps // 50))):
            t = torch.full((num_samples,), step, dtype=torch.long, device=device)
            logits = self.denoiser(x, t)

            probs = F.softmax(logits / cfg.temperature, dim=-1)
            predicted = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(num_samples, seq_len)

            # Only update currently masked positions
            mask = (x == self.mask_token_id)
            # Probability of unmasking at this step
            if step > 0:
                alpha_t = self.noise_schedule.get_alpha_cumprod(t)
                alpha_prev = self.noise_schedule.get_alpha_cumprod(t - max(1, num_steps // 50))
                unmask_prob = (1 - alpha_t) / (1 - alpha_prev + 1e-8)
                unmask_prob = unmask_prob.clamp(0, 1).unsqueeze(1).expand_as(x)
                unmask = torch.bernoulli(unmask_prob).bool() & mask
            else:
                unmask = mask

            x[unmask] = predicted[unmask]

        # Decode
        sequences = []
        token_id_lists = []
        is_valid_list = []

        for i in range(num_samples):
            ids = x[i].tolist()
            clean_ids = []
            for tid in ids:
                if tid == end_id:
                    break
                if tid == pad_id or tid == self.mask_token_id:
                    continue
                clean_ids.append(tid)
            token_id_lists.append(clean_ids)
            decoded = self.tokenizer.decode(clean_ids)
            sequences.append(decoded or '')
            is_valid_list.append(decoded is not None and self.tokenizer.is_valid(decoded))

        return GenerationOutput(
            sequences=sequences,
            token_ids=token_id_lists,
            is_valid=is_valid_list,
        )
