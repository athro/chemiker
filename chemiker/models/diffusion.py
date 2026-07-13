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

        # Guard the position-embedding table on the CPU side. Without this, an
        # over-long sequence (T > num_positions) indexes the position embedding
        # out of range and only surfaces as an *async* CUDA device-side assert
        # (indexSelectLargeIndex: srcIndex < srcSelectDimSize) whose reported
        # line is misleading. Fail loudly and precisely instead.
        num_positions = self.position_embedding.num_embeddings
        if T > num_positions:
            raise ValueError(
                f'sequence length T={T} exceeds position-embedding capacity '
                f'({num_positions}); the diffusion sampler must not request a '
                f'sequence longer than the model\'s max_seq_length.'
            )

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
        num_sampling_steps: Optional[int] = None,
        **kwargs,
    ) -> GenerationOutput:
        """Generate via the MDLM absorbing-state reverse process.

        This is a proper masked-diffusion (MDLM) sampler, consistent with the
        ``t ~ U(0, 1]`` absorbing-mask training objective in :meth:`forward`:

        * Start from a **fully ``<MASK>``** sequence (t = 1).
        * March the continuous diffusion time down a schedule
          ``t = 1 -> 0`` over ``num_sampling_steps`` (``S``) steps. At each step
          the denoiser predicts the clean-token distribution at every currently
          masked position; a token is committed there with the MDLM reverse
          posterior "unmask" probability

              p_unmask = (alpha_s - alpha_t) / (1 - alpha_t)

          where ``alpha`` is the survival (non-mask) probability of the linear
          absorbing schedule ``alpha(t) = 1 - t``, ``t`` is the current time and
          ``s < t`` the next (smaller) time. Committed positions sample the
          predicted token (temperature / top-k / top-p applied); already-unmasked
          positions are **frozen** (absorbing state is terminal — MDLM never
          re-masks). This matches how corruption was applied during training
          (each position independently absorbed to ``<MASK>`` with probability
          ``t``), so the reverse chain reflects the model, not a decoder hack.
        * A final cleanup step forces any residual ``<MASK>`` to its argmax
          prediction, so the output is **guaranteed MASK-free**.

        ``num_sampling_steps`` (a.k.a. the pinned sampler step count for the
        cost comparison) defaults to ``min(num_diffusion_steps, 128)``; more
        steps = finer schedule = higher quality but linearly higher sampling
        cost (diffusion's ~10x cost lever — pin + report it).
        """
        cfg = generation_config or GenerationConfig()
        device = self.device
        self.eval()

        # Never build a sequence longer than the denoiser's position-embedding
        # table (config.max_seq_length). The AR sampler slices its context to
        # ``max_seq_length``; the diffusion sampler generates in place, so it
        # must instead CLAMP the requested length. A caller that asks for a
        # longer ``max_length`` (e.g. a 128-token eval driver against a model
        # trained at max_seq_length=92) would otherwise index the position
        # embedding out of range -> async CUDA device-side assert.
        max_positions = self.denoiser.position_embedding.num_embeddings
        seq_len = cfg.max_length or max_positions
        if seq_len > max_positions:
            logger.warning(
                f'requested max_length={seq_len} exceeds model max_seq_length='
                f'{max_positions}; clamping generated sequence length to '
                f'{max_positions}.'
            )
            seq_len = max_positions
        end_id = self.tokenizer.vocabulary.end_id
        pad_id = self.tokenizer.vocabulary.pad_id
        vocab_size = self.tokenizer.vocab_size

        S = num_sampling_steps or min(self.noise_schedule.num_steps, 128)
        S = max(1, int(S))

        # Continuous-time grid t = 1 -> 0 (linear absorbing schedule alpha(t)=1-t).
        # times[k] is t at step k; times[k+1] = s (the next, smaller time).
        times = torch.linspace(1.0, 0.0, S + 1, device=device)

        # Start fully masked (t = 1 => alpha = 0 => every position absorbed).
        x = torch.full(
            (num_samples, seq_len), self.mask_token_id, dtype=torch.long, device=device
        )

        num_steps = self.noise_schedule.num_steps

        def _predict(cur_x: torch.Tensor, t_scalar: float) -> torch.Tensor:
            """Denoiser logits at the given continuous time (masked over <MASK>)."""
            t_idx = int(round(t_scalar * (num_steps - 1)))
            t_idx = max(0, min(num_steps - 1, t_idx))
            t_vec = torch.full((cur_x.size(0),), t_idx, dtype=torch.long, device=device)
            logits = self.denoiser(cur_x, t_vec)
            # Never emit the absorbing <MASK> token as a *prediction*.
            logits[..., self.mask_token_id] = float('-inf')
            return logits

        def _sample_tokens(logits: torch.Tensor) -> torch.Tensor:
            """Temperature / top-k / top-p sampling over the last dim -> (B, T)."""
            B, T, V = logits.shape
            flat = logits.reshape(B * T, V)
            if cfg.temperature and cfg.temperature != 1.0:
                flat = flat / cfg.temperature
            if cfg.top_k and cfg.top_k > 0:
                k = min(cfg.top_k, V)
                kth = torch.topk(flat, k, dim=-1).values[:, -1:]
                flat = flat.masked_fill(flat < kth, float('-inf'))
            if 0 < cfg.top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(flat, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                cumsum = torch.cumsum(probs, dim=-1)
                remove = (cumsum - probs) >= cfg.top_p
                sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
                flat = sorted_logits.scatter(1, sorted_idx, sorted_logits)
            probs = F.softmax(flat, dim=-1)
            # Guard the degenerate all -inf row (can happen with aggressive top-p).
            bad = ~torch.isfinite(probs).all(dim=-1) | (probs.sum(-1) <= 0)
            if bad.any():
                probs[bad] = 1.0 / V
            return torch.multinomial(probs, 1).view(B, T)

        for k in range(S):
            t = float(times[k].item())
            s = float(times[k + 1].item())
            alpha_t = 1.0 - t
            alpha_s = 1.0 - s

            mask = (x == self.mask_token_id)
            if not mask.any():
                break

            logits = _predict(x, t)
            predicted = _sample_tokens(logits)

            # MDLM reverse-posterior unmask probability for a masked position.
            denom = max(1.0 - alpha_t, 1e-8)
            p_unmask = (alpha_s - alpha_t) / denom
            p_unmask = min(max(p_unmask, 0.0), 1.0)

            if s <= 0.0:
                # Final step: commit ALL remaining masked positions.
                commit = mask
            else:
                rand = torch.rand_like(x, dtype=torch.float)
                commit = mask & (rand < p_unmask)
            x = torch.where(commit, predicted, x)

        # Safety net: force any residual <MASK> to its (temperature-free) argmax,
        # so the returned sequences are GUARANTEED to contain no <MASK>.
        residual = (x == self.mask_token_id)
        if residual.any():
            logits = _predict(x, 0.0)
            argmax = logits.argmax(dim=-1)
            x = torch.where(residual, argmax, x)

        assert not (x == self.mask_token_id).any(), 'residual <MASK> after sampling'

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
