"""
GPT-style autoregressive transformer for molecular generation.

Architecture: token embedding + positional embedding -> N x TransformerDecoderBlock -> LM head
Training: next-token prediction (cross-entropy)
Sampling: temperature, top-k, top-p (nucleus)
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from chemiker.config import ModelConfig, GenerationConfig
from chemiker.tokenizers.base import BaseTokenizer, Vocabulary
from chemiker.models.base import BaseGenerator, GenerationOutput, ModelRegistry


# ============================================================================
# Building Blocks
# ============================================================================

class CausalSelfAttention(nn.Module):
    """Multi-head causal (masked) self-attention."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float, max_seq_length: int):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask
        self.register_buffer(
            'causal_mask',
            torch.tril(torch.ones(max_seq_length, max_seq_length)).unsqueeze(0).unsqueeze(0),
        )

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask
        attn = attn.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))

        # Apply padding mask if provided
        if attention_mask is not None:
            # attention_mask: (B, T) -> (B, 1, 1, T)
            padding_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(padding_mask == 0, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class TransformerBlock(nn.Module):
    """Pre-norm transformer decoder block."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float,
                 max_seq_length: int, feedforward_dim: Optional[int] = None):
        super().__init__()
        ff_dim = feedforward_dim or (4 * hidden_dim)

        self.ln1 = nn.LayerNorm(hidden_dim)
        self.attn = CausalSelfAttention(hidden_dim, num_heads, dropout, max_seq_length)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask)
        x = x + self.mlp(self.ln2(x))
        return x


# ============================================================================
# Transformer Generator
# ============================================================================

@ModelRegistry.register('transformer')
class TransformerGenerator(BaseGenerator):
    """
    GPT-style autoregressive molecular generator.

    Generates SMILES (or SELFIES) token-by-token using a stack of
    causal transformer decoder blocks.
    """

    def __init__(self, config: ModelConfig, tokenizer: BaseTokenizer):
        super().__init__(config, tokenizer)

        vocab_size = tokenizer.vocab_size
        hidden_dim = config.hidden_dim
        max_seq = config.max_seq_length
        ff_dim = config.feedforward_dim or (4 * hidden_dim)

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.position_embedding = nn.Embedding(max_seq, hidden_dim)
        self.drop = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_dim, config.num_heads, config.dropout, max_seq, ff_dim
            )
            for _ in range(config.num_layers)
        ])

        self.ln_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        logger.info(
            f'TransformerGenerator: {self.num_parameters:,} parameters, '
            f'vocab={vocab_size}, d={hidden_dim}, layers={config.num_layers}, '
            f'heads={config.num_heads}'
        )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    # ---------------------------------------------------------------- forward

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Training forward pass with next-token prediction loss.

        Expects batch keys: 'input_ids', 'attention_mask', 'labels'
        """
        input_ids = batch['input_ids']          # (B, T)
        attention_mask = batch.get('attention_mask')  # (B, T) or None
        labels = batch.get('labels')             # (B, T) or None

        B, T = input_ids.shape
        device = input_ids.device

        positions = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)

        x = self.drop(
            self.token_embedding(input_ids) + self.position_embedding(positions)
        )

        for block in self.blocks:
            x = block(x, attention_mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab)

        result = {'logits': logits}

        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
            result['loss'] = loss

        return result

    # --------------------------------------------------------------- generate

    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        generation_config: Optional[GenerationConfig] = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Autoregressive generation with temperature, top-k, top-p sampling.
        """
        cfg = generation_config or GenerationConfig()
        device = self.device
        self.eval()

        # RAG-INTEGRATION POINT (Task 3, see docs/ROADMAP.md):
        # To make generation retrieval-conditioned, a retriever would supply
        # context here (e.g. embeddings of molecules similar to a query/seed).
        # That context would then bias `next_logits` below via the tunable
        # RAGConfig.alpha:  next_logits = (1 - alpha) * next_logits + alpha * retrieval_bias.
        # Kept out of the base TransformerGenerator; a RAGConditionedGenerator
        # will wrap this model + a Retriever.

        start_id = self.tokenizer.vocabulary.start_id
        end_id = self.tokenizer.vocabulary.end_id
        pad_id = self.tokenizer.vocabulary.pad_id

        # Start with START token
        generated = torch.full(
            (num_samples, 1), start_id, dtype=torch.long, device=device
        )
        finished = torch.zeros(num_samples, dtype=torch.bool, device=device)
        all_log_probs = [[] for _ in range(num_samples)]

        for _ in range(cfg.max_length - 1):
            # Truncate context if exceeding max sequence length
            context = generated[:, -self.config.max_seq_length:]

            logits = self.forward({'input_ids': context})['logits']
            next_logits = logits[:, -1, :]  # (B, vocab)

            # Temperature
            if cfg.temperature != 1.0:
                next_logits = next_logits / cfg.temperature

            # Top-k filtering
            if cfg.top_k > 0:
                top_k = min(cfg.top_k, next_logits.size(-1))
                values, _ = torch.topk(next_logits, top_k)
                next_logits[next_logits < values[:, -1:]] = float('-inf')

            # Top-p (nucleus) filtering
            if 0 < cfg.top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                # Remove tokens with cumulative probability above top_p
                remove_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= cfg.top_p
                sorted_logits[remove_mask] = float('-inf')
                # Scatter back
                next_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

            probs = F.softmax(next_logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Log probs
            token_log_probs = torch.log(
                probs.gather(1, next_tokens) + 1e-10
            ).squeeze(-1)

            for i in range(num_samples):
                if not finished[i]:
                    all_log_probs[i].append(token_log_probs[i].item())

            # Replace finished sequences' next token with PAD
            next_tokens[finished] = pad_id
            generated = torch.cat([generated, next_tokens], dim=1)

            # Check for END token
            finished = finished | (next_tokens.squeeze(-1) == end_id)
            if finished.all():
                break

        # Decode sequences
        sequences = []
        token_id_lists = []
        is_valid = []

        for i in range(num_samples):
            ids = generated[i].tolist()
            # Strip special tokens
            clean_ids = []
            for tid in ids:
                if tid == start_id:
                    continue
                if tid == end_id:
                    break
                if tid == pad_id:
                    continue
                clean_ids.append(tid)

            token_id_lists.append(clean_ids)
            decoded = self.tokenizer.decode(clean_ids)
            sequences.append(decoded or '')
            is_valid.append(decoded is not None and self.tokenizer.is_valid(decoded))

        return GenerationOutput(
            sequences=sequences,
            token_ids=token_id_lists,
            log_probs=all_log_probs,
            is_valid=is_valid,
        )
