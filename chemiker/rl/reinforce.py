"""
REINVENT-style policy-gradient fine-tuning for molecular generators.

Loss (per sampled molecule):
    augmented = logP_prior + sigma * reward
    loss      = mean( (augmented - logP_agent)^2 )

The prior (frozen copy of the Stage-1 base) keeps the agent close to valid
chemistry while the reward pulls it toward the objectives. Sequence log-likelihoods
are recomputed with gradients via a teacher-forced forward pass, since
`generate()` runs under no_grad.
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from rdkit import Chem

from chemiker.config import GenerationConfig, RLOptimizationConfig
from chemiker.models.base import BaseGenerator
from chemiker.rl.reward import RewardFunction


def _canonical(smiles: str) -> Optional[str]:
    """Canonical SMILES for de-duplicating generated molecules (None if invalid)."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:
        return None


def sequence_log_probs(
    model: BaseGenerator,
    token_id_lists: List[List[int]],
    device: torch.device,
    max_seq_length: int,
) -> torch.Tensor:
    """
    Total log-likelihood of each (clean) token sequence under `model`.

    Wraps each sequence with START/END, teacher-forces a forward pass, and sums
    log p(token_{t+1} | tokens_<=t) over real positions. Differentiable iff the
    model's parameters require grad.
    """
    vocab = model.tokenizer.vocabulary
    start, end, pad = vocab.start_id, vocab.end_id, vocab.pad_id

    seqs = [[start] + list(ids) + [end] for ids in token_id_lists]
    max_len = min(max(len(s) for s in seqs), max_seq_length)

    batch = torch.full((len(seqs), max_len), pad, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        s = s[:max_len]
        batch[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)

    logits = model.forward({'input_ids': batch})['logits']     # (B, L, V)
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)        # predict t+1 from t
    targets = batch[:, 1:]                                      # (B, L-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, L-1)
    mask = (targets != pad).float()
    return (tok_lp * mask).sum(dim=1)                          # (B,)


class MolecularRLTrainer:
    """REINVENT-style fine-tuner: an `agent` optimized against a frozen `prior`."""

    def __init__(
        self,
        agent: BaseGenerator,
        prior: BaseGenerator,
        reward_fn: RewardFunction,
        opt_config: RLOptimizationConfig,
        device: torch.device,
    ):
        self.agent = agent.to(device)
        self.prior = prior.to(device)
        self.reward_fn = reward_fn
        self.cfg = opt_config
        self.device = device

        # Freeze the prior.
        self.prior.eval()
        for p in self.prior.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(self.agent.parameters(), lr=opt_config.learning_rate)
        self.max_seq_length = opt_config.max_length or agent.config.max_seq_length
        self.history: List[Dict[str, float]] = []
        # Cumulative set of distinct valid molecules generated over the whole run
        # (RL stages "see" generated, not sampled, molecules — hence canonical SMILES).
        self.seen_smiles: set = set()

    def _gen_config(self) -> GenerationConfig:
        return GenerationConfig(
            temperature=self.cfg.temperature, top_k=self.cfg.top_k, top_p=self.cfg.top_p,
            max_length=self.max_seq_length, num_samples=self.cfg.batch_size,
        )

    @torch.no_grad()
    def evaluate(self, num_samples: int = 200) -> Dict[str, float]:
        self.agent.eval()
        gen = self.agent.generate(num_samples=num_samples, generation_config=self._gen_config())
        return self.reward_fn.evaluate(gen.sequences)

    def train(self, steps: Optional[int] = None) -> List[Dict[str, float]]:
        steps = steps or self.cfg.steps
        sigma = self.cfg.sigma
        logger.info(f'RL fine-tuning: {steps} steps, batch={self.cfg.batch_size}, '
                    f'sigma={sigma}, lr={self.cfg.learning_rate}, device={self.device}')

        for step in range(1, steps + 1):
            self.agent.eval()  # disable dropout; grads still flow

            # 1. Sample a batch (no grad) -> token ids + SMILES.
            with torch.no_grad():
                gen = self.agent.generate(
                    num_samples=self.cfg.batch_size, generation_config=self._gen_config()
                )

            # 2. Reward.
            rewards = self.reward_fn(gen.sequences)
            reward_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)

            # 3. Differentiable agent log-probs + frozen prior log-probs.
            agent_lp = sequence_log_probs(self.agent, gen.token_ids, self.device, self.max_seq_length)
            with torch.no_grad():
                prior_lp = sequence_log_probs(self.prior, gen.token_ids, self.device, self.max_seq_length)

            # 4. REINVENT augmented-likelihood loss.
            augmented = prior_lp + sigma * reward_t
            loss = torch.pow(augmented - agent_lp, 2).mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
            self.optimizer.step()

            # Unique generated-molecule tracking (valid, canonical) per step + cumulative.
            step_smiles = {
                cs for s, v in zip(gen.sequences, gen.is_valid) if v
                for cs in (_canonical(s),) if cs
            }
            new_unique = len(step_smiles - self.seen_smiles)
            self.seen_smiles |= step_smiles

            rec = {
                'step': step,
                'loss': float(loss.item()),
                'mean_reward': float(rewards.mean()),
                'max_reward': float(rewards.max()),
                'frac_nonzero': float((rewards > 0).mean()),
                'uniq_step': len(step_smiles),
                'uniq_new': new_unique,
                'uniq_total': len(self.seen_smiles),
            }
            self.history.append(rec)
            if step % self.cfg.log_every == 0 or step == 1:
                logger.info(f'RL step {step}/{steps} | loss={rec["loss"]:.3f} | '
                            f'mean_reward={rec["mean_reward"]:.3f} | '
                            f'max_reward={rec["max_reward"]:.3f} | '
                            f'frac>0={rec["frac_nonzero"]:.2f} | '
                            f'uniq_gen[step={rec["uniq_step"]} '
                            f'new={rec["uniq_new"]} total={rec["uniq_total"]}]')

        logger.info(f'RL unique generated molecules (valid, canonical) over '
                    f'{steps} steps: {len(self.seen_smiles):,}')
        return self.history
