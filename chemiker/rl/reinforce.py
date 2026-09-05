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

import os
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from rdkit import Chem

RL_CKPT_FORMAT = 'chemiker-rl-ckpt-1'

# Predeclared runtime stop criteria (Pi blocker E). ANY trigger stops the run; the output is NOT
# promoted (the run ends INCOMPLETE). Thresholds are conservative + declared here, overridable.
DEFAULT_STOP_CRITERIA = {
    'min_validity': 0.05,        # batch valid-SMILES fraction below this = validity collapse
    'min_unique_frac': 0.02,     # distinct/valid fraction below this = diversity/mode collapse
    'max_abstain': 0.90,         # any term abstaining on > this fraction = oracle/DoA failure spike
    'reward_regression_frac': 0.4,  # mean_reward below this * running-best = endpoint regression
    'grace_steps': 5,            # collapse/regression triggers are armed only after this many steps
}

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
        # Provenance persisted in the checkpoint (Pi blocker B): recent generated samples and the
        # per-endpoint diagnostic history over time (15 terminal examples are NOT provenance).
        self._recent_samples: List[str] = []
        self._presentations: List[Dict] = []   # FULL per-presentation provenance (Pi item 4)
        self._endpoint_history: List[Dict] = []
        self._best_reward = None                # monitor state (persisted for resume — Pi item 2)
        self._samples_cap = 5000
        self._stop_requested = False
        self.last_complete = False        # set by train(): COMPLETE vs INCOMPLETE run
        self.stop_reason = None            # set by train() when a stop-criterion (blocker E) fires
        # Attested run identity (base/vocab/objectives/commit hashes), set by the caller before
        # training; stored in every checkpoint so --resume refuses an UNRELATED checkpoint (Pi A).
        self.run_identity: Optional[Dict] = None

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

    # ---- checkpoint / resume (Gate-3 runtime controls, Pi blocker 5) ----
    @staticmethod
    def _fsync(path):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _fsync_dir(path):
        d = os.open(os.path.dirname(os.path.abspath(str(path))) or '.', os.O_RDONLY)
        try:
            os.fsync(d)
        finally:
            os.close(d)

    _REQUIRED_KEYS = ('format', 'step', 'agent_state', 'optimizer_state')

    def save_checkpoint(self, path, step: int, *, complete: bool = False) -> None:
        """DURABLE checkpoint (Pi blocker B): write a fresh temp, flush+FSYNC the file, ROTATE the
        current good checkpoint to ``.prev`` (cheap rename — previous-generation preservation on a
        corrupt/torn new write), atomically replace, then fsync the directory. ``complete``
        distinguishes a run that finished all steps (COMPLETE) from a signal/wall stop (INCOMPLETE).
        Persists generated samples + per-endpoint history alongside the resume state."""
        path = str(path)
        tmp = path + '.tmp'
        prev = path + '.prev'
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        blob = {
            'format': RL_CKPT_FORMAT,
            'step': int(step),
            'complete': bool(complete),
            'identity': self.run_identity,
            'agent_state': self.agent.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'history': self.history,
            'endpoint_history': self._endpoint_history,
            'presentations': self._presentations,
            'samples': self._recent_samples,
            'best_reward': self._best_reward,            # monitor state (Pi item 2)
            'seen_smiles': list(self.seen_smiles),
            'rng': {'torch': torch.get_rng_state(), 'cuda': cuda_rng,
                    'numpy': np.random.get_state(), 'python': random.getstate()},
            'cfg': {'sigma': self.cfg.sigma, 'batch_size': self.cfg.batch_size,
                    'learning_rate': self.cfg.learning_rate, 'steps': self.cfg.steps},
        }
        if os.path.exists(tmp):
            os.remove(tmp)                              # stale temp from a killed prior write
        torch.save(blob, tmp)
        self._fsync(tmp)
        if os.path.exists(path):
            os.replace(path, prev)                      # keep the last good generation
        os.replace(tmp, path)
        self._fsync_dir(path)
        logger.info(f'RL checkpoint saved at step {step} ({"COMPLETE" if complete else "INCOMPLETE"}) '
                    f'-> {path}')

    def _load_blob(self, path):
        """torch.load + STRUCTURAL validation (Pi blocker B). Raises on truncated/foreign/missing-key."""
        b = torch.load(str(path), map_location=self.device, weights_only=False)
        if not isinstance(b, dict) or b.get('format') != RL_CKPT_FORMAT:
            raise ValueError(f'{path}: not a {RL_CKPT_FORMAT} checkpoint (got {getattr(b, "get", lambda k: None)("format") if isinstance(b, dict) else type(b)})')
        missing = [k for k in self._REQUIRED_KEYS if k not in b]
        if missing:
            raise ValueError(f'{path}: checkpoint missing keys {missing}')
        return b

    def load_checkpoint(self, path) -> int:
        """Restore agent/optimizer/history/samples/endpoint-history/seen-set/RNG; return the
        completed step. If the primary file is corrupt/truncated, FALL BACK to the ``.prev``
        generation (Pi blocker B), else fail loud."""
        path = str(path)
        try:
            b = self._load_blob(path)
        except Exception as e:
            prev = path + '.prev'
            if os.path.exists(prev):
                logger.warning(f'RL resume: primary checkpoint unusable ({e}); '
                               f'falling back to previous generation {prev}.')
                b = self._load_blob(prev)
            else:
                raise
        # Identity check (Pi A): refuse a checkpoint from a DIFFERENT run when both sides attest.
        if self.run_identity is not None and b.get('identity') is not None \
                and b['identity'] != self.run_identity:
            raise ValueError(
                f'checkpoint identity mismatch — refusing to resume an unrelated checkpoint.\n'
                f'  checkpoint: {b["identity"]}\n  current:    {self.run_identity}')
        self.agent.load_state_dict(b['agent_state'])
        self.optimizer.load_state_dict(b['optimizer_state'])
        self.history = list(b.get('history', []))
        self._endpoint_history = list(b.get('endpoint_history', []))
        self._presentations = list(b.get('presentations', []))
        self._recent_samples = list(b.get('samples', []))
        self._best_reward = b.get('best_reward')          # restore monitor state (Pi item 2)
        self.seen_smiles = set(b.get('seen_smiles', []))
        rng = b.get('rng') or {}
        try:
            if rng.get('torch') is not None:
                torch.set_rng_state(rng['torch'].cpu().to(torch.uint8))
            if rng.get('cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in rng['cuda']])
            if rng.get('numpy') is not None:
                np.random.set_state(rng['numpy'])
            if rng.get('python') is not None:
                random.setstate(rng['python'])
        except Exception as e:                       # RNG restore is best-effort
            logger.warning(f'RL resume: RNG restore skipped ({e})')
        step = int(b['step'])
        logger.info(f'RL resume: completed_step={step} ({"COMPLETE" if b.get("complete") else "INCOMPLETE"}), '
                    f'seen_smiles={len(self.seen_smiles):,}, history={len(self.history)}')
        return step

    def _check_triggers(self, rec, diag, step, crit):
        """Return a predeclared stop-trigger reason (Pi blocker E) or None. ANY reason -> the run
        stops INCOMPLETE and the output is not promoted."""
        if not np.isfinite(rec['loss']) or not np.isfinite(rec['mean_reward']):
            return f'non-finite loss/reward (loss={rec["loss"]}, mean_reward={rec["mean_reward"]})'
        if step <= crit['grace_steps']:
            return None
        if rec['validity'] < crit['min_validity']:
            return f'validity collapse ({rec["validity"]:.3f} < {crit["min_validity"]})'
        if rec['unique_frac'] < crit['min_unique_frac']:
            return f'diversity collapse ({rec["unique_frac"]:.3f} < {crit["min_unique_frac"]})'
        if self._best_reward is not None and rec['mean_reward'] < \
                crit['reward_regression_frac'] * self._best_reward:
            return (f'endpoint regression (mean_reward {rec["mean_reward"]:.3f} < '
                    f'{crit["reward_regression_frac"]} x running-best {self._best_reward:.3f})')
        for k, v in (diag or {}).items():
            if k.startswith('abstain_') and isinstance(v, (int, float)) and v > crit['max_abstain']:
                return f'abstention spike ({k}={v:.2f} > {crit["max_abstain"]})'
        return None

    def train(self, steps: Optional[int] = None, *, checkpoint_path=None,
              save_every: Optional[int] = None, max_wall_seconds: Optional[float] = None,
              start_step: int = 0, stop_criteria: Optional[Dict] = None) -> List[Dict[str, float]]:
        steps = steps or self.cfg.steps
        # Opt-in (the production command declares them; library default is OFF so plain
        # trainer use is unaffected). Pass DEFAULT_STOP_CRITERIA to arm the blocker-E triggers.
        self._stop_criteria = stop_criteria
        # keep a resume-restored monitor value; only initialise for a genuinely fresh run.
        if not hasattr(self, '_best_reward'):
            self._best_reward = None
        sigma = self.cfg.sigma
        if start_step >= steps:
            logger.info(f'RL already complete (start_step={start_step} >= steps={steps}); '
                        f'no further steps.')
            self.last_complete = True
            return self.history
        logger.info(f'RL fine-tuning: steps {start_step + 1}..{steps}, batch={self.cfg.batch_size}, '
                    f'sigma={sigma}, lr={self.cfg.learning_rate}, device={self.device}'
                    + (f', wall_cap={max_wall_seconds}s' if max_wall_seconds else '')
                    + (f', ckpt_every={save_every}->{checkpoint_path}' if (checkpoint_path and save_every) else ''))
        t0 = time.time()
        last_step, stopped_early, last_saved = start_step, False, None

        # SIGTERM/SIGINT -> checkpoint after the current step then stop INCOMPLETE (Pi blocker B).
        import signal as _signal
        self._stop_requested = False

        def _on_signal(signum, _frame):
            self._stop_requested = True
            logger.info(f'RL received signal {signum}; will checkpoint + stop after this step.')
        _old_handlers = {}
        for _sig in (_signal.SIGTERM, _signal.SIGINT):
            try:
                _old_handlers[_sig] = _signal.signal(_sig, _on_signal)
            except (ValueError, OSError):            # not the main thread -> skip (best-effort)
                pass

        try:
            self._train_loop(steps, sigma, start_step, t0, checkpoint_path, save_every,
                             max_wall_seconds)
        finally:
            for _sig, _h in _old_handlers.items():
                try:
                    _signal.signal(_sig, _h)
                except (ValueError, OSError):
                    pass
        return self.history

    def _train_loop(self, steps, sigma, start_step, t0, checkpoint_path, save_every,
                    max_wall_seconds):
        last_step, stopped_early, last_saved = start_step, False, None

        def _oom(e):
            return isinstance(e, getattr(torch.cuda, 'OutOfMemoryError', ())) or (
                isinstance(e, RuntimeError) and 'out of memory' in str(e).lower())

        for step in range(start_step + 1, steps + 1):
            last_step = step
            self.agent.eval()  # disable dropout; grads still flow

            # 1+2. Sample + SCORE ONCE via the full breakdowns (Pi item 4: one oracle pass drives
            # the reward, the per-presentation provenance AND the endpoint diagnostics). OOM or an
            # oracle/diagnostic failure here stops the run INCOMPLETE BEFORE any optimizer mutation
            # (Pi item 3) — the model is never mutated on a bad batch.
            try:
                with torch.no_grad():
                    gen = self.agent.generate(
                        num_samples=self.cfg.batch_size, generation_config=self._gen_config())
                bds = self.reward_fn._breakdowns(gen.sequences)
            except BaseException as e:
                reason = ('CUDA OOM (no fp32 fallback)' if _oom(e)
                          else f'oracle/generation failure: {type(e).__name__}: {e}')
                self.stop_reason = reason
                logger.warning(f'RL STOP at step {step} BEFORE optimizer step: {reason} — '
                               f'checkpointing INCOMPLETE, output NOT promoted.')
                if checkpoint_path and last_saved != start_step:
                    self.save_checkpoint(checkpoint_path, last_step - 1, complete=False)
                stopped_early = True
                break
            rewards = np.array([b.reward for b in bds], dtype=np.float32)
            reward_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)

            # per-PRESENTATION provenance (Pi item 4): step, raw SMILES, validity, reward, raw
            # endpoint values, AD factors, abstained terms — for EVERY presentation (incl invalids
            # and duplicates), not a deduped sorted sample.
            for s, b in zip(gen.sequences, bds):
                self._presentations.append({
                    'step': step, 'smiles': s, 'valid': bool(b.valid),
                    'constraints_ok': bool(b.constraints_ok), 'reward': float(b.reward),
                    'raw': {k: float(v) for k, v in b.raw.items()},
                    'ad': {k: float(v) for k, v in b.ad_factors.items()},
                    'abstained': list(b.abstained)})

            # unique-molecule tracking (valid, canonical).
            step_smiles = {cs for s, v in zip(gen.sequences, gen.is_valid) if v
                           for cs in (_canonical(s),) if cs}
            new_unique = len(step_smiles - self.seen_smiles)
            self.seen_smiles |= step_smiles
            n_batch = max(len(gen.sequences), 1)

            # 3. loss (forward with grad — allocates but does NOT mutate params yet).
            try:
                agent_lp = sequence_log_probs(self.agent, gen.token_ids, self.device,
                                              self.max_seq_length)
                with torch.no_grad():
                    prior_lp = sequence_log_probs(self.prior, gen.token_ids, self.device,
                                                  self.max_seq_length)
                loss = torch.pow((prior_lp + sigma * reward_t) - agent_lp, 2).mean()
                loss_val = float(loss.item())
            except BaseException as e:
                if not _oom(e):
                    raise
                self.stop_reason = 'CUDA OOM in loss (no fp32 fallback)'
                logger.warning(f'RL STOP at step {step} BEFORE optimizer step: {self.stop_reason}')
                if checkpoint_path and last_saved != start_step:
                    self.save_checkpoint(checkpoint_path, last_step - 1, complete=False)
                stopped_early = True
                break

            rec = {
                'step': step, 'loss': loss_val,
                'mean_reward': float(rewards.mean()) if len(rewards) else 0.0,
                'max_reward': float(rewards.max()) if len(rewards) else 0.0,
                'frac_nonzero': float((rewards > 0).mean()) if len(rewards) else 0.0,
                'validity': float(sum(bool(v) for v in gen.is_valid)) / n_batch,
                'unique_frac': len(step_smiles) / n_batch,
                'uniq_step': len(step_smiles), 'uniq_new': new_unique,
                'uniq_total': len(self.seen_smiles),
            }
            diag = None
            if step % self.cfg.log_every == 0 or step == 1:
                diag = self.reward_fn.aggregate_breakdowns(bds)     # reuse — no 2nd oracle pass
                self._endpoint_history.append(
                    {'step': step, **{k: v for k, v in diag.items()
                                      if k.startswith(('des_', 'abstain_', 'ad_'))
                                      or k in ('mean_reward', 'validity', 'constraints_ok',
                                               'n_active_objectives')}})

            # ENDPOINT-SPECIFIC STOP CHECK *BEFORE* THE OPTIMIZER MUTATION (Pi item 3): a bad batch
            # (non-finite loss/reward, validity/diversity collapse, abstention spike, regression)
            # stops the run WITHOUT corrupting the model with the offending gradient.
            trigger = self._check_triggers(rec, diag, step, self._stop_criteria) \
                if self._stop_criteria else None
            self.history.append(rec)
            if step % self.cfg.log_every == 0 or step == 1:
                logger.info(f'RL step {step}/{steps} | loss={rec["loss"]:.3f} | '
                            f'mean_reward={rec["mean_reward"]:.3f} | validity={rec["validity"]:.3f} | '
                            f'frac>0={rec["frac_nonzero"]:.2f} | uniq[step={rec["uniq_step"]} '
                            f'new={rec["uniq_new"]} total={rec["uniq_total"]}]')
            if trigger:
                self.stop_reason = trigger
                logger.warning(f'RL STOP TRIGGER at step {step} (pre-step): {trigger} — '
                               f'checkpointing INCOMPLETE, output NOT promoted.')
                if checkpoint_path:
                    self.save_checkpoint(checkpoint_path, step - 1, complete=False)  # pre-mutation
                stopped_early = True
                break

            # 4. mutate (OOM-guarded).
            try:
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
                self.optimizer.step()
            except BaseException as e:
                if not _oom(e):
                    raise
                self.stop_reason = 'CUDA OOM in backward/step (no fp32 fallback)'
                logger.warning(f'RL STOP at step {step}: {self.stop_reason} — checkpointing '
                               f'INCOMPLETE from the last clean step.')
                if checkpoint_path and last_saved is not None:
                    pass                # last cadence checkpoint is the clean resume point
                stopped_early = True
                break

            # monitor state (persisted for a deterministic, identity-complete resume — Pi item 2).
            if self._best_reward is None or rec['mean_reward'] > self._best_reward:
                self._best_reward = rec['mean_reward']

            # checkpoint cadence — mid-run checkpoints are INCOMPLETE (Pi blocker 5/B).
            if checkpoint_path and save_every and (step % save_every == 0):
                self.save_checkpoint(checkpoint_path, step, complete=False)
                last_saved = step
            # wall-clock cap: checkpoint + stop cleanly so --resume continues.
            if max_wall_seconds and (time.time() - t0) >= max_wall_seconds:
                logger.info(f'RL wall cap {max_wall_seconds}s reached at step {step} — '
                            f'checkpointing + stopping INCOMPLETE (resume with the resume launcher).')
                if checkpoint_path and last_saved != step:
                    self.save_checkpoint(checkpoint_path, step, complete=False)
                    last_saved = step
                stopped_early = True
                break
            # signal (SIGTERM/SIGINT): same INCOMPLETE stop-and-resume path.
            if self._stop_requested:
                logger.info(f'RL signal stop at step {step} — checkpointing INCOMPLETE.')
                if checkpoint_path and last_saved != step:
                    self.save_checkpoint(checkpoint_path, step, complete=False)
                    last_saved = step
                stopped_early = True
                break

        # Completion semantics (Pi blocker B): a run that finished every step is COMPLETE; a
        # signal/wall stop is INCOMPLETE. Always write a final marker checkpoint with the flag.
        complete = not stopped_early
        self.last_complete = complete
        if checkpoint_path and (complete or last_saved != last_step):
            self.save_checkpoint(checkpoint_path, last_step, complete=complete)
        logger.info(f'RL {"COMPLETE" if complete else "stopped INCOMPLETE"} at step {last_step}/'
                    f'{steps} | unique generated molecules (valid, canonical): '
                    f'{len(self.seen_smiles):,}')
