"""
Model-agnostic training loop for molecular generators.

Supports pretraining, fine-tuning, mixed precision, gradient clipping,
and a callback system.
"""

from typing import Callable, Dict, List, Optional
import math
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from loguru import logger

from chemiker.config import TrainingConfig
from chemiker.models.base import BaseGenerator
from chemiker.training.callbacks import BaseCallback, LoggingCallback

VALID_LR_SCHEDULES = ('flat', 'cosine', 'linear')


def build_lr_lambda(warmup_steps: int, schedule: str = 'flat',
                    decay_steps: int = 0, min_ratio: float = 0.0) -> Callable[[int], float]:
    """Return a pure ``step -> LR multiplier`` for :class:`~torch.optim.lr_scheduler.LambdaLR`.

    Contract (B1; ``base_lr`` = the optimizer LR, so the multiplier is a fraction of it):
      * ``step < warmup_steps``: linear warmup ``step/warmup_steps`` (0 at step 0, 1 at
        the warmup boundary).
      * ``step >= warmup_steps``:
          - ``flat`` (or ``decay_steps <= 0``): constant ``1.0`` (today's behaviour).
          - ``cosine``: ``min_ratio + (1-min_ratio)*0.5*(1+cos(pi*p))``
          - ``linear``: ``1 - (1-min_ratio)*p``
        where ``p = clamp((step-warmup)/decay_steps, 0, 1)`` -- so the multiplier is
        ``1.0`` at the warmup boundary, ``min_ratio`` at ``warmup+decay_steps``, and is
        HELD at the ``min_ratio`` floor beyond that (never negative, never > 1).

    Validates its arguments so a bad CLI/config value fails loud at construction.
    """
    warmup_steps = int(warmup_steps)
    decay_steps = int(decay_steps)
    if schedule not in VALID_LR_SCHEDULES:
        raise ValueError(f'lr_schedule {schedule!r} not in {VALID_LR_SCHEDULES}')
    if warmup_steps < 0:
        raise ValueError(f'warmup_steps must be >= 0, got {warmup_steps}')
    if decay_steps < 0:
        raise ValueError(f'lr_decay_steps must be >= 0, got {decay_steps}')
    if not (0.0 <= min_ratio <= 1.0):
        raise ValueError(f'lr_min_ratio must be in [0,1], got {min_ratio}')

    decaying = schedule in ('cosine', 'linear') and decay_steps > 0

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        if not decaying:
            return 1.0
        p = (step - warmup_steps) / decay_steps
        if p >= 1.0:
            return min_ratio
        if p <= 0.0:
            return 1.0
        if schedule == 'cosine':
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        return 1.0 - (1.0 - min_ratio) * p          # linear

    return lr_lambda


class Trainer:
    """
    Generic trainer that works with any BaseGenerator subclass.

    The model only needs to implement forward(batch) -> {'loss': ...}.
    """

    def __init__(
        self,
        config: TrainingConfig,
        callbacks: Optional[List[BaseCallback]] = None,
    ):
        self.config = config
        self.callbacks = callbacks or [LoggingCallback(config.log_every_n_steps)]
        self.should_stop = False
        # When True and >1 CUDA GPU is visible, the forward/backward pass is
        # replicated across GPUs via nn.DataParallel. `self.model` stays the
        # unwrapped module (so save/generate are unaffected); only the per-step
        # compute is parallelised. Set by the caller before train().
        self.data_parallel = False

        # Will be set during train()
        self.model: Optional[BaseGenerator] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
        self.scaler: Optional[GradScaler] = None
        self.global_step = 0

    def _setup_optimizer(self, model: BaseGenerator, lr: Optional[float] = None):
        lr = lr or self.config.learning_rate
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=self.config.weight_decay,
        )

        schedule = getattr(self.config, 'lr_schedule', 'flat')
        decay_steps = int(getattr(self.config, 'lr_decay_steps', 0))
        min_ratio = float(getattr(self.config, 'lr_min_ratio', 0.0))
        needs_decay = schedule in ('cosine', 'linear') and decay_steps > 0
        # Exact back-compat: with warmup and a flat schedule this is the old
        # warmup-then-1.0 curve; with neither warmup nor decay there is NO scheduler
        # (constant LR), byte-identical to before.
        if self.config.warmup_steps > 0 or needs_decay:
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                build_lr_lambda(self.config.warmup_steps, schedule, decay_steps, min_ratio))
        else:
            self.scheduler = None

        if self.config.use_amp and torch.cuda.is_available():
            self.scaler = GradScaler()
        else:
            self.scaler = None

    def _call_callbacks(self, hook: str, **kwargs):
        for cb in self.callbacks:
            getattr(cb, hook)(self, **kwargs)

    def _train_epoch(
        self,
        model: BaseGenerator,
        train_loader: DataLoader,
        device: torch.device,
    ) -> float:
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            use_amp = self.scaler is not None
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(batch)
                # .mean() reduces the per-GPU loss vector that DataParallel
                # returns; a no-op for the single-GPU scalar case.
                loss = outputs['loss'].mean()
                loss = loss / self.config.gradient_accumulation_steps

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.gradient_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.gradient_clip)
                    self.optimizer.step()

                self.optimizer.zero_grad()

                if self.scheduler is not None:
                    self.scheduler.step()

                self.global_step += 1

            actual_loss = loss.item() * self.config.gradient_accumulation_steps
            total_loss += actual_loss
            num_batches += 1

            self._call_callbacks(
                'on_step', step=self.global_step,
                metrics={'train_loss': actual_loss},
            )

            # HARD optimizer-step cap (Gate-3 #4): stop EXACTLY at max_updates, mid-epoch,
            # so the run never overshoots by up to one round's worth of updates.
            max_updates = int(getattr(self.config, 'max_updates', 0) or 0)
            if max_updates > 0 and self.global_step >= max_updates:
                self.should_stop = True
                break

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _evaluate(
        self,
        model: BaseGenerator,
        val_loader: DataLoader,
        device: torch.device,
    ) -> float:
        model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in val_loader:
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            outputs = model(batch)
            total_loss += outputs['loss'].mean().item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def train(
        self,
        model: BaseGenerator,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        device: Optional[torch.device] = None,
        reset_optimizer: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Full training loop.

        Args:
            model: A BaseGenerator instance
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            epochs: Override config epochs
            device: Override device
            reset_optimizer: If False, keep the existing optimizer/scheduler/
                global_step across calls (used for streaming/resampled training
                so Adam state and LR warmup carry over between data chunks).

        Returns:
            Dictionary of metric history
        """
        epochs = epochs or self.config.epochs
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = model
        model = model.to(device)
        if reset_optimizer or self.optimizer is None:
            self._setup_optimizer(model)
        self.should_stop = False

        # Optional single-process multi-GPU. The optimizer is built on the
        # unwrapped model's parameters (shared with DataParallel.module), so
        # gradients land on the same tensors; only forward/backward replicate.
        fwd_model = model
        if (self.data_parallel and device.type == 'cuda'
                and torch.cuda.device_count() > 1):
            fwd_model = nn.DataParallel(model)
            logger.info(f'DataParallel across {torch.cuda.device_count()} GPUs '
                        f'(effective batch split per step)')

        history = {'train_loss': [], 'val_loss': []}

        self._call_callbacks('on_train_start')
        logger.info(
            f'Starting training: {epochs} epochs, '
            f'device={device}, params={model.num_trainable_parameters:,}'
        )

        for epoch in range(1, epochs + 1):
            self._call_callbacks('on_epoch_start', epoch=epoch)
            t0 = time.time()

            train_loss = self._train_epoch(fwd_model, train_loader, device)
            history['train_loss'].append(train_loss)

            metrics = {'train_loss': train_loss}

            if val_loader is not None:
                val_loss = self._evaluate(fwd_model, val_loader, device)
                history['val_loss'].append(val_loss)
                metrics['val_loss'] = val_loss

            elapsed = time.time() - t0
            metrics['epoch_time'] = elapsed

            self._call_callbacks('on_epoch_end', epoch=epoch, metrics=metrics)

            if self.should_stop:
                logger.info(f'Training stopped early at epoch {epoch}')
                break

        self._call_callbacks('on_train_end')
        logger.info('Training complete')
        return history

    def fine_tune(
        self,
        model: BaseGenerator,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        lr: float = 1e-5,
        freeze_layers: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, List[float]]:
        """
        Fine-tune a pretrained model on a smaller dataset.

        Args:
            model: Pretrained BaseGenerator
            train_loader: Fine-tuning data loader
            val_loader: Validation data loader
            epochs: Number of fine-tuning epochs
            lr: Learning rate (typically lower than pretraining)
            freeze_layers: Number of initial transformer blocks to freeze
            device: Device

        Returns:
            Dictionary of metric history
        """
        if freeze_layers is not None and hasattr(model, 'blocks'):
            for i, block in enumerate(model.blocks):
                if i < freeze_layers:
                    for param in block.parameters():
                        param.requires_grad = False
            logger.info(f'Froze first {freeze_layers} layers')

        # Temporarily override learning rate
        original_lr = self.config.learning_rate
        self.config.learning_rate = lr

        history = self.train(model, train_loader, val_loader, epochs=epochs, device=device)

        self.config.learning_rate = original_lr

        # Unfreeze
        if freeze_layers is not None and hasattr(model, 'blocks'):
            for block in model.blocks:
                for param in block.parameters():
                    param.requires_grad = True

        return history
