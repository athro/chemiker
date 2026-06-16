"""
Training callbacks: checkpointing, early stopping, logging.
"""

from abc import ABC
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger


class BaseCallback(ABC):
    """Abstract callback with hooks called during training."""

    def on_train_start(self, trainer: Any) -> None:
        pass

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        pass

    def on_step(self, trainer: Any, step: int, metrics: Dict[str, float]) -> None:
        pass

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: Dict[str, float]) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass


class LoggingCallback(BaseCallback):
    """Log metrics to console via loguru."""

    def __init__(self, log_every_n_steps: int = 100):
        self.log_every_n_steps = log_every_n_steps

    def on_step(self, trainer: Any, step: int, metrics: Dict[str, float]) -> None:
        if step % self.log_every_n_steps == 0:
            loss_str = ', '.join(f'{k}={v:.4f}' for k, v in metrics.items())
            logger.info(f'Step {step}: {loss_str}')

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: Dict[str, float]) -> None:
        loss_str = ', '.join(f'{k}={v:.4f}' for k, v in metrics.items())
        logger.info(f'Epoch {epoch} complete: {loss_str}')


class CheckpointCallback(BaseCallback):
    """Save model checkpoints."""

    def __init__(
        self,
        checkpoint_dir: str = './checkpoints',
        save_every_n_epochs: int = 1,
        save_best: bool = True,
        monitor: str = 'val_loss',
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_n_epochs = save_every_n_epochs
        self.save_best = save_best
        self.monitor = monitor
        self.best_value: Optional[float] = None

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: Dict[str, float]) -> None:
        if epoch % self.save_every_n_epochs == 0:
            path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pt'
            trainer.model.save(str(path))

        if self.save_best and self.monitor in metrics:
            current = metrics[self.monitor]
            if self.best_value is None or current < self.best_value:
                self.best_value = current
                path = self.checkpoint_dir / 'best_model.pt'
                trainer.model.save(str(path))
                logger.info(f'New best model ({self.monitor}={current:.4f}) saved to {path}')


class EarlyStoppingCallback(BaseCallback):
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 5, monitor: str = 'val_loss', min_delta: float = 1e-4):
        self.patience = patience
        self.monitor = monitor
        self.min_delta = min_delta
        self.best_value: Optional[float] = None
        self.counter = 0

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: Dict[str, float]) -> None:
        if self.monitor not in metrics:
            return

        current = metrics[self.monitor]
        if self.best_value is None or current < self.best_value - self.min_delta:
            self.best_value = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                logger.info(
                    f'Early stopping triggered: {self.monitor} did not improve '
                    f'for {self.patience} epochs (best={self.best_value:.4f})'
                )
                trainer.should_stop = True
