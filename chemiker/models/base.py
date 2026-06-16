"""
Base generator interface and model registry.

All generative models must subclass BaseGenerator and implement
forward() and generate().
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Type

import torch
import torch.nn as nn
from loguru import logger

from chemiker.tokenizers.base import BaseTokenizer
from chemiker.config import ModelConfig, GenerationConfig


@dataclass
class GenerationOutput:
    """Container for generation results."""
    sequences: List[str]
    token_ids: List[List[int]]
    log_probs: Optional[List[List[float]]] = None
    is_valid: List[bool] = field(default_factory=list)


class BaseGenerator(ABC, nn.Module):
    """
    Abstract base class for molecular generators.

    Subclasses must implement:
        forward(batch) -> Dict with at least 'loss'
        generate(num_samples, ...) -> GenerationOutput
    """

    def __init__(self, config: ModelConfig, tokenizer: BaseTokenizer):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer

    @abstractmethod
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.

        Args:
            batch: Dictionary from MolecularDataset.__getitem__
                   Must contain 'input_ids', 'attention_mask', 'labels'

        Returns:
            Dictionary with at least {'loss': scalar_tensor}
        """
        ...

    @abstractmethod
    def generate(
        self,
        num_samples: int,
        generation_config: Optional[GenerationConfig] = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Generate novel molecular sequences.

        Args:
            num_samples: Number of molecules to generate
            generation_config: Sampling parameters

        Returns:
            GenerationOutput
        """
        ...

    def save(self, path: str) -> None:
        """Save model weights and config."""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config.model_dump(),
        }, path)
        logger.info(f'Model saved to {path}')

    @classmethod
    def load(cls, path: str, tokenizer: BaseTokenizer, **kwargs) -> 'BaseGenerator':
        """Load model weights and config."""
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        config = ModelConfig(**checkpoint['config'])
        model = cls(config, tokenizer, **kwargs)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f'Model loaded from {path}')
        return model

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


# ============================================================================
# Model Registry
# ============================================================================

class ModelRegistry:
    """
    Central registry for generative model classes.

    Usage::

        @ModelRegistry.register('transformer')
        class TransformerGenerator(BaseGenerator):
            ...

        model = ModelRegistry.create('transformer', config, tokenizer)
    """

    _registry: Dict[str, Type[BaseGenerator]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a model class."""
        def decorator(model_cls: Type[BaseGenerator]):
            cls._registry[name] = model_cls
            return model_cls
        return decorator

    @classmethod
    def create(cls, name: str, config: ModelConfig, tokenizer: BaseTokenizer, **kwargs) -> BaseGenerator:
        """Instantiate a registered model by name."""
        if name not in cls._registry:
            available = ', '.join(cls._registry.keys()) or '(none)'
            raise ValueError(f'Unknown model \'{name}\'. Available: {available}')
        return cls._registry[name](config, tokenizer, **kwargs)

    @classmethod
    def list_available(cls) -> List[str]:
        return list(cls._registry.keys())
