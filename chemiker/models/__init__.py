"""
Generative model registry and factory.

Usage::

    from chemiker.models import get_model

    model = get_model('transformer', config.model, tokenizer)
"""

from chemiker.models.base import (
    BaseGenerator,
    GenerationOutput,
    ModelRegistry,
)
from chemiker.config import ModelConfig
from chemiker.tokenizers.base import BaseTokenizer

# Import concrete implementations so they auto-register
from chemiker.models.transformer import TransformerGenerator  # noqa: F401
from chemiker.models.vae import VAEGenerator  # noqa: F401
from chemiker.models.diffusion import DiffusionGenerator  # noqa: F401


def get_model(name: str, config: ModelConfig, tokenizer: BaseTokenizer, **kwargs) -> BaseGenerator:
    """Create a generative model by name."""
    return ModelRegistry.create(name, config, tokenizer, **kwargs)
