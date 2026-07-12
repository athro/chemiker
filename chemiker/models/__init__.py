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


def load_generator(checkpoint_path: str, tokenizer: BaseTokenizer, **kwargs) -> BaseGenerator:
    """
    Load a checkpoint and instantiate the correct generator class.

    Dispatches on the checkpoint's saved ``config.model_type`` via the
    ``ModelRegistry`` (falls back to ``'transformer'`` when the field is absent
    — e.g. legacy AR checkpoints). This is the single shared-code change that
    lets ``scripts/generate.py`` / ``scripts/generate_topk.py`` load *any*
    registered generator (AR transformer, diffusion, ...) through one call.

    The AR (``transformer``) path is byte-identical to the previous
    ``TransformerGenerator.load(...)``: same class, same weights, same config.
    """
    import torch

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model_type = checkpoint.get('config', {}).get('model_type', 'transformer')
    if model_type not in ModelRegistry.list_available():
        model_type = 'transformer'
    model_cls = ModelRegistry._registry[model_type]
    return model_cls.load(checkpoint_path, tokenizer, **kwargs)
