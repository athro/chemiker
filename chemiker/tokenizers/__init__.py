"""
Tokenizer registry and factory.

Usage::

    from chemiker.tokenizers import get_tokenizer

    tok = get_tokenizer('smiles')
    seq = tok.encode('CCO')
"""

from chemiker.tokenizers.base import (
    BaseTokenizer,
    TokenizerRegistry,
    Vocabulary,
    TokenizedSequence,
)

# Import concrete implementations so they auto-register
from chemiker.tokenizers.smiles import SMILESTokenizer  # noqa: F401

try:
    from chemiker.tokenizers.selfies import SELFIESTokenizer  # noqa: F401
except ImportError:
    pass  # selfies not installed


def get_tokenizer(name: str, **kwargs) -> BaseTokenizer:
    """
    Create a tokenizer by name.

    Args:
        name: Registered tokenizer name ('smiles', 'selfies', ...)
        **kwargs: Passed to the tokenizer constructor

    Returns:
        A BaseTokenizer instance
    """
    return TokenizerRegistry.create(name, **kwargs)
