"""
Base tokenizer infrastructure: Vocabulary, TokenizedSequence, BaseTokenizer ABC, TokenizerRegistry.

New tokenizers are added by subclassing BaseTokenizer and registering via the registry.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Type
import json
from pathlib import Path
from loguru import logger


# ============================================================================
# Vocabulary
# ============================================================================

class Vocabulary:
    """
    Token-to-ID mapping with special tokens.

    Supports dynamic growth, persistence (save/load), and
    standard special tokens: PAD, START, END, UNK.
    """

    PAD_TOKEN = '<PAD>'
    START_TOKEN = '<START>'
    END_TOKEN = '<END>'
    UNK_TOKEN = '<UNK>'
    # Dedicated absorbing-state mask token for masked/discrete diffusion.
    # NOTE: this is *not* prepended with the other specials — it is appended on
    # demand via ``add_mask_token()`` so that the AR vocabulary and all existing
    # special / molecule token ids stay byte-identical (PAD=0, START=1, END=2,
    # UNK=3, ...). Only diffusion models opt in.
    MASK_TOKEN = '<MASK>'

    def __init__(self, tokens: Optional[List[str]] = None):
        """
        Args:
            tokens: Initial list of tokens. Special tokens are always prepended.
        """
        self._token_to_id: Dict[str, int] = {}
        self._id_to_token: Dict[int, str] = {}

        # Always add special tokens first
        for special in [self.PAD_TOKEN, self.START_TOKEN, self.END_TOKEN, self.UNK_TOKEN]:
            self._add(special)

        if tokens:
            for token in tokens:
                self._add(token)

    def _add(self, token: str) -> int:
        """Add a token (no-op if already present). Returns its ID."""
        if token not in self._token_to_id:
            idx = len(self._token_to_id)
            self._token_to_id[token] = idx
            self._id_to_token[idx] = token
        return self._token_to_id[token]

    def add_token(self, token: str) -> int:
        """Public method to add a single token. Returns its ID."""
        return self._add(token)

    def add_mask_token(self) -> int:
        """
        Add the dedicated ``<MASK>`` absorbing token (idempotent).

        Appended at the current end of the vocabulary, so it never shifts the
        existing special / molecule ids. Returns the mask id.
        """
        return self._add(self.MASK_TOKEN)

    @property
    def mask_id(self) -> int:
        """ID of the ``<MASK>`` token. Raises if it was never added."""
        if self.MASK_TOKEN not in self._token_to_id:
            raise KeyError(
                'No <MASK> token in this vocabulary. Call add_mask_token() '
                '(diffusion models do this at construction).'
            )
        return self._token_to_id[self.MASK_TOKEN]

    @property
    def has_mask_token(self) -> bool:
        return self.MASK_TOKEN in self._token_to_id

    def encode_token(self, token: str) -> int:
        """Map token to ID. Returns UNK ID for unknown tokens."""
        return self._token_to_id.get(token, self._token_to_id[self.UNK_TOKEN])

    def decode_id(self, token_id: int) -> str:
        """Map ID back to token. Returns UNK for unknown IDs."""
        return self._id_to_token.get(token_id, self.UNK_TOKEN)

    @property
    def pad_id(self) -> int:
        return self._token_to_id[self.PAD_TOKEN]

    @property
    def start_id(self) -> int:
        return self._token_to_id[self.START_TOKEN]

    @property
    def end_id(self) -> int:
        return self._token_to_id[self.END_TOKEN]

    @property
    def unk_id(self) -> int:
        return self._token_to_id[self.UNK_TOKEN]

    def __len__(self) -> int:
        return len(self._token_to_id)

    def __contains__(self, token: str) -> bool:
        return token in self._token_to_id

    def tokens(self) -> List[str]:
        """Return all tokens in ID order."""
        return [self._id_to_token[i] for i in range(len(self._id_to_token))]

    def save(self, path: str | Path) -> None:
        """Save vocabulary to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self._token_to_id, f, indent=2)
        logger.info(f'Saved vocabulary ({len(self)} tokens) to {path}')

    @classmethod
    def load(cls, path: str | Path) -> 'Vocabulary':
        """Load vocabulary from a JSON file."""
        with open(path, 'r') as f:
            token_to_id = json.load(f)
        vocab = cls.__new__(cls)
        vocab._token_to_id = token_to_id
        vocab._id_to_token = {int(v): k for k, v in token_to_id.items()}
        logger.info(f'Loaded vocabulary ({len(vocab)} tokens) from {path}')
        return vocab


# ============================================================================
# TokenizedSequence
# ============================================================================

@dataclass
class TokenizedSequence:
    """Container for an encoded / tokenized molecular sequence."""
    sequence: str
    tokens: List[str]
    token_ids: List[int] = field(default_factory=list)
    is_valid: bool = True
    error_message: Optional[str] = None


# ============================================================================
# BaseTokenizer ABC
# ============================================================================

class BaseTokenizer(ABC):
    """
    Abstract base class for molecular-string tokenizers.

    Subclasses must implement:
        tokenize, detokenize, encode, decode, is_valid

    Optionally override:
        augment  (default returns empty list)
    """

    def __init__(self):
        self._vocabulary: Optional[Vocabulary] = None

    @property
    def vocabulary(self) -> Vocabulary:
        if self._vocabulary is None:
            raise RuntimeError('Vocabulary not initialised. Call _build_vocabulary() in __init__.')
        return self._vocabulary

    @vocabulary.setter
    def vocabulary(self, vocab: Vocabulary):
        self._vocabulary = vocab

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    # ----- abstract interface -----

    @abstractmethod
    def tokenize(self, sequence: str) -> List[str]:
        """Split a molecular string into a list of tokens."""
        ...

    @abstractmethod
    def detokenize(self, tokens: List[str]) -> str:
        """Join tokens back into a molecular string."""
        ...

    @abstractmethod
    def encode(self, sequence: str, validate: bool = True) -> TokenizedSequence:
        """Full encode: string -> TokenizedSequence (tokens + IDs)."""
        ...

    @abstractmethod
    def decode(self, token_ids: List[int]) -> Optional[str]:
        """Decode token IDs back to a molecular string."""
        ...

    @abstractmethod
    def is_valid(self, sequence: str) -> bool:
        """Check validity of a molecular string."""
        ...

    def augment(self, sequence: str, n: int = 5) -> List[str]:
        """
        Generate augmented variants of a sequence.
        Default implementation returns an empty list; override in subclasses.
        """
        return []


# ============================================================================
# TokenizerRegistry
# ============================================================================

class TokenizerRegistry:
    """
    Central registry for tokenizer classes.

    Usage::

        @TokenizerRegistry.register('smiles')
        class SMILESTokenizer(BaseTokenizer):
            ...

        tok = TokenizerRegistry.create('smiles', canonical=True)
    """

    _registry: Dict[str, Type[BaseTokenizer]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a tokenizer class under *name*."""
        def decorator(tokenizer_cls: Type[BaseTokenizer]):
            cls._registry[name] = tokenizer_cls
            return tokenizer_cls
        return decorator

    @classmethod
    def create(cls, name: str, **kwargs) -> BaseTokenizer:
        """Instantiate a registered tokenizer by name."""
        if name not in cls._registry:
            available = ', '.join(cls._registry.keys()) or '(none)'
            raise ValueError(f'Unknown tokenizer \'{name}\'. Available: {available}')
        return cls._registry[name](**kwargs)

    @classmethod
    def list_available(cls) -> List[str]:
        return list(cls._registry.keys())
