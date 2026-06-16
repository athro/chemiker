"""
SELFIES tokenizer: 100 % valid molecular string representation.
Requires the ``selfies`` package (pip install selfies).
"""

from typing import List, Optional

from rdkit import Chem
from loguru import logger

from chemiker.tokenizers.base import (
    BaseTokenizer, TokenizerRegistry, Vocabulary, TokenizedSequence,
)

try:
    import selfies as sf
except ImportError:
    sf = None


@TokenizerRegistry.register('selfies')
class SELFIESTokenizer(BaseTokenizer):
    """
    Tokenizes via SELFIES (SELF-referencIng Embedded Strings).

    SELFIES guarantees that every string decodes to a valid molecule,
    making it attractive for generative models.
    """

    def __init__(self, encoding_type: str = 'standard'):
        super().__init__()
        if sf is None:
            raise ImportError(
                'selfies library not installed. Install with: pip install selfies'
            )
        self.encoding_type = encoding_type
        self.vocabulary = self._build_vocabulary()

    def _build_vocabulary(self) -> Vocabulary:
        alphabet = sorted(sf.get_semantic_robust_alphabet())
        return Vocabulary(alphabet)

    # -------------------------------------------------------------- tokenize

    def tokenize(self, sequence: str) -> List[str]:
        """Split a SELFIES string into tokens."""
        return list(sf.split_selfies(sequence))

    def detokenize(self, tokens: List[str]) -> str:
        """Join SELFIES tokens back into a SELFIES string."""
        special = {
            Vocabulary.PAD_TOKEN,
            Vocabulary.START_TOKEN,
            Vocabulary.END_TOKEN,
            Vocabulary.UNK_TOKEN,
        }
        return ''.join(t for t in tokens if t not in special)

    # ---------------------------------------------------------------- encode

    def encode(self, sequence: str, validate: bool = True) -> TokenizedSequence:
        """
        Encode a SMILES string into a SELFIES TokenizedSequence.

        The input is always a *SMILES* string which gets converted to SELFIES
        internally, keeping a consistent interface across tokenizers.
        """
        try:
            selfies_str = sf.encoder(sequence)

            tokens = self.tokenize(selfies_str)
            token_ids = []
            for token in tokens:
                if token not in self.vocabulary:
                    self.vocabulary.add_token(token)
                token_ids.append(self.vocabulary.encode_token(token))

            return TokenizedSequence(
                sequence=selfies_str,
                tokens=tokens,
                token_ids=token_ids,
                is_valid=True,
            )

        except Exception as e:
            logger.error(f'SELFIES encoding failed: {e}')
            return TokenizedSequence(
                sequence='', tokens=[], token_ids=[],
                is_valid=False, error_message=str(e),
            )

    def decode(self, token_ids: List[int]) -> Optional[str]:
        """Decode token IDs → SELFIES → SMILES."""
        tokens = [self.vocabulary.decode_id(tid) for tid in token_ids]
        selfies_str = self.detokenize(tokens)
        try:
            smiles = sf.decoder(selfies_str)
            if smiles and Chem.MolFromSmiles(smiles) is not None:
                return smiles
            return None
        except Exception:
            return None

    def selfies_to_smiles(self, selfies_str: str) -> Optional[str]:
        """Convert a SELFIES string to SMILES."""
        try:
            smiles = sf.decoder(selfies_str)
            return smiles
        except Exception:
            return None

    def smiles_to_selfies(self, smiles: str) -> Optional[str]:
        """Convert a SMILES string to SELFIES."""
        try:
            return sf.encoder(smiles)
        except Exception:
            return None

    # -------------------------------------------------------------- helpers

    def is_valid(self, sequence: str) -> bool:
        """Check if a SELFIES string decodes to a valid molecule."""
        try:
            smiles = sf.decoder(sequence)
            return smiles is not None and Chem.MolFromSmiles(smiles) is not None
        except Exception:
            return False

    def augment(self, sequence: str, n: int = 5) -> List[str]:
        """SELFIES has no native augmentation; returns empty list."""
        return []
