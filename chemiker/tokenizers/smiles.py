"""
SMILES tokenizer: greedy left-to-right tokenization with a fixed vocabulary.
"""

from typing import List, Optional

from rdkit import Chem
from loguru import logger

from chemiker.tokenizers.base import (
    BaseTokenizer, TokenizerRegistry, Vocabulary, TokenizedSequence,
)


@TokenizerRegistry.register('smiles')
class SMILESTokenizer(BaseTokenizer):
    """
    Tokenizes SMILES strings using greedy longest-match (2-char before 1-char).

    Supports canonicalization, isomeric SMILES, and SMILES randomization
    for data augmentation.
    """

    def __init__(
        self,
        canonical: bool = True,
        isomeric: bool = True,
        kekulize: bool = False,
    ):
        super().__init__()
        self.canonical = canonical
        self.isomeric = isomeric
        self.kekulize = kekulize
        self.vocabulary = self._build_vocabulary()

    # ------------------------------------------------------------------ vocab

    def _build_vocabulary(self) -> Vocabulary:
        """Build the default SMILES token vocabulary."""
        atoms = [
            'C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P',
            'B', 'Si', 'Se', 'H',
            'c', 'n', 'o', 's', 'p',  # aromatic
        ]
        brackets = ['[', ']']
        bonds = ['-', '=', '#', ':', '/', '\\']
        rings = [str(i) for i in range(10)] + [f'%{i}' for i in range(10, 16)]
        branches = ['(', ')']
        special = ['+', '@', '@@']
        dot = ['.']

        all_tokens = atoms + brackets + bonds + rings + branches + special + dot
        return Vocabulary(sorted(set(all_tokens)))

    # -------------------------------------------------------------- tokenize

    def tokenize(self, smiles: str) -> List[str]:
        """
        Greedy left-to-right tokenization.
        Tries two-character tokens first, then single-character.
        """
        tokens: List[str] = []
        i = 0
        while i < len(smiles):
            if i < len(smiles) - 1:
                two_char = smiles[i:i + 2]
                if two_char in self.vocabulary:
                    tokens.append(two_char)
                    i += 2
                    continue
            char = smiles[i]
            tokens.append(char)
            i += 1
        return tokens

    def detokenize(self, tokens: List[str]) -> str:
        """Join tokens into a SMILES string, stripping special tokens."""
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
        Encode a SMILES string into a TokenizedSequence.

        Args:
            sequence: Input SMILES string
            validate: If True, canonicalize via RDKit before tokenizing

        Returns:
            TokenizedSequence
        """
        try:
            if validate:
                mol = Chem.MolFromSmiles(sequence)
                if mol is None:
                    return TokenizedSequence(
                        sequence='', tokens=[], token_ids=[],
                        is_valid=False, error_message='Invalid SMILES',
                    )
                sequence = Chem.MolToSmiles(
                    mol,
                    canonical=self.canonical,
                    isomericSmiles=self.isomeric,
                    kekuleSmiles=self.kekulize,
                )

            tokens = self.tokenize(sequence)
            token_ids = [self.vocabulary.encode_token(t) for t in tokens]

            return TokenizedSequence(
                sequence=sequence,
                tokens=tokens,
                token_ids=token_ids,
                is_valid=True,
            )

        except Exception as e:
            logger.error(f'SMILES encoding failed: {e}')
            return TokenizedSequence(
                sequence='', tokens=[], token_ids=[],
                is_valid=False, error_message=str(e),
            )

    def decode(self, token_ids: List[int]) -> Optional[str]:
        """Decode token IDs back to a SMILES string (returns None if invalid)."""
        tokens = [self.vocabulary.decode_id(tid) for tid in token_ids]
        smiles = self.detokenize(tokens)
        mol = Chem.MolFromSmiles(smiles)
        return smiles if mol is not None else None

    # -------------------------------------------------------------- helpers

    def is_valid(self, sequence: str) -> bool:
        return Chem.MolFromSmiles(sequence) is not None

    def augment(self, sequence: str, n: int = 5) -> List[str]:
        """Generate randomised SMILES variants for data augmentation."""
        mol = Chem.MolFromSmiles(sequence)
        if mol is None:
            return []

        # Get canonical form for dedup
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=self.isomeric)

        seen: set = {canonical}
        unique: List[str] = []
        for _ in range(n * 3):  # over-sample to fill after dedup
            try:
                rand_smi = Chem.MolToSmiles(
                    mol, canonical=False, doRandom=True,
                    isomericSmiles=self.isomeric,
                )
                if rand_smi and rand_smi not in seen:
                    seen.add(rand_smi)
                    unique.append(rand_smi)
                if len(unique) >= n:
                    break
            except Exception:
                continue

        return unique
