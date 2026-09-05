"""
SMILES tokenizer: greedy left-to-right tokenization with a fixed vocabulary.
"""

from typing import List, Optional

from rdkit import Chem
from loguru import logger

from chemiker.tokenizers.base import (
    BaseTokenizer, TokenizerRegistry, Vocabulary, TokenizedSequence,
)


# Two-letter element symbols recognised inside a ``[...]`` bracket INDEPENDENTLY of
# the loaded vocabulary, so a bare SMILESTokenizer() (52-token default) still
# segments e.g. ``[Na+]`` as ``[ Na + ]``.
#
# INVARIANT (this is what makes the bracket hardening byte-identical on the frozen
# base): this set MUST be a subset of the trained Stage-1 vocabulary's element
# tokens. The greedy tokenizer already joins any 2-char token that is IN the loaded
# vocab; the only *new* joins this table can introduce are for elements the loaded
# vocab lacks. Because every symbol here is also in the trained 128-token vocab, the
# deterministic rule can never join a bracket element that the frozen tokenizer would
# have split — so tokenization of the trained corpus is unchanged. Exotic elements the
# frozen base never learned (He, Ne, Kr, Xe, Rn and the trans-uranics Np, Pu, Am, …)
# are deliberately ABSENT: the frozen base splits them, so joining them would break
# that invariant. A future vocab that DOES contain them still joins them via the
# ``in self.vocabulary`` clause below, so this table need not be exhaustive.
# tests/test_smiles_tokenizer_brackets.py asserts the subset invariant.
_BRACKET_ELEMENTS_2CHAR = frozenset({
    'Ac', 'Ag', 'Al', 'Ar', 'As', 'At', 'Au', 'Ba', 'Be', 'Bi', 'Br', 'Ca', 'Cd',
    'Ce', 'Cl', 'Co', 'Cr', 'Cs', 'Cu', 'Dy', 'Er', 'Eu', 'Fe', 'Ga', 'Gd', 'Ge',
    'Hf', 'Hg', 'Ho', 'In', 'Ir', 'La', 'Li', 'Lu', 'Mg', 'Mn', 'Mo', 'Na', 'Nb',
    'Nd', 'Ni', 'Os', 'Pb', 'Pd', 'Po', 'Pr', 'Pt', 'Rb', 'Re', 'Rh', 'Ru', 'Sb',
    'Sc', 'Se', 'Si', 'Sm', 'Sn', 'Sr', 'Ta', 'Tb', 'Tc', 'Te', 'Th', 'Ti', 'Tl',
    'Tm', 'Yb', 'Zn', 'Zr',
})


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
        Greedy left-to-right tokenization (two-character tokens before single).

        Bracket-interior hardening: at the atom-symbol position INSIDE a ``[...]``
        bracket, an uppercase-led element symbol (``[A-Z][a-z]?`` — e.g. Na, Zn,
        Cu, Cl, Si, or a single ``C``/``N``) is recognised as ONE token
        *independent of vocabulary membership*, so a bare ``SMILESTokenizer()``
        (52-token default vocab, no metals) can no longer mis-segment ``[Na+]``
        into ``[ N a + ]``.

        Scope is deliberately narrow — this is the ONLY behaviour that changes:
          * Outside brackets: untouched greedy 2-char-then-1-char, still vocab-gated.
          * Inside brackets, everything that is NOT the uppercase atom symbol
            (isotope digits, aromatic lowercase symbols, chirality, H-count,
            charge, atom-map) keeps the original vocab-gated greedy behaviour, so
            its segmentation stays byte-identical.
        Under the trained 128-token vocab every bracket element already lives in
        the vocab, so the deterministic rule reproduces the old output exactly
        (verified byte-identical over the training corpus + uv_high/uv_low +
        apistox); the rule only *diverges* for a subset vocab that is missing the
        element — which is precisely the latent bug being hardened.
        """
        tokens: List[str] = []
        i = 0
        n = len(smiles)
        in_bracket = False
        element_pending = False   # inside a bracket, atom symbol not yet consumed
        while i < n:
            ch = smiles[i]

            # --- bracket state (byte-identical to emitting these as 1-char) ---
            if ch == '[' and not in_bracket:
                in_bracket = True
                element_pending = True
                tokens.append('[')
                i += 1
                continue
            if ch == ']' and in_bracket:
                in_bracket = False
                element_pending = False
                tokens.append(']')
                i += 1
                continue

            # --- bracket atom symbol: deterministic, vocab-independent ---
            if in_bracket and element_pending and ch.isalpha():
                element_pending = False
                if ch.isupper():
                    two = smiles[i:i + 2]
                    # Join a 2-letter element [A-Z][a-z] when it is a known element
                    # symbol OR already in the loaded vocab. The built-in table is a
                    # subset of the trained vocab, so this never joins a bracket
                    # element the frozen tokenizer would have split (byte-identical);
                    # it only *adds* correct joins under a subset vocab. A single
                    # uppercase atom (C, N, ...) is emitted as one token as before.
                    if (i + 1 < n and smiles[i + 1].islower()
                            and (two in _BRACKET_ELEMENTS_2CHAR
                                 or two in self.vocabulary)):
                        tokens.append(two)
                        i += 2
                    else:
                        tokens.append(ch)
                        i += 1
                    continue
                # aromatic lowercase symbol -> fall through to the untouched
                # greedy path (keeps e.g. 'se' vocab-gated, so byte-identical)

            # --- ORIGINAL greedy longest-match, unchanged ---
            if i < n - 1 and smiles[i:i + 2] in self.vocabulary:
                tokens.append(smiles[i:i + 2])
                i += 2
                continue
            tokens.append(ch)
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
