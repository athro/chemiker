"""
Loader for the FIXED, pre-encoded SELFIES subset produced by
``scripts/build_selfies_subset.py``.

The subset is a TAB-delimited ``SELFIES\\tID`` corpus with a FROZEN vocabulary
(``<corpus>.vocab.json``) and a byte-offset index (``<corpus>.idx.*``). This
module turns a (seeded) chunk of that corpus into
:class:`~chemiker.data.preprocessing.ProcessedMolecule` objects with
``selfies_token_ids`` populated against the FROZEN vocab — NO lazy vocab growth,
so token ids are byte-identical across every shard / worker / arm (the whole
point of pre-encoding; Gate-1 correction #3).

``smiles`` is filled by decoding SELFIES -> SMILES (for eval / dedup / novelty).
"""

from typing import List, Optional, Tuple

from loguru import logger

from chemiker.data.smiles_index import SmilesIndex
from chemiker.data.preprocessing import ProcessedMolecule
from chemiker.tokenizers import get_tokenizer
from chemiker.tokenizers.base import Vocabulary


def _encode_against_frozen(tokens: List[str], vocab: Vocabulary) -> List[int]:
    """Map SELFIES tokens -> ids against a FROZEN vocab (unknown -> UNK, no growth)."""
    return [vocab.encode_token(t) for t in tokens]


def load_selfies_subset_chunk(
    corpus_path: str,
    vocab: Vocabulary,
    n: int,
    seed: int = 0,
    max_token_len: int = 90,
    decode_smiles: bool = True,
) -> List[ProcessedMolecule]:
    """Seeded uniform chunk of the fixed SELFIES corpus -> ProcessedMolecule list.

    Args:
        corpus_path: path to the ``SELFIES\\tID`` corpus (with ``.idx.*`` sidecars).
        vocab: the FROZEN vocabulary loaded from ``<corpus>.vocab.json``.
        n: number of molecules to draw (uniform, seeded).
        seed: RNG seed (deterministic given corpus + n + seed).
        max_token_len: drop molecules whose SELFIES token length exceeds this.
        decode_smiles: also decode SELFIES -> SMILES (needed for eval / novelty /
            unique-CID accounting). When False, ``smiles`` is left as the raw
            SELFIES string (faster; use only when SMILES is not needed).

    Returns:
        List of ProcessedMolecule with ``selfies_token_ids`` set from the frozen
        vocab. Molecules that fail to re-tokenise or exceed ``max_token_len`` are
        dropped.
    """
    import selfies as sf

    index = SmilesIndex.load_or_build(corpus_path, smiles_col=0, id_col=1)
    # col 0 = SELFIES string, col 1 = id. index.sample returns (selfies, id).
    pairs = index.sample(n, seed=seed)

    tok = get_tokenizer('selfies')
    out: List[ProcessedMolecule] = []
    n_toolong = 0
    n_fail = 0
    for selfies_str, mid in pairs:
        if not selfies_str:
            n_fail += 1
            continue
        try:
            tokens = tok.tokenize(selfies_str)
        except Exception:
            n_fail += 1
            continue
        if not tokens or len(tokens) > max_token_len:
            n_toolong += 1
            continue
        token_ids = _encode_against_frozen(tokens, vocab)
        smiles = selfies_str
        if decode_smiles:
            try:
                smiles = sf.decoder(selfies_str) or selfies_str
            except Exception:
                smiles = selfies_str
        out.append(ProcessedMolecule(
            smiles=smiles,
            smiles_tokens=[],
            smiles_token_ids=[],
            selfies=selfies_str,
            selfies_tokens=tokens,
            selfies_token_ids=token_ids,
            mol_id=mid,
        ))
    if n_toolong or n_fail:
        logger.debug(f'selfies subset chunk: {len(out)} kept, {n_toolong} too long, '
                     f'{n_fail} failed (of {len(pairs)} drawn)')
    return out


def load_frozen_vocab(corpus_path: str) -> Vocabulary:
    """Load the frozen vocabulary that sits next to a pre-encoded SELFIES corpus."""
    from pathlib import Path
    vocab_path = Path(str(corpus_path) + '.vocab.json')
    if not vocab_path.exists():
        raise FileNotFoundError(
            f'Frozen vocab not found at {vocab_path}. Build the subset with '
            f'scripts/build_selfies_subset.py first.')
    return Vocabulary.load(vocab_path)
