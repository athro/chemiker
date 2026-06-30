"""
Evaluation metrics for molecular generation:
validity, uniqueness, novelty, diversity, property distributions.
"""

from typing import Dict, List, Optional, Callable, Union
from collections import Counter

import numpy as np
from rdkit import Chem
from loguru import logger

# Imported lazily-typed only; avoids a hard import cycle at module load.
try:  # pragma: no cover - import guard
    from chemiker.provenance import SeenSet as _SeenSet
except Exception:  # pragma: no cover
    _SeenSet = None

from chemiker.representations.fingerprints import FingerprintGenerator, SimilarityCalculator


def validity_score(smiles_list: List[str]) -> float:
    """Fraction of valid SMILES in the list."""
    if not smiles_list:
        return 0.0
    valid = sum(1 for s in smiles_list if s and Chem.MolFromSmiles(s) is not None)
    return valid / len(smiles_list)


def uniqueness_score(smiles_list: List[str]) -> float:
    """Fraction of unique canonical SMILES among valid ones."""
    valid = []
    for s in smiles_list:
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            valid.append(Chem.MolToSmiles(mol))
    if not valid:
        return 0.0
    return len(set(valid)) / len(valid)


def novelty_score(
    generated: List[str],
    reference: Union[List[str], 'object'],
) -> float:
    """Fraction of generated molecules not present in the reference set.

    ``reference`` may be either a list of SMILES (the original signature,
    rebuilt into a canonical-SMILES set each call) or a
    :class:`chemiker.provenance.SeenSet` (a persistent membership set whose
    ``__contains__`` is reused directly -- no set is rebuilt). The novelty
    math is identical in both paths.

    Note: a Bloom-backed ``SeenSet`` can only report false positives ("seen"),
    so novelty against it can only be *under*-counted (never over-reported).
    """
    # SeenSet path: reuse its membership test (and its own standardiser path).
    if _SeenSet is not None and isinstance(reference, _SeenSet):
        seen = reference
        novel = 0
        valid = 0
        for s in generated:
            if not s:
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                valid += 1
                if s not in seen:
                    novel += 1
        return novel / max(valid, 1)

    # List path (back-compat): build a canonical-SMILES reference set.
    ref_set = set()
    for s in reference:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            ref_set.add(Chem.MolToSmiles(mol))

    novel = 0
    valid = 0
    for s in generated:
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            valid += 1
            canonical = Chem.MolToSmiles(mol)
            if canonical not in ref_set:
                novel += 1

    return novel / max(valid, 1)


def diversity_score(smiles_list: List[str], fp_type: str = 'morgan') -> float:
    """
    Internal Tanimoto diversity: 1 - average pairwise Tanimoto similarity.
    Higher means more diverse.
    """
    mols = []
    for s in smiles_list:
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            mols.append(mol)

    if len(mols) < 2:
        return 0.0

    fp_gen = FingerprintGenerator()
    fps = [fp_gen.generate_morgan(mol).fingerprint for mol in mols]
    fps_array = np.array(fps)

    sim_calc = SimilarityCalculator()
    total_sim = 0.0
    count = 0
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            total_sim += sim_calc.tanimoto_similarity(fps_array[i], fps_array[j])
            count += 1

    avg_sim = total_sim / max(count, 1)
    return 1.0 - avg_sim


def property_distribution(
    smiles_list: List[str],
    property_fn: Callable,
) -> Dict[str, float]:
    """
    Compute statistics of a molecular property over a SMILES list.

    Args:
        smiles_list: List of SMILES strings
        property_fn: Function that takes an RDKit mol and returns a float

    Returns:
        Dict with mean, std, min, max, median
    """
    values = []
    for s in smiles_list:
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            try:
                values.append(float(property_fn(mol)))
            except Exception:
                continue

    if not values:
        return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'median': 0, 'count': 0}

    arr = np.array(values)
    return {
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'median': float(np.median(arr)),
        'count': len(values),
    }


def evaluate_generation(
    generated: List[str],
    reference: Optional[Union[List[str], 'object']] = None,
    reference_seen_set: Optional['object'] = None,
) -> Dict[str, float]:
    """
    Combined evaluation report for a set of generated molecules.

    Args:
        generated: List of generated SMILES
        reference: Optional reference set for novelty calculation. May be a
            list of SMILES (back-compat) or a
            :class:`chemiker.provenance.SeenSet`. When supplied, reports
            ``novelty``.
        reference_seen_set: Optional reference-level (②c) ``SeenSet``. When
            supplied, reports ``novelty_reference`` -- novelty of the
            generated molecules against the persisted reference set. May be
            passed alongside ``reference`` or on its own.

    Returns:
        Dictionary of metric scores
    """
    metrics = {
        'validity': validity_score(generated),
        'uniqueness': uniqueness_score(generated),
        'diversity': diversity_score(generated),
        'num_generated': len(generated),
    }

    if reference is not None:
        metrics['novelty'] = novelty_score(generated, reference)

    if reference_seen_set is not None:
        metrics['novelty_reference'] = novelty_score(generated, reference_seen_set)

    # Property distributions for valid molecules
    from rdkit.Chem import Descriptors, Crippen
    metrics['mw'] = property_distribution(generated, Descriptors.MolWt)
    metrics['logp'] = property_distribution(generated, Crippen.MolLogP)

    logger.info(
        f'Generation metrics: validity={metrics["validity"]:.3f}, '
        f'uniqueness={metrics["uniqueness"]:.3f}, '
        f'diversity={metrics["diversity"]:.3f}'
    )
    return metrics
