"""
Property-distribution proxy for generative-model evaluation.

CAVEAT (read this): the field-standard distribution-match metric for molecular
generation is **FCD** (Frechet ChemNet Distance), which compares generated vs
reference sets in the learned ChemNet activation space. FCD is **NOT present
in this repo** (no ``fcd_torch`` dependency). This module is the honest
STAND-IN, not a replacement: it compares the 1-D distributions of cheap RDKit
physico-chemical properties (molecular weight, LogP) between a generated set and
a held-out reference/corpus sample, via two univariate two-sample distances:

    * **KS** — the Kolmogorov-Smirnov statistic (max CDF gap, in [0, 1]); lower =
      closer distributions. Comes with a p-value.
    * **Wasserstein-1** — earth-mover distance in the property's own units
      (g/mol for MW, log-units for LogP); lower = closer. Scale-sensitive, so
      report it per property and never sum across properties of different units.

These are per-property, univariate, and blind to joint structure — a good cheap
smell-test (does the generator's MW/LogP spread match the corpus?), NOT a
substitute for FCD. If an arm's aggregate result is close, add ``fcd_torch`` and
recompute FCD before drawing a conclusion (Gate-1 correction #7).
"""

from typing import Callable, Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
from loguru import logger

from scipy.stats import ks_2samp, wasserstein_distance


#: Default properties: name -> (RDKit mol -> float). MW and LogP are the two the
#: blueprint calls out; extend by passing a custom ``properties`` mapping.
DEFAULT_PROPERTIES: Dict[str, Callable] = {
    'mw': Descriptors.MolWt,
    'logp': Crippen.MolLogP,
}


def _property_values(smiles_list: List[str], property_fn: Callable) -> np.ndarray:
    """Compute a property over parseable SMILES; returns a float array (NaN-free)."""
    vals: List[float] = []
    for s in smiles_list:
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        try:
            v = float(property_fn(mol))
        except Exception:
            continue
        if np.isfinite(v):
            vals.append(v)
    return np.asarray(vals, dtype=float)


def property_distance(
    generated: List[str],
    reference: List[str],
    properties: Optional[Dict[str, Callable]] = None,
) -> Dict[str, Dict[str, float]]:
    """1-D KS + Wasserstein distance between generated and reference distributions.

    Args:
        generated: generated SMILES.
        reference: held-out reference / corpus-sample SMILES.
        properties: name -> (mol -> float) mapping. Defaults to MW + LogP.

    Returns:
        ``{prop_name: {ks, ks_pvalue, wasserstein, n_generated, n_reference,
        gen_mean, ref_mean}}``. A property with too few valid values on either
        side yields NaN distances (and a logged warning) rather than raising.

    This is the FCD stand-in — see the module docstring for the caveat.
    """
    props = properties or DEFAULT_PROPERTIES
    out: Dict[str, Dict[str, float]] = {}
    for name, fn in props.items():
        g = _property_values(generated, fn)
        r = _property_values(reference, fn)
        if len(g) < 2 or len(r) < 2:
            logger.warning(f'property_distance[{name}]: too few valid values '
                           f'(gen={len(g)}, ref={len(r)}) — returning NaN.')
            out[name] = {
                'ks': float('nan'), 'ks_pvalue': float('nan'),
                'wasserstein': float('nan'),
                'n_generated': int(len(g)), 'n_reference': int(len(r)),
                'gen_mean': float(g.mean()) if len(g) else float('nan'),
                'ref_mean': float(r.mean()) if len(r) else float('nan'),
            }
            continue
        ks = ks_2samp(g, r)
        wd = wasserstein_distance(g, r)
        out[name] = {
            'ks': float(ks.statistic),
            'ks_pvalue': float(ks.pvalue),
            'wasserstein': float(wd),
            'n_generated': int(len(g)),
            'n_reference': int(len(r)),
            'gen_mean': float(g.mean()),
            'ref_mean': float(r.mean()),
        }
    return out


def format_property_distance(dist: Dict[str, Dict[str, float]]) -> str:
    """One-line human summary of a :func:`property_distance` result."""
    parts = []
    for name, d in dist.items():
        parts.append(f'{name}: KS={d["ks"]:.3f} (p={d["ks_pvalue"]:.2g}) '
                     f'W1={d["wasserstein"]:.3f}')
    return ' | '.join(parts)
