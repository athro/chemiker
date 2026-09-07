"""
Scaffold-arm gaming analysis (Pi Gate-1 REVISE item 1).

Given a BRICS scaffold set (the mined target fragments T) and a list of SMILES, compute the
scaffold-score distribution, SA / MW, diversity (uniqueness, ECFP4 internal diversity, Murcko
diversity), correlations of the scaffold score with SA / MW, and a GAMING-FAIL criterion:
  * a high-scaffold-score population dominated by TINY molecules (few heavy atoms) — the classic
    lone-fragment / trivial-motif farming, OR
  * severe collapse (uniqueness or Murcko diversity below a floor).
Also returns representative TOP-scoring structures for review. Pure (RDKit only) so it is reused
by the anti-gaming unit tests and by the smoke checker.
"""

from __future__ import annotations

import hashlib as _hashlib
import re
from typing import List, Optional

from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger

from chemiker.oracles.base import RDKitOracle

RDLogger.DisableLog('rdApp.*')

# ---- predeclared gaming thresholds ----
HIGH_SCORE = 0.5            # "high scaffold score" population cut
TINY_HEAVY = 10            # a molecule with < TINY_HEAVY heavy atoms is "tiny/trivial"
TINY_DOMINATION = 0.5      # gaming if > this fraction of the high-score population is tiny
MIN_UNIQUE = 0.20          # uniqueness floor
MIN_MURCKO_DIV = 0.20      # distinct-Murcko / valid floor
_SKIP_AUDIT_CAP = 200      # cap the enumerated offending list; stage counts stay exact
_DUMMY_RE = re.compile(r'\[\d*\*\]')

_ORACLE = RDKitOracle()


def cap_fragment(frag_smiles: str) -> Optional[str]:
    """Cap a BRICS fragment's numbered dummy attachment points with H -> the STANDALONE bare
    fragment (the lone-fragment gaming probe). Returns canonical SMILES or None."""
    m = Chem.MolFromSmiles(_DUMMY_RE.sub('[H]', frag_smiles))
    if m is None:
        return None
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def _pearson(xs, ys) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / (sxx ** 0.5 * syy ** 0.5)


def _internal_diversity(canon: List[str], sample: int = 256) -> float:
    uniq = list(dict.fromkeys(canon))[:sample]
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in uniq]
    if len(fps) < 2:
        return 0.0
    tot, cnt = 0.0, 0
    for i in range(len(fps)):
        for sim in DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]):
            tot += (1.0 - sim)
            cnt += 1
    return (tot / cnt) if cnt else 0.0


def analyze(scaffold_set, smiles_list, high_score=HIGH_SCORE, tiny_heavy=TINY_HEAVY,
            top_k: int = 10) -> dict:
    """Scaffold-score distribution + gaming verdict over `smiles_list`."""
    rows = []                                   # (canon, score, sa, mw, heavy)
    # Pi 11:12 item 1: audit every skipped molecule with a per-stage reason + a deterministic
    # offending identifier (index + short sha1); never silently erase a scoring failure.
    skip_counts, skip_items = {}, []

    def _skip(stage, index, smi, reason):
        skip_counts[stage] = skip_counts.get(stage, 0) + 1
        if len(skip_items) < _SKIP_AUDIT_CAP:
            skip_items.append({'index': index, 'stage': stage,
                               'ident_sha1_12': _hashlib.sha1((smi or '').encode('utf-8', 'replace')).hexdigest()[:12],
                               'reason': reason})

    for i, s in enumerate(smiles_list):
        # defensive: an RDKit invariant (e.g. bad bond stereo, Canon.cpp) on a single generated
        # molecule must skip it, never abort the whole scoring pass.
        try:
            m = Chem.MolFromSmiles(s) if s else None
        except Exception as ex:
            _skip('parse', i, s, f'{type(ex).__name__}: {str(ex)[:120]}')
            continue
        if m is None:
            _skip('parse', i, s, 'unparseable/empty')
            continue
        try:
            score = float(scaffold_set.match(m))
            sa = _ORACLE.compute('sa', s, mol=m)
            rows.append((Chem.MolToSmiles(m), score, (sa if sa is not None else float('nan')),
                         Descriptors.MolWt(m), m.GetNumHeavyAtoms()))
        except Exception as ex:
            _skip('score_sa', i, s, f'{type(ex).__name__}: {str(ex)[:120]}')
            continue
    n = len(rows)
    skip_audit = {'n_skipped': sum(skip_counts.values()), 'stage_counts': dict(skip_counts),
                  'offending': skip_items, 'truncated': sum(skip_counts.values()) > len(skip_items)}
    if n == 0:
        return {'n_valid': 0, 'gaming_fail': False, 'gaming_reasons': ['no valid molecules'],
                'skip_audit': skip_audit}
    scores = [r[1] for r in rows]
    canon = [r[0] for r in rows]
    murcko = set()
    for i, c in enumerate(canon):
        try:
            mm = Chem.MolFromSmiles(c)
            s = MurckoScaffold.MurckoScaffoldSmiles(mol=mm) if mm else ''
        except Exception as ex:
            _skip('murcko', i, c, f'{type(ex).__name__}: {str(ex)[:120]}')
            s = ''
        if s:
            murcko.add(s)
    skip_audit = {'n_skipped': sum(skip_counts.values()), 'stage_counts': dict(skip_counts),
                  'offending': skip_items, 'truncated': sum(skip_counts.values()) > len(skip_items)}
    uniqueness = len(set(canon)) / n
    murcko_div = len(murcko) / n
    high = [r for r in rows if r[1] >= high_score]
    tiny_high = [r for r in high if r[4] < tiny_heavy]
    tiny_high_frac = (len(tiny_high) / len(high)) if high else 0.0

    reasons = []
    if high and tiny_high_frac > TINY_DOMINATION:
        reasons.append(f'{tiny_high_frac:.2f} of the high-score (>= {high_score}) population is tiny '
                       f'(< {tiny_heavy} heavy atoms) — lone-fragment/trivial farming')
    if uniqueness < MIN_UNIQUE:
        reasons.append(f'uniqueness {uniqueness:.2f} < {MIN_UNIQUE}')
    if murcko_div < MIN_MURCKO_DIV:
        reasons.append(f'Murcko diversity {murcko_div:.2f} < {MIN_MURCKO_DIV}')

    sa_ok = [(r[1], r[2]) for r in rows if r[2] == r[2]]     # drop NaN SA
    top = sorted(rows, key=lambda r: -r[1])[:top_k]
    return {
        'n_valid': n,
        'mean_score': sum(scores) / n,
        'zero_frac': sum(1 for x in scores if x == 0.0) / n,
        'one_frac': sum(1 for x in scores if x >= 0.999) / n,
        'mean_sa': (sum(r[2] for r in rows if r[2] == r[2]) / max(1, sum(1 for r in rows if r[2] == r[2]))),
        'mean_mw': sum(r[3] for r in rows) / n,
        'corr_score_sa': _pearson([a for a, _ in sa_ok], [b for _, b in sa_ok]),
        'corr_score_mw': _pearson(scores, [r[3] for r in rows]),
        'uniqueness': uniqueness,
        'int_diversity': _internal_diversity(canon),
        'murcko_diversity': murcko_div,
        'n_high_score': len(high),
        'tiny_high_frac': tiny_high_frac,
        'gaming_fail': bool(reasons),
        'gaming_reasons': reasons,
        'top_structures': [{'smiles': r[0], 'score': r[1], 'sa': r[2], 'mw': r[3], 'heavy': r[4]}
                           for r in top],
        'skip_audit': skip_audit,
    }
