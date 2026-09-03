"""
Reward function for Stage-2 RL: maps a SMILES to a scalar reward in [0, 1].

reward = (hard-constraint gate) x (weighted sum of soft-objective desirabilities)

Each objective's raw property value is turned into a [0,1] *desirability*:
  - maximize: ramp from low->high
  - minimize: ramp from high->low
  - target:   Gaussian centered on target (width tol)
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from loguru import logger

from chemiker.config import RLConfig, ObjectiveSpec
from chemiker.oracles.base import BaseOracle, RDKitOracle


def _logistic(z: float) -> float:
    """Numerically stable logistic 1/(1+e^-z). Branch-free of overflow: for z>=0
    use e^-z (<=1), for z<0 use e^z/(1+e^z) (<=1). Saturates cleanly at +/-inf."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _desirability(spec: ObjectiveSpec, value: float) -> float:
    """
    Map a raw property value to a [0, 1] *desirability* according to the goal.

    Note: the sigmoid/band outputs are DESIRABILITIES (a shaped preference in
    [0,1]), never probabilities.
    """
    if value is None or math.isnan(value):
        return 0.0

    if spec.goal == 'sigmoid':
        # one-sided soft threshold; sign from `direction`.
        # desirability = logistic(+/-(x - midpoint)/width)
        z = (value - spec.midpoint) / spec.width
        if spec.direction == 'decreasing':
            z = -z
        return _logistic(z)

    if spec.goal == 'band':
        # two-sided band desirability (NOT a probability):
        # logistic((x-low)/edge_width) * logistic((high-x)/edge_width)
        z_lo = (value - spec.low) / spec.edge_width
        z_hi = (spec.high - value) / spec.edge_width
        return _logistic(z_lo) * _logistic(z_hi)

    if spec.goal == 'target':
        if spec.target is None:
            raise ValueError(f"objective '{spec.name}' goal=target needs a target")
        tol = spec.tol if spec.tol and spec.tol > 0 else 1.0
        z = (value - spec.target) / tol
        try:
            return math.exp(-0.5 * z * z)
        except OverflowError:      # |z| so large the square overflows -> tail is 0
            return 0.0

    lo = 0.0 if spec.low is None else spec.low
    hi = 1.0 if spec.high is None else spec.high
    if hi == lo:
        return 1.0 if value >= hi else 0.0
    frac = (value - lo) / (hi - lo)
    if spec.goal == 'minimize':
        frac = 1.0 - frac
    return float(min(1.0, max(0.0, frac)))


@dataclass
class RewardBreakdown:
    reward: float
    valid: bool
    constraints_ok: bool
    desirabilities: Dict[str, float] = field(default_factory=dict)
    raw: Dict[str, float] = field(default_factory=dict)


class RewardFunction:
    """Callable reward over SMILES, driven by an RLConfig."""

    def __init__(self, rl_config: RLConfig,
                 oracles: Optional[Dict[str, BaseOracle]] = None,
                 jaqpot=None, rag_store=None, scaffold_set=None):
        self.cfg = rl_config
        self.oracles = oracles or {'rdkit': RDKitOracle()}
        self.jaqpot = jaqpot          # optional JaqpotOracle (source='jaqpot')
        self.rag_store = rag_store    # optional MoleculeStore (source='rag', Stage-3 homing)
        self.scaffold_set = scaffold_set  # optional ScaffoldSet (source='scaffold')
        # Active objectives = everything NOT report_only. The reward denominator is
        # their summed weight — never fabricated (no silent fallback to 1.0). A config
        # with zero active weight is a diagnostics-only config: evaluate() works and
        # reports mean_reward=null, but the scoring/training path fails fast.
        self._active_objectives = [o for o in rl_config.objectives if not o.report_only]
        self._n_active = len(self._active_objectives)
        self._total_weight = sum(o.weight for o in self._active_objectives)
        self._elements = set(rl_config.elements_allowed) if rl_config.elements_allowed else None

    _ZERO_ACTIVE_MSG = (
        "reward config has zero active objective weight (all objectives are report_only "
        "or carry zero weight); scoring/training requires >=1 active objective with "
        "positive weight. Use evaluate() for report-only diagnostics.")

    def _combine(self, num: float, den: float, *, require_active: bool):
        """Fold a per-molecule (numerator, active-denominator) into a reward.
        require_active=True is the scoring/training path (fail fast on zero active
        weight); False is the diagnostics path (returns None -> mean_reward null)."""
        if self._total_weight <= 0:
            if require_active:
                raise ValueError(self._ZERO_ACTIVE_MSG)
            return None
        if den <= 0:                      # every active term abstained for this molecule
            return float(self.cfg.invalid_reward)
        return float(num / den)

    # ---- oracle dispatch ----
    def _value(self, obj, smiles: str, mol) -> Optional[float]:
        if obj.source == 'jaqpot':
            if self.jaqpot is None:
                raise RuntimeError(
                    f"objective '{obj.name}' has source=jaqpot but no JaqpotOracle was "
                    f"provided (RewardFunction(..., jaqpot=...))")
            return self.jaqpot.predict(obj.model_id, smiles,
                                       output_key=obj.output_key, input_key=obj.input_key)
        if obj.source == 'rag':
            if self.rag_store is None:
                raise RuntimeError(f"objective '{obj.name}' source=rag needs a rag_store")
            return self.rag_store.topk_similarity(smiles, k=obj.rag_k, agg=obj.rag_agg)
        if obj.source == 'scaffold':
            if self.scaffold_set is None:
                raise RuntimeError(f"objective '{obj.name}' source=scaffold needs a scaffold_set")
            return self.scaffold_set.match(mol)
        if obj.source in self.oracles:
            return self.oracles[obj.source].compute(obj.name, smiles, mol=mol)
        raise KeyError(f"No oracle for source '{obj.source}'. Available: "
                       f"{list(self.oracles)} + {'jaqpot' if self.jaqpot else ''}")

    # ---- constraints ----
    def _constraints_ok(self, smiles: str, mol) -> bool:
        if self.cfg.no_radicals and Descriptors.NumRadicalElectrons(mol) > 0:
            return False
        if self._elements is not None:
            for atom in mol.GetAtoms():
                if atom.GetSymbol() not in self._elements:
                    return False
        rdkit = self.oracles.get('rdkit')
        for c in self.cfg.constraints:
            v = rdkit.compute(c.property, smiles, mol=mol) if rdkit else None
            if v is None:
                return False
            if c.min is not None and v < c.min:
                return False
            if c.max is not None and v > c.max:
                return False
        return True

    # ---- scoring ----
    def _breakdown(self, smiles: str, *, require_active: bool) -> RewardBreakdown:
        """Score one molecule. report_only terms are computed for diagnostics but
        excluded from numerator AND denominator; abstain_on_fail terms drop out of
        both when their oracle returns None."""
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return RewardBreakdown(reward=self.cfg.invalid_reward, valid=False,
                                   constraints_ok=False)
        if not self._constraints_ok(smiles, mol):
            return RewardBreakdown(reward=self.cfg.invalid_reward, valid=True,
                                   constraints_ok=False)

        des, raw, num, den = {}, {}, 0.0, 0.0
        for obj in self.cfg.objectives:
            v = self._value(obj, smiles, mol)
            d = _desirability(obj, v if v is not None else float('nan'))
            des[obj.name] = d
            if v is not None:
                raw[obj.name] = v
            if obj.report_only:
                continue
            if v is None and obj.abstain_on_fail:
                continue
            num += obj.weight * d
            den += obj.weight
        reward = self._combine(num, den, require_active=require_active)
        return RewardBreakdown(reward=reward, valid=True, constraints_ok=True,
                               desirabilities=des, raw=raw)

    def score_one(self, smiles: str) -> RewardBreakdown:
        """Scoring/training entry: fails fast if there are zero active objectives."""
        return self._breakdown(smiles, require_active=True)

    def score_batch(self, smiles_list: List[str]) -> np.ndarray:
        """
        Reward for a batch, batching each objective's oracle call (one Jaqpot
        request for the whole batch instead of one per molecule). This is the
        default path used during RL.
        """
        n = len(smiles_list)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if self._total_weight <= 0:       # scoring/training path: fail fast
            raise ValueError(self._ZERO_ACTIVE_MSG)

        mols = [Chem.MolFromSmiles(s) if s else None for s in smiles_list]
        ok = [m is not None and self._constraints_ok(s, m)
              for s, m in zip(smiles_list, mols)]
        valid_idx = [i for i, o in enumerate(ok) if o]
        valid_smiles = [smiles_list[i] for i in valid_idx]

        # Compute every objective over the valid molecules in one batched call.
        obj_values: Dict[int, List] = {}
        obj_ad_factor: Dict[int, List] = {}
        for obj in self.cfg.objectives:
            ad_mode = obj.ad_mode() if obj.source == 'jaqpot' else 'off'
            factors = [1.0] * len(valid_idx)
            if obj.source == 'jaqpot':
                if self.jaqpot is None:
                    raise RuntimeError(
                        f"objective '{obj.name}' has source=jaqpot but no JaqpotOracle "
                        f"was provided (RewardFunction(..., jaqpot=...))")
                if ad_mode == 'off':
                    vals = self.jaqpot.predict_batch(
                        obj.model_id, valid_smiles,
                        output_key=obj.output_key, input_key=obj.input_key)
                else:
                    pairs = self.jaqpot.predict_batch_doa(
                        obj.model_id, valid_smiles,
                        output_key=obj.output_key, input_key=obj.input_key)
                    vals = [v for v, _ in pairs]
                    factors = [self._ad_factor(obj, ad_mode, ad) for _, ad in pairs]
            elif obj.source == 'rag':
                if self.rag_store is None:
                    raise RuntimeError(
                        f"objective '{obj.name}' has source=rag but no reference "
                        f"store was provided (RewardFunction(..., rag_store=...))")
                vals = self.rag_store.batch_topk_similarity(
                    valid_smiles, k=obj.rag_k, agg=obj.rag_agg)
            elif obj.source == 'scaffold':
                if self.scaffold_set is None:
                    raise RuntimeError(
                        f"objective '{obj.name}' has source=scaffold but no scaffold_set "
                        f"was provided (RewardFunction(..., scaffold_set=...))")
                vals = [self.scaffold_set.match(mols[valid_idx[j]])
                        for j in range(len(valid_idx))]
            elif obj.source in self.oracles:
                oracle = self.oracles[obj.source]
                vals = [oracle.compute(obj.name, valid_smiles[j], mol=mols[valid_idx[j]])
                        for j in range(len(valid_idx))]
            else:
                raise KeyError(f"No oracle for source '{obj.source}'")
            obj_values[id(obj)] = vals
            obj_ad_factor[id(obj)] = factors

        rewards = np.full(n, self.cfg.invalid_reward, dtype=np.float32)
        for j, i in enumerate(valid_idx):
            num, den = 0.0, 0.0
            for obj in self.cfg.objectives:
                v = obj_values[id(obj)][j]
                d = _desirability(obj, v if v is not None else float('nan'))
                if obj.report_only:
                    continue
                if v is None and obj.abstain_on_fail:
                    continue
                num += obj.weight * d * obj_ad_factor[id(obj)][j]
                den += obj.weight
            rewards[i] = (num / den) if den > 0 else self.cfg.invalid_reward
        return rewards

    @staticmethod
    def _ad_factor(obj, ad_mode: str, ad: dict) -> float:
        """Per-objective applicability-domain multiplier in [0,1]."""
        if ad_mode == 'hard':
            return 0.0 if ad.get('in_domain') is False else 1.0
        # soft: scale by confidence, floored. Unknown confidence -> treat as in-domain.
        conf = ad.get('confidence')
        if conf is None:
            conf = 0.0 if ad.get('in_domain') is False else 1.0
        return obj.ad_floor + (1.0 - obj.ad_floor) * float(conf)

    def __call__(self, smiles_list: List[str]) -> np.ndarray:
        return self.score_batch(smiles_list)

    def evaluate(self, smiles_list: List[str]) -> Dict[str, float]:
        """Aggregate diagnostics over a batch (mean reward, validity, per-objective means).

        Diagnostics path: an all-report_only config is ALLOWED here and reports
        ``mean_reward: None`` with ``n_active_objectives: 0`` (never a fabricated
        denominator). report_only terms still appear as des_/raw_."""
        breakdowns = [self._breakdown(s, require_active=False) for s in smiles_list]
        n = max(len(breakdowns), 1)
        out = {
            'mean_reward': (float(np.mean([b.reward for b in breakdowns]))
                            if (self._total_weight > 0 and breakdowns) else None),
            'n_active_objectives': self._n_active,
            'validity': sum(b.valid for b in breakdowns) / n,
            'constraints_ok': sum(b.constraints_ok for b in breakdowns) / n,
        }
        for obj in self.cfg.objectives:
            vals = [b.desirabilities.get(obj.name, 0.0) for b in breakdowns if b.constraints_ok]
            raws = [b.raw.get(obj.name) for b in breakdowns if obj.name in b.raw]
            out[f'des_{obj.name}'] = float(np.mean(vals)) if vals else 0.0
            if raws:
                out[f'raw_{obj.name}'] = float(np.mean(raws))
        return out
