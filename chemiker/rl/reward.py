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
    """Numerically-stable logistic 1/(1+exp(-z)) in [0,1] (no exp overflow)."""
    # 0.5*(1+tanh(z/2)) == 1/(1+exp(-z)); tanh is branch-free and overflow-safe.
    return 0.5 * (1.0 + math.tanh(0.5 * z))


def _desirability(spec: ObjectiveSpec, value: float) -> float:
    """Map a raw property value to a [0, 1] desirability according to the objective's goal.

    A NaN/None value maps to 0.0 here; the SCORING path (score_one/score_batch) treats a
    genuinely absent value (oracle abstained) separately, dropping the term rather than
    penalising it (§5.1b) — this function stays a pure value->desirability map."""
    if value is None or math.isnan(value):
        return 0.0
    if spec.goal == 'target':
        if spec.target is None:
            raise ValueError(f"objective '{spec.name}' goal=target needs a target")
        tol = spec.tol if spec.tol and spec.tol > 0 else 1.0
        return math.exp(-0.5 * ((value - spec.target) / tol) ** 2)
    if spec.goal == 'sigmoid':
        # §5.1c: logistic(±(x-midpoint)/width); sign from direction.
        z = (value - spec.midpoint) / spec.width
        if spec.direction == 'decreasing':
            z = -z
        return float(_logistic(z))
    if spec.goal == 'band':
        # §5.1c: two-sided band desirability (NOT a probability).
        return float(_logistic((value - spec.low) / spec.edge_width)
                     * _logistic((spec.high - value) / spec.edge_width))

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
    ad_factors: Dict[str, float] = field(default_factory=dict)   # applicability-domain multipliers
    abstained: List[str] = field(default_factory=list)           # ACTIVE objectives that abstained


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
        # §5.1d: report_only terms are excluded from the reward numerator AND the
        # active-weight denominator; only the ACTIVE terms drive the reward.
        self._active = [o for o in rl_config.objectives if not o.report_only]
        self._active_weight = sum(o.weight for o in self._active)
        self._elements = set(rl_config.elements_allowed) if rl_config.elements_allowed else None

    def _require_active_weight(self):
        """§5.1d: a training/scoring config MUST have >0 active-objective weight — never
        fabricate a denominator. evaluate() (diagnostics) tolerates zero active weight."""
        if self._active_weight <= 0:
            raise RuntimeError(
                'RL reward has zero active-objective weight (all objectives report_only or '
                'zero weight); a training/scoring config must have >0 active weight (§5.1d).')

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
    def _batch_obj_values(self, objs, valid_idx, valid_smiles, mols):
        """Batched (value, ad_factor) lists per objective over the constraint-OK molecules.
        Single source of truth for oracle dispatch so score_one/score_batch/evaluate all get
        IDENTICAL values AND applicability-domain treatment (Pi blocker 1)."""
        obj_values: Dict[int, List] = {}
        obj_ad_factor: Dict[int, List] = {}
        for obj in objs:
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
        return obj_values, obj_ad_factor

    def _breakdowns(self, smiles_list: List[str]) -> List[RewardBreakdown]:
        """The ONE scoring path (Pi blocker 1). Reward = sum over ACTIVE, non-abstained terms of
        w*desirability*ad_factor, divided by the FIXED active-objective weight (Pi blocker 3:
        an abstained term contributes 0 to the numerator but its weight STAYS in the
        denominator, so triggering abstention can never RAISE the reward — while a single
        failing oracle still does not collapse the other objectives, §5.1b). report_only terms
        are computed + emitted but excluded from BOTH numerator and denominator (§5.1d)."""
        n = len(smiles_list)
        mols = [Chem.MolFromSmiles(s) if s else None for s in smiles_list]
        ok = [m is not None and self._constraints_ok(s, m)
              for s, m in zip(smiles_list, mols)]
        valid_idx = [i for i, o in enumerate(ok) if o]
        valid_smiles = [smiles_list[i] for i in valid_idx]
        # compute ALL objectives (active + report_only) so evaluate() can emit every term.
        obj_values, obj_ad = self._batch_obj_values(
            self.cfg.objectives, valid_idx, valid_smiles, mols)

        out: List[RewardBreakdown] = []
        pos = {i: j for j, i in enumerate(valid_idx)}
        for i in range(n):
            if not ok[i]:
                out.append(RewardBreakdown(reward=self.cfg.invalid_reward,
                                           valid=mols[i] is not None, constraints_ok=False))
                continue
            j = pos[i]
            des, raw, adf, abst = {}, {}, {}, []
            num = 0.0
            for obj in self.cfg.objectives:
                v = obj_values[id(obj)][j]
                ad = obj_ad[id(obj)][j]
                if v is not None:
                    d = _desirability(obj, v)
                    des[obj.name] = d
                    raw[obj.name] = v
                    if obj.source == 'jaqpot' and obj.ad_mode() != 'off':
                        adf[obj.name] = ad
                    if not obj.report_only:
                        num += obj.weight * d * ad
                elif not obj.report_only:
                    abst.append(obj.name)                    # ACTIVE term abstained
            reward = (num / self._active_weight) if self._active_weight > 0 \
                else self.cfg.invalid_reward
            out.append(RewardBreakdown(reward=float(reward), valid=True, constraints_ok=True,
                                       desirabilities=des, raw=raw, ad_factors=adf,
                                       abstained=abst))
        return out

    def score_one(self, smiles: str) -> RewardBreakdown:
        # tolerant path (used by evaluate): zero active weight -> invalid_reward, never crashes.
        return self._breakdowns([smiles])[0]

    def score_batch(self, smiles_list: List[str]) -> np.ndarray:
        """Reward for a batch (the RL training path). Batches each objective's oracle call."""
        if not smiles_list:
            return np.zeros(0, dtype=np.float32)
        self._require_active_weight()             # §5.1d fail-fast (training/scoring path)
        return np.array([b.reward for b in self._breakdowns(smiles_list)], dtype=np.float32)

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
        """Aggregate diagnostics over a batch (one shared scoring path with score_*)."""
        return self.aggregate_breakdowns(self._breakdowns(list(smiles_list)))

    def aggregate_breakdowns(self, breakdowns) -> Dict[str, float]:
        """Diagnostics from PRECOMPUTED breakdowns (so the RL loop scores ONCE and reuses the same
        breakdowns for the reward, the per-presentation provenance AND the endpoint diagnostics —
        no second oracle pass): mean reward, validity, per-objective des/raw/ad means, per-term
        abstention rate."""
        n = max(len(breakdowns), 1)
        ok = [b for b in breakdowns if b.constraints_ok]
        n_ok = max(len(ok), 1)
        # §5.1d: diagnostics ALLOWED with zero active objectives; report mean_reward=None
        # rather than a fabricated number.
        mean_reward = (float(np.mean([b.reward for b in breakdowns]))
                       if self._active_weight > 0 and breakdowns else None)
        out = {
            'mean_reward': mean_reward,
            'n_active_objectives': len(self._active),
            'validity': sum(b.valid for b in breakdowns) / n,
            'constraints_ok': sum(b.constraints_ok for b in breakdowns) / n,
        }
        for obj in self.cfg.objectives:
            vals = [b.desirabilities[obj.name] for b in ok if obj.name in b.desirabilities]
            raws = [b.raw[obj.name] for b in ok if obj.name in b.raw]
            ads = [b.ad_factors[obj.name] for b in ok if obj.name in b.ad_factors]
            out[f'des_{obj.name}'] = float(np.mean(vals)) if vals else 0.0
            if raws:
                out[f'raw_{obj.name}'] = float(np.mean(raws))
            if ads:
                out[f'ad_{obj.name}'] = float(np.mean(ads))     # AD treatment is visible
            if not obj.report_only:
                # abstention rate among constraint-OK molecules (0 when no oracle abstained).
                out[f'abstain_{obj.name}'] = sum(obj.name in b.abstained for b in ok) / n_ok
        return out
