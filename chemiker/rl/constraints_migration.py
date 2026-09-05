"""
Migration mechanism: hard property constraints -> soft objectives (blueprint 5.1b).

Reconciles the "all constraints soft, never hard cliffs" directive with the current
engine, where ``RewardFunction._constraints_ok`` applies ``constraints`` (property
min/max), ``no_radicals`` and the element allow-list as HARD gates that zero the
whole reward. Under 5.1b, hard failure is reserved for genuinely invalid /
unrepresentable input (parse/valence failure); every endpoint/property criterion
(MW, LogP, TPSA, radical count, ...) becomes a SOFT objective.

This module is a MECHANISM + a linter. It does NOT mutate any shipped config and is
never invoked automatically — moving a criterion from a hard gate to a soft term
changes reward values, so applying it is an explicit, reviewable step (a new config
authored with soft terms, or a deliberate migration of an existing one).

  * ``hard_constraint_leakage(cfg)`` / ``assert_no_hard_threshold_leakage(cfg)`` —
    the acceptance-test-4 check: no endpoint/property criterion may remain in hard
    ``constraints``.
  * ``migrate_hard_constraints(cfg, ...)`` — returns a NEW RLConfig with each hard
    property constraint re-expressed as a soft ``band`` / ``sigmoid`` objective and
    ``no_radicals`` re-expressed as a soft radical-count objective. Transition widths
    are heuristic defaults meant to be TUNED, not shipped blind.
"""

from typing import List

from chemiker.config import RLConfig, ObjectiveSpec


def hard_constraint_leakage(cfg: RLConfig) -> List[str]:
    """Endpoint/property criteria still sitting in the hard ``constraints`` list.

    Per 5.1b every ``ConstraintSpec`` is an endpoint/property criterion, so this
    returns the property name of each. An empty list means no leakage.
    """
    return [c.property for c in cfg.constraints]


def assert_no_hard_threshold_leakage(cfg: RLConfig) -> None:
    """Raise if any endpoint/property criterion remains in hard ``constraints``."""
    leak = hard_constraint_leakage(cfg)
    if leak:
        raise ValueError(
            "hard-threshold leakage: endpoint/property criteria must be soft "
            f"objectives, not hard constraints (blueprint 5.1b): {leak}")


def migrate_hard_constraints(
    cfg: RLConfig,
    *,
    band_edge_frac: float = 0.05,
    sigmoid_width_frac: float = 0.05,
    min_width: float = 1e-6,
    weight: float = 1.0,
    migrate_radicals: bool = True,
) -> RLConfig:
    """
    Return a NEW RLConfig with hard property constraints converted to soft objectives.

    Mapping:
      * min AND max  -> ``band``   (low=min, high=max, edge_width = band_edge_frac*(max-min))
      * max only     -> ``sigmoid`` decreasing (midpoint=max, width = sigmoid_width_frac*|max|)
      * min only     -> ``sigmoid`` increasing (midpoint=min, width = sigmoid_width_frac*|min|)
      * ``no_radicals`` -> soft ``NumRadicalElectrons`` minimize (low=0, high=1); the hard
        gate is then disabled in the returned config.

    Transition widths are HEURISTIC starting points (fractions of the range/threshold,
    floored at ``min_width``); tune them per objective before use. The input config is
    not mutated. Element allow-lists are left as-is (an element whitelist is an
    input-representability choice, not a property criterion) — reported, not migrated.
    """
    new = cfg.model_copy(deep=True)
    for c in cfg.constraints:
        if c.min is not None and c.max is not None:
            if c.max <= c.min:
                raise ValueError(
                    f"constraint '{c.property}' has max <= min; cannot form a band")
            ew = max((c.max - c.min) * band_edge_frac, min_width)
            obj = ObjectiveSpec(name=c.property, source='rdkit', goal='band',
                                low=c.min, high=c.max, edge_width=ew, weight=weight)
        elif c.max is not None:
            w = max(abs(c.max) * sigmoid_width_frac, min_width)
            obj = ObjectiveSpec(name=c.property, source='rdkit', goal='sigmoid',
                                direction='decreasing', midpoint=c.max, width=w,
                                weight=weight)
        elif c.min is not None:
            w = max(abs(c.min) * sigmoid_width_frac, min_width)
            obj = ObjectiveSpec(name=c.property, source='rdkit', goal='sigmoid',
                                direction='increasing', midpoint=c.min, width=w,
                                weight=weight)
        else:
            continue  # a constraint with neither bound is a no-op
        new.objectives.append(obj)

    if migrate_radicals and cfg.no_radicals:
        new.objectives.append(
            ObjectiveSpec(name='NumRadicalElectrons', source='rdkit',
                          goal='minimize', low=0.0, high=1.0, weight=weight))
        new.no_radicals = False

    new.constraints = []
    return new
