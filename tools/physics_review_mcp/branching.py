"""Bounded regular Levi queries. No client-controlled scripts, paths or options."""

import re
from typing import Any

from intertwiner.gap_sla_branching import CosetEmbeddingSpec, run_gap_sla_branching
from intertwiner.gap_sla_branching.anomalies import parse_simple_cartan


def check_lie_branching(parent: str, subgroup: str, omit: int, weight: list[int]) -> list[dict[str, Any]]:
    """Branch a low weight by deleting one Bourbaki root, e.g. A2 to A1 + U1."""
    factors = subgroup.split(" + ")
    if len(factors) > 5 or factors[-1] != "U1":
        raise ValueError("expected a regular Levi subgroup ending in U1")
    types = [parent, *factors[:-1]]
    if any(not re.fullmatch("[A-G][1-8]", name) for name in types):
        raise ValueError("invalid Cartan type")
    rank, *ranks = [parse_simple_cartan(name)[1] for name in types]
    if sum(ranks) != rank - 1 or type(omit) is not int or not 1 <= omit <= rank:
        raise ValueError("invalid Levi rank or root")
    if len(weight) != rank or any(type(w) is not int or w < 0 for w in weight) or sum(weight) > 2:
        raise ValueError("invalid Dynkin weight")
    spec = CosetEmbeddingSpec(omit_bourbaki_roots=[omit])
    result = run_gap_sla_branching(parent, subgroup, spec, [weight], timeout_sec=15.0)
    actual = sorted(f"{family}{factor_rank}" for family, factor_rank in result.simple_factors)
    if actual != sorted(factors[:-1]) or result.u1_dim != 1:
        raise ValueError("deleted root yields a different subgroup")
    terms = result.branching_by_parent_hw.get(tuple(weight))
    if terms is None:
        raise ValueError(f"no branching terms found for weight {weight}")
    return [
        dict(
            weights=t.factor_weights,
            dimensions=t.factor_dims,
            charges=list(map(str, t.u1_charges)),
            multiplicity=t.multiplicity,
        )
        for t in terms
    ]
