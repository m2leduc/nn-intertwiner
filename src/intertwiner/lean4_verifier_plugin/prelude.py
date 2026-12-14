from __future__ import annotations

from .prelude_csr import LEAN4_CSR_PRELUDE
from .prelude_lie import LEAN4_LIE_PRELUDE
from .prelude_poly import (
    ALLOWED_KERNEL_AXIOMS,
    LEAN4_POLY_PRELUDE,
    MAX_CSR_DIM,
    MAX_CSR_NNZ,
    MAX_INT_BITS,
    MAX_LIE_DIM,
    MAX_PEXPR_EXPONENT,
    MAX_PEXPR_NODES,
    MAX_PEXPR_SRC_LEN,
)
from .prelude_rep import LEAN4_REP_PRELUDE
from .security import STRICT_LEAN_OPTIONS_HEADER

LEAN4_CORE_PRELUDE = (
    STRICT_LEAN_OPTIONS_HEADER
    + LEAN4_POLY_PRELUDE
    + "\n"
    + LEAN4_CSR_PRELUDE
    + "\n"
    + LEAN4_LIE_PRELUDE
    + "\n"
    + LEAN4_REP_PRELUDE
    + "\nend PhysicsBlackboard\n"
)

__all__ = [
    "ALLOWED_KERNEL_AXIOMS",
    "LEAN4_CORE_PRELUDE",
    "LEAN4_CSR_PRELUDE",
    "LEAN4_LIE_PRELUDE",
    "LEAN4_POLY_PRELUDE",
    "LEAN4_REP_PRELUDE",
    "MAX_CSR_DIM",
    "MAX_CSR_NNZ",
    "MAX_INT_BITS",
    "MAX_LIE_DIM",
    "MAX_PEXPR_EXPONENT",
    "MAX_PEXPR_NODES",
    "MAX_PEXPR_SRC_LEN",
]
