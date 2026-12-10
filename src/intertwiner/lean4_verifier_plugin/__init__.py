from __future__ import annotations

from .compilers import (
    LeanObligationBundle,
    compile_algebraic_spec_obligations,
    compile_discrete_complex_obligations,
    compile_dynamical_invariant_obligations,
    compile_expr_identities_bundle,
    compile_lie_structure_constant_blocks,
)
from .dispatcher import Lean4EnabledGateDispatcher, enqueue_lean4_promotions
from .olean_cache import classify_lean_resource_exhaustion, prepare_cached_lean_source
from .pexpr import (
    _build_unique_lean_var_index,
    _collect_ast_symbols,
    _compile_ast_structural,
    _is_poly_expr_ast,
    _is_trivial_identity,
    _LeanPExprTree,
    _p_add,
    _p_const,
    _p_mul,
    _p_pow,
    _p_var,
    _sanitize_lean_ident,
    emit_lean_expr_identity_obligation,
)
from .plugin import (
    Lean4VerifierPlugin,
    LeanRunReport,
    parse_lean_axioms_and_diagnostics,
)
from .prelude import (
    ALLOWED_KERNEL_AXIOMS,
    LEAN4_CORE_PRELUDE,
    MAX_CSR_DIM,
    MAX_CSR_NNZ,
    MAX_INT_BITS,
    MAX_LIE_DIM,
    MAX_PEXPR_EXPONENT,
    MAX_PEXPR_NODES,
    MAX_PEXPR_SRC_LEN,
)

__all__ = ['ALLOWED_KERNEL_AXIOMS', 'LEAN4_CORE_PRELUDE', 'Lean4EnabledGateDispatcher', 'Lean4VerifierPlugin', 'LeanObligationBundle', 'LeanRunReport', 'MAX_CSR_DIM', 'MAX_CSR_NNZ', 'MAX_INT_BITS', 'MAX_LIE_DIM', 'MAX_PEXPR_EXPONENT', 'MAX_PEXPR_NODES', 'MAX_PEXPR_SRC_LEN', '_LeanPExprTree', '_build_unique_lean_var_index', '_collect_ast_symbols', '_compile_ast_structural', '_is_poly_expr_ast', '_is_trivial_identity', '_p_add', '_p_const', '_p_mul', '_p_pow', '_p_var', '_sanitize_lean_ident', 'classify_lean_resource_exhaustion', 'compile_algebraic_spec_obligations', 'compile_discrete_complex_obligations', 'compile_dynamical_invariant_obligations', 'compile_expr_identities_bundle', 'compile_lie_structure_constant_blocks', 'emit_lean_expr_identity_obligation', 'enqueue_lean4_promotions', 'parse_lean_axioms_and_diagnostics', 'prepare_cached_lean_source']
