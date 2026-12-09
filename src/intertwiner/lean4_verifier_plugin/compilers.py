from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from intertwiner.blackboard_ast import (
    ExprAST,
)
from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, SparseMatrixCSR
from intertwiner.gap_lie_verifier import normalize_structure_constants
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec

from .pexpr import _is_poly_expr_ast, _sanitize_lean_ident, emit_lean_expr_identity_obligation
from .prelude import LEAN4_CORE_PRELUDE, MAX_CSR_DIM, MAX_CSR_NNZ, MAX_INT_BITS, MAX_LIE_DIM

# =============================================================================
# 3. Artifact-to-Lean-4 Obligation Compilers
# =============================================================================

def _validate_csr_matrix(mat: SparseMatrixCSR, label: str) -> None:
    """Validate CSR shape, field, row_ptr, and column bounds before emitting Lean code."""
    if mat.field not in {"Z", "GF2"}:
        raise ValueError(
            f"CSR matrix {label} uses unsupported field {mat.field!r}; Lean 4 supports 'Z' or 'GF2'."
        )
    n_rows, n_cols = mat.shape
    if n_rows <= 0 or n_cols <= 0:
        raise ValueError(f"CSR matrix {label} must have positive shape, got {mat.shape}.")
    if n_rows > MAX_CSR_DIM or n_cols > MAX_CSR_DIM:
        raise ValueError(
            f"CSR matrix {label} shape {mat.shape} exceeds Lean 4 cap ({MAX_CSR_DIM}, {MAX_CSR_DIM})."
        )
    if len(mat.vals) > MAX_CSR_NNZ:
        raise ValueError(f"CSR matrix {label} nnz={len(mat.vals)} exceeds Lean 4 cap {MAX_CSR_NNZ}.")
    if len(mat.row_ptr) != n_rows + 1:
        raise ValueError(
            f"CSR matrix {label} row_ptr length {len(mat.row_ptr)} != shape[0]+1 ({n_rows + 1})."
        )
    if mat.row_ptr[0] != 0 or mat.row_ptr[-1] != len(mat.col_idx) or len(mat.col_idx) != len(mat.vals):
        raise ValueError(f"CSR matrix {label} has inconsistent row_ptr/col_idx/vals lengths.")
    for r in range(n_rows):
        if mat.row_ptr[r] > mat.row_ptr[r + 1]:
            raise ValueError(f"CSR matrix {label} has non-monotonic row_ptr at row {r}.")
        for idx in range(mat.row_ptr[r], mat.row_ptr[r + 1]):
            c = mat.col_idx[idx]
            v = mat.vals[idx]
            if type(c) is not int or type(v) is not int:
                raise ValueError(
                    f"CSR matrix {label} requires strict int indices/values at row {r}."
                )
            if c < 0 or c >= n_cols:
                raise ValueError(
                    f"CSR matrix {label} column index {c} out of bounds [0, {n_cols}) at row {r}."
                )
            if abs(v).bit_length() > MAX_INT_BITS:
                raise ValueError(f"CSR matrix {label} value exceeds {MAX_INT_BITS}-bit cap.")

def _csr_to_lean_array_literal(mat: SparseMatrixCSR) -> str:
    rows: list[str] = []
    for r in range(mat.shape[0]):
        entries: list[str] = []
        for idx in range(mat.row_ptr[r], mat.row_ptr[r + 1]):
            c = mat.col_idx[idx]
            v = mat.vals[idx]
            v_str = f"({v})" if v < 0 else str(v)
            entries.append(f"({c}, {v_str})")
        rows.append("[" + ", ".join(entries) + "]")
    return "#[\n  " + ",\n  ".join(rows) + "\n]"

@dataclass(frozen=True)
class LeanObligationBundle:
    lean_source: str
    theorem_names: tuple[str, ...]
    checked_axioms: tuple[str, ...]

def compile_algebraic_spec_obligations(payload: dict[str, Any]) -> LeanObligationBundle:
    """
    Translate AlgebraicSpec anomaly checks and non-tautological equational
    invariant_basis identities into Lean 4.
    Fail-closed: refuses missing anomaly fields and refuses FORMALLY_PROVEN
    if only trivial scalar `0 = 0` or `p == canonicalize(p)` tautologies exist.
    """
    blocks: list[str] = []
    theorems: list[str] = []
    axioms: list[str] = []

    # 1. Exact rational anomaly-free obligations (fail-closed if any key is missing)
    for field_name, thm in [
        ("anomaly_cubic_gauge", "algebraic_cubic_gauge_anomaly_zero"),
        ("anomaly_mixed_grav", "algebraic_mixed_grav_anomaly_zero"),
    ]:
        if field_name not in payload or payload[field_name] is None:
            raise ValueError(
                f"ALGEBRAIC_SPEC missing required anomaly field {field_name!r}; refusing fail-open verification."
            )
        rat_raw = payload[field_name]
        if not isinstance(rat_raw, dict) or "p" not in rat_raw or "q" not in rat_raw:
            raise ValueError(f"ALGEBRAIC_SPEC field {field_name!r} must be a rational dict with 'p' and 'q'.")
        p_raw = rat_raw["p"]
        q_raw = rat_raw["q"]
        if type(p_raw) is not int or type(q_raw) is not int:
            raise ValueError(
                f"ALGEBRAIC_SPEC field {field_name!r} requires strict int 'p' and 'q', "
                f"got ({type(p_raw).__name__}, {type(q_raw).__name__})."
            )
        if abs(p_raw).bit_length() > MAX_INT_BITS or abs(q_raw).bit_length() > MAX_INT_BITS:
            raise ValueError(
                f"ALGEBRAIC_SPEC field {field_name!r} integer literal exceeds {MAX_INT_BITS}-bit cap."
            )
        blocks.extend([
            f"theorem {thm} : ({p_raw} : Int) = 0 ∧ ({q_raw} : Int) > 0 := by decide",
            f"#print axioms {thm}",
        ])
        theorems.append(thm)
        axioms.append(f"LEAN4_{thm.upper()}")

    if "witten_su2_parity" not in payload or payload["witten_su2_parity"] is None:
        raise ValueError(
            "ALGEBRAIC_SPEC missing required field 'witten_su2_parity'; refusing fail-open verification."
        )
    witten_raw = payload["witten_su2_parity"]
    if type(witten_raw) is not int:
        raise ValueError(
            f"ALGEBRAIC_SPEC field 'witten_su2_parity' must be strict int, got {type(witten_raw).__name__}."
        )
    if abs(witten_raw).bit_length() > MAX_INT_BITS:
        raise ValueError(
            f"ALGEBRAIC_SPEC field 'witten_su2_parity' exceeds {MAX_INT_BITS}-bit cap."
        )
    thm_w = "algebraic_witten_su2_parity_zero"
    blocks.extend([
        f"theorem {thm_w} : ({witten_raw} : Int) = 0 := by decide",
        f"#print axioms {thm_w}",
    ])
    theorems.append(thm_w)
    axioms.append("LEAN4_WITTEN_SU2_PARITY_ZERO")

    # 2. Genuine non-tautological equational polynomial obligations in invariant_basis
    inv_basis = payload.get("invariant_basis", [])
    if not isinstance(inv_basis, list):
        raise ValueError("ALGEBRAIC_SPEC 'invariant_basis' must be a list.")
    n_substantive = 0
    for idx, poly in enumerate(inv_basis):
        if not isinstance(poly, dict) or "expr" not in poly:
            raise ValueError(f"ALGEBRAIC_SPEC invariant_basis[{idx}] must be a dict containing 'expr'.")
        raw_ast = ExprAST.model_validate(poly["expr"])
        if raw_ast.op != "eq":
            raise ValueError(
                f"ALGEBRAIC_SPEC invariant_basis[{idx}] has non-equational op {raw_ast.op!r}; "
                "refusing silent skip / partial FORMALLY_PROVEN."
            )
        if len(raw_ast.args) != 2:
            raise ValueError(f"ALGEBRAIC_SPEC invariant_basis[{idx}] eq node must have 2 operands.")
        lhs_ast, rhs_ast = raw_ast.args[0], raw_ast.args[1]
        if not (_is_poly_expr_ast(lhs_ast) and _is_poly_expr_ast(rhs_ast)):
            raise ValueError(
                f"ALGEBRAIC_SPEC invariant_basis[{idx}] contains non-polynomial eq operands; refusing partial FORMALLY_PROVEN."
            )
        if lhs_ast == rhs_ast:
            continue  # Syntactic reflexivity is tautological
        thm_name = f"algebraic_inv_eq_{idx}"
        blocks.append(emit_lean_expr_identity_obligation(thm_name, lhs_ast, rhs_ast))
        theorems.append(thm_name)
        axioms.append(f"LEAN4_INVARIANT_EQ_{idx}")
        n_substantive += 1

    if n_substantive == 0:
        raise ValueError(
            "ALGEBRAIC_SPEC has no non-tautological polynomial equational obligations "
            "(refusing to award FORMALLY_PROVEN on self-declared 0=0 or p==canonicalize(p) tautologies)."
        )

    src = LEAN4_CORE_PRELUDE + "\nopen PhysicsBlackboard\n\n" + "\n\n".join(blocks) + "\n"
    return LeanObligationBundle(src, tuple(theorems), tuple(axioms))

def compile_discrete_complex_obligations(payload: dict[str, Any]) -> LeanObligationBundle:
    """Translate DiscreteComplexSpec boundary_ops into Lean 4 d_{k-1} * d_k == 0 proofs."""
    spec = DiscreteComplexSpec.model_validate(payload)
    if not spec.boundary_ops:
        raise ValueError("DiscreteComplexSpec has empty boundary_ops.")
    blocks: list[str] = []
    theorems: list[str] = []
    axioms: list[str] = []

    dims = sorted(spec.boundary_ops.keys())
    for k in dims:
        if k < 0:
            raise ValueError(
                f"DiscreteComplexSpec boundary_ops dimension key must be >= 0, got {k}."
            )
        _validate_csr_matrix(spec.boundary_ops[k], f"d_{k}")
    for k in dims:
        if (k - 1) not in spec.boundary_ops:
            continue
        d_prev = spec.boundary_ops[k - 1]
        d_cur = spec.boundary_ops[k]
        _validate_csr_matrix(d_prev, f"d_{k - 1}")
        _validate_csr_matrix(d_cur, f"d_{k}")
        if d_prev.field != d_cur.field:
            raise ValueError(
                f"Mixed boundary operator fields d_{k - 1} ({d_prev.field!r}) vs "
                f"d_{k} ({d_cur.field!r}); refusing silent mod-2 downgrade."
            )
        if d_prev.shape[1] != d_cur.shape[0]:
            raise ValueError(
                f"Incompatible boundary matrix shapes for d_{k - 1} * d_{k}: "
                f"{d_prev.shape} vs {d_cur.shape}."
            )
        mod2 = d_prev.field == "GF2"
        mod2_lit = "true" if mod2 else "false"
        thm_name = f"boundary_sq_zero_d{k - 1}_d{k}"

        blocks.extend([
            f"def mat_d{k - 1}_{k}_A : Array (List (Nat × Int)) := {_csr_to_lean_array_literal(d_prev)}",
            f"def mat_d{k - 1}_{k}_B : Array (List (Nat × Int)) := {_csr_to_lean_array_literal(d_cur)}",
            (
                f"theorem {thm_name} : csrProductIsZeroChecked {mod2_lit} "
                f"{d_prev.shape[1]} {d_cur.shape[1]} "
                f"mat_d{k - 1}_{k}_A mat_d{k - 1}_{k}_B = true := by decide"
            ),
            f"#print axioms {thm_name}",
        ])
        theorems.append(thm_name)
        axioms.append(f"LEAN4_BOUNDARY_SQ_ZERO_D{k - 1}_D{k}")

    if not theorems:
        raise ValueError("DiscreteComplexSpec has no consecutive boundary_ops pairs to verify.")

    src = LEAN4_CORE_PRELUDE + "\nopen PhysicsBlackboard\n\n" + "\n\n".join(blocks) + "\n"
    return LeanObligationBundle(src, tuple(theorems), tuple(axioms))

def compile_lie_structure_constant_blocks(
    spec: DynamicalInvariantSpec,
) -> tuple[list[str], list[str], list[str]]:
    """
    Compile exact Lie antisymmetry & Jacobi identity Lean 4 blocks for a
    DynamicalInvariantSpec with non-empty structure_constants.
    Returns (blocks, theorem_names, checked_axioms).
    """
    if not spec.structure_constants:
        return [], [], []
    gen_names = [g.name for g in spec.symmetry_generators] or None
    names, tensor, antisym_w = normalize_structure_constants(
        spec.structure_constants, generator_names=gen_names
    )
    if antisym_w is not None:
        raise ValueError(f"Cannot formalize invalid structure constants: {antisym_w}")

    dim = len(names)
    if dim <= 0 or dim > MAX_LIE_DIM:
        raise ValueError(
            f"Lie algebra dimension {dim} outside allowed Lean 4 range [1, {MAX_LIE_DIM}]."
        )
    lcm_den = 1
    for frac in tensor.values():
        lcm_den = math.lcm(lcm_den, frac.denominator)
        if lcm_den.bit_length() > MAX_INT_BITS:
            raise ValueError(f"Structure-constant common denominator exceeds {MAX_INT_BITS}-bit cap.")

    buckets: list[list[str]] = [[] for _ in range(dim * dim)]
    for (a1, b1, c1), frac in sorted(tensor.items()):
        ival = int(frac * lcm_den)
        if ival != 0:
            if abs(ival).bit_length() > MAX_INT_BITS:
                raise ValueError(f"Cleared structure constant exceeds {MAX_INT_BITS}-bit cap.")
            v_str = f"({ival})" if ival < 0 else str(ival)
            buckets[(a1 - 1) * dim + (b1 - 1)].append(f"({c1 - 1}, {v_str})")

    table_lit = "#[\n  " + ",\n  ".join("[" + ", ".join(b) + "]" for b in buckets) + "\n]"
    blocks = [
        f"def lie_dim : Nat := {dim}",
        f"def lie_sc_table : Array (List (Nat × Int)) := {table_lit}",
        "theorem lie_antisymmetry : checkLieAntisym lie_dim lie_sc_table = true := by decide",
        "#print axioms lie_antisymmetry",
        "theorem lie_jacobi_identity : checkLieJacobi lie_dim lie_sc_table = true := by decide",
        "#print axioms lie_jacobi_identity",
    ]
    return blocks, ["lie_antisymmetry", "lie_jacobi_identity"], [
        "LEAN4_LIE_ANTISYMMETRY",
        "LEAN4_LIE_JACOBI_IDENTITY",
    ]

def compile_dynamical_invariant_obligations(payload: dict[str, Any]) -> LeanObligationBundle:
    """
    Translate DynamicalInvariantSpec structure_constants (antisymmetry + Jacobi)
    into Lean 4 obligations.
    Refuses tautological `inv.expr == canonicalize_ast(inv.expr)` certifications:
    for conservation proofs dh/dt = 0, use Lean4ConservationPlugin with vector_field_ast.
    """
    spec = DynamicalInvariantSpec.model_validate(payload)
    if spec.conserved_invariants or spec.symmetry_generators:
        raise ValueError(
            "Base DYNAMICAL_INVARIANT Lean 4 compiler cannot verify conserved_invariants or "
            "symmetry_generators without vector_field_ast (use Lean4ConservationPlugin); "
            "refusing partial FORMALLY_PROVEN."
        )
    blocks, theorems, axioms = compile_lie_structure_constant_blocks(spec)

    if not theorems:
        raise ValueError(
            "Base DYNAMICAL_INVARIANT Lean 4 verification requires non-empty structure_constants "
            "(or use Lean4ConservationPlugin with vector_field_ast for algebraic dh/dt = 0 proofs); "
            "refusing tautological canonicalization certification."
        )

    src = LEAN4_CORE_PRELUDE + "\nopen PhysicsBlackboard\n\n" + "\n\n".join(blocks) + "\n"
    return LeanObligationBundle(src, tuple(theorems), tuple(axioms))

def compile_expr_identities_bundle(
    identities: Sequence[tuple[str, ExprAST, ExprAST]]
) -> LeanObligationBundle:
    """Compile arbitrary named polynomial ExprAST identities (lhs == rhs) into one Lean 4 file."""
    if not identities:
        raise ValueError("Cannot compile an empty expression-identities bundle.")

    blocks: list[str] = []
    theorems: list[str] = []
    axioms: list[str] = []
    used_names: set[str] = set()

    for name, lhs, rhs in identities:
        base_thm = "id_" + _sanitize_lean_ident(name, prefix="e_")
        safe_thm = base_thm
        suffix = 1
        while safe_thm in used_names:
            safe_thm = f"{base_thm}_{suffix}"
            suffix += 1
        used_names.add(safe_thm)
        blocks.append(emit_lean_expr_identity_obligation(safe_thm, lhs, rhs))
        theorems.append(safe_thm)
        axioms.append(f"LEAN4_{safe_thm.upper()}")

    src = LEAN4_CORE_PRELUDE + "\nopen PhysicsBlackboard\n\n" + "\n\n".join(blocks) + "\n"
    return LeanObligationBundle(src, tuple(theorems), tuple(axioms))
