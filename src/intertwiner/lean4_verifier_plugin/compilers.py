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

from .pexpr import (
    _is_poly_expr_ast,
    _is_trivial_identity,
    _sanitize_lean_ident,
    emit_lean_expr_identity_obligation,
)
from .prelude import LEAN4_CORE_PRELUDE, MAX_CSR_DIM, MAX_CSR_NNZ, MAX_INT_BITS, MAX_LIE_DIM
from .security import APPROVED_LIMITS_SCOPED_PREFIX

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

def _lean_chunked_array_literal(items: Sequence[str], chunk_size: int = 128) -> str:
    """Emit a Lean 4 Array literal with O(log N) elaboration depth via balanced chunk trees."""
    if not items:
        return "#[]"
    chunks = ["#[\n  " + ",\n  ".join(items[i : i + chunk_size]) + "\n]" for i in range(0, len(items), chunk_size)]
    def _tree(lo: int, hi: int) -> str:
        if hi - lo == 1:
            return chunks[lo]
        mid = (lo + hi) // 2
        return f"(Array.append {_tree(lo, mid)} {_tree(mid, hi)})"
    return _tree(0, len(chunks))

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
    return _lean_chunked_array_literal(rows)

@dataclass(frozen=True)
class LeanObligationBundle:
    lean_source: str
    theorem_names: tuple[str, ...]
    checked_axioms: tuple[str, ...]

def _build_core_bundle(
    blocks: Sequence[str], theorems: Sequence[str], axioms: Sequence[str]
) -> LeanObligationBundle:
    src = (
        LEAN4_CORE_PRELUDE
        + "\nopen PhysicsBlackboard\n\n"
        + "\n\n".join(blocks)
        + "\n"
    )
    return LeanObligationBundle(src, tuple(theorems), tuple(axioms))

_MAX_ANOMALY_TERMS = 256


def _parse_strict_int(val: Any, label: str, *, require_positive: bool = False, require_nonneg: bool = False) -> int:
    if type(val) is not int:
        raise ValueError(f"{label} must be strict int, got {type(val).__name__}.")
    if abs(val).bit_length() > MAX_INT_BITS:
        raise ValueError(f"{label} integer literal exceeds {MAX_INT_BITS}-bit cap.")
    if require_positive and val <= 0:
        raise ValueError(f"{label} must be strictly positive, got {val}.")
    if require_nonneg and val < 0:
        raise ValueError(f"{label} must be non-negative, got {val}.")
    return val


def _parse_strict_rat_dict(raw: Any, label: str, *, require_pos_denom: bool = False) -> tuple[int, int]:
    if not isinstance(raw, dict) or "p" not in raw or "q" not in raw:
        raise ValueError(f"{label} must be a rational dict with 'p' and 'q'.")
    p_val = _parse_strict_int(raw["p"], f"{label}.p")
    q_val = _parse_strict_int(raw["q"], f"{label}.q", require_positive=require_pos_denom)
    return p_val, q_val


def _lean_int_lit(n: int) -> str:
    return f"({n} : Int)"


def _compile_algebraic_anomaly_sum_blocks(
    payload: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """
    Formalize actual multiplet anomaly-cancellation sums (cubic gauge, mixed
    gravitational, Witten SU(2) parity, and optional branching dimension sum)
    in Lean 4 instead of rubber-stamping self-declared scalar `0 = 0` fields.
    """
    blocks: list[str] = []
    theorems: list[str] = []
    axioms: list[str] = []

    decl_rats: dict[str, tuple[int, int]] = {}
    for field_name in ("anomaly_cubic_gauge", "anomaly_mixed_grav"):
        if field_name not in payload or payload[field_name] is None:
            raise ValueError(
                f"ALGEBRAIC_SPEC missing required anomaly field {field_name!r}; refusing fail-open verification."
            )
        decl_rats[field_name] = _parse_strict_rat_dict(
            payload[field_name], f"ALGEBRAIC_SPEC field {field_name!r}"
        )

    if "witten_su2_parity" not in payload or payload["witten_su2_parity"] is None:
        raise ValueError(
            "ALGEBRAIC_SPEC missing required field 'witten_su2_parity'; refusing fail-open verification."
        )
    witten_raw = _parse_strict_int(payload["witten_su2_parity"], "ALGEBRAIC_SPEC field 'witten_su2_parity'")

    raw_terms = payload.get("chiral_anomaly_terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ValueError(
            "ALGEBRAIC_SPEC lacks explicit 'chiral_anomaly_terms' for Lean 4 anomaly-sum "
            "formalization; refusing to award FORMALLY_PROVEN on self-declared scalar fields."
        )
    if len(raw_terms) > _MAX_ANOMALY_TERMS:
        raise ValueError(
            f"ALGEBRAIC_SPEC chiral_anomaly_terms length {len(raw_terms)} exceeds cap {_MAX_ANOMALY_TERMS}."
        )

    parsed_terms: list[tuple[int, int, tuple[int, int], tuple[int, int], int]] = []
    d_cubic = 1
    d_grav = 1
    for idx, term in enumerate(raw_terms):
        if not isinstance(term, dict):
            raise ValueError(f"ALGEBRAIC_SPEC chiral_anomaly_terms[{idx}] must be a dict.")
        mult = _parse_strict_int(
            term.get("multiplicity"), f"chiral_anomaly_terms[{idx}].multiplicity", require_positive=True
        )
        dim = _parse_strict_int(
            term.get("dim"), f"chiral_anomaly_terms[{idx}].dim", require_positive=True
        )
        cub_p, cub_q = _parse_strict_rat_dict(
            term.get("cubic_gauge"), f"chiral_anomaly_terms[{idx}].cubic_gauge", require_pos_denom=True
        )
        grv_p, grv_q = _parse_strict_rat_dict(
            term.get("mixed_grav"), f"chiral_anomaly_terms[{idx}].mixed_grav", require_pos_denom=True
        )
        wit_2t = _parse_strict_int(
            term.get("witten_2t"), f"chiral_anomaly_terms[{idx}].witten_2t", require_nonneg=True
        )
        d_cubic = math.lcm(d_cubic, cub_q)
        d_grav = math.lcm(d_grav, grv_q)
        if d_cubic.bit_length() > MAX_INT_BITS or d_grav.bit_length() > MAX_INT_BITS:
            raise ValueError(f"ALGEBRAIC_SPEC anomaly sum denominator exceeds {MAX_INT_BITS}-bit cap.")
        parsed_terms.append((mult, dim, (cub_p, cub_q), (grv_p, grv_q), wit_2t))

    cubic_summands = [
        f"({_lean_int_lit(m)} * {_lean_int_lit(cp)} * {_lean_int_lit(d_cubic // cq)})"
        for m, _, (cp, cq), _, _ in parsed_terms
    ]
    grav_summands = [
        f"({_lean_int_lit(m)} * {_lean_int_lit(gp)} * {_lean_int_lit(d_grav // gq)})"
        for m, _, _, (gp, gq), _ in parsed_terms
    ]
    witten_summands = [
        f"({_lean_int_lit(m)} * {_lean_int_lit(w2t)})" for m, _, _, _, w2t in parsed_terms
    ]
    cubic_sum_expr = " + ".join(cubic_summands)
    grav_sum_expr = " + ".join(grav_summands)
    witten_sum_expr = " + ".join(witten_summands)

    p_cub, q_cub = decl_rats["anomaly_cubic_gauge"]
    p_grv, q_grv = decl_rats["anomaly_mixed_grav"]
    thm_cub = "algebraic_cubic_gauge_anomaly_zero"
    thm_grv = "algebraic_mixed_grav_anomaly_zero"
    thm_wit = "algebraic_witten_su2_parity_zero"

    blocks.extend([
        f"def algebraic_cubic_sum : Int := {cubic_sum_expr}",
        (
            f"theorem {thm_cub} : {_lean_int_lit(d_cubic)} > 0 ∧ {_lean_int_lit(q_cub)} > 0 ∧ "
            f"algebraic_cubic_sum = 0 ∧ "
            f"algebraic_cubic_sum * {_lean_int_lit(q_cub)} = {_lean_int_lit(p_cub)} * {_lean_int_lit(d_cubic)} "
            ":= by decide"
        ),
        f"#print axioms {thm_cub}",
        f"def algebraic_mixed_grav_sum : Int := {grav_sum_expr}",
        (
            f"theorem {thm_grv} : {_lean_int_lit(d_grav)} > 0 ∧ {_lean_int_lit(q_grv)} > 0 ∧ "
            f"algebraic_mixed_grav_sum = 0 ∧ "
            f"algebraic_mixed_grav_sum * {_lean_int_lit(q_grv)} = {_lean_int_lit(p_grv)} * {_lean_int_lit(d_grav)} "
            ":= by decide"
        ),
        f"#print axioms {thm_grv}",
        f"def algebraic_witten_sum : Int := {witten_sum_expr}",
        (
            f"theorem {thm_wit} : (algebraic_witten_sum % 2) = {_lean_int_lit(witten_raw)} ∧ "
            f"{_lean_int_lit(witten_raw)} = 0 := by decide"
        ),
        f"#print axioms {thm_wit}",
    ])
    theorems.extend([thm_cub, thm_grv, thm_wit])
    axioms.extend([
        "LEAN4_ALGEBRAIC_CUBIC_GAUGE_ANOMALY_SUM_ZERO",
        "LEAN4_ALGEBRAIC_MIXED_GRAV_ANOMALY_SUM_ZERO",
        "LEAN4_WITTEN_SU2_PARITY_SUM_ZERO",
    ])

    if payload.get("subgroup_cartan") is not None:
        if "uv_dim" not in payload or payload["uv_dim"] is None:
            raise ValueError(
                "ALGEBRAIC_SPEC with subgroup_cartan requires positive integer 'uv_dim' "
                "to formally verify branching dimension conservation in Lean 4."
            )
        uv_dim = _parse_strict_int(payload["uv_dim"], "ALGEBRAIC_SPEC field 'uv_dim'", require_positive=True)
        dim_sum_expr = " + ".join(f"({_lean_int_lit(m)} * {_lean_int_lit(d)})" for m, d, _, _, _ in parsed_terms)
        thm_dim = "algebraic_branching_dim_conservation"
        blocks.extend([
            f"def algebraic_branching_dim_sum : Int := {dim_sum_expr}",
            f"theorem {thm_dim} : algebraic_branching_dim_sum = {_lean_int_lit(uv_dim)} ∧ {_lean_int_lit(uv_dim)} > 0 := by decide",
            f"#print axioms {thm_dim}",
        ])
        theorems.append(thm_dim)
        axioms.append("LEAN4_ALGEBRAIC_BRANCHING_DIM_CONSERVATION")

    return blocks, theorems, axioms


def compile_algebraic_spec_obligations(payload: dict[str, Any]) -> LeanObligationBundle:
    """
    Translate AlgebraicSpec multiplet anomaly cancellation sums and non-tautological
    equational invariant_basis identities into Lean 4.
    Fail-closed: refuses missing anomaly terms, refuses self-declared `0 = 0`,
    and refuses trivial syntactic/identity tautologies (`x + 0 = x`, `1 * x = x`).
    """
    blocks, theorems, axioms = _compile_algebraic_anomaly_sum_blocks(payload)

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
        if _is_trivial_identity(lhs_ast, rhs_ast):
            continue  # Syntactic or 0/1-wrapper reflexivity is tautological
        thm_name = f"algebraic_inv_eq_{idx}"
        blocks.append(emit_lean_expr_identity_obligation(thm_name, lhs_ast, rhs_ast))
        theorems.append(thm_name)
        axioms.append(f"LEAN4_INVARIANT_EQ_{idx}")
        n_substantive += 1

    if n_substantive == 0:
        raise ValueError(
            "ALGEBRAIC_SPEC has no non-tautological polynomial equational obligations "
            "(refusing to award FORMALLY_PROVEN on trivial or self-declared tautologies)."
        )

    return _build_core_bundle(blocks, theorems, axioms)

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

        mat_a = f"mat_d{k - 1}_{k}_A"
        mat_b = f"mat_d{k - 1}_{k}_B"
        n_cols_a = d_prev.shape[1]
        n_cols_b = d_cur.shape[1]
        blocks.extend([
            f"def {mat_a} : Array (List (Nat × Int)) := {_csr_to_lean_array_literal(d_prev)}",
            f"def {mat_b} : Array (List (Nat × Int)) := {_csr_to_lean_array_literal(d_cur)}",
            (
                f"{APPROVED_LIMITS_SCOPED_PREFIX}"
                f"theorem {thm_name} : {mat_a}.size > 0 ∧ {mat_b}.size > 0 ∧ {n_cols_a} = {mat_b}.size ∧ "
                f"∀ i j, i < {mat_a}.size → "
                f"if {mod2_lit} then matMulEntry {n_cols_a} {mat_a} {mat_b} i j % 2 = 0 "
                f"else matMulEntry {n_cols_a} {mat_a} {mat_b} i j = 0 :=\n"
                f"  csrProductIsZeroChecked_sound {mod2_lit} {n_cols_a} {n_cols_b} {mat_a} {mat_b} (by decide)"
            ),
            f"#print axioms {thm_name}",
        ])
        theorems.append(thm_name)
        axioms.append(f"LEAN4_BOUNDARY_SQ_ZERO_D{k - 1}_D{k}")

    if not theorems:
        raise ValueError("DiscreteComplexSpec has no consecutive boundary_ops pairs to verify.")

    return _build_core_bundle(blocks, theorems, axioms)

def compile_lie_structure_constant_blocks(
    spec: DynamicalInvariantSpec,
) -> tuple[list[str], list[str], list[str]]:
    """
    Compile exact Lie antisymmetry & Jacobi identity Lean 4 blocks for a
    DynamicalInvariantSpec with non-empty structure_constants.
    Returns (blocks, theorem_names, checked_axioms).
    """
    if spec.structure_constants is None or (
        not spec.structure_constants and not spec.symmetry_generators
    ):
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

    table_lit = _lean_chunked_array_literal(["[" + ", ".join(b) + "]" for b in buckets])
    blocks = [
        f"def lie_dim : Nat := {dim}",
        f"def lie_sc_table : Array (List (Nat × Int)) := {table_lit}",
        (
            f"{APPROVED_LIMITS_SCOPED_PREFIX}"
            "private theorem lie_antisym_check : checkLieAntisym lie_dim lie_sc_table = true := by decide"
        ),
        (
            "theorem lie_antisymmetry :\n"
            "    lie_dim > 0 ∧ lie_sc_table.size = lie_dim * lie_dim ∧\n"
            "    (∀ a c, a < lie_dim → scEntry lie_dim lie_sc_table a a c = 0) ∧\n"
            "    (∀ a b c, a < lie_dim → b < lie_dim →\n"
            "      scEntry lie_dim lie_sc_table a b c + scEntry lie_dim lie_sc_table b a c = 0) :=\n"
            "  checkLieAntisym_sound lie_dim lie_sc_table lie_antisym_check"
        ),
        "#print axioms lie_antisymmetry",
        (
            f"{APPROVED_LIMITS_SCOPED_PREFIX}"
            "theorem lie_jacobi_identity :\n"
            "    ∀ i j k c, i < lie_dim → j < lie_dim → k < lie_dim →\n"
            "      jacobiSum lie_dim lie_sc_table i j k c = 0 :=\n"
            "  checkLieJacobi_sound lie_dim lie_sc_table lie_antisym_check (by decide)"
        ),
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

    return _build_core_bundle(blocks, theorems, axioms)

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

    return _build_core_bundle(blocks, theorems, axioms)
