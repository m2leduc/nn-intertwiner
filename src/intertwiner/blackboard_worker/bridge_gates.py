from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy as sp
from pydantic import ValidationError

from intertwiner._shared import validate_sha256_hex
from intertwiner.blackboard_ast import ExactRational, ast_to_sympy, canonicalize_ast
from intertwiner.clifford_bridge_proposer import BridgeMorphism
from intertwiner.clifford_yukawa_higgs import Spin10YukawaBasis
from intertwiner.equivariant_simplicial_gnn import (
    DiscreteComplexSpec,
    compute_wl_complex_hash,
)

from .dynamical_witness import build_qec_witness_fields
from .models import (
    EpistemicState,
    GateEvaluationResult,
    VerifierEngine,
    _is_sympy_zero,
    _safe_json_sha256,
)


class _BridgeAndComplexGateMixin:
    """Verification gate handlers for DISCRETE_COMPLEX and BRIDGE_MORPHISM."""

    enable_spinor_screen: bool

    def _get_spin10_basis(self) -> Spin10YukawaBasis:
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # Gate 3: DISCRETE_COMPLEX -> equivariant_simplicial_gnn.py (d1 d2 == 0 & WL)
    # -------------------------------------------------------------------------
    def _verify_discrete_complex(
        self, target_hash: str, payload: dict[str, Any]
    ) -> GateEvaluationResult:
        try:
            spec = DiscreteComplexSpec.model_validate(payload)
        except (ValidationError, ValueError, TypeError) as exc:
            witness = {"violation": "INVALID_DISCRETE_COMPLEX_SPEC", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="CHAIN_COMPLEX",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["DISCRETE_COMPLEX_SCHEMA"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )

        failures: list[dict[str, Any]] = []
        axioms = ["BOUNDARY_SQUARED_ZERO", "WL_CANONICAL_GRAPH_HASH", "RG_TRAJECTORY_FINITE"]

        # 1. Exact chain-complex identity d_{k-1} @ d_k == 0 for every consecutive pair.
        #    Fail closed if boundary_ops is empty or lacks consecutive pairs.
        dims = sorted(spec.boundary_ops.keys())
        checked_pairs = 0
        for k in dims:
            if (k - 1) in spec.boundary_ops:
                checked_pairs += 1
                d_prev = spec.boundary_ops[k - 1]
                d_cur = spec.boundary_ops[k]
                try:
                    is_zero = d_prev.matmul_is_zero(d_cur)
                except (ValueError, IndexError, TypeError) as exc:
                    failures.append({
                        "violation": "BOUNDARY_OP_INVALID",
                        "dimensions": [k - 1, k],
                        "error": str(exc),
                    })
                    continue
                if not is_zero:
                    failures.append({
                        "violation": "BOUNDARY_SQUARED_NONZERO",
                        "dimensions": [k - 1, k],
                    })
        if checked_pairs == 0:
            failures.append({
                "violation": "MISSING_BOUNDARY_OPS",
                "available_dims": dims,
            })

        # 2. Verify permutation-invariant WL graph hash matches boundary operators (require d1, d2)
        recomputed_wl: str | None = None
        if 1 in spec.boundary_ops and 2 in spec.boundary_ops:
            try:
                recomputed_wl = compute_wl_complex_hash(spec.boundary_ops[1], spec.boundary_ops[2])
            except (ValueError, IndexError, TypeError) as exc:
                failures.append({"violation": "WL_HASH_COMPUTATION_ERROR", "error": str(exc)})
            else:
                if recomputed_wl != spec.canonical_graph_hash:
                    failures.append({
                        "violation": "WL_CANONICAL_HASH_MISMATCH",
                        "declared": spec.canonical_graph_hash,
                        "recomputed": recomputed_wl,
                    })
        else:
            failures.append({
                "violation": "MISSING_WL_BOUNDARY_PAIR",
                "available_dims": dims,
            })

        # 3. Validate RG trajectory finiteness & consistent symbol keys
        if spec.rg_trajectory:
            expected_keys = set(spec.rg_trajectory[0].couplings.keys())
            for idx, sample in enumerate(spec.rg_trajectory):
                if not math.isfinite(sample.scale_log_mu):
                    failures.append({"violation": "RG_NONFINITE_SCALE", "sample_index": idx})
                    break
                if set(sample.couplings.keys()) != expected_keys:
                    failures.append({"violation": "RG_KEY_DRIFT", "sample_index": idx})
                    break
                if not all(math.isfinite(v) for v in sample.couplings.values()):
                    failures.append({"violation": "RG_NONFINITE_COUPLING", "sample_index": idx})
                    break

        # Bind the log hash to the verifier's own recomputed outputs (WL hash, checked
        # boundary pairs), not just the target/declared hashes, so the certificate
        # attests the computed verification content.
        log_hash = hashlib.sha256(
            f"complex:{target_hash}:{spec.canonical_graph_hash}:{recomputed_wl}:{checked_pairs}".encode(
                "ascii"
            )
        ).hexdigest()

        if failures:
            cx_witness: dict[str, Any] = {"violation": failures[0]["violation"], "failures": failures}
            if spec.complex_type == "TANNER_QEC":
                cx_witness.update(build_qec_witness_fields(spec))
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="CHAIN_COMPLEX",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness=cx_witness,
                elapsed_ms=0,
            )
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="CHAIN_COMPLEX",
            verdict="PASS",
            granted_state="SYMBOLIC_PASS",
            checked_axioms=axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness=None,
            elapsed_ms=0,
        )

    # -------------------------------------------------------------------------
    # Gate 5: BRIDGE_MORPHISM -> clifford_spinor_bridge.py + clifford_yukawa_higgs.py
    # -------------------------------------------------------------------------
    def _verify_bridge_morphism(
        self,
        target_hash: str,
        payload: dict[str, Any],
        *,
        parents: Sequence[dict[str, Any]] = (),
    ) -> GateEvaluationResult:
        try:
            bridge = BridgeMorphism.model_validate(payload)
        except (ValidationError, ValueError, TypeError) as exc:
            witness = {"violation": "INVALID_BRIDGE_MORPHISM_SPEC", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["BRIDGE_MORPHISM_SCHEMA"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )

        failures: list[dict[str, Any]] = []
        axioms = ["BRIDGE_COMMUTING_CHECKS", "BRIDGE_AST_CANONICAL", "BRIDGE_VALIDITY_CONSTRAINTS"]

        # 1. Reject bridges referencing any REFUTED parent artifact
        for p in parents:
            if p.get("epistemic_state") == "REFUTED":
                failures.append({
                    "violation": "REFUTED_ENDPOINT_DEPENDENCY",
                    "endpoint_hash": p["canonical_hash"],
                })

        # 2. Require explicit commuting_checks (mirrors SQL chk_bridge_requires_commuting_checks)
        if not bridge.commuting_checks:
            failures.append({"violation": "MISSING_COMMUTING_CHECKS"})

        # 2b. Bridge endpoint references must be non-null strings, and any 64-char
        #     (hash-shaped) endpoint must be a valid lowercase SHA-256 hex digest.
        #     Fail closed (mirrors SQL chk_bridge_requires_commuting_checks): a JSON null
        #     or malformed hash endpoint would otherwise silently skip parent loading.
        for ep_field in ("source_hash", "target_hash"):
            ep_val = getattr(bridge, ep_field)
            if not isinstance(ep_val, str) or not ep_val:
                failures.append({
                    "violation": "INVALID_BRIDGE_ENDPOINT_HASH",
                    "field": ep_field,
                    "error": "Endpoint must be a non-empty string (content hash or label).",
                })
            elif len(ep_val) == 64:
                try:
                    validate_sha256_hex(ep_val, label=ep_field)
                except ValueError as exc:
                    failures.append({
                        "violation": "INVALID_BRIDGE_ENDPOINT_HASH",
                        "field": ep_field,
                        "error": str(exc),
                    })

        # 3. Canonicalize and validate all symbol_dictionary & validity_constraints ASTs
        rational_vals: dict[str, float] = {}
        sym_subs: dict[sp.Symbol, sp.Basic] = {}
        for lbl, ast_obj in bridge.symbol_dictionary.items():
            try:
                canon = canonicalize_ast(ast_obj, make_monic=False)
                if canon.op == "rat" and isinstance(canon.value, ExactRational):
                    q_val = canon.value.q
                    if q_val == 0:
                        failures.append({"violation": "ZERO_DENOMINATOR_SYMBOL", "symbol": lbl})
                    else:
                        f_val = float(Fraction(canon.value.p, q_val))
                        if not math.isfinite(f_val):
                            failures.append({"violation": "NONFINITE_SYMBOL_VALUE", "symbol": lbl})
                        else:
                            rational_vals[lbl] = f_val
                            sym_subs[sp.Symbol(lbl)] = sp.Rational(canon.value.p, q_val)
                else:
                    expr_s = ast_to_sympy(canon)
                    lbl_sym = sp.Symbol(lbl)
                    if lbl_sym not in expr_s.free_symbols:
                        sym_subs[lbl_sym] = expr_s
            except (ValidationError, ValueError, TypeError, OverflowError, RecursionError) as exc:
                failures.append({"violation": "INVALID_BRIDGE_SYMBOL_AST", "symbol": lbl, "error": str(exc)})

        if sym_subs:
            for _ in range(len(sym_subs)):
                updated = {k: v.subs(sym_subs) for k, v in sym_subs.items()}
                if updated == sym_subs:
                    break
                sym_subs = updated
            else:
                failures.append({
                    "violation": "INVALID_BRIDGE_SYMBOL_AST",
                    "symbol": ",".join(sorted(s.name for s in sym_subs)),
                    "error": "Cyclic symbol_dictionary definitions detected.",
                })

        # 4. Validate every commuting_check (guard NaN/Inf, negative norms, and formal_equation).
        #    Track per-check whether the GATE itself proved the formal_equation identically
        #    zero: SYMBOLIC_PASS must never rest on the self-declared exact_symbolic_match /
        #    discrepancy_norm fields alone.
        checks_formally_proven: list[bool] = []
        for chk_idx, chk in enumerate(bridge.commuting_checks):
            norm_ok = math.isfinite(chk.discrepancy_norm) and 0.0 <= chk.discrepancy_norm <= 1e-7
            if (not chk.exact_symbolic_match) or (not norm_ok):
                failures.append({
                    "violation": "COMMUTING_DIAGRAM_DISCREPANCY",
                    "source_op": chk.source_op,
                    "target_op": chk.target_op,
                    "discrepancy_norm": chk.discrepancy_norm
                    if math.isfinite(chk.discrepancy_norm)
                    else str(chk.discrepancy_norm),
                })
            proven = False
            if chk.formal_equation is not None:
                try:
                    canon_fe = canonicalize_ast(chk.formal_equation, make_monic=False)
                    if canon_fe.op != "eq" or len(canon_fe.args) != 2:
                        if chk.exact_symbolic_match:
                            failures.append({
                                "violation": "INVALID_COMMUTING_FORMAL_EQUATION",
                                "index": chk_idx,
                                "error": f"Expected 'eq' AST with 2 args, got {canon_fe.op!r}.",
                            })
                    else:
                        fe_lhs = ast_to_sympy(canon_fe.args[0]).subs(sym_subs)
                        fe_rhs = ast_to_sympy(canon_fe.args[1]).subs(sym_subs)
                        fe_diff = sp.expand(fe_lhs - fe_rhs)
                        if _is_sympy_zero(fe_diff):
                            proven = True
                        elif chk.exact_symbolic_match:
                            failures.append({
                                "violation": "COMMUTING_FORMAL_EQUATION_CONTRADICTION",
                                "index": chk_idx,
                                "source_op": chk.source_op,
                                "target_op": chk.target_op,
                                "residual": str(fe_diff),
                            })
                except (ValidationError, ValueError, TypeError, ArithmeticError, RecursionError) as exc:
                    if chk.exact_symbolic_match:
                        failures.append({
                            "violation": "INVALID_COMMUTING_FORMAL_EQUATION",
                            "index": chk_idx,
                            "error": str(exc),
                        })
            checks_formally_proven.append(proven)

        all_vc_eq_proven = bool(bridge.validity_constraints)
        for c_idx, c_ast in enumerate(bridge.validity_constraints):
            try:
                canon_c = canonicalize_ast(c_ast, make_monic=False)
                if canon_c.op not in ("eq", "le", "lt") or len(canon_c.args) != 2:
                    all_vc_eq_proven = False
                    failures.append({
                        "violation": "INVALID_VALIDITY_CONSTRAINT_AST",
                        "index": c_idx,
                        "error": f"Expected relational op eq/le/lt, got {canon_c.op!r}.",
                    })
                    continue
                lhs_s = ast_to_sympy(canon_c.args[0]).subs(sym_subs)
                rhs_s = ast_to_sympy(canon_c.args[1]).subs(sym_subs)
                diff_s = sp.expand(lhs_s - rhs_s)
                if canon_c.op == "eq":
                    if not _is_sympy_zero(diff_s):
                        all_vc_eq_proven = False
                        failures.append({
                            "violation": "VALIDITY_CONSTRAINT_VIOLATED",
                            "index": c_idx,
                            "op": "eq",
                            "residual": str(diff_s),
                        })
                else:
                    all_vc_eq_proven = False
                    rel_expr = sp.Le(lhs_s, rhs_s) if canon_c.op == "le" else sp.Lt(lhs_s, rhs_s)
                    truth = sp.simplify(rel_expr)
                    if truth is sp.S.true or truth is True:
                        continue
                    if not diff_s.free_symbols:
                        val_d = complex(diff_s.evalf())
                        if math.isfinite(val_d.real) and abs(val_d.imag) <= 1e-12:
                            ok_ineq = (val_d.real <= 0.0) if canon_c.op == "le" else (val_d.real < 0.0)
                            if ok_ineq:
                                continue
                    failures.append({
                        "violation": "VALIDITY_CONSTRAINT_VIOLATED",
                        "index": c_idx,
                        "op": canon_c.op,
                        "residual": str(diff_s),
                    })
            except (ValidationError, ValueError, TypeError, ArithmeticError, RecursionError) as exc:
                all_vc_eq_proven = False
                failures.append({"violation": "INVALID_VALIDITY_CONSTRAINT_AST", "index": c_idx, "error": str(exc)})

        for m_idx, m_ast in enumerate(bridge.metric_axioms):
            try:
                canonicalize_ast(m_ast, make_monic=False)
            except (ValidationError, ValueError, TypeError, RecursionError) as exc:
                failures.append({"violation": "INVALID_METRIC_AXIOM_AST", "index": m_idx, "error": str(exc)})

        # 5. Inspect actual payload symbols for Spin(10) / Clifford / Yukawa invariants
        #    (never trigger via naive hash substrings or check only a verifier-local singleton).
        engine: VerifierEngine = "SYMPY"
        spin10_markers = any(
            k.startswith(("Cl_", "Yukawa_", "Spin10_", "Higgs_", "Unbroken_", "U1_Center_"))
            or k in ("unbroken_dim", "u1_center_dim")
            for k in bridge.symbol_dictionary
        )
        if self.enable_spinor_screen and spin10_markers:
            engine = "PYTORCH_SPINOR"
            axioms.append("SPIN10_PAYLOAD_INVARIANT_SCREEN")
            # Validate Spin(10) algebraic bounds on actual payload values
            for dim_key in ("Unbroken_Dim", "Unbroken_Gauge_Dim", "unbroken_dim"):
                if dim_key in rational_vals:
                    v_dim = rational_vals[dim_key]
                    if abs(v_dim - round(v_dim)) > 1e-9:
                        failures.append({
                            "violation": "SPIN10_NON_INTEGER_DIM",
                            "symbol": dim_key,
                            "value": v_dim,
                        })
                    elif not (0.0 <= v_dim <= 45.0):
                        failures.append({
                            "violation": "SPIN10_UNBROKEN_DIM_OUT_OF_RANGE",
                            "symbol": dim_key,
                            "value": v_dim,
                        })
            for u1_key in ("U1_Center_Dim", "u1_center_dim"):
                if u1_key in rational_vals:
                    v_u1 = rational_vals[u1_key]
                    if abs(v_u1 - round(v_u1)) > 1e-9:
                        failures.append({
                            "violation": "SPIN10_NON_INTEGER_DIM",
                            "symbol": u1_key,
                            "value": v_u1,
                        })
                    elif not (0.0 <= v_u1 <= 5.0):
                        failures.append({
                            "violation": "SPIN10_U1_RANK_OUT_OF_RANGE",
                            "symbol": u1_key,
                            "value": v_u1,
                        })
            if "Yukawa_Chi2_Total" in rational_vals and rational_vals["Yukawa_Chi2_Total"] < 0.0:
                failures.append({
                    "violation": "NEGATIVE_YUKAWA_CHI2",
                    "value": rational_vals["Yukawa_Chi2_Total"],
                })
            if "Yukawa_Max_Abs_Coupling" in rational_vals and rational_vals["Yukawa_Max_Abs_Coupling"] < 0.0:
                failures.append({
                    "violation": "NEGATIVE_YUKAWA_COUPLING",
                    "value": rational_vals["Yukawa_Max_Abs_Coupling"],
                })
            basis = self._get_spin10_basis()
            cc_ax = basis.cc.verify_axioms()
            if max(cc_ax.values()) > 1e-12:
                failures.append({"violation": "SPIN10_C_AXIOM_ERROR", "residuals": cc_ax})

        log_hash = _safe_json_sha256(bridge.model_dump(mode="json"))

        if failures:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine=engine,
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms,
                proof_or_log_hash=log_hash,
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )

        # Pure algebraic identity bridges earn SYMBOLIC_PASS (unlocking Stage-2 Lean 4)
        # only when the gate itself proved every eq(...) validity_constraint and every
        # commuting check's formal_equation identically zero via SymPy — never from the
        # self-declared exact_symbolic_match / discrepancy_norm fields alone.
        all_checks_formally_proven = bool(checks_formally_proven) and all(checks_formally_proven)
        is_pure_algebraic_bridge = (
            engine == "SYMPY"
            and bridge.morphism_kind != "RG_FLOW_LIFT"
            and all_vc_eq_proven
            and all_checks_formally_proven
        )
        granted: EpistemicState = "SYMBOLIC_PASS" if is_pure_algebraic_bridge else "NUMERICAL_PASS"
        if is_pure_algebraic_bridge:
            axioms.append("BRIDGE_VALIDITY_CONSTRAINTS_PROVEN")
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine=engine,
            verdict="PASS",
            granted_state=granted,
            checked_axioms=axioms,
            proof_or_log_hash=log_hash,
            counterexample_witness=None,
            elapsed_ms=0,
        )
