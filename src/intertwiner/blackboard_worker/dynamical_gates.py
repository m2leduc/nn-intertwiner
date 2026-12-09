from __future__ import annotations

import hashlib
import logging
import math
import random
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal

import sympy as sp
from pydantic import ValidationError

# --- Local 9-module mathematical-physics stack ---
from intertwiner.blackboard_ast import ast_to_sympy, canonicalize_ast
from intertwiner.gap_lie_verifier import (
    AlgebraicSpecRef,
    DynamicalSpecRef,
    compute_jacobiator,
    normalize_structure_constants,
    run_gap_lie_analysis,
    verify_structure_constants_against_algebraic_spec,
)
from intertwiner.jet_sindy_poincare import DynamicalInvariantSpec

from .models import (
    _MAX_STAGE1_AST_NODES,
    GateEvaluationResult,
    VerifierEngine,
    _ast_node_count,
    _is_sympy_zero,
    _safe_json_sha256,
)

logger = logging.getLogger(__name__)

class _DynamicalInvariantMixin:
    """Dynamical invariant verification gate handler."""

    drift_tol: float
    gap_binary: str
    gap_timeout_sec: float
    _has_gap: bool


    # -------------------------------------------------------------------------
    # Gate 4: DYNAMICAL_INVARIANT -> jet_sindy_poincare.py + gap_lie_verifier.py
    # -------------------------------------------------------------------------
    def _check_conserved_drift_and_asts(
        self,
        target_hash: str,
        spec: DynamicalInvariantSpec,
        drift_limit: float,
        axioms: list[str],
    ) -> GateEvaluationResult | None:
        failures: list[dict[str, Any]] = []
        for idx, inv in enumerate(spec.conserved_invariants):
            if (
                not math.isfinite(inv.max_drift_dh_dt)
                or inv.max_drift_dh_dt < 0.0
                or inv.max_drift_dh_dt > drift_limit
            ):
                failures.append({
                    "violation": "INVARIANT_DRIFT_EXCEEDED",
                    "invariant_index": idx,
                    "max_drift_dh_dt": inv.max_drift_dh_dt if math.isfinite(inv.max_drift_dh_dt) else str(inv.max_drift_dh_dt),
                    "limit": drift_limit,
                })
            try:
                canonicalize_ast(inv.expr, make_monic=True)
            except (ValidationError, ValueError, TypeError, RecursionError) as exc:
                failures.append({
                    "violation": "INVALID_INVARIANT_AST",
                    "invariant_index": idx,
                    "error": str(exc),
                })

        if failures:
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms + ["INVARIANT_DRIFT_BOUND"],
                proof_or_log_hash=_safe_json_sha256(failures),
                counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                elapsed_ms=0,
            )
        return None

    def _verify_structure_constants_subgate(
        self,
        target_hash: str,
        spec: DynamicalInvariantSpec,
        parents: Sequence[dict[str, Any]],
        axioms: list[str],
    ) -> tuple[
        GateEvaluationResult | None,
        bool,
        VerifierEngine,
        list[str],
        str,
        list[str],
        dict[tuple[int, int, int], Fraction],
    ]:
        assert spec.structure_constants is not None
        sc_passed = False
        sc_engine: VerifierEngine = "SYMPY"
        sc_axioms: list[str] = []
        sc_log_hash = ""
        sc_names: list[str] = []
        sc_tensor: dict[tuple[int, int, int], Fraction] = {}

        def _err(res: GateEvaluationResult) -> tuple[
            GateEvaluationResult | None,
            bool,
            VerifierEngine,
            list[str],
            str,
            list[str],
            dict[tuple[int, int, int], Fraction],
        ]:
            return res, sc_passed, sc_engine, sc_axioms, sc_log_hash, sc_names, sc_tensor

        gen_names = [g.name for g in spec.symmetry_generators] or None
        try:
            names, tensor, antisym_w = normalize_structure_constants(
                spec.structure_constants, generator_names=gen_names
            )
        except (ValueError, KeyError, TypeError) as exc:
            sc_err = {"violation": "INVALID_STRUCTURE_CONSTANTS", "error": str(exc)}
            return _err(GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms + ["LIE_ANTISYMMETRY"],
                proof_or_log_hash=_safe_json_sha256(sc_err),
                counterexample_witness=sc_err,
                elapsed_ms=0,
            ))
        if antisym_w is not None:
            return _err(GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="GAP",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms + ["LIE_ANTISYMMETRY"],
                proof_or_log_hash=_safe_json_sha256(antisym_w),
                counterexample_witness=antisym_w,
                elapsed_ms=0,
            ))
        sc_names = names
        sc_tensor = tensor

        # Check if any parent artifact is an AlgebraicSpec to compare Cartan type against
        alg_parent = next((p for p in parents if p.get("artifact_kind") == "ALGEBRAIC_SPEC"), None)
        has_alg_cartan = (
            alg_parent is not None
            and isinstance(alg_parent.get("payload"), dict)
            and "cartan_type" in alg_parent["payload"]
        )
        if self._has_gap and has_alg_cartan:
            assert alg_parent is not None
            alg_p = alg_parent["payload"]
            raw_sig = alg_p.get("clifford_signature", (0, 0, 0))
            sig_tup = (
                (int(raw_sig[0]), int(raw_sig[1]), int(raw_sig[2]))
                if isinstance(raw_sig, (list, tuple)) and len(raw_sig) == 3
                else (0, 0, 0)
            )
            rf_policy: Literal["compact", "lorentzian_clifford"] = (
                "lorentzian_clifford"
                if (sig_tup[0] > 0 and sig_tup[1] > 0 and sig_tup[2] == 0)
                else "compact"
            )
            alg_ref = AlgebraicSpecRef(
                canonical_hash=alg_parent["canonical_hash"],
                clifford_signature=sig_tup,
                cartan_type=alg_p["cartan_type"],
                subgroup_cartan=alg_p.get("subgroup_cartan"),
            )
            dyn_ref = DynamicalSpecRef(
                canonical_hash=target_hash,
                generator_names=names,
                structure_constants=spec.structure_constants,
            )
            cert, _ = verify_structure_constants_against_algebraic_spec(
                dyn_ref,
                alg_ref,
                real_form_policy=rf_policy,
                gap_binary=self.gap_binary,
                timeout_sec=self.gap_timeout_sec,
            )
            if cert.verdict != "PASS":
                return _err(GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict=cert.verdict,
                    granted_state=None,
                    checked_axioms=axioms + cert.checked_axioms,
                    proof_or_log_hash=cert.proof_or_log_hash,
                    counterexample_witness=cert.counterexample_witness,
                    elapsed_ms=0,
                ))
            sc_passed = True
            sc_engine = "GAP"
            sc_axioms = list(cert.checked_axioms)
            sc_log_hash = cert.proof_or_log_hash
        else:
            # Exact rational Jacobi check in Python even without an AlgebraicSpec parent
            dim = len(names)
            for i in range(1, dim + 1):
                for j in range(i + 1, dim + 1):
                    for k in range(j + 1, dim + 1):
                        jac = compute_jacobiator(tensor, dim, i, j, k)
                        if jac:
                            jac_witness: dict[str, Any] = {
                                "violation": "JACOBI_IDENTITY_FAILED",
                                "failing_generators": [names[i - 1], names[j - 1], names[k - 1]],
                                "jacobiator_nonzero_components": {
                                    names[m - 1]: str(v) for m, v in jac.items()
                                },
                            }
                            return _err(GateEvaluationResult(
                                target_hash=target_hash,
                                verifier_engine="SYMPY",
                                verdict="FAIL",
                                granted_state=None,
                                checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                                proof_or_log_hash=_safe_json_sha256(jac_witness),
                                counterexample_witness=jac_witness,
                                elapsed_ms=0,
                            ))

            if has_alg_cartan and not self._has_gap:
                return _err(GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="GAP",
                    verdict="UNDECIDED",
                    granted_state=None,
                    checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "GAP_BINARY_AVAILABLE"],
                    proof_or_log_hash=hashlib.sha256(b"gap_missing_cartan").hexdigest(),
                    counterexample_witness={"violation": "GAP_BINARY_NOT_FOUND"},
                    elapsed_ms=0,
                ))

            if self._has_gap:
                gap_an = run_gap_lie_analysis(
                    dim, tensor, gap_binary=self.gap_binary, timeout_sec=self.gap_timeout_sec
                )
                log_hash = hashlib.sha256(gap_an.raw_json.encode("utf-8")).hexdigest()
                if not gap_an.jacobi_ok:
                    gap_jac_witness: dict[str, Any] = {
                        "violation": "JACOBI_IDENTITY_FAILED",
                        "jacobi_counterexample": list(gap_an.jacobi_counterexample)
                        if gap_an.jacobi_counterexample is not None
                        else None,
                    }
                    return _err(GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="FAIL",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"],
                        proof_or_log_hash=log_hash,
                        counterexample_witness=gap_jac_witness,
                        elapsed_ms=0,
                    ))
                if gap_an.semisimple_type_failed:
                    witness = {
                        "violation": "SEMISIMPLE_TYPE_IDENTIFICATION_FAILED",
                        "semisimple_type_raw": gap_an.semisimple_type_raw,
                    }
                    return _err(GateEvaluationResult(
                        target_hash=target_hash,
                        verifier_engine="GAP",
                        verdict="UNDECIDED",
                        granted_state=None,
                        checked_axioms=axioms + ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "KILLING_FORM_SIGNATURE"],
                        proof_or_log_hash=log_hash,
                        counterexample_witness=witness,
                        elapsed_ms=0,
                    ))
                sc_passed = True
                sc_engine = "GAP"
                sc_axioms = ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY", "KILLING_FORM_SIGNATURE"]
                sc_log_hash = log_hash
            else:
                sc_passed = True
                sc_engine = "SYMPY"
                sc_axioms = ["LIE_ANTISYMMETRY", "JACOBI_IDENTITY"]
                sc_log_hash = hashlib.sha256(f"sympy_lie:{target_hash}".encode("ascii")).hexdigest()
        return None, sc_passed, sc_engine, sc_axioms, sc_log_hash, sc_names, sc_tensor

    def _verify_vector_field_invariants_subgate(
        self,
        target_hash: str,
        spec: DynamicalInvariantSpec,
        drift_limit: float,
        base_axioms: list[str],
        sc_passed: bool,
        sc_engine: VerifierEngine,
        sc_log_hash: str,
        sc_names: list[str],
        sc_tensor: dict[tuple[int, int, int], Fraction],
    ) -> GateEvaluationResult | None:
        assert spec.vector_field_ast is not None
        failures: list[dict[str, Any]] = []
        try:
            for vf_k, vf_node in spec.vector_field_ast.items():
                if _ast_node_count(vf_node) > _MAX_STAGE1_AST_NODES:
                    failures.append({
                        "violation": "AST_COMPLEXITY_EXCEEDED",
                        "field": f"vector_field_ast[{vf_k!r}]",
                    })
            vf_sym: dict[sp.Symbol, sp.Expr] = {
                sp.Symbol(k): ast_to_sympy(v) for k, v in spec.vector_field_ast.items()
            }
            declared_sym_set = set(vf_sym.keys())
            declared_name_set = set(spec.vector_field_ast.keys())
            for vf_s, f_expr in vf_sym.items():
                vf_unknown = f_expr.free_symbols - declared_sym_set
                if vf_unknown:
                    failures.append({
                        "violation": "UNDECLARED_VECTOR_FIELD_SYMBOL",
                        "component": vf_s.name,
                        "undeclared_symbols": sorted(s.name for s in vf_unknown),
                    })
            if not failures and not any(not _is_sympy_zero(f_expr) for f_expr in vf_sym.values()):
                failures.append({"violation": "TRIVIAL_ZERO_VECTOR_FIELD"})

            all_exact_zero = True
            max_probe_drift = 0.0
            sym_list = sorted(vf_sym.keys(), key=lambda s: s.name)
            rng_probe = random.Random(20260101)
            probe_pts = [
                {s: rng_probe.uniform(0.25, 1.85) for s in sym_list}
                for _ in range(8)
            ]

            def _probe_rel_drift(
                resid_expr: sp.Basic,
                scale_terms: Sequence[sp.Basic],
                fallback_expr: sp.Basic | None,
                nonfinite_code: str,
                meta: dict[str, Any],
            ) -> None:
                nonlocal max_probe_drift
                for pt in probe_pts:
                    val = complex(resid_expr.evalf(subs=pt))
                    if not (math.isfinite(val.real) and math.isfinite(val.imag)):
                        failures.append({"violation": nonfinite_code, **meta})
                        return
                    term_scale = 0.0
                    for t_expr in scale_terms:
                        t_val = complex(t_expr.evalf(subs=pt))
                        if math.isfinite(t_val.real) and math.isfinite(t_val.imag):
                            term_scale += abs(t_val)
                    if term_scale <= 1e-30:
                        if fallback_expr is not None:
                            fb_val = complex(fallback_expr.evalf(subs=pt))
                            term_scale = (
                                max(1.0, abs(fb_val))
                                if (math.isfinite(fb_val.real) and math.isfinite(fb_val.imag))
                                else 1.0
                            )
                        else:
                            term_scale = 1.0
                    max_probe_drift = max(max_probe_drift, abs(val) / term_scale)

            for idx, inv in enumerate(spec.conserved_invariants):
                if _ast_node_count(inv.expr) > _MAX_STAGE1_AST_NODES:
                    failures.append({"violation": "AST_COMPLEXITY_EXCEEDED", "invariant_index": idx})
                    continue
                h_expr = ast_to_sympy(inv.expr)
                unknown_syms = h_expr.free_symbols - declared_sym_set
                if unknown_syms:
                    failures.append({
                        "violation": "UNDECLARED_INVARIANT_SYMBOL",
                        "invariant_index": idx,
                        "undeclared_symbols": sorted(s.name for s in unknown_syms),
                    })
                    continue
                partials = {sym_var: sp.diff(h_expr, sym_var) for sym_var in vf_sym}
                if not any(not _is_sympy_zero(d_expr) for d_expr in partials.values()):
                    failures.append({
                        "violation": "TRIVIAL_CONSTANT_INVARIANT",
                        "invariant_index": idx,
                    })
                    continue
                term_list = [partials[sym_var] * f_expr for sym_var, f_expr in vf_sym.items()]
                lie_deriv = sp.Add(*term_list) if term_list else sp.Integer(0)
                if not _is_sympy_zero(lie_deriv):
                    all_exact_zero = False
                    _probe_rel_drift(
                        sp.expand(lie_deriv),
                        term_list,
                        h_expr,
                        "LIE_DERIVATIVE_NONFINITE",
                        {"invariant_index": idx},
                    )

            # Validate symmetry generators [L_a, F] = 0 and optional [L_a, L_b] = f^c_{ab} L_c
            compiled_sym_vfs: list[tuple[str, dict[sp.Symbol, sp.Expr]]] = []
            if spec.symmetry_generators and not failures:
                vf_jac = {
                    s_out: {s_in: sp.diff(vf_sym[s_out], s_in) for s_in in sym_list}
                    for s_out in sym_list
                }
                for g_idx, gen in enumerate(spec.symmetry_generators):
                    if not math.isfinite(gen.commutator_residual_inf) or gen.commutator_residual_inf < 0.0:
                        failures.append({
                            "violation": "INVALID_SYMMETRY_RESIDUAL",
                            "generator": gen.name,
                        })
                        continue
                    bad_keys = set(gen.vector_field_ast.keys()) - declared_name_set
                    if bad_keys:
                        failures.append({
                            "violation": "UNDECLARED_SYMMETRY_SYMBOL",
                            "generator": gen.name,
                            "undeclared_symbols": sorted(bad_keys),
                        })
                        continue
                    g_sym: dict[sp.Symbol, sp.Expr] = {}
                    gen_bad = False
                    for s_var in sym_list:
                        raw_g = gen.vector_field_ast.get(s_var.name)
                        if raw_g is None:
                            g_sym[s_var] = sp.Integer(0)
                            continue
                        if _ast_node_count(raw_g) > _MAX_STAGE1_AST_NODES:
                            failures.append({
                                "violation": "AST_COMPLEXITY_EXCEEDED",
                                "generator": gen.name,
                            })
                            gen_bad = True
                            break
                        expr_g = ast_to_sympy(raw_g)
                        unk_g = expr_g.free_symbols - declared_sym_set
                        if unk_g:
                            failures.append({
                                "violation": "UNDECLARED_SYMMETRY_SYMBOL",
                                "generator": gen.name,
                                "undeclared_symbols": sorted(s.name for s in unk_g),
                            })
                            gen_bad = True
                            break
                        g_sym[s_var] = expr_g
                    if gen_bad:
                        continue
                    if not any(not _is_sympy_zero(g_expr) for g_expr in g_sym.values()):
                        failures.append({
                            "violation": "TRIVIAL_ZERO_SYMMETRY_GENERATOR",
                            "generator": gen.name,
                        })
                        continue
                    compiled_sym_vfs.append((gen.name, g_sym))
                    for s_out in sym_list:
                        c_terms = [
                            *(g_sym[s_k] * vf_jac[s_out][s_k] for s_k in sym_list),
                            *(-vf_sym[s_k] * sp.diff(g_sym[s_out], s_k) for s_k in sym_list),
                        ]
                        comm_j = sp.Add(*c_terms) if c_terms else sp.Integer(0)
                        if not _is_sympy_zero(comm_j):
                            all_exact_zero = False
                            _probe_rel_drift(
                                sp.expand(comm_j),
                                c_terms,
                                None,
                                "SYMMETRY_COMMUTATOR_NONFINITE",
                                {"generator": gen.name, "component": s_out.name, "generator_index": g_idx},
                            )

                if sc_passed and sc_tensor and not failures and len(compiled_sym_vfs) == len(sc_names):
                    for a in range(len(compiled_sym_vfs)):
                        name_a, vf_a = compiled_sym_vfs[a]
                        for b in range(a + 1, len(compiled_sym_vfs)):
                            name_b, vf_b = compiled_sym_vfs[b]
                            for s_out in sym_list:
                                lhs_terms = [
                                    *(vf_a[s_k] * sp.diff(vf_b[s_out], s_k) for s_k in sym_list),
                                    *(-vf_b[s_k] * sp.diff(vf_a[s_out], s_k) for s_k in sym_list),
                                ]
                                rhs_terms = [
                                    -sp.Rational(sc_tensor[(a + 1, b + 1, c + 1)].numerator, sc_tensor[(a + 1, b + 1, c + 1)].denominator)
                                    * compiled_sym_vfs[c][1][s_out]
                                    for c in range(len(compiled_sym_vfs))
                                    if (a + 1, b + 1, c + 1) in sc_tensor
                                ]
                                all_t = lhs_terms + rhs_terms
                                diff_ab = sp.Add(*all_t) if all_t else sp.Integer(0)
                                if not _is_sympy_zero(diff_ab):
                                    all_exact_zero = False
                                    _probe_rel_drift(
                                        sp.expand(diff_ab),
                                        all_t,
                                        None,
                                        "LIE_CLOSURE_NONFINITE",
                                        {"generators": [name_a, name_b], "component": s_out.name},
                                    )
            if failures:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="SYMPY",
                    verdict="FAIL",
                    granted_state=None,
                    checked_axioms=base_axioms + ["SYMBOLIC_LIE_DERIVATIVE"],
                    proof_or_log_hash=_safe_json_sha256(failures),
                    counterexample_witness={"violation": failures[0]["violation"], "failures": failures},
                    elapsed_ms=0,
                )
            if all_exact_zero:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine=sc_engine if (sc_passed and sc_engine == "GAP") else "SYMPY",
                    verdict="PASS",
                    granted_state="SYMBOLIC_PASS",
                    checked_axioms=base_axioms + ["SYMBOLIC_LIE_DERIVATIVE_ZERO"],
                    proof_or_log_hash=hashlib.sha256(f"sympy_lie_zero:{target_hash}:{sc_log_hash}".encode("ascii")).hexdigest(),
                    counterexample_witness=None,
                    elapsed_ms=0,
                )
            if max_probe_drift <= drift_limit:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine="FP64_INTEGRATOR",
                    verdict="PASS",
                    granted_state="NUMERICAL_PASS",
                    checked_axioms=base_axioms + ["NUMERICAL_LIE_DERIVATIVE_BOUND"],
                    proof_or_log_hash=hashlib.sha256(f"num_lie:{target_hash}:{max_probe_drift:.3e}".encode("ascii")).hexdigest(),
                    counterexample_witness=None,
                    elapsed_ms=0,
                )
            drift_witness: dict[str, Any] = {
                "violation": "INVARIANT_DRIFT_EXCEEDED",
                "computed_lie_derivative_norm": max_probe_drift,
                "limit": drift_limit,
            }
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="FP64_INTEGRATOR",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=base_axioms + ["NUMERICAL_LIE_DERIVATIVE_BOUND"],
                proof_or_log_hash=_safe_json_sha256(drift_witness),
                counterexample_witness=drift_witness,
                elapsed_ms=0,
            )
        except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as exc:
            witness = {"violation": "LIE_DERIVATIVE_VERIFICATION_ERROR", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=base_axioms + ["SYMBOLIC_LIE_DERIVATIVE"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )
        return None

    def _verify_dynamical_invariant(
        self,
        target_hash: str,
        payload: dict[str, Any],
        *,
        parents: Sequence[dict[str, Any]] = (),
        precision_floor: float | None = None,
    ) -> GateEvaluationResult:
        try:
            spec = DynamicalInvariantSpec.model_validate(payload)
        except (ValidationError, ValueError, TypeError) as exc:
            witness = {"violation": "INVALID_DYNAMICAL_INVARIANT_SPEC", "error": str(exc)}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=["DYNAMICAL_INVARIANT_SCHEMA"],
                proof_or_log_hash=_safe_json_sha256(witness),
                counterexample_witness=witness,
                elapsed_ms=0,
            )

        drift_limit = precision_floor if precision_floor is not None else self.drift_tol
        axioms = ["INVARIANT_AST_CANONICAL"]

        if not spec.conserved_invariants and not spec.structure_constants and not spec.symmetry_generators:
            empty_witness: dict[str, Any] = {"violation": "EMPTY_DYNAMICAL_INVARIANT"}
            return GateEvaluationResult(
                target_hash=target_hash,
                verifier_engine="SYMPY",
                verdict="FAIL",
                granted_state=None,
                checked_axioms=axioms,
                proof_or_log_hash=_safe_json_sha256(empty_witness),
                counterexample_witness=empty_witness,
                elapsed_ms=0,
            )

        if (drift_fail := self._check_conserved_drift_and_asts(target_hash, spec, drift_limit, axioms)) is not None:
            return drift_fail

        sc_passed = False
        sc_engine: VerifierEngine = "SYMPY"
        sc_axioms: list[str] = []
        sc_log_hash = ""
        sc_names: list[str] = []
        sc_tensor: dict[tuple[int, int, int], Fraction] = {}
        if spec.structure_constants:
            err_res, sc_passed, sc_engine, sc_axioms, sc_log_hash, sc_names, sc_tensor = (
                self._verify_structure_constants_subgate(target_hash, spec, parents, axioms)
            )
            if err_res is not None:
                return err_res
            if not spec.conserved_invariants and not spec.symmetry_generators:
                return GateEvaluationResult(
                    target_hash=target_hash,
                    verifier_engine=sc_engine,
                    verdict="PASS",
                    granted_state="SYMBOLIC_PASS",
                    checked_axioms=axioms + sc_axioms,
                    proof_or_log_hash=sc_log_hash,
                    counterexample_witness=None,
                    elapsed_ms=0,
                )

        base_axioms = axioms + sc_axioms
        if spec.vector_field_ast:
            vf_res = self._verify_vector_field_invariants_subgate(
                target_hash,
                spec,
                drift_limit,
                base_axioms,
                sc_passed,
                sc_engine,
                sc_log_hash,
                sc_names,
                sc_tensor,
            )
            if vf_res is not None:
                return vf_res

        no_vf_witness = {
            "violation": "UNVERIFIED_DRIFT_NO_VECTOR_FIELD",
            "reason": "Cannot verify max_drift_dh_dt without vector_field_ast or structure_constants.",
        }
        return GateEvaluationResult(
            target_hash=target_hash,
            verifier_engine="SYMPY",
            verdict="UNDECIDED",
            granted_state=None,
            checked_axioms=base_axioms,
            proof_or_log_hash=_safe_json_sha256(no_vf_witness),
            counterexample_witness=no_vf_witness,
            elapsed_ms=0,
        )
