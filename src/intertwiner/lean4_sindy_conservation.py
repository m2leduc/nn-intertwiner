from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from intertwiner.blackboard_ast import (
    ExactRational,
    ExprAST,
    Rat,
    canonicalize_ast,
)
from intertwiner.blackboard_worker import (
    ArtifactKind,
    GateEvaluationResult,
    canonical_payload_hash,
)
from intertwiner.jet_sindy_poincare import (
    CandidateInvariant,
    DynamicalInvariantSpec,
    JetDiscoveryArtifacts,
    SymmetryGenerator,
)
from intertwiner.lean4_verifier_plugin import (
    LEAN4_CORE_PRELUDE,
    Lean4EnabledGateDispatcher,
    Lean4VerifierPlugin,
    LeanObligationBundle,
    _IDENT_SANITIZE_RE,
    _LeanPExprTree,
    _collect_ast_symbols,
    _compile_ast_structural,
    _is_poly_expr_ast,
    _p_add,
    _p_const,
    _p_mul,
    _p_var,
    _safe_lean_var,
    compile_dynamical_invariant_obligations,
)

# =============================================================================
# 1. Lean 4 Core Extension: In-Kernel Formal Derivatives & Lie Conservation
# =============================================================================

LEAN4_CONSERVATION_PRELUDE = r"""
namespace PhysicsBlackboard

-- Formal algebraic partial derivative inside the Lean 4 kernel (no Python/SymPy TCB)
def PExpr.deriv (k : Nat) : PExpr → PExpr
  | .c _ => .c 0
  | .v i => if i == k then .c 1 else .c 0
  | .add a b => .add (a.deriv k) (b.deriv k)
  | .mul a b => .add (.mul (a.deriv k) b) (.mul a (b.deriv k))

-- Symbolic Lie derivative L_F(h) = sum_i (dh/dx_i) * F_i
def PExpr.lieDeriv : List (Nat × PExpr) → PExpr → PExpr
  | [], _ => .c 0
  | (i, fi) :: rest, h => .add (.mul (h.deriv i) fi) (PExpr.lieDeriv rest h)

-- Direct evaluation of sum_i (dh/dx_i)(x) * F_i(x)
def evalLieDeriv (env : Nat → Int) : List (Nat × PExpr) → PExpr → Int
  | [], _ => 0
  | (i, fi) :: rest, h => (h.deriv i).eval env * fi.eval env + evalLieDeriv env rest h

theorem PExpr.lieDeriv_eval (env : Nat → Int) (h : PExpr) :
    ∀ vf, (PExpr.lieDeriv vf h).eval env = evalLieDeriv env vf h
  | [] => rfl
  | (_, _) :: rest => by
    simp only [PExpr.lieDeriv, PExpr.eval, evalLieDeriv]
    rw [PExpr.lieDeriv_eval env h rest]

-- Reflective conservation theorem for polynomial invariants: sum_i (dh/dx_i) * F_i = 0
theorem conservation_of_norm (vf : List (Nat × PExpr)) (h : PExpr)
    (hnorm : (PExpr.lieDeriv vf h).norm = []) :
    ∀ env, evalLieDeriv env vf h = 0 := fun env => by
  have h0 : (PExpr.c 0).norm = [] := rfl
  rw [← PExpr.lieDeriv_eval env h vf]
  exact peq_of_norm (PExpr.lieDeriv vf h) (.c 0) (hnorm.trans h0.symm) env

-- Quotient-rule Lie conservation for Laurent/rational invariants h = num / den:
--   d(num / den)/dt = 0  <=>  den * L_F(num) = num * L_F(den)
def PExpr.quotLieDerivLhs (vf : List (Nat × PExpr)) (num den : PExpr) : PExpr :=
  .mul den (PExpr.lieDeriv vf num)

def PExpr.quotLieDerivRhs (vf : List (Nat × PExpr)) (num den : PExpr) : PExpr :=
  .mul num (PExpr.lieDeriv vf den)

theorem quot_conservation_of_norm (vf : List (Nat × PExpr)) (num den : PExpr)
    (hnorm : (PExpr.quotLieDerivLhs vf num den).norm = (PExpr.quotLieDerivRhs vf num den).norm) :
    ∀ env, den.eval env * evalLieDeriv env vf num
           = num.eval env * evalLieDeriv env vf den := fun env => by
  have heq := peq_of_norm (PExpr.quotLieDerivLhs vf num den) (PExpr.quotLieDerivRhs vf num den) hnorm env
  simpa only [PExpr.quotLieDerivLhs, PExpr.quotLieDerivRhs, PExpr.eval, PExpr.lieDeriv_eval] using heq

-- Symmetry commutator conservation [L, F]^j = 0  <=>  L(F_j) = F(L_j)
theorem symmetry_commutator_of_norm (vfL vfF : List (Nat × PExpr)) (compL compF : PExpr)
    (hnorm : (PExpr.lieDeriv vfL compF).norm = (PExpr.lieDeriv vfF compL).norm) :
    ∀ env, evalLieDeriv env vfL compF = evalLieDeriv env vfF compL := fun env => by
  have heq := peq_of_norm (PExpr.lieDeriv vfL compF) (PExpr.lieDeriv vfF compL) hnorm env
  simpa only [PExpr.lieDeriv_eval] using heq

end PhysicsBlackboard
"""

# =============================================================================
# 2. Structural Laurent & Vector-Field Compilers (Zero SymPy Expansion)
# =============================================================================

def _is_laurent_expr_ast(node: ExprAST) -> bool:
    """True for polynomial or rational/Laurent ExprASTs (allowing negative integer powers)."""
    if node.op in {"sym", "rat"}:
        return True
    if node.op in {"add", "mul"}:
        return all(_is_laurent_expr_ast(a) for a in node.args)
    if node.op == "pow":
        base, exp = node.args
        return (
            exp.op == "rat"
            and isinstance(exp.value, ExactRational)
            and exp.value.q == 1
            and _is_laurent_expr_ast(base)
        )
    return False

def _p_is_one(tree: _LeanPExprTree) -> bool:
    return tree.pexpr_src == "PExpr.c 1"

def _p_mul_clean(a: _LeanPExprTree, b: _LeanPExprTree) -> _LeanPExprTree:
    if _p_is_one(a):
        return b
    if _p_is_one(b):
        return a
    return _p_mul(a, b)

def _p_pow_clean(base: _LeanPExprTree, exp: int) -> _LeanPExprTree:
    if exp == 0:
        return _p_const(1)
    acc = base
    for _ in range(exp - 1):
        acc = _p_mul_clean(acc, base)
    return acc

def _compile_laurent_ast_structural(
    node: ExprAST, var_index: dict[str, tuple[int, str]]
) -> tuple[_LeanPExprTree, _LeanPExprTree, int]:
    """
    Structurally represent a polynomial or Laurent ExprAST as:
        node == num_tree / (int_denom * den_tree)
    with zero algebraic expansion. Pure polynomials always yield den_tree == PExpr.c 1.
    """
    if node.op == "sym":
        assert isinstance(node.value, str)
        idx, lvar = var_index[node.value]
        return _p_var(idx, lvar), _p_const(1), 1

    if node.op == "rat":
        assert isinstance(node.value, ExactRational)
        return _p_const(node.value.p), _p_const(1), node.value.q

    if node.op == "mul":
        if not node.args:
            return _p_const(1), _p_const(1), 1
        num, den, q = _compile_laurent_ast_structural(node.args[0], var_index)
        for arg in node.args[1:]:
            n_i, d_i, q_i = _compile_laurent_ast_structural(arg, var_index)
            num = _p_mul_clean(num, n_i)
            den = _p_mul_clean(den, d_i)
            q *= q_i
        return num, den, q

    if node.op == "add":
        if not node.args:
            return _p_const(0), _p_const(1), 1
        num, den, q = _compile_laurent_ast_structural(node.args[0], var_index)
        for arg in node.args[1:]:
            n_i, d_i, q_i = _compile_laurent_ast_structural(arg, var_index)
            q_lcm = math.lcm(q, q_i)
            s1 = q_lcm // q
            s2 = q_lcm // q_i
            lhs_scaled = _p_mul_clean(_p_const(s1), num)
            rhs_scaled = _p_mul_clean(_p_const(s2), n_i)
            if den.pexpr_src == d_i.pexpr_src:
                num = _p_add(lhs_scaled, rhs_scaled)
                q = q_lcm
            else:
                num = _p_add(_p_mul_clean(lhs_scaled, d_i), _p_mul_clean(rhs_scaled, den))
                den = _p_mul_clean(den, d_i)
                q = q_lcm
        return num, den, q

    if node.op == "pow":
        base, exp = node.args
        assert exp.op == "rat" and isinstance(exp.value, ExactRational) and exp.value.q == 1
        k = exp.value.p
        if k == 0:
            return _p_const(1), _p_const(1), 1
        bn, bd, bq = _compile_laurent_ast_structural(base, var_index)
        if k > 0:
            return _p_pow_clean(bn, k), _p_pow_clean(bd, k), bq ** k
        # Negative power: (bn / (bq * bd))^{-|k|} = (bq^{|k|} * bd^{|k|}) / bn^{|k|}
        if bn.pexpr_src == "PExpr.c 0":
            raise ValueError("Division by zero literal in negative power ExprAST.")
        ak = -k
        new_num = _p_mul_clean(_p_const(bq ** ak), _p_pow_clean(bd, ak))
        new_den = _p_pow_clean(bn, ak)
        return new_num, new_den, 1

    raise ValueError(f"Unsupported ExprAST op for Laurent PExpr compilation: {node.op!r}")

def _compile_vector_field_common_denom(
    ordered_syms: Sequence[str],
    vf_asts: dict[str, ExprAST],
    var_index: dict[str, tuple[int, str]],
) -> tuple[list[_LeanPExprTree], int]:
    """
    Compile a polynomial vector field F(x) into integer PExpr components
    sharing a single positive common denominator D_F: F_i = scaled_i / D_F.
    """
    raw_compiled: list[tuple[_LeanPExprTree, int]] = []
    for sym in ordered_syms:
        ast_i = vf_asts.get(sym, Rat(0))
        if not _is_poly_expr_ast(ast_i):
            raise ValueError(f"Vector field component F[{sym!r}] must be polynomial for Lean 4 PExpr reflection.")
        raw_compiled.append(_compile_ast_structural(ast_i, var_index))

    D_F = 1
    for _, d_i in raw_compiled:
        D_F = math.lcm(D_F, d_i)

    scaled = [
        _p_mul_clean(_p_const(D_F // d_i), tree_i) for tree_i, d_i in raw_compiled
    ]
    return scaled, D_F

def _env_expr_lean(ordered_syms: Sequence[str]) -> tuple[str, str, str]:
    binders = " ".join(f"({_safe_lean_var(s)} : Int)" for s in ordered_syms)
    intros = " ".join(_safe_lean_var(s) for s in ordered_syms)
    arms = " ".join(f"| {i} => {_safe_lean_var(s)}" for i, s in enumerate(ordered_syms))
    env_fn = f"(fun idx => match idx with {arms} | _ => 0)"
    return binders, intros, env_fn

# =============================================================================
# 3. SINDy Conservation & Symmetry-Commutator Lean 4 Bundle Compiler
# =============================================================================

def compile_sindy_conservation_bundle(
    vector_field_asts: dict[str, ExprAST],
    conserved_invariants: Sequence[CandidateInvariant | ExprAST],
    *,
    phase_symbol_order: Optional[Sequence[str]] = None,
    symmetry_generators: Sequence[SymmetryGenerator] = (),
    verify_symmetries: bool = True,
    extra_tail_blocks: Sequence[str] = (),
    extra_theorems: Sequence[str] = (),
    extra_axioms: Sequence[str] = (),
) -> LeanObligationBundle:
    """
    Generate a standalone Lean 4 obligation bundle proving:
      1. Universal conservation sum_i (dh/dx_i) * F_i(x) = 0 for every polynomial
         invariant h(x) (and M * L_F(P) = P * L_F(M) for Laurent invariants h = P/M).
      2. Optional universal symmetry commutation [L_a, F]^j = 0 for polynomial
         symmetry generators L_a.
    """
    # Collect full ordered phase-space variable table
    sym_set: set[str] = set(vector_field_asts.keys())
    for ast_i in vector_field_asts.values():
        _collect_ast_symbols(ast_i, sym_set)
    inv_asts: list[ExprAST] = [
        inv.expr if isinstance(inv, CandidateInvariant) else inv for inv in conserved_invariants
    ]
    for h_ast in inv_asts:
        _collect_ast_symbols(h_ast, sym_set)
    if verify_symmetries:
        for gen in symmetry_generators:
            for g_ast in gen.vector_field_ast.values():
                _collect_ast_symbols(g_ast, sym_set)

    if phase_symbol_order is not None:
        ordered_syms = list(phase_symbol_order) + sorted(sym_set - set(phase_symbol_order))
    else:
        ordered_syms = sorted(sym_set)

    if not ordered_syms:
        raise ValueError("Cannot emit conservation proofs for an empty phase space.")

    var_index = {s: (i, _safe_lean_var(s)) for i, s in enumerate(ordered_syms)}
    binders, intros, env_fn = _env_expr_lean(ordered_syms)

    # Compile SINDy vector field F(x) with positive common denominator D_F
    vf_trees, D_F = _compile_vector_field_common_denom(ordered_syms, vector_field_asts, var_index)
    vf_entries = ",\n  ".join(f"({i}, {t.pexpr_src})" for i, t in enumerate(vf_trees))

    blocks: list[str] = [
        f"-- Cleared common denominator for vector field F(x): D_F = {D_F}",
        f"def sindy_vf : List (Nat × PExpr) := [\n  {vf_entries}\n]",
    ]
    theorems: list[str] = list(extra_theorems)
    axioms: list[str] = list(extra_axioms)

    # Verify D_F > 0 so clearing denominator preserves exact zero-equivalence
    thm_df = "sindy_vf_common_denom_pos"
    blocks.extend([
        f"theorem {thm_df} : ({D_F} : Nat) > 0 := by decide",
        f"#print axioms {thm_df}",
    ])
    theorems.append(thm_df)
    axioms.append("LEAN4_SINDY_VF_DENOM_POS")

    # 1. Emit universal conservation theorems for every formalizable invariant h(x)
    n_inv_emitted = 0
    for idx, h_ast in enumerate(inv_asts):
        if not _is_laurent_expr_ast(h_ast):
            continue
        num_tree, den_tree, _ = _compile_laurent_ast_structural(h_ast, var_index)
        n_inv_emitted += 1

        if _p_is_one(den_tree):
            # Pure polynomial invariant: sum_i (dh/dx_i)(x) * F_i(x) = 0
            def_h = f"sindy_inv_{idx}"
            thm = f"sindy_conservation_inv_{idx}"
            blocks.extend([
                f"def {def_h} : PExpr := {num_tree.pexpr_src}",
                f"theorem {thm} : ∀ {binders}, evalLieDeriv {env_fn} sindy_vf {def_h} = 0 := by",
                f"  intro {intros}",
                f"  exact conservation_of_norm sindy_vf {def_h} (by decide) {env_fn}",
                f"#print axioms {thm}",
            ])
            theorems.append(thm)
            axioms.append(f"LEAN4_CONSERVATION_POLY_INV_{idx}")
        else:
            # Laurent / inverse-coupling invariant h = num / den:
            # proves den(x) * L_F(num)(x) = num(x) * L_F(den)(x) universally
            def_num = f"sindy_inv_{idx}_num"
            def_den = f"sindy_inv_{idx}_den"
            thm = f"sindy_quot_conservation_inv_{idx}"
            blocks.extend([
                f"def {def_num} : PExpr := {num_tree.pexpr_src}",
                f"def {def_den} : PExpr := {den_tree.pexpr_src}",
                f"theorem {thm} : ∀ {binders},",
                f"    {def_den}.eval {env_fn} * evalLieDeriv {env_fn} sindy_vf {def_num}",
                f"    = {def_num}.eval {env_fn} * evalLieDeriv {env_fn} sindy_vf {def_den} := by",
                f"  intro {intros}",
                f"  exact quot_conservation_of_norm sindy_vf {def_num} {def_den} (by decide) {env_fn}",
                f"#print axioms {thm}",
            ])
            theorems.append(thm)
            axioms.append(f"LEAN4_CONSERVATION_LAURENT_INV_{idx}")

    # 2. Emit universal symmetry-commutation theorems [L_a, F]^j = 0
    n_sym_emitted = 0
    if verify_symmetries:
        for g_idx, gen in enumerate(symmetry_generators):
            if not all(_is_poly_expr_ast(a) for a in gen.vector_field_ast.values()):
                continue
            safe_g = _IDENT_SANITIZE_RE.sub("_", gen.name) or f"L{g_idx}"
            g_trees, D_L = _compile_vector_field_common_denom(
                ordered_syms, gen.vector_field_ast, var_index
            )
            g_entries = ",\n  ".join(f"({i}, {t.pexpr_src})" for i, t in enumerate(g_trees))
            vf_g_def = f"sindy_sym_vf_{g_idx}_{safe_g}"
            blocks.append(f"-- Symmetry generator {gen.name} (D_L = {D_L})")
            blocks.append(f"def {vf_g_def} : List (Nat × PExpr) := [\n  {g_entries}\n]")

            for comp_i, sym_name in enumerate(ordered_syms):
                safe_c = _IDENT_SANITIZE_RE.sub("_", sym_name)
                thm_c = f"sindy_sym_comm_{g_idx}_{safe_g}_comp_{comp_i}_{safe_c}"
                compL_src = g_trees[comp_i].pexpr_src
                compF_src = vf_trees[comp_i].pexpr_src
                blocks.extend([
                    f"theorem {thm_c} : ∀ {binders},",
                    f"    evalLieDeriv {env_fn} {vf_g_def} ({compF_src})",
                    f"    = evalLieDeriv {env_fn} sindy_vf ({compL_src}) := by",
                    f"  intro {intros}",
                    f"  exact symmetry_commutator_of_norm {vf_g_def} sindy_vf ({compL_src}) ({compF_src}) (by decide) {env_fn}",
                    f"#print axioms {thm_c}",
                ])
                theorems.append(thm_c)
                n_sym_emitted += 1
            axioms.append(f"LEAN4_SYMMETRY_COMMUTATOR_{safe_g.upper()}")

    if n_inv_emitted == 0 and n_sym_emitted == 0 and not extra_theorems:
        raise ValueError("No formalizable polynomial/Laurent invariants or symmetries found.")

    blocks.extend(extra_tail_blocks)

    src = (
        LEAN4_CORE_PRELUDE
        + "\n"
        + LEAN4_CONSERVATION_PRELUDE
        + "\nopen PhysicsBlackboard\n\n"
        + "\n\n".join(blocks)
        + "\n"
    )
    return LeanObligationBundle(src, tuple(theorems), tuple(axioms))

# =============================================================================
# 4. Payload Helper & Extended Lean4VerifierPlugin / VerificationGateDispatcher
# =============================================================================

def attach_sindy_vector_field(
    discovery: JetDiscoveryArtifacts,
) -> dict[str, Any]:
    """
    Serialize a JetDiscoveryArtifacts DynamicalInvariantSpec payload with
    `vector_field_ast` attached so Lean4ConservationPlugin proves dh/dt = 0
    automatically when promoting SYMBOLIC_PASS -> FORMALLY_PROVEN.
    """
    payload = discovery.spec.model_dump(mode="json")
    payload["vector_field_ast"] = {
        sym: ast.model_dump(mode="json")
        for sym, ast in discovery.sindy_field.vector_field_asts.items()
    }
    return payload

class Lean4ConservationPlugin(Lean4VerifierPlugin):
    """
    Extends Lean4VerifierPlugin so DYNAMICAL_INVARIANT artifacts carrying
    `vector_field_ast` emit universal Lean 4 conservation proofs (dh/dt = 0)
    and symmetry-commutator proofs ([L_a, F] = 0) alongside Lie/Jacobi proofs.
    """

    def __init__(
        self,
        *,
        verify_symmetries: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.verify_symmetries = verify_symmetries

    def compile_artifact_bundle(
        self, artifact_kind: ArtifactKind, payload: dict[str, Any]
    ) -> LeanObligationBundle:
        if artifact_kind == "DYNAMICAL_INVARIANT" and payload.get("vector_field_ast"):
            spec = DynamicalInvariantSpec.model_validate(payload)
            vf_asts = {
                sym: ExprAST.model_validate(raw_ast)
                for sym, raw_ast in payload["vector_field_ast"].items()
            }
            phase_order = [s.name for s in spec.phase_symbols]

            # Also include Lie antisymmetry & Jacobi obligations if structure_constants exist
            extra_blocks: list[str] = []
            extra_thms: list[str] = []
            extra_ax: list[str] = []
            if spec.structure_constants:
                base_bundle = compile_dynamical_invariant_obligations(payload)
                marker = "open PhysicsBlackboard"
                tail = base_bundle.lean_source.split(marker, 1)[1].strip()
                # Keep only the Lie antisymmetry/Jacobi definitions & theorems
                extra_blocks.append(tail)
                extra_thms.extend(base_bundle.theorem_names)
                extra_ax.extend(base_bundle.checked_axioms)

            return compile_sindy_conservation_bundle(
                vf_asts,
                spec.conserved_invariants,
                phase_symbol_order=phase_order,
                symmetry_generators=spec.symmetry_generators,
                verify_symmetries=self.verify_symmetries,
                extra_tail_blocks=extra_blocks,
                extra_theorems=extra_thms,
                extra_axioms=extra_ax,
            )

        return super().compile_artifact_bundle(artifact_kind, payload)

    def verify_sindy_discovery(
        self,
        discovery: JetDiscoveryArtifacts,
        *,
        current_epistemic_state: str = "SYMBOLIC_PASS",
        require_symbolic_pass: bool = False,
    ) -> GateEvaluationResult:
        """Direct convenience hook for verifying JetDiscoveryArtifacts from jet_sindy_poincare.py."""
        payload = attach_sindy_vector_field(discovery)
        c_hash = canonical_payload_hash("DYNAMICAL_INVARIANT", payload)
        return self.verify_artifact(
            canonical_hash=c_hash,
            artifact_kind="DYNAMICAL_INVARIANT",
            payload=payload,
            current_epistemic_state=current_epistemic_state,
            require_symbolic_pass=require_symbolic_pass,
        )

class Lean4ConservationDispatcher(Lean4EnabledGateDispatcher):
    """Drop-in VerificationGateDispatcher wired with Lean4ConservationPlugin."""

    def __init__(
        self,
        *,
        lean_plugin: Optional[Lean4ConservationPlugin] = None,
        auto_promote_to_lean4: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            lean_plugin=lean_plugin or Lean4ConservationPlugin(),
            auto_promote_to_lean4=auto_promote_to_lean4,
            **kwargs,
        )

# =============================================================================
# 5. Self-Test: 6D Oscillator (Poly + Symmetry), SM 1-Loop RG (Laurent) & False Claim
# =============================================================================

if __name__ == "__main__":
    import sympy as sp
    from intertwiner.blackboard_ast import Op, Sym, sympy_to_ast
    from intertwiner.jet_sindy_poincare import SymbolDecl

    plugin = Lean4ConservationPlugin()
    dispatcher = Lean4ConservationDispatcher(lean_plugin=plugin)

    # --- Case A: 6D Isotropic Anharmonic Oscillator (Polynomial F, J1, Quartic H, SO(3) L1) ---
    q1, q2, q3, p1, p2, p3 = sp.symbols("q1 q2 q3 p1 p2 p3")
    r2 = q1**2 + q2**2 + q3**2
    osc_vf = {
        "q1": sympy_to_ast(p1),
        "q2": sympy_to_ast(p2),
        "q3": sympy_to_ast(p3),
        "p1": sympy_to_ast(-(1 + r2) * q1),
        "p2": sympy_to_ast(-(1 + r2) * q2),
        "p3": sympy_to_ast(-(1 + r2) * q3),
    }
    J1_ast = sympy_to_ast(q2 * p3 - q3 * p2)
    H_ast = sympy_to_ast(
        sp.Rational(1, 2) * (p1**2 + p2**2 + p3**2)
        + sp.Rational(1, 2) * r2
        + sp.Rational(1, 4) * (r2**2)
    )
    L1_gen = SymmetryGenerator(
        name="L1",
        vector_field_ast={
            "q1": Rat(0), "q2": Sym("q3"), "q3": Op("mul", Rat(-1), Sym("q2")),
            "p1": Rat(0), "p2": Sym("p3"), "p3": Op("mul", Rat(-1), Sym("p2")),
        },
        commutator_residual_inf=0.0,
    )
    osc_payload = DynamicalInvariantSpec(
        source_complex_hash="unnamed_6d_oscillator",
        phase_symbols=[SymbolDecl(name=n) for n in ["q1", "q2", "q3", "p1", "p2", "p3"]],
        jet_order=1,
        ambient_dim=6,
        intrinsic_dim_est=2.0,
        invariant_count_gap=4,
        noise_scale_plateau=(0.02, 0.25),
        symmetry_generators=[L1_gen],
        conserved_invariants=[
            CandidateInvariant(expr=J1_ast, complexity_nodes=7, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=True),
            CandidateInvariant(expr=H_ast, complexity_nodes=30, max_drift_dh_dt=0.0, is_hilbert_weyl_basis=True),
        ],
    ).model_dump(mode="json")
    osc_payload["vector_field_ast"] = {k: v.model_dump(mode="json") for k, v in osc_vf.items()}
    osc_bundle = plugin.compile_artifact_bundle("DYNAMICAL_INVARIANT", osc_payload)

    # --- Case B: Standard Model 1-Loop RG (Laurent / Inverse-Coupling Invariant) ---
    a1, a2, a3 = sp.symbols("a_A2_0 a_A1_1 a_U1_Y")
    sm_rg_vf = {
        "a_A2_0": sympy_to_ast(-14 * a1**2),
        "a_A1_1": sympy_to_ast(sp.Rational(-19, 3) * a2**2),
        "a_U1_Y": sympy_to_ast(sp.Rational(41, 5) * a3**2),
    }
    rg_inv_1 = sympy_to_ast(a1**(-1) - sp.Rational(42, 19) * a2**(-1))
    rg_inv_2 = sympy_to_ast(a1**(-1) + sp.Rational(70, 41) * a3**(-1))
    rg_payload = DynamicalInvariantSpec(
        source_complex_hash="sm_rg_1loop",
        phase_symbols=[SymbolDecl(name=n) for n in ["a_A2_0", "a_A1_1", "a_U1_Y"]],
        jet_order=2,
        ambient_dim=3,
        intrinsic_dim_est=1.0,
        invariant_count_gap=2,
        noise_scale_plateau=(0.01, 0.2),
        conserved_invariants=[
            CandidateInvariant(expr=rg_inv_1, complexity_nodes=8, max_drift_dh_dt=0.0),
            CandidateInvariant(expr=rg_inv_2, complexity_nodes=8, max_drift_dh_dt=0.0),
        ],
    ).model_dump(mode="json")
    rg_payload["vector_field_ast"] = {k: v.model_dump(mode="json") for k, v in sm_rg_vf.items()}
    rg_bundle = plugin.compile_artifact_bundle("DYNAMICAL_INVARIANT", rg_payload)

    # --- Case C: Deliberate Non-Conserved Candidate (Must Be Rejected by Lean 4) ---
    fake_bundle = compile_sindy_conservation_bundle(
        osc_vf,
        [sympy_to_ast(q1**2 + p2**2)],
        phase_symbol_order=["q1", "q2", "q3", "p1", "p2", "p3"],
    )

    if not plugin.is_available():
        print("[INFO] `lean` binary not found on PATH; all 3 conservation bundles compiled cleanly.")
        print(f"       6D Oscillator theorems ({len(osc_bundle.theorem_names)}): {osc_bundle.theorem_names}")
        print(f"       SM 1-Loop RG theorems  ({len(rg_bundle.theorem_names)}): {rg_bundle.theorem_names}")
        print("\n--- Preview of Generated 6D Oscillator Conservation Theorem Tail ---")
        print("\n".join(osc_bundle.lean_source.splitlines()[-18:]))
    else:
        for label, payload in [("6D_Oscillator_Poly_and_Sym", osc_payload), ("SM_1Loop_RG_Laurent", rg_payload)]:
            h = canonical_payload_hash("DYNAMICAL_INVARIANT", payload)
            res = dispatcher.evaluate(
                canonical_hash=h,
                artifact_kind="DYNAMICAL_INVARIANT",
                payload=payload,
                requested_gate="LEAN4",
                current_epistemic_state="SYMBOLIC_PASS",
            )
            assert res.verdict == "PASS" and res.granted_state == "FORMALLY_PROVEN", res
            print(
                f"[PASS] {label:27s} -> {res.granted_state} in {res.elapsed_ms}ms "
                f"(checked {len(res.checked_axioms)} obligations)"
            )

        bad_rep = plugin.run_lean_bundle(fake_bundle)
        assert not bad_rep.ok and len(bad_rep.diagnostics) > 0
        print(f"[PASS] Lean 4 rejected non-conserved quantity (q1^2 + p2^2): {bad_rep.diagnostics[0]['message']}")

