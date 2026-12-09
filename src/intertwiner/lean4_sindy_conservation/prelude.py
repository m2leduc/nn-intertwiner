from __future__ import annotations

# =============================================================================
# 1. Lean 4 Core Extension: In-Kernel Algebraic Z Formal Derivatives & Lie Deriv
#    Scope: proves algebraic polynomial/Laurent Lie-derivative cancellation over
#    Int (NOT analytic ODE conservation over Real / HasDerivAt along trajectories).
# =============================================================================

LEAN4_CONSERVATION_PRELUDE = r"""
namespace PhysicsBlackboard

-- Formal algebraic partial derivative over Int inside the Lean 4 kernel
-- (Scope: algebraic polynomial/Laurent Lie-derivative cancellation over Z,
--  not analytic ODE conservation over R)
def PExpr.deriv (k : Nat) : PExpr → PExpr
  | .c _ => .c 0
  | .v i => if i == k then .c 1 else .c 0
  | .add a b => .add (a.deriv k) (b.deriv k)
  | .mul a b => .add (.mul (a.deriv k) b) (.mul a (b.deriv k))

-- Non-vacuity predicates inside the Lean 4 kernel:
-- 1. Denominator polynomial is algebraically non-zero (norm != [])
def PExpr.isNonZero (e : PExpr) : Bool :=
  !e.norm.isEmpty

-- 2. Polynomial invariant is algebraically non-constant (some partial derivative != 0)
def PExpr.isNonConstant (nVars : Nat) (e : PExpr) : Bool :=
  (List.range nVars).any (fun k => !(e.deriv k).norm.isEmpty)

-- 3. Laurent invariant num / den is algebraically non-constant:
--    some partial derivative satisfies den * d(num)/dx_k != num * d(den)/dx_k
def PExpr.quotIsNonConstant (nVars : Nat) (num den : PExpr) : Bool :=
  (List.range nVars).any (fun k =>
    (PExpr.mul den (num.deriv k)).norm != (PExpr.mul num (den.deriv k)).norm)

-- Symbolic Lie derivative L_F(h) = sum_i (dh/dx_i) * F_i
def PExpr.lieDeriv : List (Nat × PExpr) → PExpr → PExpr
  | [], _ => .c 0
  | (i, fi) :: rest, h => .add (.mul (h.deriv i) fi) (PExpr.lieDeriv rest h)

-- Direct evaluation of sum_i (dh/dx_i)(x) * F_i(x) over Int
def evalLieDeriv (env : Nat → Int) : List (Nat × PExpr) → PExpr → Int
  | [], _ => 0
  | (i, fi) :: rest, h => (h.deriv i).eval env * fi.eval env + evalLieDeriv env rest h

theorem PExpr.lieDeriv_eval (env : Nat → Int) (h : PExpr) :
    ∀ vf, (PExpr.lieDeriv vf h).eval env = evalLieDeriv env vf h
  | [] => rfl
  | (_, _) :: rest => by
    simp only [PExpr.lieDeriv, PExpr.eval, evalLieDeriv]
    rw [PExpr.lieDeriv_eval env h rest]

-- Reflective algebraic Lie-derivative cancellation over Z for polynomial invariants:
--   sum_i (dh/dx_i) * F_i = 0 over Int
theorem conservation_of_norm (vf : List (Nat × PExpr)) (h : PExpr)
    (hnorm : (PExpr.lieDeriv vf h).norm = []) :
    ∀ env, evalLieDeriv env vf h = 0 := fun env => by
  have h0 : (PExpr.c 0).norm = [] := rfl
  rw [← PExpr.lieDeriv_eval env h vf]
  exact peq_of_norm (PExpr.lieDeriv vf h) (.c 0) (hnorm.trans h0.symm) env

-- Quotient-rule algebraic Lie-derivative cancellation over Z for Laurent invariants h = num / den:
--   den * L_F(num) = num * L_F(den) over Int (paired with non-zero den & non-constant obligations)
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

-- Symmetry commutator algebraic cancellation over Z: [L, F]^j = 0  <=>  L(F_j) = F(L_j)
theorem symmetry_commutator_of_norm (vfL vfF : List (Nat × PExpr)) (compL compF : PExpr)
    (hnorm : (PExpr.lieDeriv vfL compF).norm = (PExpr.lieDeriv vfF compL).norm) :
    ∀ env, evalLieDeriv env vfL compF = evalLieDeriv env vfF compL := fun env => by
  have heq := peq_of_norm (PExpr.lieDeriv vfL compF) (PExpr.lieDeriv vfF compL) hnorm env
  simpa only [PExpr.lieDeriv_eval] using heq

-- Non-zero symmetry vector field check: at least one component has non-empty normal form
def PExpr.vfIsNonZero (vf : List (Nat × PExpr)) : Bool :=
  vf.any (fun p => !p.2.norm.isEmpty)

-- Exact Lie-bracket closure over Z: scale * [L_a, L_b]^j = rhs^j  (cleared common denominators)
theorem lie_bracket_closure_of_norm (scale : Int) (vfA vfB : List (Nat × PExpr))
    (compA compB rhs : PExpr)
    (hnorm : (PExpr.mul (.c scale) (PExpr.lieDeriv vfA compB)).norm
           = (PExpr.add (PExpr.mul (.c scale) (PExpr.lieDeriv vfB compA)) rhs).norm) :
    ∀ env, scale * evalLieDeriv env vfA compB
           = scale * evalLieDeriv env vfB compA + rhs.eval env := fun env => by
  have heq := peq_of_norm
    (PExpr.mul (.c scale) (PExpr.lieDeriv vfA compB))
    (PExpr.add (PExpr.mul (.c scale) (PExpr.lieDeriv vfB compA)) rhs)
    hnorm env
  simpa only [PExpr.eval, PExpr.lieDeriv_eval] using heq

end PhysicsBlackboard
"""

# =============================================================================
# 2. Structural Laurent & Vector-Field Compilers (Zero SymPy Expansion)
# =============================================================================

MAX_PEXPR_NODES = 4096
MAX_PEXPR_SRC_LEN = 65536
MAX_INT_BITS = 2048
MAX_LEAN_BUNDLE_CHARS = 512 * 1024
MAX_LEAN_THEOREMS = 256
