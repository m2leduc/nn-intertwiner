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
  | .pow _ 0 => .c 0
  | .pow a (n + 1) => .mul (.c (Int.ofNat (n + 1))) (.mul (.pow a n) (a.deriv k))

-- Exact integer determinant & cleared Jacobian minor for functional independence proofs
def removeAt {α : Type} : Nat → List α → List α
  | _, [] => []
  | 0, _ :: xs => xs
  | n + 1, x :: xs => x :: removeAt n xs

def detIntGo (sub : Nat → Int) : Nat → Int → List Int → Int
  | _, _, [] => 0
  | idx, sign, a :: as => sign * a * sub idx + detIntGo sub (idx + 1) (-sign) as

def detIntAux : Nat → List (List Int) → Int
  | 0, _ => 1
  | _, [] => 1
  | _, [row] => match row with | [a] => a | _ => 0
  | fuel + 1, row :: rest =>
    detIntGo (fun idx => detIntAux fuel (rest.map (removeAt idx))) 0 1 row

def detInt (m : List (List Int)) : Int :=
  detIntAux m.length m

def jacEntry (num den : PExpr) (col : Nat) (env : Nat → Int) : Int :=
  den.eval env * (num.deriv col).eval env - num.eval env * (den.deriv col).eval env

def jacobianMinor (env : Nat → Int) (invs : List (PExpr × PExpr)) (cols : List Nat) : List (List Int) :=
  invs.map (fun p => cols.map (fun c => jacEntry p.1 p.2 c env))

def allDensNonZero (env : Nat → Int) : List PExpr → Prop
  | [] => True
  | d :: ds => d.eval env ≠ 0 ∧ allDensNonZero env ds

def instDecidableAllDensNonZero (env : Nat → Int) : ∀ (ds : List PExpr), Decidable (allDensNonZero env ds)
  | [] => isTrue trivial
  | d :: ds =>
    haveI : Decidable (allDensNonZero env ds) := instDecidableAllDensNonZero env ds
    inferInstanceAs (Decidable (d.eval env ≠ 0 ∧ allDensNonZero env ds))

instance (env : Nat → Int) (ds : List PExpr) : Decidable (allDensNonZero env ds) :=
  instDecidableAllDensNonZero env ds

-- Existential non-vacuity predicates over PExpr.eval (no unverified boolean reflection in TCB):
def PExpr.existsNonZero (e : PExpr) : Prop :=
  ∃ env : Nat → Int, e.eval env ≠ 0

def PExpr.existsNonConstant (e : PExpr) : Prop :=
  ∃ env1 env2 : Nat → Int, e.eval env1 ≠ e.eval env2

def PExpr.quotExistsNonConstant (num den : PExpr) : Prop :=
  ∃ env1 env2 : Nat → Int,
    den.eval env1 ≠ 0 ∧ den.eval env2 ≠ 0 ∧
    num.eval env1 * den.eval env2 ≠ num.eval env2 * den.eval env1

def PExpr.vfExistsNonZero (vf : List (Nat × PExpr)) : Prop :=
  ∃ env : Nat → Int, ∃ p, p ∈ vf ∧ p.2.eval env ≠ 0

-- Legacy boolean helpers retained for backwards compatibility
def PExpr.isNonZero (e : PExpr) : Bool :=
  !e.norm.isEmpty

def PExpr.isNonConstant (nVars : Nat) (e : PExpr) : Bool :=
  (List.range nVars).any (fun k => !(e.deriv k).norm.isEmpty)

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
