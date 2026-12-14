from __future__ import annotations

# =============================================================================
# 1. Lean 4 Core Extension: In-Kernel Algebraic Z Formal Derivatives & Lie Deriv
#    Scope: proves algebraic polynomial/Laurent Lie-derivative cancellation over
#    Int (NOT analytic ODE conservation over Real / HasDerivAt along trajectories).
# =============================================================================

LEAN4_CONSERVATION_PRELUDE = r"""
namespace PhysicsBlackboard

-- Zero/unit-pruning smart constructors for formal partial derivatives (exact in every CommRingLaw)
def PExpr.simpAdd : PExpr → PExpr → PExpr
  | .c 0, b => b
  | a, .c 0 => a
  | a, b => .add a b

def PExpr.simpMul : PExpr → PExpr → PExpr
  | .c 0, _ => .c 0
  | _, .c 0 => .c 0
  | .c 1, b => b
  | a, .c 1 => a
  | a, b => .mul a b

def PExpr.simpPow (a : PExpr) : Nat → PExpr
  | 0 => .c 1
  | 1 => a
  | n => .pow a n

theorem PExpr.simpAdd_eval (env : Nat → Int) (a b : PExpr) :
    (PExpr.simpAdd a b).eval env = a.eval env + b.eval env := by
  unfold PExpr.simpAdd
  split <;> simp [PExpr.eval]

theorem PExpr.simpMul_eval (env : Nat → Int) (a b : PExpr) :
    (PExpr.simpMul a b).eval env = a.eval env * b.eval env := by
  unfold PExpr.simpMul
  split <;> simp [PExpr.eval]

theorem PExpr.simpPow_eval (env : Nat → Int) (a : PExpr) :
    ∀ n, (PExpr.simpPow a n).eval env = (a.eval env) ^ n
  | 0 => by simp [PExpr.simpPow, PExpr.eval]
  | 1 => by simp [PExpr.simpPow, Int.pow_succ, Int.pow_zero]
  | _ + 2 => rfl

-- Formal algebraic partial derivative over Int inside the Lean 4 kernel
-- (Scope: algebraic polynomial/Laurent Lie-derivative cancellation over Z,
--  not analytic ODE conservation over R)
def PExpr.deriv (k : Nat) : PExpr → PExpr
  | .c _ => .c 0
  | .v i => if i == k then .c 1 else .c 0
  | .add a b => PExpr.simpAdd (a.deriv k) (b.deriv k)
  | .mul a b => PExpr.simpAdd (PExpr.simpMul (a.deriv k) b) (PExpr.simpMul a (b.deriv k))
  | .pow _ 0 => .c 0
  | .pow a (n + 1) =>
    PExpr.simpMul (.c (Int.ofNat (n + 1))) (PExpr.simpMul (PExpr.simpPow a n) (a.deriv k))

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

def vfCompEval (vf : List (Nat × PExpr)) (comp : Nat) (env : Nat → Int) : Int :=
  match vf.find? (fun p => p.1 == comp) with
  | some (_, e) => e.eval env
  | none => 0

def symEvalMatrix (vfs : List (List (Nat × PExpr))) (probes : List (Nat × (Nat → Int))) : List (List Int) :=
  vfs.map (fun vf => probes.map (fun pr => vfCompEval vf pr.1 pr.2))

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

-- Polymorphic commutative-ring Lie derivative and conservation soundness
-- (holds universally over any commutative ring α, including Int, Rat, Real, Complex)
def evalLieDerivRing {α : Type} [CommRingLaw α] (env : Nat → α) : List (Nat × PExpr) → PExpr → α
  | [], _ => CommRingLaw.zero
  | (i, fi) :: rest, h =>
    CommRingLaw.add
      (CommRingLaw.mul ((h.deriv i).evalRing env) (fi.evalRing env))
      (evalLieDerivRing env rest h)

theorem PExpr.lieDeriv_evalRing {α : Type} [CommRingLaw α] (env : Nat → α) (h : PExpr) :
    ∀ vf, (PExpr.lieDeriv vf h).evalRing env = evalLieDerivRing env vf h
  | [] => CommRingLaw.ofInt_zero
  | (_, _) :: rest => by
    simp only [PExpr.lieDeriv, PExpr.evalRing, evalLieDerivRing]
    rw [PExpr.lieDeriv_evalRing env h rest]

theorem conservation_of_norm_ring {α : Type} [CommRingLaw α] (vf : List (Nat × PExpr)) (h : PExpr)
    (hnorm : (PExpr.lieDeriv vf h).norm = []) :
    ∀ env : Nat → α, evalLieDerivRing env vf h = CommRingLaw.zero := fun env => by
  have h0 : (PExpr.c 0).norm = [] := rfl
  have heq := peq_of_norm_ring (α := α) (PExpr.lieDeriv vf h) (.c 0) (hnorm.trans h0.symm) env
  rw [PExpr.lieDeriv_evalRing env h vf, PExpr.evalRing, CommRingLaw.ofInt_zero] at heq
  exact heq

theorem quot_conservation_of_norm_ring {α : Type} [CommRingLaw α]
    (vf : List (Nat × PExpr)) (num den : PExpr)
    (hnorm : (PExpr.quotLieDerivLhs vf num den).norm = (PExpr.quotLieDerivRhs vf num den).norm) :
    ∀ env : Nat → α,
      CommRingLaw.mul (den.evalRing env) (evalLieDerivRing env vf num)
      = CommRingLaw.mul (num.evalRing env) (evalLieDerivRing env vf den) := fun env => by
  have heq := peq_of_norm_ring (α := α)
    (PExpr.quotLieDerivLhs vf num den) (PExpr.quotLieDerivRhs vf num den) hnorm env
  simpa only [PExpr.quotLieDerivLhs, PExpr.quotLieDerivRhs, PExpr.evalRing, PExpr.lieDeriv_evalRing] using heq

theorem symmetry_commutator_of_norm_ring {α : Type} [CommRingLaw α]
    (vfL vfF : List (Nat × PExpr)) (compL compF : PExpr)
    (hnorm : (PExpr.lieDeriv vfL compF).norm = (PExpr.lieDeriv vfF compL).norm) :
    ∀ env : Nat → α, evalLieDerivRing env vfL compF = evalLieDerivRing env vfF compL := fun env => by
  have heq := peq_of_norm_ring (α := α)
    (PExpr.lieDeriv vfL compF) (PExpr.lieDeriv vfF compL) hnorm env
  simpa only [PExpr.lieDeriv_evalRing] using heq

theorem lie_bracket_closure_of_norm_ring {α : Type} [CommRingLaw α]
    (scale : Int) (vfA vfB : List (Nat × PExpr))
    (compA compB rhs : PExpr)
    (hnorm : (PExpr.mul (.c scale) (PExpr.lieDeriv vfA compB)).norm
           = (PExpr.add (PExpr.mul (.c scale) (PExpr.lieDeriv vfB compA)) rhs).norm) :
    ∀ env : Nat → α,
      CommRingLaw.mul (CommRingLaw.ofInt scale) (evalLieDerivRing env vfA compB)
      = CommRingLaw.add
          (CommRingLaw.mul (CommRingLaw.ofInt scale) (evalLieDerivRing env vfB compA))
          (rhs.evalRing env) := fun env => by
  have heq := peq_of_norm_ring (α := α)
    (PExpr.mul (.c scale) (PExpr.lieDeriv vfA compB))
    (PExpr.add (PExpr.mul (.c scale) (PExpr.lieDeriv vfB compA)) rhs)
    hnorm env
  simpa only [PExpr.evalRing, PExpr.lieDeriv_evalRing] using heq

-- Positive and negative #guard suite for conservation / non-vacuity checkers
#guard PExpr.isNonZero (.add (.pow (.v 0) 2) (.c 1)) == true
#guard PExpr.isNonZero (.add (.v 0) (.mul (.c (-1)) (.v 0))) == false
#guard PExpr.isNonConstant 2 (.add (.pow (.v 0) 2) (.pow (.v 1) 2)) == true
#guard PExpr.isNonConstant 2 (.c 5) == false
#guard PExpr.isNonConstant 2 (.add (.v 0) (.mul (.c (-1)) (.v 0))) == false
#guard PExpr.quotIsNonConstant 2 (.v 0) (.v 1) == true
#guard PExpr.quotIsNonConstant 2 (.mul (.c 2) (.v 0)) (.v 0) == false
#guard PExpr.vfIsNonZero [(0, .v 1), (1, .mul (.c (-1)) (.v 0))] == true
#guard PExpr.vfIsNonZero [(0, .c 0), (1, .add (.v 0) (.mul (.c (-1)) (.v 0)))] == false
#guard (PExpr.pow (.v 0) 4).deriv 1 == .c 0
#guard ((PExpr.pow (.v 0) 4).deriv 0).norm == [(4, [0, 0, 0])]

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
