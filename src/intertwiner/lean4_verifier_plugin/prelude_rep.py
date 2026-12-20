from __future__ import annotations

from .prelude_rep_rat import LEAN4_REP_RAT_SOUNDNESS
from .prelude_rep_sound import LEAN4_REP_SOUNDNESS

# =============================================================================
# Lean 4 Zero-Mathlib Classical Lie Algebra Representation & 5-Channel Anomaly Prelude
# =============================================================================
# Computes directly from Bourbaki Dynkin labels for classical simple Lie algebras
# A_n (n >= 1), B_n (n >= 1), C_n (n >= 1), D_n (n >= 3):
#   - Exact Weyl dimension dim(lambda) with checked exact divisibility (`exactDiv`)
#   - Exact doubled Dynkin index 2*T(lambda) (normalized 2*T(fund SU(N)) = 1)
#   - Exact Okubo / Banks-Georgi cubic anomaly A(lambda) for A_{n >= 2} & D_3 = A_3
#   - Exact Witten Z2 global anomaly parity (2*T mod 2) for A_1, B_1, B_2, C_n
#   - All 5 4D anomaly channels for reductive groups G = prod_a G_a x U(1)^t:
#       [G_a]^3, [G_a]^2 U(1)_u, U(1)_u U(1)_v U(1)_w, [Grav]^2 U(1)_u, Witten Z2

_LEAN4_REP_DEFS = r"""
-- ============================================================================
-- Classical Representation Theory & 5-Channel 4D Anomaly Certification Engine
-- ============================================================================

inductive CartanFamily where
  | A
  | B
  | C
  | D
  deriving DecidableEq, Repr

structure SimpleFactor where
  family : CartanFamily
  rank : Nat
  deriving DecidableEq, Repr

structure RatPair where
  p : Int
  q : Int
  deriving DecidableEq, Repr

structure ChiralTerm where
  mult : Nat
  weights : List (List Nat)
  u1 : List RatPair
  deriving DecidableEq, Repr

def exactDiv (num den : Int) : Option Int :=
  if den > 0 && num % den == 0 then some (num / den) else none

def ratNorm (p q : Int) : RatPair :=
  if q == 0 then { p := 0, q := 0 }
  else
    let p' := if q < 0 then -p else p
    let q' := if q < 0 then -q else q
    let g := Int.ofNat (Int.gcd p' q')
    if g > 1 then { p := p' / g, q := q' / g } else { p := p', q := q' }

def ratZero : RatPair := { p := 0, q := 1 }

def ratAddRaw (a b : RatPair) : RatPair :=
  { p := a.p * b.q + b.p * a.q, q := a.q * b.q }

def ratMulRaw (a b : RatPair) : RatPair :=
  { p := a.p * b.p, q := a.q * b.q }

def ratScaleRaw (k : Int) (a : RatPair) : RatPair :=
  { p := k * a.p, q := a.q }

def ratAdd (a b : RatPair) : RatPair :=
  ratNorm (a.p * b.q + b.p * a.q) (a.q * b.q)

def ratMul (a b : RatPair) : RatPair :=
  ratNorm (a.p * b.p) (a.q * b.q)

def ratScaleInt (k : Int) (a : RatPair) : RatPair :=
  ratNorm (k * a.p) a.q

def ratIsZero (a : RatPair) : Bool :=
  a.q > 0 && a.p == 0

def ratEq (a b : RatPair) : Bool :=
  a.q > 0 && b.q > 0 && a.p * b.q == b.p * a.q

def validSimpleFactor (f : SimpleFactor) : Bool :=
  match f.family with
  | .A => f.rank >= 1
  | .B => f.rank >= 1
  | .C => f.rank >= 1
  | .D => f.rank >= 3

def suffixSums : List Nat → List Nat
  | [] => []
  | x :: xs =>
    let rest := suffixSums xs
    (x + rest.headD 0) :: rest

def pairProd (f : Int → Int → Int) : List Int → Int
  | [] => 1
  | x :: xs => (xs.foldl (fun acc y => acc * f x y) 1) * pairProd f xs

def listProdInt : List Int → Int
  | [] => 1
  | x :: xs => x * listProdInt xs

def listSumInt : List Int → Int
  | [] => 0
  | x :: xs => x + listSumInt xs

def zipAddInt : List Int → List Int → List Int
  | x :: xs, y :: ys => (x + y) :: zipAddInt xs ys
  | _, _ => []

def casimirDotInt : List Int → List Int → Int
  | w :: ws, r :: rs => w * (w + 2 * r) + casimirDotInt ws rs
  | _, _ => 0

def descStepInts : Nat → Int → Int → List Int
  | 0, _, _ => []
  | k + 1, start, step => start :: descStepInts k (start - step) step

def weylDimA? (n : Nat) (lam : List Nat) : Option Int :=
  if n == 0 || lam.length != n then none
  else
    let bigN := n + 1
    let ps := (suffixSums lam).map Int.ofNat ++ [0]
    let rho := descStepInts bigN (Int.ofNat n) 1
    let shifted := zipAddInt ps rho
    let num := pairProd (fun x y => x - y) shifted
    let den := pairProd (fun x y => x - y) rho
    exactDiv num den

def doubledDynkinA? (n : Nat) (lam : List Nat) : Option Int :=
  match weylDimA? n lam with
  | none => none
  | some d =>
    let bigN := Int.ofNat (n + 1)
    let ps := (suffixSums lam).map Int.ofNat ++ [0]
    let s1 := listSumInt ps
    let s2 := listSumInt (ps.map (fun x => x * x))
    let twoRho := descStepInts (n + 1) (Int.ofNat n) 2
    let sRho := listSumInt (List.zipWith (fun a b => a * b) twoRho ps)
    let num := d * (bigN * (s2 + sRho) - s1 * s1)
    let den := bigN * (bigN * bigN - 1)
    exactDiv num den

def cubicAnomalyA? (n : Nat) (lam : List Nat) : Option Int :=
  if n == 0 || lam.length != n then none
  else if n < 2 then some 0
  else
    match weylDimA? n lam with
    | none => none
    | some d =>
      let bigN := Int.ofNat (n + 1)
      let ps := (suffixSums lam).map Int.ofNat ++ [0]
      let rho := descStepInts (n + 1) (Int.ofNat n) 1
      let ls := zipAddInt ps rho
      let lSum := listSumInt ls
      let centered := ls.map (fun x => bigN * x - lSum)
      let s3 := listSumInt (centered.map (fun x => x * x * x))
      let num := 2 * d * s3
      let den := bigN * bigN * (bigN * bigN - 1) * (bigN * bigN - 4)
      exactDiv num den

def orthDoubledB (n : Nat) (lam : List Nat) : List Int :=
  let last := Int.ofNat (lam.getD (n - 1) 0)
  let body := (suffixSums (lam.take (n - 1))).map (fun s => 2 * Int.ofNat s + last)
  body ++ [last]

def weylDimB? (n : Nat) (lam : List Nat) : Option Int :=
  if n == 0 || lam.length != n then none
  else
    let w := orthDoubledB n lam
    let r := descStepInts n (Int.ofNat (2 * n - 1)) 2
    let u := zipAddInt w r
    let num := listProdInt u * pairProd (fun x y => (x - y) * (x + y)) u
    let den := listProdInt r * pairProd (fun x y => (x - y) * (x + y)) r
    exactDiv num den

def doubledDynkinB? (n : Nat) (lam : List Nat) : Option Int :=
  if n == 0 || lam.length != n then none
  else if n == 1 then doubledDynkinA? 1 lam
  else
    match weylDimB? n lam with
    | none => none
    | some d =>
      let w := orthDoubledB n lam
      let r := descStepInts n (Int.ofNat (2 * n - 1)) 2
      let dot := casimirDotInt w r
      let den := 4 * Int.ofNat n * Int.ofNat (2 * n + 1)
      exactDiv (d * dot) den

def weylDimC? (n : Nat) (lam : List Nat) : Option Int :=
  if n == 0 || lam.length != n then none
  else
    let v := (suffixSums lam).map Int.ofNat
    let r := descStepInts n (Int.ofNat n) 1
    let u := zipAddInt v r
    let num := listProdInt u * pairProd (fun x y => (x - y) * (x + y)) u
    let den := listProdInt r * pairProd (fun x y => (x - y) * (x + y)) r
    exactDiv num den

def doubledDynkinC? (n : Nat) (lam : List Nat) : Option Int :=
  if n == 0 || lam.length != n then none
  else
    match weylDimC? n lam with
    | none => none
    | some d =>
      let v := (suffixSums lam).map Int.ofNat
      let r := descStepInts n (Int.ofNat n) 1
      let dot := casimirDotInt v r
      let den := 2 * Int.ofNat n * Int.ofNat (2 * n + 1)
      exactDiv (d * dot) den

def orthDoubledD (n : Nat) (lam : List Nat) : List Int :=
  let a := Int.ofNat (lam.getD (n - 2) 0)
  let b := Int.ofNat (lam.getD (n - 1) 0)
  let body := (suffixSums (lam.take (n - 2))).map (fun s => 2 * Int.ofNat s + a + b)
  body ++ [a + b, b - a]

def weylDimD? (n : Nat) (lam : List Nat) : Option Int :=
  if n < 3 || lam.length != n then none
  else
    let w := orthDoubledD n lam
    let r := descStepInts n (Int.ofNat (2 * n - 2)) 2
    let u := zipAddInt w r
    let num := pairProd (fun x y => (x - y) * (x + y)) u
    let den := pairProd (fun x y => (x - y) * (x + y)) r
    exactDiv num den

def doubledDynkinD? (n : Nat) (lam : List Nat) : Option Int :=
  if n < 3 || lam.length != n then none
  else
    match weylDimD? n lam with
    | none => none
    | some d =>
      let w := orthDoubledD n lam
      let r := descStepInts n (Int.ofNat (2 * n - 2)) 2
      let dot := casimirDotInt w r
      let den := 4 * Int.ofNat n * Int.ofNat (2 * n - 1)
      exactDiv (d * dot) den

def irrepDim? (f : SimpleFactor) (lam : List Nat) : Option Int :=
  if !validSimpleFactor f || lam.length != f.rank then none
  else
    match f.family with
    | .A => weylDimA? f.rank lam
    | .B => weylDimB? f.rank lam
    | .C => weylDimC? f.rank lam
    | .D => weylDimD? f.rank lam

def irrepDoubledDynkin? (f : SimpleFactor) (lam : List Nat) : Option Int :=
  if !validSimpleFactor f || lam.length != f.rank then none
  else
    match f.family with
    | .A => doubledDynkinA? f.rank lam
    | .B => doubledDynkinB? f.rank lam
    | .C => doubledDynkinC? f.rank lam
    | .D => doubledDynkinD? f.rank lam

def irrepCubicAnomaly? (f : SimpleFactor) (lam : List Nat) : Option Int :=
  if !validSimpleFactor f || lam.length != f.rank then none
  else
    match f.family with
    | .A => cubicAnomalyA? f.rank lam
    | .D =>
      if f.rank == 3 then
        cubicAnomalyA? 3 [lam.getD 1 0, lam.getD 0 0, lam.getD 2 0]
      else some 0
    | _ => some 0

def irrepDim (f : SimpleFactor) (lam : List Nat) : Int :=
  (irrepDim? f lam).getD 0

def irrepDoubledDynkin (f : SimpleFactor) (lam : List Nat) : Int :=
  (irrepDoubledDynkin? f lam).getD 0

def irrepCubicAnomaly (f : SimpleFactor) (lam : List Nat) : Int :=
  (irrepCubicAnomaly? f lam).getD 0

def validIrrepExact (f : SimpleFactor) (lam : List Nat) : Bool :=
  match irrepDim? f lam, irrepDoubledDynkin? f lam, irrepCubicAnomaly? f lam with
  | some d, some _, some _ => d > 0
  | _, _, _ => false

def hasWittenZ2 (f : SimpleFactor) : Bool :=
  match f.family with
  | .A => f.rank == 1
  | .B => f.rank == 1 || f.rank == 2
  | .C => f.rank >= 1
  | .D => false

def termFactorDims (factors : List SimpleFactor) (weights : List (List Nat)) : List Int :=
  List.zipWith irrepDim factors weights

def termTotalDim (factors : List SimpleFactor) (t : ChiralTerm) : Int :=
  listProdInt (termFactorDims factors t.weights)

def otherFactorsDim (dims : List Int) (skipIdx : Nat) : Int :=
  let rec go (idx : Nat) : List Int → Int
    | [] => 1
    | d :: ds => (if idx == skipIdx then 1 else d) * go (idx + 1) ds
  go 0 dims

def validFactorWeights (factors : List SimpleFactor) (terms : List ChiralTerm) : Bool :=
  factors.all validSimpleFactor
  && terms.all (fun t =>
    t.weights.length == factors.length
    && (List.zipWith (fun f w => w.length == f.rank && validIrrepExact f w) factors t.weights).all id)

def validU1Charges (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  terms.all (fun t => t.u1.length == nU1 && t.u1.all (fun q => q.q > 0))

def validSpectrum (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  !terms.isEmpty
  && (factors.length > 0 || nU1 > 0)
  && validFactorWeights factors terms
  && validU1Charges nU1 terms
  && terms.all (fun t => t.mult > 0 && termTotalDim factors t > 0)

def spectrumTotalDim (factors : List SimpleFactor) (terms : List ChiralTerm) : Int :=
  terms.foldl (fun acc t => acc + Int.ofNat t.mult * termTotalDim factors t) 0

def cubicNonAbelianSum (factors : List SimpleFactor) (terms : List ChiralTerm) (a : Nat) : Int :=
  let fac := factors.getD a { family := .A, rank := 0 }
  terms.foldl (fun acc t =>
    let dims := termFactorDims factors t.weights
    let w := t.weights.getD a []
    acc + Int.ofNat t.mult * irrepCubicAnomaly fac w * otherFactorsDim dims a) 0

def mixedGaugeU1Sum (factors : List SimpleFactor) (terms : List ChiralTerm) (a u : Nat) : RatPair :=
  let fac := factors.getD a { family := .A, rank := 0 }
  terms.foldl (fun acc t =>
    let dims := termFactorDims factors t.weights
    let w := t.weights.getD a []
    let q := t.u1.getD u ratZero
    let coeff := Int.ofNat t.mult * irrepDoubledDynkin fac w * otherFactorsDim dims a
    ratAdd acc (ratScaleInt coeff q)) ratZero

def mixedGaugeU1SumRaw (factors : List SimpleFactor) (terms : List ChiralTerm) (a u : Nat) : RatPair :=
  let fac := factors.getD a { family := .A, rank := 0 }
  terms.foldl (fun acc t =>
    let dims := termFactorDims factors t.weights
    let w := t.weights.getD a []
    let q := t.u1.getD u ratZero
    let coeff := Int.ofNat t.mult * irrepDoubledDynkin fac w * otherFactorsDim dims a
    ratAddRaw acc (ratScaleRaw coeff q)) ratZero

def cubicU1Sum (factors : List SimpleFactor) (terms : List ChiralTerm) (u v w : Nat) : RatPair :=
  terms.foldl (fun acc t =>
    let d := termTotalDim factors t
    let qu := t.u1.getD u ratZero
    let qv := t.u1.getD v ratZero
    let qw := t.u1.getD w ratZero
    let q3 := ratMul (ratMul qu qv) qw
    ratAdd acc (ratScaleInt (Int.ofNat t.mult * d) q3)) ratZero

def cubicU1SumRaw (factors : List SimpleFactor) (terms : List ChiralTerm) (u v w : Nat) : RatPair :=
  terms.foldl (fun acc t =>
    let d := termTotalDim factors t
    let qu := t.u1.getD u ratZero
    let qv := t.u1.getD v ratZero
    let qw := t.u1.getD w ratZero
    let q3 := ratMulRaw (ratMulRaw qu qv) qw
    ratAddRaw acc (ratScaleRaw (Int.ofNat t.mult * d) q3)) ratZero

def mixedGravU1Sum (factors : List SimpleFactor) (terms : List ChiralTerm) (u : Nat) : RatPair :=
  terms.foldl (fun acc t =>
    let d := termTotalDim factors t
    let qu := t.u1.getD u ratZero
    ratAdd acc (ratScaleInt (Int.ofNat t.mult * d) qu)) ratZero

def mixedGravU1SumRaw (factors : List SimpleFactor) (terms : List ChiralTerm) (u : Nat) : RatPair :=
  terms.foldl (fun acc t =>
    let d := termTotalDim factors t
    let qu := t.u1.getD u ratZero
    ratAddRaw acc (ratScaleRaw (Int.ofNat t.mult * d) qu)) ratZero

def wittenZ2Sum (factors : List SimpleFactor) (terms : List ChiralTerm) (a : Nat) : Int :=
  let fac := factors.getD a { family := .A, rank := 0 }
  if !hasWittenZ2 fac then 0
  else
    terms.foldl (fun acc t =>
      let dims := termFactorDims factors t.weights
      let w := t.weights.getD a []
      acc + Int.ofNat t.mult * irrepDoubledDynkin fac w * otherFactorsDim dims a) 0

def allNatBelow (n : Nat) (p : Nat → Bool) : Bool :=
  (List.range n).all p

def checkCubicNonAbelian (factors : List SimpleFactor) (terms : List ChiralTerm) : Bool :=
  validFactorWeights factors terms
  && allNatBelow factors.length (fun a => cubicNonAbelianSum factors terms a == 0)

def checkMixedGaugeU1 (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  validFactorWeights factors terms
  && validU1Charges nU1 terms
  && allNatBelow factors.length (fun a =>
    allNatBelow nU1 (fun u => ratIsZero (mixedGaugeU1Sum factors terms a u)))

def checkCubicU1 (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  validFactorWeights factors terms
  && validU1Charges nU1 terms
  && allNatBelow nU1 (fun u =>
    allNatBelow nU1 (fun v =>
      allNatBelow nU1 (fun w =>
        ratIsZero (cubicU1Sum factors terms u v w))))

def checkMixedGravU1 (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  validFactorWeights factors terms
  && validU1Charges nU1 terms
  && allNatBelow nU1 (fun u => ratIsZero (mixedGravU1Sum factors terms u))

def checkWittenZ2 (factors : List SimpleFactor) (terms : List ChiralTerm) : Bool :=
  validFactorWeights factors terms
  && allNatBelow factors.length (fun a =>
    let fac := factors.getD a { family := .A, rank := 0 }
    if hasWittenZ2 fac then (wittenZ2Sum factors terms a % 2) == 0 else true)

def allFiveAnomaliesCancel (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  validSpectrum factors nU1 terms
  && checkCubicNonAbelian factors terms
  && checkMixedGaugeU1 factors nU1 terms
  && checkCubicU1 factors nU1 terms
  && checkMixedGravU1 factors nU1 terms
  && checkWittenZ2 factors terms
"""

LEAN4_REP_PRELUDE = _LEAN4_REP_DEFS + "\n" + LEAN4_REP_RAT_SOUNDNESS + "\n" + LEAN4_REP_SOUNDNESS

__all__ = ["LEAN4_REP_PRELUDE"]
