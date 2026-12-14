from __future__ import annotations

# =============================================================================
# Lean 4 Zero-Mathlib Classical Lie Algebra Representation & 5-Channel Anomaly Prelude
# =============================================================================
# Computes directly from Bourbaki Dynkin labels for classical simple Lie algebras
# A_n (n >= 1), B_n (n >= 1), C_n (n >= 1), D_n (n >= 3):
#   - Exact Weyl dimension dim(lambda)
#   - Exact doubled Dynkin index 2*T(lambda) (normalized 2*T(fund SU(N)) = 1)
#   - Exact Okubo / Banks-Georgi cubic anomaly A(lambda) for A_{n >= 2} & D_3 = A_3
#   - Exact Witten Z2 global anomaly parity (2*T mod 2) for A_1, B_1, B_2, C_n
#   - All 5 4D anomaly channels for reductive groups G = prod_a G_a x U(1)^t:
#       [G_a]^3, [G_a]^2 U(1)_u, U(1)_u U(1)_v U(1)_w, [Grav]^2 U(1)_u, Witten Z2

LEAN4_REP_PRELUDE = r"""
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

def ratNorm (p q : Int) : RatPair :=
  if q == 0 then { p := 0, q := 0 }
  else
    let p' := if q < 0 then -p else p
    let q' := if q < 0 then -q else q
    let g := Int.ofNat (Int.gcd p' q')
    if g > 1 then { p := p' / g, q := q' / g } else { p := p', q := q' }

def ratZero : RatPair := { p := 0, q := 1 }

def ratAdd (a b : RatPair) : RatPair :=
  ratNorm (a.p * b.q + b.p * a.q) (a.q * b.q)

def ratMul (a b : RatPair) : RatPair :=
  ratNorm (a.p * b.p) (a.q * b.q)

def ratScaleInt (k : Int) (a : RatPair) : RatPair :=
  ratNorm (k * a.p) a.q

def ratIsZero (a : RatPair) : Bool :=
  a.q > 0 && a.p == 0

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

def weylDimA (n : Nat) (lam : List Nat) : Int :=
  let bigN := n + 1
  let ps := (suffixSums lam).map Int.ofNat ++ [0]
  let rho := descStepInts bigN (Int.ofNat n) 1
  let shifted := zipAddInt ps rho
  let num := pairProd (fun x y => x - y) shifted
  let den := pairProd (fun x y => x - y) rho
  if den == 0 then 0 else num / den

def doubledDynkinA (n : Nat) (lam : List Nat) : Int :=
  let bigN := Int.ofNat (n + 1)
  let d := weylDimA n lam
  let ps := (suffixSums lam).map Int.ofNat ++ [0]
  let s1 := listSumInt ps
  let s2 := listSumInt (ps.map (fun x => x * x))
  let twoRho := descStepInts (n + 1) (Int.ofNat n) 2
  let sRho := listSumInt (List.zipWith (fun a b => a * b) twoRho ps)
  let num := d * (bigN * (s2 + sRho) - s1 * s1)
  let den := bigN * (bigN * bigN - 1)
  if den == 0 then 0 else num / den

def cubicAnomalyA (n : Nat) (lam : List Nat) : Int :=
  if n < 2 then 0
  else
    let bigN := Int.ofNat (n + 1)
    let d := weylDimA n lam
    let ps := (suffixSums lam).map Int.ofNat ++ [0]
    let rho := descStepInts (n + 1) (Int.ofNat n) 1
    let ls := zipAddInt ps rho
    let lSum := listSumInt ls
    let centered := ls.map (fun x => bigN * x - lSum)
    let s3 := listSumInt (centered.map (fun x => x * x * x))
    let num := 2 * d * s3
    let den := bigN * bigN * (bigN * bigN - 1) * (bigN * bigN - 4)
    if den == 0 then 0 else num / den

def orthDoubledB (n : Nat) (lam : List Nat) : List Int :=
  let last := Int.ofNat (lam.getD (n - 1) 0)
  let body := (suffixSums (lam.take (n - 1))).map (fun s => 2 * Int.ofNat s + last)
  body ++ [last]

def weylDimB (n : Nat) (lam : List Nat) : Int :=
  let w := orthDoubledB n lam
  let r := descStepInts n (Int.ofNat (2 * n - 1)) 2
  let u := zipAddInt w r
  let num := listProdInt u * pairProd (fun x y => (x - y) * (x + y)) u
  let den := listProdInt r * pairProd (fun x y => (x - y) * (x + y)) r
  if den == 0 then 0 else num / den

def doubledDynkinB (n : Nat) (lam : List Nat) : Int :=
  if n == 1 then doubledDynkinA 1 lam
  else
    let d := weylDimB n lam
    let w := orthDoubledB n lam
    let r := descStepInts n (Int.ofNat (2 * n - 1)) 2
    let dot := casimirDotInt w r
    let den := 4 * Int.ofNat n * Int.ofNat (2 * n + 1)
    if den == 0 then 0 else (d * dot) / den

def weylDimC (n : Nat) (lam : List Nat) : Int :=
  let v := (suffixSums lam).map Int.ofNat
  let r := descStepInts n (Int.ofNat n) 1
  let u := zipAddInt v r
  let num := listProdInt u * pairProd (fun x y => (x - y) * (x + y)) u
  let den := listProdInt r * pairProd (fun x y => (x - y) * (x + y)) r
  if den == 0 then 0 else num / den

def doubledDynkinC (n : Nat) (lam : List Nat) : Int :=
  let d := weylDimC n lam
  let v := (suffixSums lam).map Int.ofNat
  let r := descStepInts n (Int.ofNat n) 1
  let dot := casimirDotInt v r
  let den := 2 * Int.ofNat n * Int.ofNat (2 * n + 1)
  if den == 0 then 0 else (d * dot) / den

def orthDoubledD (n : Nat) (lam : List Nat) : List Int :=
  let a := Int.ofNat (lam.getD (n - 2) 0)
  let b := Int.ofNat (lam.getD (n - 1) 0)
  let body := (suffixSums (lam.take (n - 2))).map (fun s => 2 * Int.ofNat s + a + b)
  body ++ [a + b, b - a]

def weylDimD (n : Nat) (lam : List Nat) : Int :=
  let w := orthDoubledD n lam
  let r := descStepInts n (Int.ofNat (2 * n - 2)) 2
  let u := zipAddInt w r
  let num := pairProd (fun x y => (x - y) * (x + y)) u
  let den := pairProd (fun x y => (x - y) * (x + y)) r
  if den == 0 then 0 else num / den

def doubledDynkinD (n : Nat) (lam : List Nat) : Int :=
  let d := weylDimD n lam
  let w := orthDoubledD n lam
  let r := descStepInts n (Int.ofNat (2 * n - 2)) 2
  let dot := casimirDotInt w r
  let den := 4 * Int.ofNat n * Int.ofNat (2 * n - 1)
  if den == 0 then 0 else (d * dot) / den

def irrepDim (f : SimpleFactor) (lam : List Nat) : Int :=
  if !validSimpleFactor f || lam.length != f.rank then 0
  else
    match f.family with
    | .A => weylDimA f.rank lam
    | .B => weylDimB f.rank lam
    | .C => weylDimC f.rank lam
    | .D => weylDimD f.rank lam

def irrepDoubledDynkin (f : SimpleFactor) (lam : List Nat) : Int :=
  if !validSimpleFactor f || lam.length != f.rank then 0
  else
    match f.family with
    | .A => doubledDynkinA f.rank lam
    | .B => doubledDynkinB f.rank lam
    | .C => doubledDynkinC f.rank lam
    | .D => doubledDynkinD f.rank lam

def irrepCubicAnomaly (f : SimpleFactor) (lam : List Nat) : Int :=
  if !validSimpleFactor f || lam.length != f.rank then 0
  else
    match f.family with
    | .A => cubicAnomalyA f.rank lam
    | .D =>
      if f.rank == 3 then
        cubicAnomalyA 3 [lam.getD 1 0, lam.getD 0 0, lam.getD 2 0]
      else 0
    | _ => 0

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

def validSpectrum (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  !terms.isEmpty
  && (factors.length > 0 || nU1 > 0)
  && factors.all validSimpleFactor
  && terms.all (fun t =>
    t.mult > 0
    && t.weights.length == factors.length
    && t.u1.length == nU1
    && t.u1.all (fun q => q.q > 0)
    && (List.zipWith (fun f w => w.length == f.rank) factors t.weights).all id
    && termTotalDim factors t > 0)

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

def cubicU1Sum (factors : List SimpleFactor) (terms : List ChiralTerm) (u v w : Nat) : RatPair :=
  terms.foldl (fun acc t =>
    let d := termTotalDim factors t
    let qu := t.u1.getD u ratZero
    let qv := t.u1.getD v ratZero
    let qw := t.u1.getD w ratZero
    let q3 := ratMul (ratMul qu qv) qw
    ratAdd acc (ratScaleInt (Int.ofNat t.mult * d) q3)) ratZero

def mixedGravU1Sum (factors : List SimpleFactor) (terms : List ChiralTerm) (u : Nat) : RatPair :=
  terms.foldl (fun acc t =>
    let d := termTotalDim factors t
    let qu := t.u1.getD u ratZero
    ratAdd acc (ratScaleInt (Int.ofNat t.mult * d) qu)) ratZero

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
  allNatBelow factors.length (fun a => cubicNonAbelianSum factors terms a == 0)

def checkMixedGaugeU1 (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  allNatBelow factors.length (fun a =>
    allNatBelow nU1 (fun u => ratIsZero (mixedGaugeU1Sum factors terms a u)))

def checkCubicU1 (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  allNatBelow nU1 (fun u =>
    allNatBelow nU1 (fun v =>
      allNatBelow nU1 (fun w =>
        ratIsZero (cubicU1Sum factors terms u v w))))

def checkMixedGravU1 (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  allNatBelow nU1 (fun u => ratIsZero (mixedGravU1Sum factors terms u))

def checkWittenZ2 (factors : List SimpleFactor) (terms : List ChiralTerm) : Bool :=
  allNatBelow factors.length (fun a =>
    let fac := factors.getD a { family := .A, rank := 0 }
    if hasWittenZ2 fac then (wittenZ2Sum factors terms a % 2) == 0 else true)

def allFiveAnomaliesCancel (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm) : Bool :=
  validSpectrum factors nU1 terms
  && checkCubicNonAbelian factors terms
  && checkMixedGaugeU1 factors nU1 terms
  && checkCubicU1 factors nU1 terms
  && checkMixedGravU1 factors nU1 terms
  && checkWittenZ2 factors terms

-- ============================================================================
-- Positive & Negative #guard Regression Suite for Representation & Anomaly Engine
-- ============================================================================

-- Classical dimensions, Dynkin indices & Okubo cubic anomalies
#guard irrepDim { family := .A, rank := 2 } [1, 0] == 3
#guard irrepDim { family := .A, rank := 4 } [0, 0, 0, 1] == 5
#guard irrepDim { family := .A, rank := 4 } [0, 1, 0, 0] == 10
#guard irrepDim { family := .D, rank := 5 } [0, 0, 0, 0, 1] == 16
#guard irrepDim { family := .B, rank := 2 } [0, 1] == 4
#guard irrepDim { family := .C, rank := 3 } [1, 0, 0] == 6
#guard irrepDoubledDynkin { family := .A, rank := 1 } [1] == 1
#guard irrepDoubledDynkin { family := .B, rank := 2 } [0, 1] == 1
#guard irrepDoubledDynkin { family := .C, rank := 3 } [1, 0, 0] == 1
#guard irrepDoubledDynkin { family := .D, rank := 5 } [0, 0, 0, 0, 1] == 4
#guard irrepCubicAnomaly { family := .A, rank := 2 } [1, 0] == 1
#guard irrepCubicAnomaly { family := .A, rank := 2 } [0, 1] == -1
#guard irrepCubicAnomaly { family := .A, rank := 4 } [0, 0, 0, 1] == -1
#guard irrepCubicAnomaly { family := .A, rank := 4 } [0, 1, 0, 0] == 1
#guard irrepCubicAnomaly { family := .D, rank := 3 } [0, 1, 0] == 1
#guard irrepCubicAnomaly { family := .D, rank := 3 } [0, 0, 1] == -1

-- Positive: 1 generation of Standard Model (SU(3)_C x SU(2)_L x U(1)_Y) from Dynkin labels
#guard
  let smFactors : List SimpleFactor := [{ family := .A, rank := 2 }, { family := .A, rank := 1 }]
  let smGen : List ChiralTerm := [
    { mult := 1, weights := [[1, 0], [1]], u1 := [{ p := 1, q := 6 }] },
    { mult := 1, weights := [[0, 1], [0]], u1 := [{ p := -2, q := 3 }] },
    { mult := 1, weights := [[0, 1], [0]], u1 := [{ p := 1, q := 3 }] },
    { mult := 1, weights := [[0, 0], [1]], u1 := [{ p := -1, q := 2 }] },
    { mult := 1, weights := [[0, 0], [0]], u1 := [{ p := 1, q := 1 }] },
    { mult := 1, weights := [[0, 0], [0]], u1 := [{ p := 0, q := 1 }] }
  ]
  allFiveAnomaliesCancel smFactors 1 smGen && spectrumTotalDim smFactors smGen == 16

-- Positive: SU(5) 5bar + 10 + 1
#guard
  let su5 : List SimpleFactor := [{ family := .A, rank := 4 }]
  let su5Gen : List ChiralTerm := [
    { mult := 1, weights := [[0, 0, 0, 1]], u1 := [] },
    { mult := 1, weights := [[0, 1, 0, 0]], u1 := [] },
    { mult := 1, weights := [[0, 0, 0, 0]], u1 := [] }
  ]
  allFiveAnomaliesCancel su5 0 su5Gen && spectrumTotalDim su5 su5Gen == 16

-- Positive: SO(10) 16 spinor
#guard
  let so10 : List SimpleFactor := [{ family := .D, rank := 5 }]
  let spin16 : List ChiralTerm := [{ mult := 1, weights := [[0, 0, 0, 0, 1]], u1 := [] }]
  allFiveAnomaliesCancel so10 0 spin16 && spectrumTotalDim so10 spin16 == 16

-- Negative: single SU(2) doublet fails Witten Z2 anomaly
#guard
  let su2 : List SimpleFactor := [{ family := .A, rank := 1 }]
  let oneDoublet : List ChiralTerm := [{ mult := 1, weights := [[1]], u1 := [] }]
  !allFiveAnomaliesCancel su2 0 oneDoublet && !checkWittenZ2 su2 oneDoublet

-- Negative: SM terms attached to A1 (wrong gauge group) rejected by validSpectrum
#guard
  let fakeA1 : List SimpleFactor := [{ family := .A, rank := 1 }]
  let smTerm : List ChiralTerm := [{ mult := 1, weights := [[1, 0], [1]], u1 := [{ p := 1, q := 6 }] }]
  !allFiveAnomaliesCancel fakeA1 0 smTerm
"""

__all__ = ["LEAN4_REP_PRELUDE"]
