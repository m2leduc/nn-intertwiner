from __future__ import annotations

# =============================================================================
# Lean 4 Zero-Mathlib 5-Channel Anomaly Reflection Soundness & #guard Suite
# =============================================================================
# Reflection soundness theorems for `prelude_rep.py`:
#   - `allNatBelow_sound`, `validIrrepExact_sound`, `validFactorWeights_sound`,
#     `validSpectrum_sound`
#   - `checkCubicNonAbelian_sound`, `checkMixedGaugeU1_sound`,
#     `checkCubicU1_sound`, `checkMixedGravU1_sound`, `checkWittenZ2_sound`,
#     `allFiveAnomaliesCancel_sound`
#   - Positive & negative `#guard` regression suite (including `den ∤ num`)

LEAN4_REP_SOUNDNESS = r"""
-- ============================================================================
-- 5-Channel Anomaly Reflection Soundness Theorems
-- ============================================================================

theorem allNatBelow_sound (n : Nat) (p : Nat → Bool) (h : allNatBelow n p = true) :
    ∀ i, i < n → p i = true := by
  intro i hi
  unfold allNatBelow at h
  exact List.all_eq_true.mp h i (List.mem_range.mpr hi)

private theorem zipWith_all_getD {α β : Type} (p : α → β → Bool) (da : α) (db : β) :
    ∀ (xs : List α) (ys : List β),
      xs.length = ys.length →
      (List.zipWith p xs ys).all id = true →
      ∀ a, a < xs.length → p (xs.getD a da) (ys.getD a db) = true
  | [], [], _, _, _, ha => by simp at ha
  | [], _ :: _, hlen, _, _, _ => by simp at hlen
  | _ :: _, [], hlen, _, _, _ => by simp at hlen
  | x :: xs, y :: ys, hlen, hall, a, ha => by
    simp only [List.zipWith_cons_cons, List.all_cons, id_eq, Bool.and_eq_true] at hall
    cases a with
    | zero => exact hall.1
    | succ a' =>
      simp only [List.length_cons] at hlen ha
      exact zipWith_all_getD p da db xs ys (Nat.succ.inj hlen) hall.2 a' (Nat.lt_of_succ_lt_succ ha)

theorem validIrrepExact_sound (f : SimpleFactor) (lam : List Nat)
    (h : validIrrepExact f lam = true) :
    ∃ d t2 cub,
      irrepDim? f lam = some d ∧ d > 0 ∧
      irrepDoubledDynkin? f lam = some t2 ∧
      irrepCubicAnomaly? f lam = some cub := by
  unfold validIrrepExact at h
  cases hd : irrepDim? f lam with
  | none => simp [hd] at h
  | some d =>
    cases ht : irrepDoubledDynkin? f lam with
    | none => simp [hd, ht] at h
    | some t2 =>
      cases hc : irrepCubicAnomaly? f lam with
      | none => simp [hd, ht, hc] at h
      | some cub =>
        simp only [hd, ht, hc, decide_eq_true_eq] at h
        exact ⟨d, t2, cub, rfl, h, rfl, rfl⟩

theorem validFactorWeights_sound (factors : List SimpleFactor) (terms : List ChiralTerm)
    (h : validFactorWeights factors terms = true) :
    (∀ f ∈ factors, validSimpleFactor f = true) ∧
    (∀ t ∈ terms,
      t.weights.length = factors.length ∧
      ∀ a, a < factors.length →
        let fac := factors.getD a { family := .A, rank := 0 }
        let w := t.weights.getD a []
        w.length = fac.rank ∧
        ∃ d t2 cub,
          irrepDim? fac w = some d ∧ d > 0 ∧
          irrepDoubledDynkin? fac w = some t2 ∧
          irrepCubicAnomaly? fac w = some cub) := by
  unfold validFactorWeights at h
  simp only [Bool.and_eq_true] at h
  refine ⟨fun f hf => List.all_eq_true.mp h.1 f hf, fun t ht => ?_⟩
  have ht1 := List.all_eq_true.mp h.2 t ht
  simp only [Bool.and_eq_true, beq_iff_eq] at ht1
  refine ⟨ht1.1, fun a ha => ?_⟩
  have hz := zipWith_all_getD
    (fun f w => w.length == f.rank && validIrrepExact f w)
    { family := .A, rank := 0 } [] factors t.weights ht1.1.symm ht1.2 a ha
  simp only [Bool.and_eq_true, beq_iff_eq] at hz
  exact ⟨hz.1, validIrrepExact_sound _ _ hz.2⟩

theorem validSpectrum_sound (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm)
    (h : validSpectrum factors nU1 terms = true) :
    terms ≠ [] ∧
    (factors.length > 0 ∨ nU1 > 0) ∧
    (∀ f ∈ factors, validSimpleFactor f = true) ∧
    (∀ t ∈ terms,
      t.mult > 0 ∧
      t.weights.length = factors.length ∧
      t.u1.length = nU1 ∧
      (∀ q ∈ t.u1, q.Valid) ∧
      (∀ a, a < factors.length →
        let fac := factors.getD a { family := .A, rank := 0 }
        let w := t.weights.getD a []
        w.length = fac.rank ∧
        ∃ d t2 cub,
          irrepDim? fac w = some d ∧ d > 0 ∧
          irrepDoubledDynkin? fac w = some t2 ∧
          irrepCubicAnomaly? fac w = some cub) ∧
      termTotalDim factors t > 0) := by
  unfold validSpectrum at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨hne, hgroup⟩, hfw⟩, hu1⟩, hpos⟩
  have htermsNe : terms ≠ [] := by
    intro hemp
    subst hemp
    simp at hne
  have ⟨hfacs, hweights⟩ := validFactorWeights_sound factors terms hfw
  have hu1s := validU1Charges_sound nU1 terms hu1
  refine ⟨htermsNe, hgroup, hfacs, fun t ht => ?_⟩
  have hp := List.all_eq_true.mp hpos t ht
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hp
  have ⟨hwlen, hwexact⟩ := hweights t ht
  have ⟨hu1len, hu1val⟩ := hu1s t ht
  exact ⟨hp.1, hwlen, hu1len, hu1val, hwexact, hp.2⟩

theorem checkCubicNonAbelian_sound (factors : List SimpleFactor) (terms : List ChiralTerm)
    (h : checkCubicNonAbelian factors terms = true) :
    validFactorWeights factors terms = true ∧
    (∀ a, a < factors.length → cubicNonAbelianSum factors terms a = 0) := by
  unfold checkCubicNonAbelian at h
  simp only [Bool.and_eq_true] at h
  refine ⟨h.1, fun a ha => ?_⟩
  have ha' := allNatBelow_sound factors.length _ h.2 a ha
  simp only [beq_iff_eq] at ha'
  exact ha'

theorem checkMixedGaugeU1_sound (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm)
    (h : checkMixedGaugeU1 factors nU1 terms = true) :
    validFactorWeights factors terms = true ∧
    validU1Charges nU1 terms = true ∧
    (∀ a u, a < factors.length → u < nU1 →
      (mixedGaugeU1Sum factors terms a u).Equiv ratZero ∧
      (mixedGaugeU1SumRaw factors terms a u).Equiv ratZero) := by
  unfold checkMixedGaugeU1 at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨hfw, hu1⟩, hall⟩
  refine ⟨hfw, hu1, fun a u ha hu => ?_⟩
  have h1 := allNatBelow_sound factors.length _ hall a ha
  have h2 := allNatBelow_sound nU1 _ h1 u hu
  have hzero := ratIsZero_sound _ h2
  have hraw := (mixedGaugeU1Sum_equiv_raw factors nU1 terms a u hu1).symm.trans hzero
  exact ⟨hzero, hraw⟩

theorem checkCubicU1_sound (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm)
    (h : checkCubicU1 factors nU1 terms = true) :
    validFactorWeights factors terms = true ∧
    validU1Charges nU1 terms = true ∧
    (∀ u v w, u < nU1 → v < nU1 → w < nU1 →
      (cubicU1Sum factors terms u v w).Equiv ratZero ∧
      (cubicU1SumRaw factors terms u v w).Equiv ratZero) := by
  unfold checkCubicU1 at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨hfw, hu1⟩, hall⟩
  refine ⟨hfw, hu1, fun u v w hu hv hw => ?_⟩
  have h1 := allNatBelow_sound nU1 _ hall u hu
  have h2 := allNatBelow_sound nU1 _ h1 v hv
  have h3 := allNatBelow_sound nU1 _ h2 w hw
  have hzero := ratIsZero_sound _ h3
  have hraw := (cubicU1Sum_equiv_raw factors nU1 terms u v w hu1).symm.trans hzero
  exact ⟨hzero, hraw⟩

theorem checkMixedGravU1_sound (factors : List SimpleFactor) (nU1 : Nat) (terms : List ChiralTerm)
    (h : checkMixedGravU1 factors nU1 terms = true) :
    validFactorWeights factors terms = true ∧
    validU1Charges nU1 terms = true ∧
    (∀ u, u < nU1 →
      (mixedGravU1Sum factors terms u).Equiv ratZero ∧
      (mixedGravU1SumRaw factors terms u).Equiv ratZero) := by
  unfold checkMixedGravU1 at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨hfw, hu1⟩, hall⟩
  refine ⟨hfw, hu1, fun u hu => ?_⟩
  have h1 := allNatBelow_sound nU1 _ hall u hu
  have hzero := ratIsZero_sound _ h1
  have hraw := (mixedGravU1Sum_equiv_raw factors nU1 terms u hu1).symm.trans hzero
  exact ⟨hzero, hraw⟩

theorem checkWittenZ2_sound (factors : List SimpleFactor) (terms : List ChiralTerm)
    (h : checkWittenZ2 factors terms = true) :
    validFactorWeights factors terms = true ∧
    (∀ a, a < factors.length →
      hasWittenZ2 (factors.getD a { family := .A, rank := 0 }) = true →
      ∃ k : Int, wittenZ2Sum factors terms a = 2 * k) := by
  unfold checkWittenZ2 at h
  simp only [Bool.and_eq_true] at h
  refine ⟨h.1, fun a ha hw => ?_⟩
  have ha' := allNatBelow_sound factors.length _ h.2 a ha
  simp only [hw, ↓reduceIte, beq_iff_eq] at ha'
  exact ⟨wittenZ2Sum factors terms a / 2, by omega⟩

theorem allFiveAnomaliesCancel_sound (factors : List SimpleFactor) (nU1 : Nat)
    (terms : List ChiralTerm) (h : allFiveAnomaliesCancel factors nU1 terms = true) :
    (∀ a, a < factors.length → cubicNonAbelianSum factors terms a = 0) ∧
    (∀ a u, a < factors.length → u < nU1 →
      (mixedGaugeU1Sum factors terms a u).Equiv ratZero ∧
      (mixedGaugeU1SumRaw factors terms a u).Equiv ratZero) ∧
    (∀ u v w, u < nU1 → v < nU1 → w < nU1 →
      (cubicU1Sum factors terms u v w).Equiv ratZero ∧
      (cubicU1SumRaw factors terms u v w).Equiv ratZero) ∧
    (∀ u, u < nU1 →
      (mixedGravU1Sum factors terms u).Equiv ratZero ∧
      (mixedGravU1SumRaw factors terms u).Equiv ratZero) ∧
    (∀ a, a < factors.length →
      hasWittenZ2 (factors.getD a { family := .A, rank := 0 }) = true →
      ∃ k : Int, wittenZ2Sum factors terms a = 2 * k) := by
  unfold allFiveAnomaliesCancel at h
  simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨_, hcub⟩, hmg⟩, hcu1⟩, hgrav⟩, hwit⟩
  exact ⟨(checkCubicNonAbelian_sound factors terms hcub).2,
         (checkMixedGaugeU1_sound factors nU1 terms hmg).2.2,
         (checkCubicU1_sound factors nU1 terms hcu1).2.2,
         (checkMixedGravU1_sound factors nU1 terms hgrav).2.2,
         (checkWittenZ2_sound factors terms hwit).2⟩

-- ============================================================================
-- Positive & Negative #guard Regression Suite for Representation & Anomaly Engine
-- ============================================================================

-- Exact divisibility positive & negative controls (den ∤ num and den ≤ 0 fail closed)
#guard exactDiv 12 4 == some 3
#guard exactDiv (-12) 4 == some (-3)
#guard exactDiv 7 3 == none
#guard exactDiv (-7) 3 == none
#guard exactDiv 6 0 == none
#guard exactDiv 6 (-3) == none

-- Exact rational equality & normalization positive & negative controls
#guard ratEq (ratAdd { p := 1, q := 6 } { p := 1, q := 3 }) { p := 1, q := 2 }
#guard !ratEq { p := 0, q := 0 } ratZero
#guard !ratIsZero { p := 0, q := 0 }
#guard !ratIsZero { p := 0, q := -2 }

-- Classical dimensions, Dynkin indices & Okubo cubic anomalies (exact Option Int)
#guard irrepDim? { family := .A, rank := 2 } [1, 0] == some 3
#guard irrepDim? { family := .A, rank := 4 } [0, 0, 0, 1] == some 5
#guard irrepDim? { family := .A, rank := 4 } [0, 1, 0, 0] == some 10
#guard irrepDim? { family := .D, rank := 5 } [0, 0, 0, 0, 1] == some 16
#guard irrepDim? { family := .B, rank := 2 } [0, 1] == some 4
#guard irrepDim? { family := .C, rank := 3 } [1, 0, 0] == some 6
#guard irrepDoubledDynkin? { family := .A, rank := 1 } [1] == some 1
#guard irrepDoubledDynkin? { family := .B, rank := 2 } [0, 1] == some 1
#guard irrepDoubledDynkin? { family := .C, rank := 3 } [1, 0, 0] == some 1
#guard irrepDoubledDynkin? { family := .D, rank := 5 } [0, 0, 0, 0, 1] == some 4
#guard irrepCubicAnomaly? { family := .A, rank := 2 } [1, 0] == some 1
#guard irrepCubicAnomaly? { family := .A, rank := 2 } [0, 1] == some (-1)
#guard irrepCubicAnomaly? { family := .A, rank := 4 } [0, 0, 0, 1] == some (-1)
#guard irrepCubicAnomaly? { family := .A, rank := 4 } [0, 1, 0, 0] == some 1
#guard irrepCubicAnomaly? { family := .D, rank := 3 } [0, 1, 0] == some 1
#guard irrepCubicAnomaly? { family := .D, rank := 3 } [0, 0, 1] == some (-1)

-- Negative controls on invalid rank / non-exact-divisibility edge inputs
#guard irrepDim? { family := .D, rank := 2 } [1, 0] == none
#guard weylDimA? 2 [1] == none
#guard doubledDynkinD? 1 [1] == none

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

-- Negative: SM terms attached to A1 (wrong gauge group) rejected by validSpectrum & checkers
#guard
  let fakeA1 : List SimpleFactor := [{ family := .A, rank := 1 }]
  let smTerm : List ChiralTerm := [{ mult := 1, weights := [[1, 0], [1]], u1 := [{ p := 1, q := 6 }] }]
  !allFiveAnomaliesCancel fakeA1 0 smTerm && !checkCubicNonAbelian fakeA1 smTerm

-- Negative: U(1) term with zero denominator rejected by validSpectrum & U(1) checkers
#guard
  let su2 : List SimpleFactor := [{ family := .A, rank := 1 }]
  let badU1 : List ChiralTerm := [{ mult := 2, weights := [[1]], u1 := [{ p := 0, q := 0 }] }]
  !validSpectrum su2 1 badU1 && !checkMixedGravU1 su2 1 badU1
"""

__all__ = ["LEAN4_REP_SOUNDNESS"]
