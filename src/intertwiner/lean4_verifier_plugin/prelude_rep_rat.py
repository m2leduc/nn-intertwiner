from __future__ import annotations

# =============================================================================
# Lean 4 Zero-Mathlib Exact Divisibility & Rational Arithmetic Soundness
# =============================================================================
# Kernel-checked soundness theorems for `exactDiv` and `RatPair` operations
# defined in `prelude_rep.py`, establishing that `gcd`-reduced rational
# anomaly sums (`mixedGaugeU1Sum`, `cubicU1Sum`, `mixedGravU1Sum`) are
# exact-rational equivalent (`RatPair.Equiv`) to their division-free raw sums.

LEAN4_REP_RAT_SOUNDNESS = r"""
-- ============================================================================
-- Exact Divisibility & Exact Rational Arithmetic Soundness
-- ============================================================================

theorem exactDiv_sound (num den q : Int) (h : exactDiv num den = some q) :
    den > 0 ∧ num = den * q := by
  unfold exactDiv at h
  by_cases hc : (den > 0 && num % den == 0) = true
  · simp only [hc, ↓reduceIte, Option.some.injEq] at h
    subst h
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
    refine ⟨hc.1, ?_⟩
    have hdiv := Int.mul_ediv_add_emod num den
    rw [hc.2, Int.add_zero] at hdiv
    exact hdiv.symm
  · simp only [hc, ↓reduceIte, reduceCtorEq] at h

theorem exactDiv_none_of_le_zero (num den : Int) (h : den ≤ 0) :
    exactDiv num den = none := by
  cases hres : exactDiv num den with
  | none => rfl
  | some q =>
    have ⟨hpos, _⟩ := exactDiv_sound num den q hres
    omega

theorem exactDiv_none_of_not_mul (num den : Int) (h : ∀ q : Int, num ≠ den * q) :
    exactDiv num den = none := by
  cases hres : exactDiv num den with
  | none => rfl
  | some q =>
    have ⟨_, hmul⟩ := exactDiv_sound num den q hres
    exact False.elim (h q hmul)

def RatPair.Valid (a : RatPair) : Prop :=
  a.q > 0

def RatPair.Equiv (a b : RatPair) : Prop :=
  a.q > 0 ∧ b.q > 0 ∧ a.p * b.q = b.p * a.q

theorem RatPair.Equiv.refl {a : RatPair} (ha : a.Valid) : a.Equiv a :=
  ⟨ha, ha, rfl⟩

theorem RatPair.Equiv.symm {a b : RatPair} (h : a.Equiv b) : b.Equiv a :=
  ⟨h.2.1, h.1, h.2.2.symm⟩

theorem RatPair.Equiv.trans {a b c : RatPair} (hab : a.Equiv b) (hbc : b.Equiv c) :
    a.Equiv c := by
  refine ⟨hab.1, hbc.2.1, ?_⟩
  have hbq : b.q ≠ 0 := Int.ne_of_gt hab.2.1
  apply Int.eq_of_mul_eq_mul_left hbq
  calc
    b.q * (a.p * c.q) = (a.p * b.q) * c.q := by rw [← Int.mul_assoc, Int.mul_comm b.q a.p]
    _ = (b.p * a.q) * c.q := by rw [hab.2.2]
    _ = (b.p * c.q) * a.q := by rw [Int.mul_assoc, Int.mul_comm a.q c.q, ← Int.mul_assoc]
    _ = (c.p * b.q) * a.q := by rw [hbc.2.2]
    _ = b.q * (c.p * a.q) := by rw [Int.mul_comm c.p b.q, Int.mul_assoc]

theorem ratEq_sound (a b : RatPair) (h : ratEq a b = true) : a.Equiv b := by
  simp only [ratEq, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem ratZero_valid : ratZero.Valid := by
  simp [ratZero, RatPair.Valid]

theorem ratIsZero_sound (a : RatPair) (h : ratIsZero a = true) : a.Equiv ratZero := by
  simp only [ratIsZero, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  refine ⟨h.1, ratZero_valid, ?_⟩
  simp [ratZero, h.2]

private theorem int_mul_ediv_of_dvd {g x : Int} (hg : g ≠ 0) (hdvd : g ∣ x) :
    g * (x / g) = x := by
  rcases hdvd with ⟨k, rfl⟩
  rw [Int.mul_ediv_cancel_left k hg]

private theorem ratNorm_pos_helper (p q p' q' : Int)
    (hq'pos : q' > 0) (hpq' : p' * q = p * q') :
    let g := Int.ofNat (Int.gcd p' q')
    let r : RatPair := if g > 1 then { p := p' / g, q := q' / g } else { p := p', q := q' }
    r.q > 0 ∧ r.p * q = p * r.q := by
  intro g r
  dsimp only [r]
  split
  · rename_i hg1
    have hgpos : g > 0 := by omega
    have hgne : g ≠ 0 := by omega
    have hp_div : g * (p' / g) = p' :=
      int_mul_ediv_of_dvd hgne (Int.gcd_dvd_left p' q')
    have hq_div : g * (q' / g) = q' :=
      int_mul_ediv_of_dvd hgne (Int.gcd_dvd_right p' q')
    have hqdiv_pos : q' / g > 0 := by
      by_cases hle : q' / g ≤ 0
      · have hprod : g * (q' / g) ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) hle
        omega
      · omega
    refine ⟨hqdiv_pos, ?_⟩
    apply Int.eq_of_mul_eq_mul_left hgne
    calc
      g * ((p' / g) * q) = (g * (p' / g)) * q := by rw [Int.mul_assoc]
      _ = p' * q := by rw [hp_div]
      _ = p * q' := hpq'
      _ = p * (g * (q' / g)) := by rw [hq_div]
      _ = g * (p * (q' / g)) := by rw [← Int.mul_assoc, Int.mul_comm p g, Int.mul_assoc]
  · exact ⟨hq'pos, hpq'⟩

theorem ratNorm_sound (p q : Int) (hq : q ≠ 0) :
    (ratNorm p q).q > 0 ∧ (ratNorm p q).p * q = p * (ratNorm p q).q := by
  unfold ratNorm
  have hq0 : (q == 0) = false := beq_false_of_ne hq
  simp only [hq0, Bool.false_eq_true, ↓reduceIte]
  have hq'pos : (if q < 0 then -q else q) > 0 := by
    split <;> omega
  have hpq' : (if q < 0 then -p else p) * q = p * (if q < 0 then -q else q) := by
    split
    · rw [Int.neg_mul, Int.mul_neg]
    · rfl
  exact ratNorm_pos_helper p q (if q < 0 then -p else p) (if q < 0 then -q else q) hq'pos hpq'

theorem ratAddRaw_valid {a b : RatPair} (ha : a.Valid) (hb : b.Valid) :
    (ratAddRaw a b).Valid :=
  Int.mul_pos ha hb

theorem ratMulRaw_valid {a b : RatPair} (ha : a.Valid) (hb : b.Valid) :
    (ratMulRaw a b).Valid :=
  Int.mul_pos ha hb

theorem ratScaleRaw_valid (k : Int) {a : RatPair} (ha : a.Valid) :
    (ratScaleRaw k a).Valid :=
  ha

theorem ratAdd_equiv_raw {a b : RatPair} (ha : a.Valid) (hb : b.Valid) :
    (ratAdd a b).Equiv (ratAddRaw a b) := by
  have hden : a.q * b.q > 0 := Int.mul_pos ha hb
  have h := ratNorm_sound (a.p * b.q + b.p * a.q) (a.q * b.q) (by omega)
  exact ⟨h.1, hden, h.2⟩

theorem ratMul_equiv_raw {a b : RatPair} (ha : a.Valid) (hb : b.Valid) :
    (ratMul a b).Equiv (ratMulRaw a b) := by
  have hden : a.q * b.q > 0 := Int.mul_pos ha hb
  have h := ratNorm_sound (a.p * b.p) (a.q * b.q) (by omega)
  exact ⟨h.1, hden, h.2⟩

theorem ratScaleInt_equiv_raw (k : Int) {a : RatPair} (ha : a.Valid) :
    (ratScaleInt k a).Equiv (ratScaleRaw k a) := by
  have h := ratNorm_sound (k * a.p) a.q (Int.ne_of_gt ha)
  exact ⟨h.1, ha, h.2⟩

theorem ratAddRaw_congr {a a' b b' : RatPair} (ha : a.Equiv a') (hb : b.Equiv b') :
    (ratAddRaw a b).Equiv (ratAddRaw a' b') := by
  refine ⟨Int.mul_pos ha.1 hb.1, Int.mul_pos ha.2.1 hb.2.1, ?_⟩
  dsimp only [ratAddRaw]
  have h1 : (a.p * b.q) * (a'.q * b'.q) = (a'.p * b'.q) * (a.q * b.q) := by
    calc
      (a.p * b.q) * (a'.q * b'.q) = (a.p * a'.q) * (b.q * b'.q) := by
        rw [Int.mul_assoc, Int.mul_left_comm b.q a'.q b'.q, ← Int.mul_assoc]
      _ = (a'.p * a.q) * (b.q * b'.q) := by rw [ha.2.2]
      _ = (a'.p * a.q) * (b'.q * b.q) := by rw [Int.mul_comm b.q b'.q]
      _ = (a'.p * b'.q) * (a.q * b.q) := by
        rw [Int.mul_assoc, Int.mul_left_comm a.q b'.q b.q, ← Int.mul_assoc]
  have h2 : (b.p * a.q) * (a'.q * b'.q) = (b'.p * a'.q) * (a.q * b.q) := by
    calc
      (b.p * a.q) * (a'.q * b'.q) = (b.p * b'.q) * (a.q * a'.q) := by
        rw [Int.mul_assoc, Int.mul_comm a'.q b'.q, Int.mul_left_comm a.q b'.q a'.q, ← Int.mul_assoc]
      _ = (b'.p * b.q) * (a.q * a'.q) := by rw [hb.2.2]
      _ = (b'.p * b.q) * (a'.q * a.q) := by rw [Int.mul_comm a.q a'.q]
      _ = (b'.p * a'.q) * (b.q * a.q) := by
        rw [Int.mul_assoc, Int.mul_left_comm b.q a'.q a.q, ← Int.mul_assoc]
      _ = (b'.p * a'.q) * (a.q * b.q) := by rw [Int.mul_comm b.q a.q]
  rw [Int.add_mul, Int.add_mul, h1, h2]

theorem ratMulRaw_congr {a a' b b' : RatPair} (ha : a.Equiv a') (hb : b.Equiv b') :
    (ratMulRaw a b).Equiv (ratMulRaw a' b') := by
  refine ⟨Int.mul_pos ha.1 hb.1, Int.mul_pos ha.2.1 hb.2.1, ?_⟩
  dsimp only [ratMulRaw]
  calc
    (a.p * b.p) * (a'.q * b'.q) = (a.p * a'.q) * (b.p * b'.q) := by
      rw [Int.mul_assoc, Int.mul_left_comm b.p a'.q b'.q, ← Int.mul_assoc]
    _ = (a'.p * a.q) * (b'.p * b.q) := by rw [ha.2.2, hb.2.2]
    _ = (a'.p * b'.p) * (a.q * b.q) := by
      rw [Int.mul_assoc, Int.mul_left_comm a.q b'.p b.q, ← Int.mul_assoc]

theorem ratScaleRaw_congr (k : Int) {a a' : RatPair} (ha : a.Equiv a') :
    (ratScaleRaw k a).Equiv (ratScaleRaw k a') := by
  refine ⟨ha.1, ha.2.1, ?_⟩
  dsimp only [ratScaleRaw]
  rw [Int.mul_assoc, ha.2.2, ← Int.mul_assoc, Int.mul_comm k a'.p, Int.mul_assoc]

theorem ratAdd_congr {a a' b b' : RatPair} (ha : a.Equiv a') (hb : b.Equiv b') :
    (ratAdd a b).Equiv (ratAddRaw a' b') :=
  (ratAdd_equiv_raw ha.1 hb.1).trans (ratAddRaw_congr ha hb)

theorem ratMul_congr {a a' b b' : RatPair} (ha : a.Equiv a') (hb : b.Equiv b') :
    (ratMul a b).Equiv (ratMulRaw a' b') :=
  (ratMul_equiv_raw ha.1 hb.1).trans (ratMulRaw_congr ha hb)

theorem ratScaleInt_congr (k : Int) {a a' : RatPair} (ha : a.Equiv a') :
    (ratScaleInt k a).Equiv (ratScaleRaw k a') :=
  (ratScaleInt_equiv_raw k ha.1).trans (ratScaleRaw_congr k ha)

private theorem getD_rat_valid (qs : List RatPair) (u : Nat)
    (h : ∀ q ∈ qs, q.Valid) : (qs.getD u ratZero).Valid := by
  induction qs generalizing u with
  | nil => exact ratZero_valid
  | cons x xs ih =>
    cases u with
    | zero => exact h x (List.mem_cons_self ..)
    | succ u' => exact ih u' (fun q hq => h q (List.mem_cons_of_mem x hq))

private theorem foldl_ratSum_equiv {α : Type} (fNorm fRaw : α → RatPair) :
    ∀ (xs : List α) (accNorm accRaw : RatPair),
      accNorm.Equiv accRaw →
      (∀ x ∈ xs, (fNorm x).Equiv (fRaw x)) →
      (xs.foldl (fun acc x => ratAdd acc (fNorm x)) accNorm).Equiv
      (xs.foldl (fun acc x => ratAddRaw acc (fRaw x)) accRaw)
  | [], _, _, hacc, _ => hacc
  | x :: xs, accNorm, accRaw, hacc, hf => by
    simp only [List.foldl_cons]
    have hx := hf x (List.mem_cons_self ..)
    have hstep := ratAdd_congr hacc hx
    exact foldl_ratSum_equiv fNorm fRaw xs _ _ hstep
      (fun y hy => hf y (List.mem_cons_of_mem x hy))

theorem validU1Charges_sound (nU1 : Nat) (terms : List ChiralTerm)
    (h : validU1Charges nU1 terms = true) :
    ∀ t ∈ terms, t.u1.length = nU1 ∧ ∀ q ∈ t.u1, q.Valid := by
  intro t ht
  unfold validU1Charges at h
  have h1 := List.all_eq_true.mp h t ht
  simp only [Bool.and_eq_true, beq_iff_eq] at h1
  refine ⟨h1.1, fun q hq => ?_⟩
  have h2 := List.all_eq_true.mp h1.2 q hq
  simp only [decide_eq_true_eq] at h2
  exact h2

theorem mixedGaugeU1Sum_equiv_raw (factors : List SimpleFactor) (nU1 : Nat)
    (terms : List ChiralTerm) (a u : Nat)
    (hu1 : validU1Charges nU1 terms = true) :
    (mixedGaugeU1Sum factors terms a u).Equiv (mixedGaugeU1SumRaw factors terms a u) := by
  unfold mixedGaugeU1Sum mixedGaugeU1SumRaw
  apply foldl_ratSum_equiv
  · exact RatPair.Equiv.refl ratZero_valid
  · intro t ht
    have hq := getD_rat_valid t.u1 u (validU1Charges_sound nU1 terms hu1 t ht).2
    exact ratScaleInt_equiv_raw _ hq

theorem cubicU1Sum_equiv_raw (factors : List SimpleFactor) (nU1 : Nat)
    (terms : List ChiralTerm) (u v w : Nat)
    (hu1 : validU1Charges nU1 terms = true) :
    (cubicU1Sum factors terms u v w).Equiv (cubicU1SumRaw factors terms u v w) := by
  unfold cubicU1Sum cubicU1SumRaw
  apply foldl_ratSum_equiv
  · exact RatPair.Equiv.refl ratZero_valid
  · intro t ht
    have hvalid := (validU1Charges_sound nU1 terms hu1 t ht).2
    have hqu := getD_rat_valid t.u1 u hvalid
    have hqv := getD_rat_valid t.u1 v hvalid
    have hqw := getD_rat_valid t.u1 w hvalid
    have h12 := ratMul_equiv_raw hqu hqv
    have h123 := ratMul_congr h12 (RatPair.Equiv.refl hqw)
    exact ratScaleInt_congr _ h123

theorem mixedGravU1Sum_equiv_raw (factors : List SimpleFactor) (nU1 : Nat)
    (terms : List ChiralTerm) (u : Nat)
    (hu1 : validU1Charges nU1 terms = true) :
    (mixedGravU1Sum factors terms u).Equiv (mixedGravU1SumRaw factors terms u) := by
  unfold mixedGravU1Sum mixedGravU1SumRaw
  apply foldl_ratSum_equiv
  · exact RatPair.Equiv.refl ratZero_valid
  · intro t ht
    have hq := getD_rat_valid t.u1 u (validU1Charges_sound nU1 terms hu1 t ht).2
    exact ratScaleInt_equiv_raw _ hq
"""

__all__ = ["LEAN4_REP_RAT_SOUNDNESS"]
