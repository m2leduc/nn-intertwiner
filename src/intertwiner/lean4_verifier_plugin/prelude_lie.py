from __future__ import annotations

# =============================================================================
# 1C. Pure Lean 4 Core Prelude — Verified Lie Antisymmetry & Jacobi Soundness
# =============================================================================

LEAN4_LIE_PRELUDE = r"""
-- ---------------------------------------------------------------------------
-- C. Exact Lie Structure-Constant Antisymmetry & Jacobi + Kernel Soundness
-- ---------------------------------------------------------------------------

def scRow (dim : Nat) (table : Array (List (Nat × Int))) (a b : Nat) : List (Nat × Int) :=
  table.getD (a * dim + b) []

def scEntry (dim : Nat) (table : Array (List (Nat × Int))) (a b c : Nat) : Int :=
  rowEntry c (scRow dim table a b)

def jacobiSum (dim : Nat) (table : Array (List (Nat × Int))) (i j k c : Nat) : Int :=
  sumRange dim (fun m =>
    scEntry dim table j k m * scEntry dim table i m c
    + scEntry dim table k i m * scEntry dim table j m c
    + scEntry dim table i j m * scEntry dim table k m c)

def lieTableBoundsOk (dim : Nat) (table : Array (List (Nat × Int))) : Bool :=
  dim > 0
  && table.size == dim * dim
  && csrBoundsOk dim table

def checkLieAntisym (dim : Nat) (table : Array (List (Nat × Int))) : Bool :=
  lieTableBoundsOk dim table &&
  allRange dim fun a =>
    allRange dim fun b =>
      if a == b then
        ((scRow dim table a a).foldl (fun acc p => addAssoc p.1 p.2 acc) []).isEmpty
      else if a < b then
        let acc := (scRow dim table a b).foldl (fun acc p => addAssoc p.1 p.2 acc) []
        ((scRow dim table b a).foldl (fun acc p => addAssoc p.1 p.2 acc) acc).isEmpty
      else true

theorem rowEntry_foldl_addAssoc (c : Nat) :
    ∀ row acc,
      rowEntry c (row.foldl (fun a p => addAssoc p.1 p.2 a) acc) =
      rowEntry c row + rowEntry c acc
  | [], acc => by simp [rowEntry]
  | p :: rest, acc => by
    simp only [List.foldl_cons, rowEntry]
    rw [rowEntry_foldl_addAssoc c rest (addAssoc p.1 p.2 acc), rowEntry_addAssoc]
    omega

theorem rowEntry_eq_zero_of_isEmpty (c : Nat) (row : List (Nat × Int)) (h : row.isEmpty = true) :
    rowEntry c row = 0 := by
  cases row with
  | nil => rfl
  | cons _ _ => simp at h

theorem checkLieAntisym_sound (dim : Nat) (table : Array (List (Nat × Int)))
    (h : checkLieAntisym dim table = true) :
    dim > 0 ∧ table.size = dim * dim ∧
    (∀ a c, a < dim → scEntry dim table a a c = 0) ∧
    (∀ a b c, a < dim → b < dim →
      scEntry dim table a b c + scEntry dim table b a c = 0) := by
  simp only [checkLieAntisym, lieTableBoundsOk, Bool.and_eq_true, decide_eq_true_eq,
             beq_iff_eq] at h
  rcases h with ⟨⟨⟨hdim, hsz⟩, _⟩, hall⟩
  have hdiag : ∀ a c, a < dim → scEntry dim table a a c = 0 := by
    intro a c ha
    have h1 := allRange_sound dim _ (allRange_sound dim _ hall a ha) a ha
    simp only [↓reduceIte] at h1
    have h0 := rowEntry_eq_zero_of_isEmpty c _ h1
    rw [rowEntry_foldl_addAssoc, rowEntry, Int.add_zero] at h0
    exact h0
  have hanti : ∀ a b c, a < dim → b < dim →
      scEntry dim table a b c + scEntry dim table b a c = 0 := by
    intro a b c ha hb
    rcases Nat.lt_trichotomy a b with hlt | heq | hgt
    · have h1 := allRange_sound dim _ (allRange_sound dim _ hall a ha) b hb
      simp only [Nat.ne_of_lt hlt, ↓reduceIte, hlt] at h1
      have h0 := rowEntry_eq_zero_of_isEmpty c _ h1
      rw [rowEntry_foldl_addAssoc, rowEntry_foldl_addAssoc, rowEntry, Int.add_zero] at h0
      unfold scEntry
      omega
    · subst heq
      rw [hdiag a c ha]
      decide
    · have h1 := allRange_sound dim _ (allRange_sound dim _ hall b hb) a ha
      simp only [Nat.ne_of_lt hgt, ↓reduceIte, hgt] at h1
      have h0 := rowEntry_eq_zero_of_isEmpty c _ h1
      rw [rowEntry_foldl_addAssoc, rowEntry_foldl_addAssoc, rowEntry, Int.add_zero] at h0
      unfold scEntry
      omega
  exact ⟨hdim, hsz, hdiag, hanti⟩

def accumBracket (dim : Nat) (table : Array (List (Nat × Int))) (x : Nat)
    (rowYZ : List (Nat × Int)) (acc : List (Nat × Int)) : List (Nat × Int) :=
  rowYZ.foldl (fun a p => accumRow p.2 (scRow dim table x p.1) a) acc

def sumBracketRow (dim : Nat) (table : Array (List (Nat × Int))) (x : Nat) :
    List (Nat × Int) → Nat → Int
  | [], _ => 0
  | p :: rest, c => p.2 * scEntry dim table x p.1 c + sumBracketRow dim table x rest c

theorem rowEntry_accumBracket (dim : Nat) (table : Array (List (Nat × Int))) (x c : Nat) :
    ∀ rowYZ acc,
      rowEntry c (accumBracket dim table x rowYZ acc) =
      sumBracketRow dim table x rowYZ c + rowEntry c acc
  | [], acc => by simp [accumBracket, sumBracketRow]
  | p :: rest, acc => by
    simp only [accumBracket, List.foldl_cons, sumBracketRow]
    have ih := rowEntry_accumBracket dim table x c rest (accumRow p.2 (scRow dim table x p.1) acc)
    unfold accumBracket at ih
    rw [ih, rowEntry_accumRow]
    simp only [scEntry]
    omega

theorem sumBracketRow_eq_sumRange (dim : Nat) (table : Array (List (Nat × Int))) (x c : Nat) :
    ∀ rowYZ, csrRowBoundsOk dim rowYZ = true →
      sumRange dim (fun m => rowEntry m rowYZ * scEntry dim table x m c) =
      sumBracketRow dim table x rowYZ c
  | [], _ => by
    simp only [rowEntry, Int.zero_mul, sumBracketRow]
    exact sumRange_zero dim
  | p :: rest, hb => by
    simp only [csrRowBoundsOk, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hb
    simp only [rowEntry, sumBracketRow]
    have hsplit :
        sumRange dim (fun m => ((if p.1 == m then p.2 else 0) + rowEntry m rest) * scEntry dim table x m c) =
        sumRange dim (fun m => (if p.1 == m then p.2 * scEntry dim table x p.1 c else 0)
                               + rowEntry m rest * scEntry dim table x m c) := by
      apply sumRange_congr
      intro m _
      rw [Int.add_mul]
      by_cases hpm : p.1 = m
      · subst hpm; simp
      · have hbf : (p.1 == m) = false := beq_false_of_ne hpm
        simp [hbf]
    rw [hsplit, sumRange_add, sumRange_ite_eq dim p.1 (p.2 * scEntry dim table x p.1 c) hb.1]
    rw [sumBracketRow_eq_sumRange dim table x c rest hb.2]

def jacobiSparseOk (dim : Nat) (table : Array (List (Nat × Int))) (i j k : Nat) : Bool :=
  let acc1 := accumBracket dim table i (scRow dim table j k) []
  let acc2 := accumBracket dim table j (scRow dim table k i) acc1
  let acc3 := accumBracket dim table k (scRow dim table i j) acc2
  acc3.isEmpty

def checkLieJacobi (dim : Nat) (table : Array (List (Nat × Int))) : Bool :=
  lieTableBoundsOk dim table &&
  allRange dim fun i =>
    allRange dim fun j =>
      if i < j then
        allRange dim fun k =>
          if j < k then jacobiSparseOk dim table i j k else true
      else true

theorem scRow_bounds_of_lieTableBoundsOk (dim : Nat) (table : Array (List (Nat × Int)))
    (hb : lieTableBoundsOk dim table = true) (a b : Nat) (ha : a < dim) (hb' : b < dim) :
    csrRowBoundsOk dim (scRow dim table a b) = true := by
  simp only [lieTableBoundsOk, csrBoundsOk, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hb
  rcases hb with ⟨⟨_, hsz⟩, hall⟩
  have hidx : a * dim + b < table.size := by
    rw [hsz]
    have h1 : (a + 1) * dim ≤ dim * dim := Nat.mul_le_mul_right dim ha
    have h2 : a * dim + b < a * dim + dim := Nat.add_lt_add_left hb' (a * dim)
    rw [Nat.add_mul, Nat.one_mul] at h1
    exact Nat.lt_of_lt_of_le h2 h1
  exact allRange_sound table.size _ hall (a * dim + b) hidx

theorem jacobiSum_of_sparseOk (dim : Nat) (table : Array (List (Nat × Int)))
    (hb : lieTableBoundsOk dim table = true)
    (i j k c : Nat) (hi : i < dim) (hj : j < dim) (hk : k < dim)
    (hok : jacobiSparseOk dim table i j k = true) :
    jacobiSum dim table i j k c = 0 := by
  have h0 := rowEntry_eq_zero_of_isEmpty c _ hok
  rw [rowEntry_accumBracket, rowEntry_accumBracket, rowEntry_accumBracket, rowEntry, Int.add_zero] at h0
  have hb_jk := scRow_bounds_of_lieTableBoundsOk dim table hb j k hj hk
  have hb_ki := scRow_bounds_of_lieTableBoundsOk dim table hb k i hk hi
  have hb_ij := scRow_bounds_of_lieTableBoundsOk dim table hb i j hi hj
  have h1 := sumBracketRow_eq_sumRange dim table i c (scRow dim table j k) hb_jk
  have h2 := sumBracketRow_eq_sumRange dim table j c (scRow dim table k i) hb_ki
  have h3 := sumBracketRow_eq_sumRange dim table k c (scRow dim table i j) hb_ij
  unfold jacobiSum
  rw [sumRange_add, sumRange_add]
  have e1 : sumRange dim (fun m => scEntry dim table j k m * scEntry dim table i m c) =
      sumBracketRow dim table i (scRow dim table j k) c := h1
  have e2 : sumRange dim (fun m => scEntry dim table k i m * scEntry dim table j m c) =
      sumBracketRow dim table j (scRow dim table k i) c := h2
  have e3 : sumRange dim (fun m => scEntry dim table i j m * scEntry dim table k m c) =
      sumBracketRow dim table k (scRow dim table i j) c := h3
  rw [e1, e2, e3]
  omega

theorem jacobiSum_cyclic (dim : Nat) (table : Array (List (Nat × Int))) (i j k c : Nat) :
    jacobiSum dim table j k i c = jacobiSum dim table i j k c := by
  unfold jacobiSum
  apply sumRange_congr
  intro m _
  omega

theorem jacobiSum_swap12 (dim : Nat) (table : Array (List (Nat × Int)))
    (hanti : ∀ a b m, a < dim → b < dim → scEntry dim table a b m + scEntry dim table b a m = 0)
    (i j k c : Nat) (hi : i < dim) (hj : j < dim) (hk : k < dim) :
    jacobiSum dim table j i k c = -jacobiSum dim table i j k c := by
  have hneg : ∀ a b m, a < dim → b < dim → scEntry dim table a b m = -scEntry dim table b a m := by
    intro a b m ha hb
    have h := hanti a b m ha hb
    omega
  have hsum_neg : ∀ n (f : Nat → Int), sumRange n (fun m => -f m) = -sumRange n f := by
    intro n f
    induction n with
    | zero => simp [sumRange]
    | succ r ih => simp only [sumRange, ih]; omega
  unfold jacobiSum
  rw [← hsum_neg]
  apply sumRange_congr
  intro m _
  rw [hneg i k m hi hk, hneg k j m hk hj, hneg j i m hj hi]
  rw [Int.neg_mul, Int.neg_mul, Int.neg_mul]
  omega

theorem jacobiSum_eq12 (dim : Nat) (table : Array (List (Nat × Int)))
    (hdiag : ∀ a m, a < dim → scEntry dim table a a m = 0)
    (hanti : ∀ a b m, a < dim → b < dim → scEntry dim table a b m + scEntry dim table b a m = 0)
    (i k c : Nat) (hi : i < dim) (hk : k < dim) :
    jacobiSum dim table i i k c = 0 := by
  unfold jacobiSum
  rw [sumRange_congr dim _ (fun _ => 0)]
  · exact sumRange_zero dim
  · intro m _
    have h1 := hanti i k m hi hk
    have h2 := hdiag i m hi
    rw [h2, Int.zero_mul, Int.add_zero, ← Int.add_mul, h1, Int.zero_mul]

theorem checkLieJacobi_sound (dim : Nat) (table : Array (List (Nat × Int)))
    (hAnti : checkLieAntisym dim table = true)
    (hJac : checkLieJacobi dim table = true) :
    ∀ i j k c, i < dim → j < dim → k < dim →
      jacobiSum dim table i j k c = 0 := by
  have ⟨_, _, hdiag, hanti⟩ := checkLieAntisym_sound dim table hAnti
  simp only [checkLieJacobi, Bool.and_eq_true] at hJac
  rcases hJac with ⟨hb, hall⟩
  have hord : ∀ a b d c, a < dim → b < dim → d < dim → a < b → b < d →
      jacobiSum dim table a b d c = 0 := by
    intro a b d c ha hb' hd hab hbd
    have h1 := allRange_sound dim _ (allRange_sound dim _ hall a ha) b hb'
    simp only [hab, ↓reduceIte] at h1
    have h2 := allRange_sound dim _ h1 d hd
    simp only [hbd, ↓reduceIte] at h2
    exact jacobiSum_of_sparseOk dim table hb a b d c ha hb' hd h2
  intro i j k c hi hj hk
  rcases Nat.lt_trichotomy i j with hij | rfl | hji
  · rcases Nat.lt_trichotomy j k with hjk | rfl | hkj
    · exact hord i j k c hi hj hk hij hjk
    · rw [← jacobiSum_cyclic]; exact jacobiSum_eq12 dim table hdiag hanti j i c hj hi
    · rcases Nat.lt_trichotomy i k with hik | rfl | hki
      · rw [← jacobiSum_cyclic, jacobiSum_swap12 dim table hanti k j i c hk hj hi]
        rw [jacobiSum_cyclic, hord i k j c hi hk hj hik hkj]; rfl
      · rw [jacobiSum_cyclic, jacobiSum_eq12 dim table hdiag hanti i j c hi hj]
      · rw [← jacobiSum_cyclic, ← jacobiSum_cyclic, hord k i j c hk hi hj hki hij]
  · exact jacobiSum_eq12 dim table hdiag hanti i k c hi hk
  · rcases Nat.lt_trichotomy i k with hik | rfl | hki
    · rw [jacobiSum_swap12 dim table hanti j i k c hj hi hk, hord j i k c hj hi hk hji hik]; rfl
    · rw [jacobiSum_cyclic, jacobiSum_eq12 dim table hdiag hanti i j c hi hj]
    · rcases Nat.lt_trichotomy j k with hjk | rfl | hkj
      · rw [← jacobiSum_cyclic, hord j k i c hj hk hi hjk hki]
      · rw [← jacobiSum_cyclic]; exact jacobiSum_eq12 dim table hdiag hanti j i c hj hi
      · rw [jacobiSum_swap12 dim table hanti j i k c hj hi hk]
        rw [← jacobiSum_cyclic, ← jacobiSum_cyclic, hord k j i c hk hj hi hkj hji]; rfl

-- Positive and negative #guard suite for Lie table bounds, antisymmetry, and Jacobi checkers
#guard lieTableBoundsOk 3 #[
  [], [(2, 1)], [(1, -1)],
  [(2, -1)], [], [(0, 1)],
  [(1, 1)], [(0, -1)], []
] == true
#guard lieTableBoundsOk 0 #[] == false
#guard lieTableBoundsOk 3 #[[], []] == false
#guard lieTableBoundsOk 2 #[[(2, 1)], [], [], []] == false
#guard checkLieAntisym 3 #[
  [], [(2, 1)], [(1, -1)],
  [(2, -1)], [], [(0, 1)],
  [(1, 1)], [(0, -1)], []
] == true
#guard checkLieJacobi 3 #[
  [], [(2, 1)], [(1, -1)],
  [(2, -1)], [], [(0, 1)],
  [(1, 1)], [(0, -1)], []
] == true
-- Negative: nonzero diagonal fails antisymmetry
#guard checkLieAntisym 2 #[[(0, 1)], [], [], []] == false
-- Negative: symmetric off-diagonal fails antisymmetry
#guard checkLieAntisym 2 #[[], [(0, 1)], [(0, 1)], []] == false
-- Negative: antisymmetric table violating Jacobi ([0,1]=e1, [1,2]=e0, [2,0]=0 => J(0,1,2) = -e0 ≠ 0)
#guard checkLieAntisym 3 #[
  [], [(1, 1)], [],
  [(1, -1)], [], [(0, 1)],
  [], [(0, -1)], []
] == true
#guard checkLieJacobi 3 #[
  [], [(1, 1)], [],
  [(1, -1)], [], [(0, 1)],
  [], [(0, -1)], []
] == false
"""
