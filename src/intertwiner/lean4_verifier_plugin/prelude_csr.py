from __future__ import annotations

# =============================================================================
# 1B. Pure Lean 4 Core Prelude — Verified Sparse CSR Matrix Composition
# =============================================================================

LEAN4_CSR_PRELUDE = r"""
-- ---------------------------------------------------------------------------
-- B. Exact Sparse CSR Matrix Composition + Kernel Reflection Soundness
-- ---------------------------------------------------------------------------

def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

theorem sumRange_zero (n : Nat) : sumRange n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [sumRange, ih]

theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun k => f k + g k) = sumRange n f + sumRange n g := by
  induction n with
  | zero => simp [sumRange]
  | succ m ih =>
    simp only [sumRange, ih]
    omega

theorem sumRange_congr (n : Nat) (f g : Nat → Int) (h : ∀ k, k < n → f k = g k) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [sumRange]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h m (Nat.lt_succ_self m)]

theorem sumRange_ite_eq (n k0 : Nat) (v : Int) (hk : k0 < n) :
    sumRange n (fun k => if k0 == k then v else 0) = v := by
  induction n with
  | zero => cases hk
  | succ m ih =>
    simp only [sumRange]
    by_cases hEq : k0 = m
    · subst hEq
      have h0 : sumRange k0 (fun k => if k0 == k then v else 0) = 0 := by
        rw [sumRange_congr k0 _ (fun _ => 0)]
        · exact sumRange_zero k0
        · intro k hlt
          have hne : (k0 == k) = false := beq_false_of_ne (Nat.ne_of_gt hlt)
          simp [hne]
      rw [h0]
      simp
    · have hlt : k0 < m := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ hk) hEq
      have hne : (k0 == m) = false := beq_false_of_ne hEq
      rw [ih hlt, hne]
      simp

def rowEntry (j : Nat) : List (Nat × Int) → Int
  | [] => 0
  | p :: rest => (if p.1 == j then p.2 else 0) + rowEntry j rest

def csrEntry (mat : Array (List (Nat × Int))) (i j : Nat) : Int :=
  rowEntry j (mat.getD i [])

def matMulEntry (numColsA : Nat) (matA matB : Array (List (Nat × Int))) (i j : Nat) : Int :=
  sumRange numColsA (fun k => csrEntry matA i k * csrEntry matB k j)

def addAssoc (k : Nat) (v : Int) : List (Nat × Int) → List (Nat × Int)
  | [] => if v == 0 then [] else [(k, v)]
  | p :: rest =>
    if k == p.1 then
      let s := v + p.2
      if s == 0 then rest else (p.1, s) :: rest
    else p :: addAssoc k v rest

theorem rowEntry_addAssoc (j k : Nat) (v : Int) :
    ∀ row, rowEntry j (addAssoc k v row) = (if k == j then v else 0) + rowEntry j row
  | [] => by
    simp only [addAssoc, rowEntry]
    by_cases hv : v = 0
    · subst hv; simp [rowEntry]
    · have hbf : (v == 0) = false := beq_false_of_ne hv
      simp [hbf, rowEntry]
  | p :: rest => by
    simp only [addAssoc]
    by_cases hkp : k = p.1
    · subst hkp
      simp only [beq_self_eq_true, ↓reduceIte]
      by_cases hs : v + p.2 = 0
      · simp only [hs, beq_self_eq_true, ↓reduceIte, rowEntry]
        by_cases hpj : p.1 = j
        · subst hpj; simp only [beq_self_eq_true, ↓reduceIte]; omega
        · have hbf : (p.1 == j) = false := beq_false_of_ne hpj
          simp [hbf]
      · have hbf : (v + p.2 == 0) = false := beq_false_of_ne hs
        simp only [hbf, Bool.false_eq_true, ↓reduceIte, rowEntry]
        by_cases hpj : p.1 = j
        · subst hpj; simp only [beq_self_eq_true, ↓reduceIte]; omega
        · have hbf2 : (p.1 == j) = false := beq_false_of_ne hpj
          simp [hbf2]
    · have hne : (k == p.1) = false := beq_false_of_ne hkp
      simp only [hne, Bool.false_eq_true, ↓reduceIte, rowEntry]
      rw [rowEntry_addAssoc j k v rest]
      omega

def accumRow (v1 : Int) (rowB : List (Nat × Int)) (acc : List (Nat × Int)) : List (Nat × Int) :=
  rowB.foldl (fun a p => addAssoc p.1 (v1 * p.2) a) acc

theorem rowEntry_accumRow (j : Nat) (v1 : Int) :
    ∀ rowB acc, rowEntry j (accumRow v1 rowB acc) = v1 * rowEntry j rowB + rowEntry j acc
  | [], acc => by simp [accumRow, rowEntry]
  | p :: rest, acc => by
    simp only [accumRow, List.foldl_cons]
    have ih := rowEntry_accumRow j v1 rest (addAssoc p.1 (v1 * p.2) acc)
    unfold accumRow at ih
    rw [ih, rowEntry_addAssoc, rowEntry]
    by_cases hpj : p.1 = j
    · subst hpj
      simp only [beq_self_eq_true, ↓reduceIte]
      rw [Int.mul_add]
      omega
    · have hbf : (p.1 == j) = false := beq_false_of_ne hpj
      simp only [hbf, Bool.false_eq_true, ↓reduceIte, Int.zero_add]

def multiplyRow (rowA : List (Nat × Int)) (matB : Array (List (Nat × Int))) : List (Nat × Int) :=
  rowA.foldl (fun acc p => accumRow p.2 (matB.getD p.1 []) acc) []

def sumRowMul : List (Nat × Int) → Array (List (Nat × Int)) → Nat → Int
  | [], _, _ => 0
  | p :: rest, matB, j => p.2 * csrEntry matB p.1 j + sumRowMul rest matB j

theorem rowEntry_multiplyRow_aux (j : Nat) (matB : Array (List (Nat × Int))) :
    ∀ rowA acc,
      rowEntry j (rowA.foldl (fun a p => accumRow p.2 (matB.getD p.1 []) a) acc) =
      sumRowMul rowA matB j + rowEntry j acc
  | [], acc => by simp [sumRowMul]
  | p :: rest, acc => by
    simp only [List.foldl_cons, sumRowMul]
    rw [rowEntry_multiplyRow_aux j matB rest (accumRow p.2 (matB.getD p.1 []) acc)]
    rw [rowEntry_accumRow]
    simp only [csrEntry]
    omega

theorem rowEntry_multiplyRow (j : Nat) (rowA : List (Nat × Int)) (matB : Array (List (Nat × Int))) :
    rowEntry j (multiplyRow rowA matB) = sumRowMul rowA matB j := by
  unfold multiplyRow
  rw [rowEntry_multiplyRow_aux, rowEntry, Int.add_zero]

def rowIsZero (mod2 : Bool) (row : List (Nat × Int)) : Bool :=
  row.all (fun p => if mod2 then (p.2 % 2 == 0) else (p.2 == 0))

theorem rowEntry_of_rowIsZero (mod2 : Bool) :
    ∀ row, rowIsZero mod2 row = true → ∀ j,
      if mod2 then rowEntry j row % 2 = 0 else rowEntry j row = 0
  | [], _, j => by cases mod2 <;> simp [rowEntry]
  | p :: rest, h, j => by
    simp only [rowIsZero, List.all_cons, Bool.and_eq_true] at h
    have ih := rowEntry_of_rowIsZero mod2 rest h.2 j
    cases mod2 with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, beq_iff_eq] at h ih ⊢
      simp only [rowEntry, h.1, ih]
      split <;> simp
    | true =>
      simp only [↓reduceIte, beq_iff_eq] at h ih ⊢
      simp only [rowEntry]
      split
      · rw [Int.add_emod, h.1, ih]; decide
      · rw [Int.zero_add]; exact ih

def csrRowBoundsOk (numCols : Nat) (row : List (Nat × Int)) : Bool :=
  row.all (fun p => p.1 < numCols)

theorem sumRowMul_eq_sumRange (numColsA : Nat) (matB : Array (List (Nat × Int))) (j : Nat) :
    ∀ rowA, csrRowBoundsOk numColsA rowA = true →
      sumRange numColsA (fun k => rowEntry k rowA * csrEntry matB k j) = sumRowMul rowA matB j
  | [], _ => by
    simp only [rowEntry, Int.zero_mul, sumRowMul]
    exact sumRange_zero numColsA
  | p :: rest, hb => by
    simp only [csrRowBoundsOk, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hb
    simp only [rowEntry, sumRowMul]
    have hsplit :
        sumRange numColsA (fun k => ((if p.1 == k then p.2 else 0) + rowEntry k rest) * csrEntry matB k j) =
        sumRange numColsA (fun k => (if p.1 == k then p.2 * csrEntry matB p.1 j else 0)
                                    + rowEntry k rest * csrEntry matB k j) := by
      apply sumRange_congr
      intro k _
      rw [Int.add_mul]
      by_cases hpk : p.1 = k
      · subst hpk; simp
      · have hbf : (p.1 == k) = false := beq_false_of_ne hpk
        simp [hbf]
    rw [hsplit, sumRange_add, sumRange_ite_eq numColsA p.1 (p.2 * csrEntry matB p.1 j) hb.1]
    rw [sumRowMul_eq_sumRange numColsA matB j rest hb.2]

def allRangeAux (fuel lo hi : Nat) (p : Nat → Bool) : Bool :=
  match fuel with
  | 0 => false
  | fuel' + 1 =>
    if lo >= hi then true
    else if lo + 1 == hi then p lo
    else
      let mid := (lo + hi) / 2
      allRangeAux fuel' lo mid p && allRangeAux fuel' mid hi p

def allRange (n : Nat) (p : Nat → Bool) : Bool :=
  allRangeAux (n + 1) 0 n p

theorem allRangeAux_sound (fuel lo hi : Nat) (p : Nat → Bool)
    (h : allRangeAux fuel lo hi p = true) :
    ∀ i, lo ≤ i → i < hi → p i = true := by
  induction fuel generalizing lo hi with
  | zero => simp [allRangeAux] at h
  | succ fuel' ih =>
    intro i hlo hhi
    simp only [allRangeAux] at h
    split at h
    · omega
    · split at h
      · have heq : i = lo := by simp only [beq_iff_eq] at *; omega
        subst heq; exact h
      · simp only [Bool.and_eq_true] at h
        by_cases hlt : i < (lo + hi) / 2
        · exact ih lo ((lo + hi) / 2) h.1 i hlo hlt
        · exact ih ((lo + hi) / 2) hi h.2 i (Nat.le_of_not_lt hlt) hhi

theorem allRange_sound (n : Nat) (p : Nat → Bool)
    (h : allRange n p = true) :
    ∀ i, i < n → p i = true :=
  fun i hi => allRangeAux_sound (n + 1) 0 n p h i (Nat.zero_le i) hi

def csrBoundsOk (numCols : Nat) (mat : Array (List (Nat × Int))) : Bool :=
  allRange mat.size (fun i => csrRowBoundsOk numCols (mat.getD i []))

def csrProductIsZero (mod2 : Bool) (matA matB : Array (List (Nat × Int))) : Bool :=
  allRange matA.size (fun i => rowIsZero mod2 (multiplyRow (matA.getD i []) matB))

def csrProductIsZeroChecked (mod2 : Bool) (numColsA numColsB : Nat)
    (matA matB : Array (List (Nat × Int))) : Bool :=
  matA.size > 0
  && matB.size > 0
  && numColsA == matB.size
  && csrBoundsOk numColsA matA
  && csrBoundsOk numColsB matB
  && csrProductIsZero mod2 matA matB

theorem array_getD_mem_toList {α : Type} (arr : Array α) (i : Nat) (d : α) (hi : i < arr.size) :
    arr.getD i d ∈ arr.toList := by
  have h1 : arr.getD i d = arr[i] := by simp [Array.getD, hi]
  rw [h1]
  exact Array.getElem_mem_toList hi

theorem csrProductIsZeroChecked_sound (mod2 : Bool) (numColsA numColsB : Nat)
    (matA matB : Array (List (Nat × Int)))
    (h : csrProductIsZeroChecked mod2 numColsA numColsB matA matB = true) :
    matA.size > 0 ∧ matB.size > 0 ∧ numColsA = matB.size ∧
    ∀ i j, i < matA.size →
      if mod2 then matMulEntry numColsA matA matB i j % 2 = 0
      else matMulEntry numColsA matA matB i j = 0 := by
  simp only [csrProductIsZeroChecked, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hApos, hBpos⟩, hCols⟩, hBndA⟩, _⟩, hProd⟩
  refine ⟨hApos, hBpos, hCols, ?_⟩
  intro i j hi
  have hrowBnd : csrRowBoundsOk numColsA (matA.getD i []) = true :=
    allRange_sound matA.size _ hBndA i hi
  have hrowZero : rowIsZero mod2 (multiplyRow (matA.getD i []) matB) = true :=
    allRange_sound matA.size _ hProd i hi
  have heq : matMulEntry numColsA matA matB i j = rowEntry j (multiplyRow (matA.getD i []) matB) := by
    change sumRange numColsA (fun k => rowEntry k (matA.getD i []) * csrEntry matB k j) = _
    rw [sumRowMul_eq_sumRange numColsA matB j (matA.getD i []) hrowBnd]
    rw [rowEntry_multiplyRow]
  rw [heq]
  exact rowEntry_of_rowIsZero mod2 _ hrowZero j

-- Positive and negative #guard suite for CSR bounds and product reflection checkers
#guard csrBoundsOk 2 #[[(0, 1), (1, -1)], [(1, 2)]] == true
#guard csrBoundsOk 2 #[[(2, 1)]] == false
#guard csrProductIsZeroChecked false 2 2 #[[(0, 1), (1, -1)]] #[[(0, 3)], [(0, 3)]] == true
#guard csrProductIsZeroChecked true 2 2 #[[(0, 1), (1, 1)]] #[[(0, 1)], [(0, 1)]] == true
#guard csrProductIsZeroChecked false 2 2 #[[(0, 1), (1, 1)]] #[[(0, 1)], [(0, 1)]] == false
#guard csrProductIsZeroChecked false 2 2 #[[(0, 1)]] #[[(0, 1)], [(0, 1)]] == false
#guard csrProductIsZeroChecked false 3 2 #[[(0, 1)]] #[[(0, 1)], [(0, 1)]] == false
#guard csrProductIsZeroChecked false 2 2 #[] #[[(0, 1)], [(0, 1)]] == false
#guard csrProductIsZeroChecked false 2 2 #[[(2, 1)]] #[[(0, 1)], [(0, 1)]] == false
"""
