from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from intertwiner.gap_lie_verifier import (
    validate_and_escape_gap_path,
)

from .anomalies import parse_simple_cartan, validate_simple_cartan
from .models import BranchingTerm, CosetEmbeddingSpec


def _canonical_factor_index_pairs(
    simple_factors: Sequence[tuple[str, int]],
    indices: Sequence[Fraction],
) -> list[tuple[str, Fraction]]:
    """Return sorted (canonical_factor_str, dynkin_index) pairs for order-safe comparison."""
    pairs: list[tuple[str, Fraction]] = []
    for (fam, rk), idx_val in zip(simple_factors, indices, strict=True):
        if fam in {"B", "C"} and rk == 1:
            label = "A1"
        elif fam == "C" and rk == 2:
            label = "B2"
        elif fam == "D" and rk == 3:
            label = "A3"
        else:
            label = f"{fam}{rk}"
        pairs.append((label, idx_val))
    pairs.sort(key=lambda item: (item[0], item[1]))
    return pairs

def _canonicalize_step_factor_order(
    child_factors: tuple[tuple[str, int], ...],
    dynkin_indices: tuple[Fraction, ...],
    proj_mat: list[list[Fraction]],
    child_b_mats: tuple[list[list[Fraction]], ...],
    branching_map: dict[tuple[int, ...], list[BranchingTerm]],
) -> tuple[
    tuple[tuple[str, int], ...],
    tuple[Fraction, ...],
    list[list[Fraction]],
    tuple[list[list[Fraction]], ...],
    dict[tuple[int, ...], list[BranchingTerm]],
]:
    """
    Sort child simple factors deterministically by (-rank, family) (larger rank
    first, e.g. A2 before A1, A3 before A1, E6 before A2), permuting Dynkin
    embedding indices, projection rows, bilinear blocks, and branching terms
    consistently.
    """
    n_factors = len(child_factors)
    if n_factors <= 1:
        return child_factors, dynkin_indices, proj_mat, child_b_mats, branching_map

    # Compute row slices of proj_mat for each semisimple factor before sorting
    offsets: list[tuple[int, int]] = []
    cur = 0
    for _fam, rk in child_factors:
        offsets.append((cur, cur + rk))
        cur += rk
    rk_total = cur

    # Tie-break identical factor types deterministically by descending parent Bourbaki projection rows
    def _factor_sort_key(idx: int) -> tuple[int, str, tuple[tuple[Fraction, ...], ...], int]:
        lo, hi = offsets[idx]
        neg_rows = tuple(tuple(-x for x in row) for row in proj_mat[lo:hi])
        return (-child_factors[idx][1], child_factors[idx][0], neg_rows, idx)

    perm = sorted(range(n_factors), key=_factor_sort_key)
    if perm == list(range(n_factors)):
        return child_factors, dynkin_indices, proj_mat, child_b_mats, branching_map

    new_factors = tuple(child_factors[i] for i in perm)
    new_d_idx = (
        tuple(dynkin_indices[i] for i in perm)
        if len(dynkin_indices) == n_factors
        else dynkin_indices
    )
    new_b_mats = tuple(child_b_mats[i] for i in perm)
    new_proj: list[list[Fraction]] = []
    for i in perm:
        lo, hi = offsets[i]
        new_proj.extend(proj_mat[lo:hi])
    new_proj.extend(proj_mat[rk_total:])  # Preserve U(1) rows at the bottom

    new_branching: dict[tuple[int, ...], list[BranchingTerm]] = {}
    for p_hw, terms in branching_map.items():
        new_branching[p_hw] = [
            BranchingTerm(
                factor_weights=tuple(t.factor_weights[i] for i in perm),
                factor_dims=tuple(t.factor_dims[i] for i in perm),
                u1_charges=t.u1_charges,
                multiplicity=t.multiplicity,
            )
            for t in terms
        ]

    return new_factors, new_d_idx, new_proj, new_b_mats, new_branching

def build_gap_sla_step_script(
    parent_family: str,
    parent_rank: int,
    embedding: CosetEmbeddingSpec,
    target_semisimple_factors: tuple[str, ...],
    parent_hws_bourbaki: Sequence[Sequence[int]],
    out_json_path: str,
) -> str:
    """
    Build a batch GAP SLA script for one symmetry-breaking step.
    Validates and sanitizes all interpolated arguments to prevent GAP script
    injection, enforces Cartan alignment via SetCartanSubalgebra(K, H_K) in
    regular_levi mode, disambiguates sla_database matches by Dynkin embedding
    indices, resolves ProjectionMatrix(L, K) orientation via coroots P_coroot
    (handling equal-rank embeddings), and canonically orders D_n (n >= 4)
    spinor fork nodes.
    """
    fam, rk = validate_simple_cartan(parent_family, parent_rank)
    parent_code = f"{fam}{rk}"
    escaped_path = validate_and_escape_gap_path(out_json_path)

    # Validate & canonicalize target_semisimple_factors (C2->B2, D3->A3, B1/C1->A1)
    # in (-rank, family) order matching _canonicalize_step_factor_order.
    parsed_targets: list[tuple[str, int]] = []
    for tok in target_semisimple_factors:
        tfam, trk = parse_simple_cartan(tok)
        if tfam in {"B", "C"} and trk == 1:
            tfam, trk = "A", 1
        elif tfam == "C" and trk == 2:
            tfam, trk = "B", 2
        elif tfam == "D" and trk == 3:
            tfam, trk = "A", 3
        parsed_targets.append((tfam, trk))
    parsed_targets.sort(key=lambda t: (-t[1], t[0]))
    validated_targets = [f"{tf}{tr}" for tf, tr in parsed_targets]

    # Validate parent highest weights strictly (no silent truncation)
    unique_hws: list[tuple[int, ...]] = []
    seen_hws: set[tuple[int, ...]] = set()
    for hw in parent_hws_bourbaki:
        if len(hw) != rk:
            raise ValueError(
                f"Parent highest weight {list(hw)} has length {len(hw)}, "
                f"expected rank {rk} for {parent_code}."
            )
        hw_tup = tuple(int(x) for x in hw)
        if any(x < 0 for x in hw_tup):
            raise ValueError(
                f"Parent highest weight {list(hw_tup)} contains negative Dynkin labels."
            )
        if hw_tup not in seen_hws:
            seen_hws.add(hw_tup)
            unique_hws.append(hw_tup)
    unique_hws.sort()

    lines: list[str] = [
        'if LoadPackage("sla") <> true then',
        '  Error("GAP SLA package is not installed or failed to load.");',
        "fi;;",
        f'out := OutputTextFile("{escaped_path}", false);;',
        "SetPrintFormattingStatus(out, false);;",
        "WriteRat := function(stream, r)",
        '  AppendTo(stream, "[", NumeratorRat(r), ",", DenominatorRat(r), "]");',
        "end;;",
        "CorootMetricMat := function(B)",
        "  local n, max_sq;",
        "  n := Length(B);",
        "  max_sq := Maximum(List([1..n], k -> B[k][k]));",
        "  return List([1..n], r -> List([1..n], c -> 2 * max_sq * B[r][c] / (B[r][r] * B[c][c])));",
        "end;;",
    ]

    if embedding.mode == "regular_levi":
        omit_ints: list[int] = []
        for r_idx in embedding.omit_bourbaki_roots:
            ri = int(r_idx)
            if not (1 <= ri <= rk):
                raise ValueError(
                    f"omit_bourbaki_roots entry {ri} out of range 1..{rk} for {parent_code}."
                )
            omit_ints.append(ri)
        if len(set(omit_ints)) >= rk:
            raise ValueError(
                f"Cannot omit all {rk} simple roots of {parent_code} in regular_levi mode."
            )
        omit_list = ", ".join(str(i) for i in omit_ints)
        lines.extend([
            f'L := SimpleLieAlgebra("{fam}", {rk}, Rationals);;',
            "R_L := RootSystem(L);;",
            "ct_L := CartanType(CartanMatrix(R_L));;",
            "enum_L := Concatenation(ct_L.enumeration);;",
            "cg_L := CanonicalGenerators(R_L);;",
            "H_L := CartanSubalgebra(L);;",
            f"omit_b := [{omit_list}];;",
            f"keep_b := Filtered([1..{rk}], i -> not (i in omit_b));;",
            "keep_gap := List(keep_b, b -> enum_L[b]);;",
            "gens_K := Concatenation(List(keep_gap, i -> cg_L[1][i]), List(keep_gap, i -> cg_L[2][i]));;",
            "K := Subalgebra(L, gens_K);;",
            "H_K := Subalgebra(K, List(keep_gap, i -> cg_L[3][i]));;",
            "SetCartanSubalgebra(K, H_K);;",
            "h_basis_L := Basis(H_L, cg_L[3]);;",
            "B_L := BilinearFormMat(R_L);;",
            "G_coroot_L := CorootMetricMat(B_L);;",
        ])
    else:
        if (fam in {"B", "C"} and rk == 1) or (fam == "C" and rk == 2) or (fam == "D" and rk == 3):
            canon_hint = "A1" if rk == 1 else ("B2" if fam == "C" else "A3")
            raise ValueError(
                f"sla_database mode requires canonical SLA parent type {canon_hint!r} "
                f"instead of alias {parent_code!r} to preserve Bourbaki highest-weight ordering."
            )
        lines.extend([
            f'db := LieAlgebraAndSubalgebras("{parent_code}");;',
            "L := db.liealg;;",
            "R_L := RootSystem(L);;",
            "ct_L := CartanType(CartanMatrix(R_L));;",
            "enum_L := Concatenation(ct_L.enumeration);;",
            "cg_L := CanonicalGenerators(R_L);;",
            "H_L := CartanSubalgebra(L);;",
            "h_basis_L := Basis(H_L, cg_L[3]);;",
            "B_L := BilinearFormMat(R_L);;",
            "G_coroot_L := CorootMetricMat(B_L);;",
        ])
        if embedding.sla_subalg_index is not None:
            idx = int(embedding.sla_subalg_index)
            if idx < 1:
                raise ValueError(f"sla_subalg_index must be >= 1, got {idx}.")
            lines.append(f"K := db.subalgs[{idx}];;")
        else:
            target_tokens = ", ".join(f'"{t}"' for t in validated_targets)
            lines.extend([
                "CanonFactor := function(t)",
                '  if t[1] = "B" and t[2] = 1 then return "A1"; fi;',
                '  if t[1] = "C" and t[2] = 1 then return "A1"; fi;',
                '  if t[1] = "C" and t[2] = 2 then return "B2"; fi;',
                '  if t[1] = "D" and t[2] = 3 then return "A3"; fi;',
                "  return Concatenation(t[1], String(t[2]));",
                "end;;",
                f"want_factors := [{target_tokens}];;",
                "Sort(want_factors);;",
                "matches := [];;",
                "for cand in db.subalgs do",
                "  if Dimension(cand) > 0 then",
                "    ct_c := CartanType(CartanMatrix(RootSystem(cand)));;",
                "    got_f := [];;",
                "    for tf in ct_c.types do",
                '      if tf[1] = "D" and tf[2] = 2 then Append(got_f, ["A1", "A1"]);',
                "      else Add(got_f, CanonFactor(tf)); fi;",
                "    od;",
                "    Sort(got_f);;",
                "    if got_f = want_factors then Add(matches, cand); fi;",
                "  fi;",
                "od;;",
                "if Length(matches) = 0 then",
                '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SUBALGEBRA_NOT_FOUND_IN_SLA_DB\\"}");',
                "  CloseStream(out);; QuitGap(0);",
                "fi;;",
            ])
            if embedding.expected_embedding_indices is not None:
                if len(embedding.expected_embedding_indices) != len(validated_targets):
                    raise ValueError(
                        f"expected_embedding_indices length {len(embedding.expected_embedding_indices)} "
                        f"!= number of target simple factors {len(validated_targets)}."
                    )
                want_pairs = ", ".join(
                    f'["{t}", {x.p}/{x.q}]'
                    for t, x in zip(validated_targets, embedding.expected_embedding_indices, strict=True)
                )
                lines.extend([
                    f"want_pairs := SortedList([{want_pairs}]);;",
                    "idx_matches := [];;",
                    "for cand in matches do",
                    "  R_c := RootSystem(cand);;",
                    "  ct_c := CartanType(CartanMatrix(R_c));;",
                    "  cg_c := CanonicalGenerators(R_c);;",
                    "  B_c := BilinearFormMat(R_c);;",
                    "  P_c := List(cg_c[3], hk -> Coefficients(h_basis_L, hk));;",
                    "  if ForAll(P_c, row -> row <> fail) then",
                    "    got_pairs := [];;",
                    "    for a in [1..Length(ct_c.types)] do",
                    "      en_c := ct_c.enumeration[a];;",
                    "      B_ca := List(en_c, r -> List(en_c, c -> B_c[r][c]));;",
                    "      G_ca := CorootMetricMat(B_ca);;",
                    "      p_c := P_c[en_c[1]];;",
                    "      j_ca := (p_c * (G_coroot_L * p_c)) / G_ca[1][1];;",
                    "      Add(got_pairs, [CanonFactor(ct_c.types[a]), j_ca]);;",
                    "    od;;",
                    "    Sort(got_pairs);;",
                    "    if got_pairs = want_pairs then Add(idx_matches, cand); fi;;",
                    "  fi;;",
                    "od;;",
                    "if Length(idx_matches) = 0 then",
                    '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SUBALGEBRA_DYNKIN_INDEX_NOT_FOUND_IN_SLA_DB\\"}");',
                    "  CloseStream(out);; QuitGap(0);",
                    "fi;;",
                    "matches := idx_matches;;",
                ])
            lines.extend([
                "if Length(matches) > 1 then",
                '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"AMBIGUOUS_SUBALGEBRA_IN_SLA_DB\\",\\"match_count\\":", Length(matches), "}");',
                "  CloseStream(out);; QuitGap(0);",
                "fi;;",
            ])
            lines.append("K := matches[1];;")

    # Extract K's CartanType, BilinearFormMat, centralizing u(1)^t torus cc,
    # resolve ProjectionMatrix orientation unambiguously via coroots, and
    # canonically orient D_4 triality / D_{n>=5} spinor fork nodes.
    lines.extend([
        "Z_K := Intersection(H_L, LieCentralizer(L, K));;",
        "cc := BasisVectors(Basis(Z_K));;",
        "n_u1 := Length(cc);;",
        "R_K := RootSystem(K);;",
        "ct_K := CartanType(CartanMatrix(R_K));;",
        "enum_K_blocks := List(ct_K.enumeration, ShallowCopy);;",
        "rk_K := Length(Concatenation(enum_K_blocks));;",
        "cg_K := CanonicalGenerators(R_K);;",
        "B_K := BilinearFormMat(R_K);;",
        "ss_type_K := SemiSimpleType(K);;",
        "if ss_type_K = fail then",
        '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SEMISIMPLE_TYPE_IDENTIFICATION_FAILED\\"}");',
        "  CloseStream(out);; QuitGap(0);",
        "fi;;",
        "P_sla := ProjectionMatrix(L, K);;",
        "P_coroot := List(cg_K[3], hk -> Coefficients(h_basis_L, hk));;",
        "if not ForAll(P_coroot, row -> row <> fail) then",
        '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"CARTAN_SUBALGEBRA_NOT_ALIGNED\\"}");',
        "  CloseStream(out);; QuitGap(0);",
        "fi;;",
        "if P_sla = P_coroot then",
        "  P_raw := P_sla;;",
        "elif TransposedMat(P_sla) = P_coroot then",
        "  P_raw := TransposedMat(P_sla);;",
        "else",
        '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"PROJECTION_MATRIX_COROOT_MISMATCH\\"}");',
        "  CloseStream(out);; QuitGap(0);",
        "fi;;",
        "# Compute exact per-factor Dynkin embedding indices directly in enum_K_blocks order",
        "d_idx := [];;",
        "for a in [1..Length(enum_K_blocks)] do",
        "  en := enum_K_blocks[a];;",
        "  B_Ka := List(en, r -> List(en, c -> B_K[r][c]));;",
        "  G_Ka := CorootMetricMat(B_Ka);;",
        "  p_row := P_raw[en[1]];;",
        "  Add(d_idx, (p_row * (G_coroot_L * p_row)) / G_Ka[1][1]);;",
        "od;;",
        "# Canonicalize D_4 triality {1, 3, 4} and D_n (n >= 5) spinor fork {n-1, n}",
        "for a in [1..Length(ct_K.types)] do",
        '  if ct_K.types[a][1] = "D" and ct_K.types[a][2] = 4 then',
        "    en_a := enum_K_blocks[a];;",
        "    tri_nodes := [en_a[1], en_a[3], en_a[4]];;",
        "    Sort(tri_nodes, function(u, v)",
        "      return List(enum_L, c_idx -> P_raw[u][c_idx]) > List(enum_L, c_idx -> P_raw[v][c_idx]);",
        "    end);;",
        "    en_a[1] := tri_nodes[1];;",
        "    en_a[3] := tri_nodes[2];;",
        "    en_a[4] := tri_nodes[3];;",
        '  elif ct_K.types[a][1] = "D" and ct_K.types[a][2] >= 5 then',
        "    rk_a := ct_K.types[a][2];;",
        "    en_a := enum_K_blocks[a];;",
        "    row_1 := List(enum_L, c_idx -> P_raw[en_a[rk_a - 1]][c_idx]);;",
        "    row_2 := List(enum_L, c_idx -> P_raw[en_a[rk_a]][c_idx]);;",
        "    if row_1 < row_2 then",
        "      tmp_node := en_a[rk_a - 1];;",
        "      en_a[rk_a - 1] := en_a[rk_a];;",
        "      en_a[rk_a] := tmp_node;;",
        "    fi;;",
        "  fi;;",
        "od;;",
        "enum_K_flat := Concatenation(enum_K_blocks);;",
        "P_bourb := List(enum_K_flat, r_idx -> List(enum_L, c_idx -> P_raw[r_idx][c_idx]));;",
        "for c_elem in cc do",
        "  coords_gap := Coefficients(h_basis_L, c_elem);;",
        "  Add(P_bourb, List(enum_L, c_idx -> coords_gap[c_idx]));;",
        "od;;",
    ])

    hw_literals = ", ".join("[" + ", ".join(str(x) for x in hw) + "]" for hw in unique_hws)
    lines.extend([
        f"req_hws_bourb := [{hw_literals}];;",
        'AppendTo(out, "{\\"ok\\":true");',
        f'AppendTo(out, ",\\"parent_type\\":\\"{parent_code}\\"");',
        'AppendTo(out, ",\\"subgroup_semisimple_type\\":\\"", ss_type_K, "\\"");',
        'AppendTo(out, ",\\"u1_dim\\":", n_u1);',
        # Emit parent Bourbaki BilinearFormMat
        'AppendTo(out, ",\\"parent_bilinear_mat\\":[");',
        "for r in [1..Length(enum_L)] do",
        '  if r > 1 then AppendTo(out, ","); fi;',
        '  AppendTo(out, "[");',
        "  for c in [1..Length(enum_L)] do",
        '    if c > 1 then AppendTo(out, ","); fi;',
        "    WriteRat(out, B_L[enum_L[r]][enum_L[c]]);",
        "  od;",
        '  AppendTo(out, "]");',
        "od;",
        'AppendTo(out, "]");',
        # Emit child simple factors
        'AppendTo(out, ",\\"simple_factors\\":[");',
        "for a in [1..Length(ct_K.types)] do",
        '  if a > 1 then AppendTo(out, ","); fi;',
        '  AppendTo(out, "[\\"", ct_K.types[a][1], "\\",", ct_K.types[a][2], "]");',
        "od;",
        'AppendTo(out, "]");',
        # Emit Dynkin embedding indices
        'AppendTo(out, ",\\"dynkin_indices\\":[");',
        "for i in [1..Length(d_idx)] do",
        '  if i > 1 then AppendTo(out, ","); fi;',
        "  WriteRat(out, d_idx[i]);",
        "od;",
        'AppendTo(out, "]");',
        # Emit Bourbaki-reindexed ProjectionMatrix (semisimple + u(1)^t rows)
        'AppendTo(out, ",\\"projection_matrix\\":[");',
        "for r in [1..Length(P_bourb)] do",
        '  if r > 1 then AppendTo(out, ","); fi;',
        '  AppendTo(out, "[");',
        "  for c in [1..Length(P_bourb[r])] do",
        '    if c > 1 then AppendTo(out, ","); fi;',
        "    WriteRat(out, P_bourb[r][c]);",
        "  od;",
        '  AppendTo(out, "]");',
        "od;",
        'AppendTo(out, "]");',
        # Emit per-factor Bourbaki simple-root BilinearFormMat blocks
        'AppendTo(out, ",\\"factor_bilinear_mats\\":[");',
        "for a in [1..Length(enum_K_blocks)] do",
        '  if a > 1 then AppendTo(out, ","); fi;',
        "  en := enum_K_blocks[a];;",
        '  AppendTo(out, "[");',
        "  for r in [1..Length(en)] do",
        '    if r > 1 then AppendTo(out, ","); fi;',
        '    AppendTo(out, "[");',
        "    for c in [1..Length(en)] do",
        '      if c > 1 then AppendTo(out, ","); fi;',
        "      WriteRat(out, B_K[en[r]][en[c]]);",
        "    od;",
        '    AppendTo(out, "]");',
        "  od;",
        '  AppendTo(out, "]");',
        "od;",
        'AppendTo(out, "]");',
        # Execute SLA Branching + exact parent module dimension for each requested HW
        'AppendTo(out, ",\\"branchings\\":[");',
        "for h_idx in [1..Length(req_hws_bourb)] do",
        '  if h_idx > 1 then AppendTo(out, ","); fi;',
        "  hw_b := req_hws_bourb[h_idx];;",
        f"  hw_gap := List([1..{rk}], i -> 0);;",
        f"  for b in [1..{rk}] do hw_gap[enum_L[b]] := hw_b[b]; od;;",
        "  p_dim := DimensionOfHighestWeightModule(L, hw_gap);;",
        "  if n_u1 = 0 then",
        "    br := Branching(L, K, hw_gap);;",
        "  else",
        "    br := Branching(L, K, cc, hw_gap);;",
        "  fi;;",
        '  AppendTo(out, "{\\"parent_hw\\":[");',
        "  for j in [1..Length(hw_b)] do",
        '    if j > 1 then AppendTo(out, ","); fi;',
        "    AppendTo(out, hw_b[j]);",
        "  od;",
        '  AppendTo(out, "],\\"parent_dim\\":", p_dim, ",\\"terms\\":[");',
        "  for t_idx in [1..Length(br[1])] do",
        '    if t_idx > 1 then AppendTo(out, ","); fi;',
        "    w_raw := br[1][t_idx];;",
        "    mult := br[2][t_idx];;",
        '    AppendTo(out, "{\\"mult\\":", mult, ",\\"factor_weights\\":[");',
        "    for a in [1..Length(enum_K_blocks)] do",
        '      if a > 1 then AppendTo(out, ","); fi;',
        "      en := enum_K_blocks[a];;",
        '      AppendTo(out, "[");',
        "      for j in [1..Length(en)] do",
        '        if j > 1 then AppendTo(out, ","); fi;',
        "        AppendTo(out, w_raw[en[j]]);",
        "      od;",
        '      AppendTo(out, "]");',
        "    od;",
        '    AppendTo(out, "],\\"factor_dims\\":[");',
        "    for a in [1..Length(enum_K_blocks)] do",
        '      if a > 1 then AppendTo(out, ","); fi;',
        "      en := enum_K_blocks[a];;",
        "      w_mask := List([1..rk_K], i -> 0);;",
        "      for idx_k in en do w_mask[idx_k] := w_raw[idx_k]; od;;",
        "      AppendTo(out, DimensionOfHighestWeightModule(K, w_mask));",
        "    od;",
        '    AppendTo(out, "],\\"u1_charges\\":[");',
        "    for u in [1..n_u1] do",
        '      if u > 1 then AppendTo(out, ","); fi;',
        "      WriteRat(out, w_raw[rk_K + u]);",
        "    od;",
        '    AppendTo(out, "]}");',
        "  od;",
        '  AppendTo(out, "]}");',
        "od;",
        'AppendTo(out, "]}");',
        "CloseStream(out);;",
        "QUIT;",
    ])
    return "\n".join(lines) + "\n"

def build_gap_sla_branching_script(
    parent_family: str,
    parent_rank: int,
    embedding: CosetEmbeddingSpec,
    target_semisimple_factors: tuple[str, ...],
    parent_hws_bourbaki: Sequence[Sequence[int]],
    out_json_path: str,
) -> str:
    """Alias for unified ``build_gap_sla_step_script``."""
    return build_gap_sla_step_script(
        parent_family,
        parent_rank,
        embedding,
        target_semisimple_factors,
        parent_hws_bourbaki,
        out_json_path,
    )
