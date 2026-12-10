from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from intertwiner.gap_lie_verifier import (
    validate_and_escape_gap_path,
)

from .anomalies import parse_simple_cartan, validate_simple_cartan
from .models import BranchingTerm, CosetEmbeddingSpec
from .script_blocks import (
    _GAP_PROJECTION_AND_ORIENTATION_LINES,
    emit_gap_json_matrices_and_branchings,
)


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

def _canonicalize_step_targets_and_hws(
    rk: int,
    parent_code: str,
    target_semisimple_factors: tuple[str, ...],
    parent_hws_bourbaki: Sequence[Sequence[int]],
) -> tuple[list[str], list[tuple[int, ...]]]:
    """Validate and canonicalize target simple factors and parent Bourbaki highest weights."""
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
    return validated_targets, unique_hws


def _emit_gap_sla_prelude(escaped_path: str) -> list[str]:
    return [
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


def _emit_a1_to_u1_script_lines(hw_literals: str) -> list[str]:
    """Emit a self-contained GAP script for pure-Cartan breaking A1 -> U(1)."""
    return [
        'L := SimpleLieAlgebra("A", 1, Rationals);;',
        "R_L := RootSystem(L);;",
        "B_L := BilinearFormMat(R_L);;",
        f"req_hws_bourb := [{hw_literals}];;",
        'AppendTo(out, "{\\"ok\\":true,\\"parent_type\\":\\"A1\\",\\"subgroup_semisimple_type\\":\\"\\",\\"u1_dim\\":1");',
        'AppendTo(out, ",\\"parent_bilinear_mat\\":[[");',
        "WriteRat(out, B_L[1][1]);",
        'AppendTo(out, "]],\\"simple_factors\\":[],\\"dynkin_indices\\":[],\\"projection_matrix\\":[[[1,1]]],\\"factor_bilinear_mats\\":[],\\"branchings\\":[");',
        "for h_idx in [1..Length(req_hws_bourb)] do",
        '  if h_idx > 1 then AppendTo(out, ","); fi;',
        "  hw_b := req_hws_bourb[h_idx];;",
        "  m := hw_b[1];;",
        "  p_dim := DimensionOfHighestWeightModule(L, hw_b);;",
        '  AppendTo(out, "{\\"parent_hw\\":[", m, "],\\"parent_dim\\":", p_dim, ",\\"terms\\":[");',
        "  for k in [0..m] do",
        '    if k > 0 then AppendTo(out, ","); fi;',
        "    q := m - 2 * k;;",
        '    AppendTo(out, "{\\"mult\\":1,\\"factor_weights\\":[],\\"factor_dims\\":[],\\"u1_charges\\":[");',
        "    WriteRat(out, q);",
        '    AppendTo(out, "]}");',
        "  od;",
        '  AppendTo(out, "]}");',
        "od;",
        'AppendTo(out, "]}");',
        "CloseStream(out);;",
        "QUIT;",
    ]


def _emit_regular_levi_subalgebra_lines(
    fam: str, rk: int, parent_code: str, omit_ints: list[int]
) -> list[str]:
    omit_list = ", ".join(str(i) for i in omit_ints)
    return [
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
    ]


def _emit_sla_database_subalgebra_lines(
    parent_code: str,
    embedding: CosetEmbeddingSpec,
    validated_targets: list[str],
) -> list[str]:
    lines = [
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
    ]
    if embedding.sla_subalg_index is not None:
        idx = int(embedding.sla_subalg_index)
        if idx < 1:
            raise ValueError(f"sla_subalg_index must be >= 1, got {idx}.")
        lines.extend([
            f"if {idx} > Length(db.subalgs) then",
            '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SUBALGEBRA_NOT_FOUND_IN_SLA_DB\\",\\"subalg_count\\":", Length(db.subalgs), "}");',
            "  CloseStream(out);; QuitGap(0);",
            "fi;;",
            f"K := db.subalgs[{idx}];;",
        ])
        return lines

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
            "had_unaligned := false;;",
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
            "  else",
            "    had_unaligned := true;;",
            "  fi;;",
            "od;;",
            "if Length(idx_matches) = 0 then",
            "  if had_unaligned then",
            '    AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"CARTAN_SUBALGEBRA_NOT_ALIGNED\\"}");',
            "  else",
            '    AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"SUBALGEBRA_DYNKIN_INDEX_NOT_FOUND_IN_SLA_DB\\"}");',
            "  fi;;",
            "  CloseStream(out);; QuitGap(0);",
            "fi;;",
            "matches := idx_matches;;",
        ])
    lines.extend([
        "if Length(matches) > 1 then",
        '  AppendTo(out, "{\\"ok\\":false,\\"error\\":\\"AMBIGUOUS_SUBALGEBRA_IN_SLA_DB\\",\\"match_count\\":", Length(matches), "}");',
        "  CloseStream(out);; QuitGap(0);",
        "fi;;",
        "K := matches[1];;",
    ])
    return lines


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
    if (fam in {"B", "C"} and rk == 1) or (fam == "C" and rk == 2) or (fam == "D" and rk == 3):
        canon_hint = "A1" if rk == 1 else ("B2" if fam == "C" else "A3")
        raise ValueError(
            f"{embedding.mode} mode requires canonical SLA parent type {canon_hint!r} "
            f"instead of alias {parent_code!r} to preserve Bourbaki highest-weight ordering."
        )
    escaped_path = validate_and_escape_gap_path(out_json_path)
    validated_targets, unique_hws = _canonicalize_step_targets_and_hws(
        rk, parent_code, target_semisimple_factors, parent_hws_bourbaki
    )
    hw_literals = ", ".join("[" + ", ".join(str(x) for x in hw) + "]" for hw in unique_hws)

    lines = _emit_gap_sla_prelude(escaped_path)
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
            if fam == "A" and rk == 1 and set(omit_ints) == {1}:
                lines.extend(_emit_a1_to_u1_script_lines(hw_literals))
                return "\n".join(lines) + "\n"
            raise ValueError(
                f"Cannot omit all {rk} simple roots of {parent_code} in regular_levi mode "
                "(pure-Cartan breaking is supported for A1 -> U1 only)."
            )
        lines.extend(_emit_regular_levi_subalgebra_lines(fam, rk, parent_code, omit_ints))
    else:
        lines.extend(
            _emit_sla_database_subalgebra_lines(
                parent_code, embedding, validated_targets
            )
        )

    lines.extend(_GAP_PROJECTION_AND_ORIENTATION_LINES)
    lines.extend(emit_gap_json_matrices_and_branchings(parent_code, rk, hw_literals))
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
