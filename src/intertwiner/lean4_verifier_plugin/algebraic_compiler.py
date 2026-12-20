"""Lean 4 compiler for ALGEBRAIC_SPEC: Dynkin-label 5-channel anomaly checker & legacy scalar sums."""
from __future__ import annotations

import math
import re
from typing import Any

from .prelude import MAX_INT_BITS

_MAX_ANOMALY_TERMS = 128
_MAX_GAUGE_FACTORS = 16
_MAX_U1_FACTORS = 8
_MAX_CLASSICAL_RANK = 16
_SIMPLE_TOK_RE = re.compile(r"^([ABCD])\s*(\d+)$")
_U1_TOK_RE = re.compile(r"^U\s*\(?\s*1\s*\)?(?:[_A-Za-z0-9]*)?$")


def parse_strict_int(
    raw: Any,
    label: str,
    *,
    require_positive: bool = False,
    require_nonneg: bool = False,
) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{label} must be an integer, got {type(raw).__name__}.")
    if raw.bit_length() > MAX_INT_BITS:
        raise ValueError(f"{label} integer exceeds {MAX_INT_BITS}-bit cap.")
    if require_positive and raw <= 0:
        raise ValueError(f"{label} must be > 0, got {raw}.")
    if require_nonneg and raw < 0:
        raise ValueError(f"{label} must be >= 0, got {raw}.")
    return raw


def parse_strict_rat_dict(
    raw: Any, label: str, *, require_pos_denom: bool = False
) -> tuple[int, int]:
    if not isinstance(raw, dict) or "p" not in raw or "q" not in raw:
        raise ValueError(f"{label} must be a rational dict with 'p' and 'q'.")
    p_val = parse_strict_int(raw["p"], f"{label}.p")
    q_val = parse_strict_int(raw["q"], f"{label}.q", require_positive=require_pos_denom)
    return p_val, q_val


def _lean_int_lit(n: int) -> str:
    return f"({n} : Int)"


def parse_reductive_cartan_spec(spec_str: str) -> tuple[list[tuple[str, int]], int]:
    """
    Parse a classical reductive gauge-group Cartan string such as:
      - 'A2 + A1 + U1'  -> ([('A', 2), ('A', 1)], 1)
      - 'A3 + A1 + A1'  -> ([('A', 3), ('A', 1), ('A', 1)], 0)
      - 'A4 + U1'       -> ([('A', 4)], 1)
      - 'D5'            -> ([('D', 5)], 0)
    Validates classical families A, B, C, D and exact rank domains.
    """
    if not isinstance(spec_str, str) or not spec_str.strip():
        raise ValueError(f"Expected non-empty Cartan gauge group string, got {spec_str!r}.")
    tokens = [tok.strip() for tok in re.split(r"[+x×,]", spec_str) if tok.strip()]
    if not tokens:
        raise ValueError(f"Empty Cartan gauge group string: {spec_str!r}.")

    factors: list[tuple[str, int]] = []
    n_u1 = 0
    for tok in tokens:
        up = tok.upper()
        if _U1_TOK_RE.fullmatch(up):
            n_u1 += 1
            continue
        m = _SIMPLE_TOK_RE.fullmatch(up)
        if not m:
            raise ValueError(
                f"Unsupported or invalid Cartan factor {tok!r} in {spec_str!r}; "
                "Dynkin-label Lean 4 checker supports classical A_n, B_n, C_n, D_n and U1."
            )
        fam = m.group(1)
        rk = int(m.group(2))
        if fam in ("A", "B", "C") and rk < 1:
            raise ValueError(f"Invalid rank for {fam}{rk}: expected rank >= 1.")
        if fam == "D" and rk < 3:
            raise ValueError(f"Invalid simple Cartan type D{rk}: expected rank >= 3.")
        if rk > _MAX_CLASSICAL_RANK:
            raise ValueError(f"Cartan factor {fam}{rk} exceeds rank cap {_MAX_CLASSICAL_RANK}.")
        factors.append((fam, rk))

    if len(factors) > _MAX_GAUGE_FACTORS:
        raise ValueError(f"Too many simple gauge factors ({len(factors)} > {_MAX_GAUGE_FACTORS}).")
    if n_u1 > _MAX_U1_FACTORS:
        raise ValueError(f"Too many U(1) gauge factors ({n_u1} > {_MAX_U1_FACTORS}).")
    if not factors and n_u1 == 0:
        raise ValueError(f"No gauge factors parsed from {spec_str!r}.")
    return factors, n_u1


def has_dynkin_label_spectrum(payload: dict[str, Any]) -> bool:
    """Return True when ALGEBRAIC_SPEC carries explicit Dynkin-label multiplet terms."""
    raw_terms = payload.get("irrep_spectrum") or payload.get("chiral_anomaly_terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        return False
    return any(
        isinstance(t, dict) and ("factor_weights" in t or "dynkin_labels" in t)
        for t in raw_terms
    )


def _parse_term_weights(
    term: dict[str, Any],
    idx: int,
    factors: list[tuple[str, int]],
) -> list[list[int]]:
    raw_w = term.get("factor_weights", term.get("dynkin_labels"))
    if not isinstance(raw_w, list):
        raise ValueError(
            f"Dynkin-label ALGEBRAIC_SPEC term[{idx}] must define 'factor_weights' or 'dynkin_labels'."
        )
    if not factors:
        if len(raw_w) != 0:
            raise ValueError(
                f"Term[{idx}] provides non-empty Dynkin weights for a pure-U(1) gauge group."
            )
        return []

    # Nested list-of-lists: one Dynkin label list per simple factor
    if raw_w and all(isinstance(el, list) for el in raw_w):
        if len(raw_w) != len(factors):
            raise ValueError(
                f"Term[{idx}] has {len(raw_w)} factor weight tuples, expected {len(factors)} "
                f"for gauge factors {factors}."
            )
        out: list[list[int]] = []
        for f_idx, ((fam, rk), w_list) in enumerate(zip(factors, raw_w, strict=True)):
            if len(w_list) != rk:
                raise ValueError(
                    f"Term[{idx}] factor {f_idx} ({fam}{rk}) expects {rk} Dynkin labels, got {len(w_list)}."
                )
            out.append(
                [
                    parse_strict_int(x, f"term[{idx}].weights[{f_idx}][{k}]", require_nonneg=True)
                    for k, x in enumerate(w_list)
                ]
            )
        return out

    # Flat list of ints: split strictly by factor ranks
    total_rank = sum(rk for _, rk in factors)
    if len(raw_w) != total_rank:
        raise ValueError(
            f"Term[{idx}] flat dynkin_labels length {len(raw_w)} does not match total rank "
            f"{total_rank} of gauge factors {factors}."
        )
    flat = [parse_strict_int(x, f"term[{idx}].dynkin_labels[{k}]", require_nonneg=True) for k, x in enumerate(raw_w)]
    out_split: list[list[int]] = []
    pos = 0
    for _, rk in factors:
        out_split.append(flat[pos : pos + rk])
        pos += rk
    return out_split


def compile_dynkin_anomaly_blocks(
    payload: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """
    Compile an ALGEBRAIC_SPEC with Dynkin-label chiral spectrum into Lean 4 theorems
    that independently compute Weyl dimensions, Dynkin indices, Okubo cubic anomalies,
    Witten Z2 parity, and all 5 4D anomaly channels directly from Dynkin labels.
    """
    gauge_spec_str = payload.get("subgroup_cartan") or payload.get("cartan_type")
    if not isinstance(gauge_spec_str, str) or not gauge_spec_str.strip():
        raise ValueError(
            "Dynkin-label ALGEBRAIC_SPEC requires 'subgroup_cartan' or 'cartan_type'."
        )
    factors, n_u1 = parse_reductive_cartan_spec(gauge_spec_str)

    raw_terms = payload.get("irrep_spectrum") or payload.get("chiral_anomaly_terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ValueError("Dynkin-label ALGEBRAIC_SPEC requires a non-empty multiplet spectrum.")
    if len(raw_terms) > _MAX_ANOMALY_TERMS:
        raise ValueError(f"ALGEBRAIC_SPEC spectrum length {len(raw_terms)} exceeds cap {_MAX_ANOMALY_TERMS}.")

    lean_terms: list[str] = []
    for idx, term in enumerate(raw_terms):
        if not isinstance(term, dict):
            raise ValueError(f"ALGEBRAIC_SPEC spectrum[{idx}] must be a dict.")
        mult = parse_strict_int(term.get("multiplicity", 1), f"spectrum[{idx}].multiplicity", require_positive=True)
        weights = _parse_term_weights(term, idx, factors)
        raw_u1 = term.get("u1_charges", [])
        if not isinstance(raw_u1, list):
            raise ValueError(f"spectrum[{idx}].u1_charges must be a list.")
        if len(raw_u1) != n_u1:
            raise ValueError(
                f"spectrum[{idx}] has {len(raw_u1)} U(1) charges, expected {n_u1} for gauge group {gauge_spec_str!r}."
            )
        u1_pairs = [
            parse_strict_rat_dict(q_raw, f"spectrum[{idx}].u1_charges[{u_idx}]", require_pos_denom=True)
            for u_idx, q_raw in enumerate(raw_u1)
        ]
        w_lean = "[" + ", ".join("[" + ", ".join(str(x) for x in w) + "]" for w in weights) + "]"
        u1_lean = (
            "["
            + ", ".join(f"{{ p := {_lean_int_lit(p)}, q := {_lean_int_lit(q)} }}" for p, q in u1_pairs)
            + "]"
        )
        lean_terms.append(f"{{ mult := {mult}, weights := {w_lean}, u1 := {u1_lean} }}")

    fac_lean = (
        "["
        + ", ".join(f"{{ family := .{fam}, rank := {rk} }}" for fam, rk in factors)
        + "]"
    )
    spec_lean = "[\n  " + ",\n  ".join(lean_terms) + "\n]"

    blocks: list[str] = [
        f"def algebraic_gauge_factors : List PhysicsBlackboard.SimpleFactor := {fac_lean}",
        f"def algebraic_n_u1 : Nat := {n_u1}",
        f"def algebraic_chiral_spectrum : List PhysicsBlackboard.ChiralTerm := {spec_lean}",
    ]
    theorems: list[str] = []
    axioms: list[str] = []

    pb = "PhysicsBlackboard"
    gf, nu, cs = "algebraic_gauge_factors", "algebraic_n_u1", "algebraic_chiral_spectrum"
    checks = [
        (
            "algebraic_dynkin_spectrum_valid",
            (
                f"{cs} ≠ [] ∧ ({gf}.length > 0 ∨ {nu} > 0) ∧ "
                f"(∀ f ∈ {gf}, {pb}.validSimpleFactor f = true) ∧ "
                f"(∀ t ∈ {cs}, t.mult > 0 ∧ t.weights.length = {gf}.length ∧ t.u1.length = {nu} ∧ "
                f"(∀ q ∈ t.u1, q.Valid) ∧ (∀ a, a < {gf}.length → "
                f"let fac := {gf}.getD a {{ family := .A, rank := 0 }}; let w := t.weights.getD a []; "
                f"w.length = fac.rank ∧ ∃ d t2 cub, {pb}.irrepDim? fac w = some d ∧ d > 0 ∧ "
                f"{pb}.irrepDoubledDynkin? fac w = some t2 ∧ {pb}.irrepCubicAnomaly? fac w = some cub) ∧ "
                f"{pb}.termTotalDim {gf} t > 0)"
            ),
            f"{pb}.validSpectrum_sound {gf} {nu} {cs} (by decide)",
            "LEAN4_DYNKIN_SPECTRUM_VALID",
        ),
        (
            "algebraic_dynkin_cubic_nonabelian_zero",
            (
                f"{pb}.validFactorWeights {gf} {cs} = true ∧ "
                f"(∀ a, a < {gf}.length → {pb}.cubicNonAbelianSum {gf} {cs} a = 0)"
            ),
            f"{pb}.checkCubicNonAbelian_sound {gf} {cs} (by decide)",
            "LEAN4_DYNKIN_CUBIC_NONABELIAN_ZERO",
        ),
        (
            "algebraic_dynkin_mixed_gauge_u1_zero",
            (
                f"{pb}.validFactorWeights {gf} {cs} = true ∧ {pb}.validU1Charges {nu} {cs} = true ∧ "
                f"(∀ a u, a < {gf}.length → u < {nu} → "
                f"({pb}.mixedGaugeU1Sum {gf} {cs} a u).Equiv {pb}.ratZero ∧ "
                f"({pb}.mixedGaugeU1SumRaw {gf} {cs} a u).Equiv {pb}.ratZero)"
            ),
            f"{pb}.checkMixedGaugeU1_sound {gf} {nu} {cs} (by decide)",
            "LEAN4_DYNKIN_MIXED_GAUGE_U1_ZERO",
        ),
        (
            "algebraic_dynkin_cubic_u1_zero",
            (
                f"{pb}.validFactorWeights {gf} {cs} = true ∧ {pb}.validU1Charges {nu} {cs} = true ∧ "
                f"(∀ u v w, u < {nu} → v < {nu} → w < {nu} → "
                f"({pb}.cubicU1Sum {gf} {cs} u v w).Equiv {pb}.ratZero ∧ "
                f"({pb}.cubicU1SumRaw {gf} {cs} u v w).Equiv {pb}.ratZero)"
            ),
            f"{pb}.checkCubicU1_sound {gf} {nu} {cs} (by decide)",
            "LEAN4_DYNKIN_CUBIC_U1_ZERO",
        ),
        (
            "algebraic_dynkin_mixed_grav_u1_zero",
            (
                f"{pb}.validFactorWeights {gf} {cs} = true ∧ {pb}.validU1Charges {nu} {cs} = true ∧ "
                f"(∀ u, u < {nu} → ({pb}.mixedGravU1Sum {gf} {cs} u).Equiv {pb}.ratZero ∧ "
                f"({pb}.mixedGravU1SumRaw {gf} {cs} u).Equiv {pb}.ratZero)"
            ),
            f"{pb}.checkMixedGravU1_sound {gf} {nu} {cs} (by decide)",
            "LEAN4_DYNKIN_MIXED_GRAV_U1_ZERO",
        ),
        (
            "algebraic_dynkin_witten_z2_zero",
            (
                f"{pb}.validFactorWeights {gf} {cs} = true ∧ "
                f"(∀ a, a < {gf}.length → "
                f"{pb}.hasWittenZ2 ({gf}.getD a {{ family := .A, rank := 0 }}) = true → "
                f"∃ k : Int, {pb}.wittenZ2Sum {gf} {cs} a = 2 * k)"
            ),
            f"{pb}.checkWittenZ2_sound {gf} {cs} (by decide)",
            "LEAN4_DYNKIN_WITTEN_Z2_ZERO",
        ),
    ]
    for thm_name, prop_str, proof_str, ax_name in checks:
        blocks.append(f"theorem {thm_name} :\n    {prop_str} :=\n  {proof_str}")
        blocks.append(f"#print axioms {thm_name}")
        theorems.append(thm_name)
        axioms.append(ax_name)

    # Optional UV dimension conservation (either via explicit UV Dynkin labels or integer uv_dim)
    if payload.get("uv_dynkin_labels") is not None and payload.get("cartan_type") is not None:
        uv_factors, uv_u1 = parse_reductive_cartan_spec(str(payload["cartan_type"]))
        if len(uv_factors) != 1 or uv_u1 != 0:
            raise ValueError(
                f"uv_dynkin_labels requires a single simple parent cartan_type, got {payload['cartan_type']!r}."
            )
        uv_fam, uv_rk = uv_factors[0]
        raw_uv_lam = payload["uv_dynkin_labels"]
        if not isinstance(raw_uv_lam, list) or len(raw_uv_lam) != uv_rk:
            raise ValueError(f"uv_dynkin_labels must have length {uv_rk} for {uv_fam}{uv_rk}.")
        uv_lam = [parse_strict_int(x, f"uv_dynkin_labels[{i}]", require_nonneg=True) for i, x in enumerate(raw_uv_lam)]
        uv_lam_lean = "[" + ", ".join(str(x) for x in uv_lam) + "]"
        thm_dim = "algebraic_dynkin_dim_conservation"
        blocks.extend([
            f"def algebraic_uv_factor : PhysicsBlackboard.SimpleFactor := {{ family := .{uv_fam}, rank := {uv_rk} }}",
            f"def algebraic_uv_dim : Int := PhysicsBlackboard.irrepDim algebraic_uv_factor {uv_lam_lean}",
            (
                f"theorem {thm_dim} : "
                f"PhysicsBlackboard.irrepDim? algebraic_uv_factor {uv_lam_lean} = some algebraic_uv_dim ∧ "
                "PhysicsBlackboard.spectrumTotalDim algebraic_gauge_factors algebraic_chiral_spectrum = algebraic_uv_dim "
                "∧ algebraic_uv_dim > 0 := by decide"
            ),
            f"#print axioms {thm_dim}",
        ])
        theorems.append(thm_dim)
        axioms.append("LEAN4_DYNKIN_DIM_CONSERVATION")
    elif payload.get("uv_dim") is not None:
        uv_dim = parse_strict_int(payload["uv_dim"], "ALGEBRAIC_SPEC field 'uv_dim'", require_positive=True)
        thm_dim = "algebraic_dynkin_dim_conservation"
        blocks.extend([
            (
                f"theorem {thm_dim} : "
                f"PhysicsBlackboard.spectrumTotalDim algebraic_gauge_factors algebraic_chiral_spectrum = {_lean_int_lit(uv_dim)} "
                f"∧ {_lean_int_lit(uv_dim)} > 0 := by decide"
            ),
            f"#print axioms {thm_dim}",
        ])
        theorems.append(thm_dim)
        axioms.append("LEAN4_DYNKIN_DIM_CONSERVATION")

    return blocks, theorems, axioms


def compile_legacy_anomaly_sum_blocks(
    payload: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """
    Legacy pre-computed multiplet anomaly-cancellation sum checker (used when
    ALGEBRAIC_SPEC supplies scalar per-multiplet terms without Dynkin labels;
    requires a SYMBOLIC_PASS GAP/SLA parent under ``require_gap_provenance=True``).
    """
    blocks: list[str] = []
    theorems: list[str] = []
    axioms: list[str] = []

    decl_rats: dict[str, tuple[int, int]] = {}
    for field_name in ("anomaly_cubic_gauge", "anomaly_mixed_grav"):
        if field_name not in payload or payload[field_name] is None:
            raise ValueError(
                f"ALGEBRAIC_SPEC missing required anomaly field {field_name!r}; refusing fail-open verification."
            )
        decl_rats[field_name] = parse_strict_rat_dict(
            payload[field_name], f"ALGEBRAIC_SPEC field {field_name!r}"
        )

    if "witten_su2_parity" not in payload or payload["witten_su2_parity"] is None:
        raise ValueError(
            "ALGEBRAIC_SPEC missing required field 'witten_su2_parity'; refusing fail-open verification."
        )
    witten_raw = parse_strict_int(payload["witten_su2_parity"], "ALGEBRAIC_SPEC field 'witten_su2_parity'")

    raw_terms = payload.get("chiral_anomaly_terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ValueError(
            "ALGEBRAIC_SPEC lacks explicit 'chiral_anomaly_terms' for Lean 4 anomaly-sum "
            "formalization; refusing to award FORMALLY_PROVEN on self-declared scalar fields."
        )
    if len(raw_terms) > _MAX_ANOMALY_TERMS:
        raise ValueError(
            f"ALGEBRAIC_SPEC chiral_anomaly_terms length {len(raw_terms)} exceeds cap {_MAX_ANOMALY_TERMS}."
        )

    parsed_terms: list[tuple[int, int, tuple[int, int], tuple[int, int], int]] = []
    d_cubic = 1
    d_grav = 1
    for idx, term in enumerate(raw_terms):
        if not isinstance(term, dict):
            raise ValueError(f"ALGEBRAIC_SPEC chiral_anomaly_terms[{idx}] must be a dict.")
        mult = parse_strict_int(
            term.get("multiplicity"), f"chiral_anomaly_terms[{idx}].multiplicity", require_positive=True
        )
        dim = parse_strict_int(
            term.get("dim"), f"chiral_anomaly_terms[{idx}].dim", require_positive=True
        )
        cub_p, cub_q = parse_strict_rat_dict(
            term.get("cubic_gauge"), f"chiral_anomaly_terms[{idx}].cubic_gauge", require_pos_denom=True
        )
        grv_p, grv_q = parse_strict_rat_dict(
            term.get("mixed_grav"), f"chiral_anomaly_terms[{idx}].mixed_grav", require_pos_denom=True
        )
        wit_2t = parse_strict_int(
            term.get("witten_2t"), f"chiral_anomaly_terms[{idx}].witten_2t", require_nonneg=True
        )
        d_cubic = math.lcm(d_cubic, cub_q)
        d_grav = math.lcm(d_grav, grv_q)
        if d_cubic.bit_length() > MAX_INT_BITS or d_grav.bit_length() > MAX_INT_BITS:
            raise ValueError(f"ALGEBRAIC_SPEC anomaly sum denominator exceeds {MAX_INT_BITS}-bit cap.")
        parsed_terms.append((mult, dim, (cub_p, cub_q), (grv_p, grv_q), wit_2t))

    cubic_sum_expr = " + ".join(
        f"({_lean_int_lit(m)} * {_lean_int_lit(cp)} * {_lean_int_lit(d_cubic // cq)})"
        for m, _, (cp, cq), _, _ in parsed_terms
    )
    grav_sum_expr = " + ".join(
        f"({_lean_int_lit(m)} * {_lean_int_lit(gp)} * {_lean_int_lit(d_grav // gq)})"
        for m, _, _, (gp, gq), _ in parsed_terms
    )
    witten_sum_expr = " + ".join(
        f"({_lean_int_lit(m)} * {_lean_int_lit(w2t)})" for m, _, _, _, w2t in parsed_terms
    )

    p_cub, q_cub = decl_rats["anomaly_cubic_gauge"]
    p_grv, q_grv = decl_rats["anomaly_mixed_grav"]
    thm_cub = "algebraic_cubic_gauge_anomaly_zero"
    thm_grv = "algebraic_mixed_grav_anomaly_zero"
    thm_wit = "algebraic_witten_su2_parity_zero"

    blocks.extend([
        f"def algebraic_cubic_sum : Int := {cubic_sum_expr}",
        (
            f"theorem {thm_cub} : {_lean_int_lit(d_cubic)} > 0 ∧ {_lean_int_lit(q_cub)} > 0 ∧ "
            f"algebraic_cubic_sum = 0 ∧ "
            f"algebraic_cubic_sum * {_lean_int_lit(q_cub)} = {_lean_int_lit(p_cub)} * {_lean_int_lit(d_cubic)} "
            ":= by decide"
        ),
        f"#print axioms {thm_cub}",
        f"def algebraic_mixed_grav_sum : Int := {grav_sum_expr}",
        (
            f"theorem {thm_grv} : {_lean_int_lit(d_grav)} > 0 ∧ {_lean_int_lit(q_grv)} > 0 ∧ "
            f"algebraic_mixed_grav_sum = 0 ∧ "
            f"algebraic_mixed_grav_sum * {_lean_int_lit(q_grv)} = {_lean_int_lit(p_grv)} * {_lean_int_lit(d_grav)} "
            ":= by decide"
        ),
        f"#print axioms {thm_grv}",
        f"def algebraic_witten_sum : Int := {witten_sum_expr}",
        (
            f"theorem {thm_wit} : (algebraic_witten_sum % 2) = {_lean_int_lit(witten_raw)} ∧ "
            f"{_lean_int_lit(witten_raw)} = 0 := by decide"
        ),
        f"#print axioms {thm_wit}",
    ])
    theorems.extend([thm_cub, thm_grv, thm_wit])
    axioms.extend([
        "LEAN4_ALGEBRAIC_CUBIC_GAUGE_ANOMALY_SUM_ZERO",
        "LEAN4_ALGEBRAIC_MIXED_GRAV_ANOMALY_SUM_ZERO",
        "LEAN4_WITTEN_SU2_PARITY_SUM_ZERO",
    ])

    if payload.get("subgroup_cartan") is not None:
        if "uv_dim" not in payload or payload["uv_dim"] is None:
            raise ValueError(
                "ALGEBRAIC_SPEC with subgroup_cartan requires positive integer 'uv_dim' "
                "to formally verify branching dimension conservation in Lean 4."
            )
        uv_dim = parse_strict_int(payload["uv_dim"], "ALGEBRAIC_SPEC field 'uv_dim'", require_positive=True)
        dim_sum_expr = " + ".join(f"({_lean_int_lit(m)} * {_lean_int_lit(d)})" for m, d, _, _, _ in parsed_terms)
        thm_dim = "algebraic_branching_dim_conservation"
        blocks.extend([
            f"def algebraic_branching_dim_sum : Int := {dim_sum_expr}",
            f"theorem {thm_dim} : algebraic_branching_dim_sum = {_lean_int_lit(uv_dim)} ∧ {_lean_int_lit(uv_dim)} > 0 := by decide",
            f"#print axioms {thm_dim}",
        ])
        theorems.append(thm_dim)
        axioms.append("LEAN4_ALGEBRAIC_BRANCHING_DIM_CONSERVATION")

    return blocks, theorems, axioms


__all__ = [
    "compile_dynkin_anomaly_blocks",
    "compile_legacy_anomaly_sum_blocks",
    "has_dynkin_label_spectrum",
    "parse_reductive_cartan_spec",
    "parse_strict_int",
    "parse_strict_rat_dict",
]
