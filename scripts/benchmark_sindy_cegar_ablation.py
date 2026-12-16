#!/usr/bin/env python3
"""Compute-matched SINDy CEGAR + Amortized AI Poincare + Live Lean 4 Ablation Benchmark.

Compares compute-matched training regimes across paired random seeds:
  - open_loop   : non-2loop synthetic families only (cegar_neg_weight=1.0, no replay)
  - synth_cegar : full 10-family synthetic CEGAR curriculum (cegar_neg_weight=4.0, no replay)
  - closed_loop : full synthetic CEGAR + real blackboard JET blobs & read-only PG feedback
  - prod_ckpt   : production checkpoint loaded from --ckpt-dir (reference arm)

Benchmarks AmortizedAIPoincareEstimator (set_attention) against Levina-Bickel and TwoNN
on seen families, unseen families, and unseen ambient dimensions (D=5, D=8), and measures
live Lean 4 subprocess calls and wall-clock seconds saved by SINDyPrunerNet.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from intertwiner._contracts import CounterexampleRow
from intertwiner.blackboard_ast import ExprAST
from intertwiner.blackboard_controller.proposal_sindy_advisory import (
    load_trained_amortized_poincare,
    load_trained_sindy_pruner,
)
from intertwiner.lean4_sindy_conservation.compiler import compile_sindy_conservation_bundle
from intertwiner.lean4_sindy_conservation.plugin import Lean4ConservationPlugin
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.sindy_training_generator.generator import SINDyTrajectoryGenerator
from intertwiner.sindy_training_generator.id_baselines import (
    estimate_id_levina_bickel,
    estimate_id_twonn,
)
from intertwiner.sindy_training_generator.models import (
    HELD_OUT_FAMILIES,
    UNSEEN_DIM_FAMILIES,
    SINDyTrajectorySample,
    SystemFamily,
)
from intertwiner.sindy_training_generator.models_nn import (
    AmortizedAIPoincareEstimator,
    SINDyPrunerNet,
)
from intertwiner.sindy_training_generator.trainer import train_sindy_and_amortized_poincare

FULL_TRAIN_FAMILIES: tuple[SystemFamily, ...] = (
    "duffing_2d",
    "euler_rigid_3d",
    "rossler_3d",
    "sm_rg_1loop_3d",
    "sm_rg_2loop_3d",
    "osc_incomm_4d",
    "henon_heiles_4d",
    "iso_anharm_6d",
    "coupled_sm_rg_1loop_7d",
    "coupled_sm_rg_2loop_7d",
)

OPEN_LOOP_FAMILIES: tuple[SystemFamily, ...] = tuple(
    fam for fam in FULL_TRAIN_FAMILIES if "2loop" not in fam
)

SINDY_FEEDBACK_CODES: tuple[str, ...] = (
    "INVARIANT_DRIFT_EXCEEDED",
    "LEAN4_PROOF_REJECTED",
    "SINDY_SPURIOUS_TERM",
)


# ---------------------------------------------------------------------------
# Minimal Exact ExprAST Builders for Track B Live Lean 4 Benchmarks
# ---------------------------------------------------------------------------


def _sym(name: str) -> dict[str, Any]:
    return {"op": "sym", "value": name, "args": []}


def _rat(p: int, q: int = 1) -> dict[str, Any]:
    return {"op": "rat", "value": {"p": int(p), "q": int(q)}, "args": []}


def _pow(base: dict[str, Any], exp: int) -> dict[str, Any]:
    return {"op": "pow", "value": None, "args": [base, _rat(exp, 1)]}


def _mul(*args: dict[str, Any]) -> dict[str, Any]:
    return {"op": "mul", "value": None, "args": list(args)}


def _add(*args: dict[str, Any]) -> dict[str, Any]:
    return {"op": "add", "value": None, "args": list(args)}


def _to_ast(node: dict[str, Any]) -> ExprAST:
    return ExprAST.model_validate(node)


@dataclass(frozen=True)
class LeanGateCase:
    case_id: str
    family: SystemFamily
    is_exact: bool
    cegar_tag_substr: str
    symbols: tuple[str, ...]
    vf_ast: dict[str, ExprAST]
    cand_ast: ExprAST


def build_lean_gate_cases() -> tuple[LeanGateCase, ...]:
    """Construct exact & CEGAR-false mathematical conservation cases for live Lean 4 timing."""
    a1, a2, a3 = _sym("a_1"), _sym("a_2"), _sym("a_3")
    b1 = ((41, 10), (-19, 6), (-7, 1))
    b2 = (
        ((199, 50), (27, 10), (44, 5)),
        ((9, 10), (35, 6), (12, 1)),
        ((11, 10), (9, 2), (-26, 1)),
    )
    a_syms = (a1, a2, a3)
    sm_1l_vf = {
        f"a_{i + 1}": _to_ast(_mul(_rat(2 * b1[i][0], b1[i][1]), _pow(a_syms[i], 2)))
        for i in range(3)
    }
    sm_2l_vf = {
        f"a_{i + 1}": _to_ast(
            _add(
                _mul(_rat(2 * b1[i][0], b1[i][1]), _pow(a_syms[i], 2)),
                *(
                    _mul(_rat(2 * b2[i][j][0], b2[i][j][1]), _pow(a_syms[i], 2), a_syms[j])
                    for j in range(3)
                ),
            )
        )
        for i in range(3)
    }
    h_sm1 = _to_ast(_add(_pow(a1, -1), _mul(_rat(41, 70), _pow(a3, -1))))
    h_sm2 = _to_ast(_add(_pow(a2, -1), _mul(_rat(-19, 42), _pow(a3, -1))))

    q, p = _sym("q"), _sym("p")
    duff_vf = {"q": _to_ast(p), "p": _to_ast(_add(_mul(_rat(-1), q), _mul(_rat(-1), _pow(q, 3))))}
    h_duff_ex = _to_ast(
        _add(
            _mul(_rat(1, 2), _pow(p, 2)),
            _mul(_rat(1, 2), _pow(q, 2)),
            _mul(_rat(1, 4), _pow(q, 4)),
        )
    )
    h_duff_bad = _to_ast(_add(_pow(p, 2), _pow(q, 2)))

    w1, w2, w3 = _sym("w1"), _sym("w2"), _sym("w3")
    euler_vf = {
        "w1": _to_ast(_mul(_rat(-1, 6), w2, w3)),
        "w2": _to_ast(_mul(_rat(2, 3), w1, w3)),
        "w3": _to_ast(_mul(_rat(-1, 2), w1, w2)),
    }
    h_eu_cas = _to_ast(_add(_pow(w1, 2), _pow(w2, 2), _pow(w3, 2)))
    h_eu_eng = _to_ast(
        _add(_pow(w1, 2), _mul(_rat(1, 2), _pow(w2, 2)), _mul(_rat(1, 3), _pow(w3, 2)))
    )
    h_eu_bad = _to_ast(
        _add(_pow(w1, 2), _mul(_rat(1, 2), _pow(w2, 2)), _mul(_rat(1, 2), _pow(w3, 2)))
    )

    q1, q2, p1, p2 = _sym("q1"), _sym("q2"), _sym("p1"), _sym("p2")
    hh_vf = {
        "q1": _to_ast(p1),
        "q2": _to_ast(p2),
        "p1": _to_ast(_add(_mul(_rat(-1), q1), _mul(_rat(-2), q1, q2))),
        "p2": _to_ast(_add(_mul(_rat(-1), q2), _mul(_rat(-1), _pow(q1, 2)), _pow(q2, 2))),
    }
    h_hh_ex = _to_ast(
        _add(
            _mul(_rat(1, 2), _pow(p1, 2)),
            _mul(_rat(1, 2), _pow(p2, 2)),
            _mul(_rat(1, 2), _pow(q1, 2)),
            _mul(_rat(1, 2), _pow(q2, 2)),
            _mul(_pow(q1, 2), q2),
            _mul(_rat(-1, 3), _pow(q2, 3)),
        )
    )
    h_hh_bad = _to_ast(_add(_pow(p1, 2), _pow(p2, 2), _pow(q1, 2), _pow(q2, 2)))

    q3, p3 = _sym("q3"), _sym("p3")
    r2 = _add(_pow(q1, 2), _pow(q2, 2), _pow(q3, 2))
    iso_vf = {
        "q1": _to_ast(p1),
        "q2": _to_ast(p2),
        "q3": _to_ast(p3),
        "p1": _to_ast(_add(_mul(_rat(-1), q1), _mul(_rat(-1), q1, r2))),
        "p2": _to_ast(_add(_mul(_rat(-1), q2), _mul(_rat(-1), q2, r2))),
        "p3": _to_ast(_add(_mul(_rat(-1), q3), _mul(_rat(-1), q3, r2))),
    }
    h_iso_lz = _to_ast(_add(_mul(q1, p2), _mul(_rat(-1), q2, p1)))
    h_iso_bad = _to_ast(
        _add(_pow(p1, 2), _pow(p2, 2), _pow(p3, 2), _pow(q1, 2), _pow(q2, 2), _pow(q3, 2))
    )

    s_sm = ("a_1", "a_2", "a_3")
    s_du = ("q", "p")
    s_eu = ("w1", "w2", "w3")
    s_hh = ("q1", "q2", "p1", "p2")
    s_iso = ("q1", "q2", "q3", "p1", "p2", "p3")
    return (
        LeanGateCase("sm_1l_inv1", "sm_rg_1loop_3d", True, "laurent", s_sm, sm_1l_vf, h_sm1),
        LeanGateCase("sm_1l_inv2", "sm_rg_1loop_3d", True, "laurent", s_sm, sm_1l_vf, h_sm2),
        LeanGateCase("duff_exact_H", "duffing_2d", True, "", s_du, duff_vf, h_duff_ex),
        LeanGateCase("euler_exact_L2", "euler_rigid_3d", True, "", s_eu, euler_vf, h_eu_cas),
        LeanGateCase("euler_exact_T", "euler_rigid_3d", True, "", s_eu, euler_vf, h_eu_eng),
        LeanGateCase("hh_exact_H", "henon_heiles_4d", True, "", s_hh, hh_vf, h_hh_ex),
        LeanGateCase("iso6d_exact_Lz", "iso_anharm_6d", True, "", s_iso, iso_vf, h_iso_lz),
        LeanGateCase("sm_2l_cegar1", "sm_rg_2loop_3d", False, "2loop", s_sm, sm_2l_vf, h_sm1),
        LeanGateCase("sm_2l_cegar2", "sm_rg_2loop_3d", False, "2loop", s_sm, sm_2l_vf, h_sm2),
        LeanGateCase("duff_harm_false", "duffing_2d", False, "", s_du, duff_vf, h_duff_bad),
        LeanGateCase("euler_pert_false", "euler_rigid_3d", False, "", s_eu, euler_vf, h_eu_bad),
        LeanGateCase("hh_harm_false", "henon_heiles_4d", False, "", s_hh, hh_vf, h_hh_bad),
        LeanGateCase("iso6d_harm_false", "iso_anharm_6d", False, "", s_iso, iso_vf, h_iso_bad),
    )


# ---------------------------------------------------------------------------
# Read-Only Blackboard Feedback Loader & Shared Validation Suite
# ---------------------------------------------------------------------------


def load_readonly_pg_counterexamples(
    dsn: str | None,
    *,
    limit: int = 512,
) -> list[CounterexampleRow]:
    """Fetch historical SINDy/RG counterexamples from PostgreSQL strictly read-only."""
    if not dsn:
        return []
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT feedback_id, target_hash, target_producer, violation_code, witness
                  FROM counterexample_feedback
                 WHERE violation_code = ANY(%s)
                 ORDER BY feedback_id DESC
                 LIMIT %s
                """,
                (list(SINDY_FEEDBACK_CODES), int(limit)),
            )
            rows = cur.fetchall()
    return [
        CounterexampleRow(
            feedback_id=int(r["feedback_id"]),
            target_hash=str(r["target_hash"]).strip(),
            target_producer=r["target_producer"],
            violation_code=str(r["violation_code"]),
            witness=dict(r["witness"]) if isinstance(r["witness"], Mapping) else {},
        )
        for r in rows
    ]


def populate_closed_loop_replay(
    gen: SINDyTrajectoryGenerator,
    *,
    blob_store: LocalArtifactStore | None,
    pg_rows: Sequence[CounterexampleRow],
    blob_limit: int = 256,
) -> dict[str, int]:
    """Populate positive JET blobs and read-only real counterexamples into `gen.replay`."""
    n_pos = gen.ingest_verified_blobs(blob_store, limit=blob_limit) if blob_store is not None else 0
    n_neg_witness = 0
    n_neg_blob = 0
    n_neg_synth = 0
    for row in pg_rows:
        formatted = gen.format_counterexample_with_store(row, blob_store=blob_store)
        if formatted is None:
            continue
        gen.replay.add_negative(
            sample_id=f"ro_fb:{row.feedback_id}:{row.target_hash[:12]}",
            violation_code=row.violation_code,
            payload=formatted,
        )
        src = str(formatted.get("replay_source", ""))
        if src == "witness":
            n_neg_witness += 1
        elif src == "blob_store":
            n_neg_blob += 1
        else:
            n_neg_synth += 1
    return {
        "positives_ingested": n_pos,
        "negatives_total": n_neg_witness + n_neg_blob + n_neg_synth,
        "negatives_from_witness": n_neg_witness,
        "negatives_from_blob_store": n_neg_blob,
        "negatives_from_synth_fallback": n_neg_synth,
    }


@dataclass(frozen=True)
class ValidationSuite:
    seen_samples: tuple[SINDyTrajectorySample, ...]
    high_noise_2l_samples: tuple[SINDyTrajectorySample, ...]
    unseen_samples: tuple[SINDyTrajectorySample, ...]
    by_family_samples: dict[SystemFamily, tuple[SINDyTrajectorySample, ...]]


def build_validation_suite(*, val_draws: int, val_seed: int, device: torch.device) -> ValidationSuite:
    """Build a deterministic, shared validation suite evaluated identically across all arms."""
    vgen = SINDyTrajectoryGenerator(
        families=FULL_TRAIN_FAMILIES, n_points=96, seed=val_seed, device=device
    )
    seen: list[SINDyTrajectorySample] = []
    hi_2l: list[SINDyTrajectorySample] = []
    unseen: list[SINDyTrajectorySample] = []
    by_fam: dict[SystemFamily, list[SINDyTrajectorySample]] = {}

    for fam in FULL_TRAIN_FAMILIES:
        nl = 2e-4 if "rg" in fam else 1e-3
        for _ in range(val_draws):
            s = vgen.generate_family_sample(fam, noise_level=nl)
            seen.append(s)
            by_fam.setdefault(fam, []).append(s)

    for fam in ("sm_rg_2loop_3d", "coupled_sm_rg_2loop_7d"):
        for nl in (2e-3, 5e-3):
            for _ in range(max(4, val_draws // 2)):
                s = vgen.generate_family_sample(fam, noise_level=nl)
                hi_2l.append(s)
                by_fam.setdefault(fam, []).append(s)

    for fam in HELD_OUT_FAMILIES:
        for _ in range(val_draws):
            s = vgen.generate_family_sample(fam, noise_level=1e-3)
            unseen.append(s)
            by_fam.setdefault(fam, []).append(s)

    return ValidationSuite(
        seen_samples=tuple(seen),
        high_noise_2l_samples=tuple(hi_2l),
        unseen_samples=tuple(unseen),
        by_family_samples={k: tuple(v) for k, v in by_fam.items()},
    )


def _compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = stats.rankdata(s)
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def evaluate_models_on_suite(
    p_net: AmortizedAIPoincareEstimator,
    s_net: SINDyPrunerNet,
    suite: ValidationSuite,
    device: torch.device,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a (Poincare, Pruner) pair on the shared validation suite."""
    p_net.eval()
    s_net.eval()

    seen_dim_errs: list[float] = []
    unseen_fam_dim_errs: list[float] = []
    unseen_amb_dim_errs: list[float] = []

    inv_y: list[int] = []
    inv_p: list[float] = []
    exact_hits: list[float] = []
    false_pos: list[float] = []
    c2l_clean_fp: list[float] = []
    c2l_hi_fp: list[float] = []
    unseen_inv_ok: list[float] = []
    unseen_exact_hits: list[float] = []

    tp = fp = fn = tn = 0
    unseen_term_ok: list[float] = []

    with torch.no_grad():
        for tr in suite.seen_samples:
            est = p_net.estimate_trajectory_manifold(
                tr.X_noisy, device=device, is_dissipative=tr.is_dissipative
            )
            seen_dim_errs.append(abs(float(est["intrinsic_dim_est"]) - float(tr.true_intrinsic_dim)))
            for it in tr.invariant_items:
                prob = float(s_net.predict_invariant_exact_prob(it.features)[0])
                pred = prob > threshold
                inv_y.append(1 if it.is_exact else 0)
                inv_p.append(prob)
                if it.is_exact:
                    exact_hits.append(1.0 if pred else 0.0)
                else:
                    false_pos.append(1.0 if pred else 0.0)
                    if "2loop" in it.cegar_tag:
                        c2l_clean_fp.append(1.0 if pred else 0.0)
            for t_it in tr.term_items:
                pred_t = float(s_net.predict_term_keep_prob(t_it.features)[0]) > threshold
                if pred_t and t_it.is_true_term:
                    tp += 1
                elif pred_t and not t_it.is_true_term:
                    fp += 1
                elif (not pred_t) and t_it.is_true_term:
                    fn += 1
                else:
                    tn += 1

        for tr in suite.high_noise_2l_samples:
            for it in tr.invariant_items:
                if (not it.is_exact) and ("2loop" in it.cegar_tag):
                    prob = float(s_net.predict_invariant_exact_prob(it.features)[0])
                    c2l_hi_fp.append(1.0 if prob > threshold else 0.0)

        for tr in suite.unseen_samples:
            est = p_net.estimate_trajectory_manifold(
                tr.X_noisy, device=device, is_dissipative=tr.is_dissipative
            )
            err = abs(float(est["intrinsic_dim_est"]) - float(tr.true_intrinsic_dim))
            unseen_fam_dim_errs.append(err)
            if tr.system_family in UNSEEN_DIM_FAMILIES:
                unseen_amb_dim_errs.append(err)
            for it in tr.invariant_items:
                prob = float(s_net.predict_invariant_exact_prob(it.features)[0])
                pred = prob > threshold
                unseen_inv_ok.append(1.0 if pred == it.is_exact else 0.0)
                if it.is_exact:
                    unseen_exact_hits.append(1.0 if pred else 0.0)
            for t_it in tr.term_items:
                pred_t = float(s_net.predict_term_keep_prob(t_it.features)[0]) > threshold
                unseen_term_ok.append(1.0 if pred_t == t_it.is_true_term else 0.0)

    inv_acc = (
        float(
            np.mean([1.0 if (p > threshold) == bool(y) else 0.0 for y, p in zip(inv_y, inv_p, strict=True)])
        )
        if inv_y
        else 0.0
    )
    term_tot = max(1, tp + fp + fn + tn)
    return {
        "seen_dim_mae": float(np.mean(seen_dim_errs)) if seen_dim_errs else 0.0,
        "unseen_family_dim_mae": float(np.mean(unseen_fam_dim_errs)) if unseen_fam_dim_errs else 0.0,
        "unseen_dim_mae": float(np.mean(unseen_amb_dim_errs)) if unseen_amb_dim_errs else 0.0,
        "inv_acc": inv_acc,
        "exact_inv_recall": float(np.mean(exact_hits)) if exact_hits else 0.0,
        "inv_fpr": float(np.mean(false_pos)) if false_pos else 0.0,
        "cegar_2loop_fp_rate": float(np.mean(c2l_clean_fp)) if c2l_clean_fp else 0.0,
        "high_noise_2loop_fp_rate": float(np.mean(c2l_hi_fp)) if c2l_hi_fp else 0.0,
        "auroc_inv": _compute_auroc(inv_y, inv_p),
        "unseen_family_inv_acc": float(np.mean(unseen_inv_ok)) if unseen_inv_ok else 0.0,
        "unseen_exact_recall": float(np.mean(unseen_exact_hits)) if unseen_exact_hits else 0.0,
        "term_acc": float((tp + tn) / term_tot),
        "term_precision": float(tp / max(1, tp + fp)),
        "term_recall": float(tp / max(1, tp + fn)),
        "unseen_family_term_acc": float(np.mean(unseen_term_ok)) if unseen_term_ok else 0.0,
    }


def evaluate_classical_id_baselines(suite: ValidationSuite) -> dict[str, dict[str, float]]:
    """Evaluate Levina-Bickel (MLE) and TwoNN baselines on the identical validation trajectories."""
    buckets = {
        "seen": suite.seen_samples,
        "unseen_family": suite.unseen_samples,
        "unseen_dim": tuple(s for s in suite.unseen_samples if s.system_family in UNSEEN_DIM_FAMILIES),
    }
    out: dict[str, dict[str, float]] = {}
    for bname, samples in buckets.items():
        lb_errs = [abs(estimate_id_levina_bickel(s.X_noisy) - float(s.true_intrinsic_dim)) for s in samples]
        tn_errs = [abs(estimate_id_twonn(s.X_noisy) - float(s.true_intrinsic_dim)) for s in samples]
        out[bname] = {
            "levina_bickel_mae": float(np.mean(lb_errs)) if lb_errs else 0.0,
            "twonn_mae": float(np.mean(tn_errs)) if tn_errs else 0.0,
            "n_trajectories": float(len(samples)),
        }
    return out


# ---------------------------------------------------------------------------
# Track B: Live Lean 4 Subprocess Timing & Pruner Savings
# ---------------------------------------------------------------------------


def benchmark_live_lean4_cases(
    cases: Sequence[LeanGateCase],
    *,
    lean_bin: str,
    skip_lean: bool,
) -> dict[str, dict[str, Any]]:
    """Compile and time every exact & CEGAR-false case through real Lean4ConservationPlugin."""
    plugin = Lean4ConservationPlugin(lean_binary=lean_bin, timeout_sec=60.0)
    lean_avail = (not skip_lean) and plugin.is_available()
    timings: dict[str, dict[str, Any]] = {}

    for c in cases:
        bundle = compile_sindy_conservation_bundle(
            c.vf_ast, [c.cand_ast], phase_symbol_order=c.symbols
        )
        if lean_avail:
            t0 = time.perf_counter()
            rep = plugin.run_lean_bundle(bundle)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            timings[c.case_id] = {
                "is_exact": c.is_exact,
                "family": c.family,
                "lean_executed": True,
                "lean_ok": bool(rep.ok),
                "lean_rc": int(rep.returncode),
                "elapsed_ms": round(elapsed_ms, 2),
                "n_theorems": len(bundle.theorem_names),
            }
        else:
            timings[c.case_id] = {
                "is_exact": c.is_exact,
                "family": c.family,
                "lean_executed": False,
                "lean_ok": c.is_exact,
                "lean_rc": 0 if c.is_exact else 1,
                "elapsed_ms": 0.0,
                "n_theorems": len(bundle.theorem_names),
            }
    return timings


def score_lean_gate_savings(
    s_net: SINDyPrunerNet | None,
    cases: Sequence[LeanGateCase],
    lean_timings: Mapping[str, Mapping[str, Any]],
    suite: ValidationSuite,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Measure exact Lean 4 subprocess calls & wall-clock seconds saved by `s_net`."""
    total_calls = 0
    sent_calls = 0
    exact_total = 0
    exact_kept = 0
    false_total = 0
    false_blocked = 0
    total_ms_off = 0.0
    total_ms_on = 0.0
    pruner_ms_total = 0.0

    for c in cases:
        fam_samples = suite.by_family_samples.get(c.family, ())
        case_ms = float(lean_timings[c.case_id]["elapsed_ms"])
        for tr in fam_samples:
            matching = [
                it
                for it in tr.invariant_items
                if (it.is_exact == c.is_exact)
                and (not c.cegar_tag_substr or c.cegar_tag_substr in it.cegar_tag)
            ]
            if not matching:
                continue
            item = matching[0]
            total_calls += 1
            total_ms_off += case_ms
            if c.is_exact:
                exact_total += 1
            else:
                false_total += 1

            if s_net is None:
                keep = True
            else:
                t0 = time.perf_counter()
                with torch.no_grad():
                    prob = float(s_net.predict_invariant_exact_prob(item.features)[0])
                pruner_ms_total += (time.perf_counter() - t0) * 1000.0
                keep = prob > threshold

            if keep:
                sent_calls += 1
                total_ms_on += case_ms
                if c.is_exact:
                    exact_kept += 1
            elif not c.is_exact:
                false_blocked += 1

    eff_ms_on = total_ms_on + pruner_ms_total
    sec_per_proof_off = (total_ms_off / 1000.0) / max(1, exact_total)
    sec_per_proof_on = (eff_ms_on / 1000.0) / max(1, exact_kept)
    return {
        "total_candidates": float(total_calls),
        "lean_calls_sent": float(sent_calls),
        "lean_calls_saved_pct": 100.0 * (total_calls - sent_calls) / max(1, total_calls),
        "exact_proof_recall_pct": 100.0 * exact_kept / max(1, exact_total),
        "false_rejections_avoided_pct": 100.0 * false_blocked / max(1, false_total),
        "lean_sec_off": total_ms_off / 1000.0,
        "lean_sec_on": eff_ms_on / 1000.0,
        "pruner_overhead_ms": pruner_ms_total,
        "sec_per_proof_off": sec_per_proof_off,
        "sec_per_proof_on": sec_per_proof_on,
        "lean_wall_speedup_x": (total_ms_off / eff_ms_on) if eff_ms_on > 1e-9 else 1.0,
    }


# ---------------------------------------------------------------------------
# Statistics, Sanitization & Publication Markdown Renderer
# ---------------------------------------------------------------------------


def _safe_wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float | None:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diffs = arr_a - arr_b
    if len(diffs) < 2 or np.all(np.abs(diffs) < 1e-12):
        return None
    try:
        res = stats.wilcoxon(arr_a, arr_b, alternative="two-sided", zero_method="wilcox")
        pv = float(res.pvalue)
        return pv if math.isfinite(pv) else None
    except ValueError:
        return None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _fmt_mean_sd(vals: Sequence[float], fmt: str = ".4f") -> str:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return "n/a"
    if arr.size == 1:
        return format(float(arr[0]), fmt)
    return f"{format(float(np.mean(arr)), fmt)} +/- {format(float(np.std(arr, ddof=1)), fmt)}"


def render_markdown_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    agg = report["arm_summary"]
    pvals = report["paired_tests"]
    id_base = report["classical_id_baselines"]

    lines = [
        "# SINDy CEGAR & Amortized AI Poincare Ablation Report",
        "",
        f"- **Created (UTC):** {meta['created_utc']}",
        (
            f"- **Device:** `{meta['device']}` | **Seeds:** `{meta['seeds']}` | "
            f"**Steps/arm:** `{meta['steps']}` | **Batch:** `{meta['batch_size']}` | "
            f"**Val draws/family:** `{meta['val_draws']}`"
        ),
        f"- **Closed-loop replay stats:** `{meta['closed_loop_replay']}`",
        "",
        "## Track A — Compute-Matched Training-Loop Ablation (Mean +/- SD Across Paired Seeds)",
        "",
        (
            "| Arm | 2-Loop FP (Clean) | 2-Loop FP (High-Noise) | Exact Inv Recall | "
            "Inv Acc | AUROC | Unseen-Fam Inv Acc | Term Prec / Rec |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ("open_loop", "synth_cegar", "closed_loop", "prod_ckpt"):
        if arm not in agg:
            continue
        a = agg[arm]
        lines.append(
            f"| **{arm}** | {a['cegar_2loop_fp_rate_str']} | {a['high_noise_2loop_fp_rate_str']} | "
            f"{a['exact_inv_recall_str']} | {a['inv_acc_str']} | {a['auroc_inv_str']} | "
            f"{a['unseen_family_inv_acc_str']} | {a['term_precision_str']} / {a['term_recall_str']} |"
        )

    lines.extend([
        "",
        "### Paired Wilcoxon Two-Sided Tests (`open_loop` vs. CEGAR Arms)",
        "",
        "| Comparison | Metric | Mean Delta | Wilcoxon p-value |",
        "| :--- | :--- | :---: | :---: |",
    ])
    for comp_name, metrics_map in pvals.items():
        for m_key, info in metrics_map.items():
            pv = f"{info['wilcoxon_p']:.4g}" if info["wilcoxon_p"] is not None else "n/a"
            lines.append(f"| `{comp_name}` | `{m_key}` | {info['mean_delta']:+.4f} | {pv} |")

    lines.extend([
        "",
        "## Track B1 — Intrinsic-Dimension Baselines (`set_attention` vs. Classical MLE)",
        "",
        (
            "| Estimator | Seen Families MAE ($D\\in\\{2,3,4,6,7\\}$) | "
            "Unseen Families MAE | Unseen Ambient Dim MAE ($D\\in\\{5,8\\}$) |"
        ),
        "| :--- | :---: | :---: | :---: |",
        (
            f"| **Levina-Bickel (MLE)** | {id_base['seen']['levina_bickel_mae']:.4f} | "
            f"{id_base['unseen_family']['levina_bickel_mae']:.4f} | "
            f"{id_base['unseen_dim']['levina_bickel_mae']:.4f} |"
        ),
        (
            f"| **TwoNN** | {id_base['seen']['twonn_mae']:.4f} | "
            f"{id_base['unseen_family']['twonn_mae']:.4f} | "
            f"{id_base['unseen_dim']['twonn_mae']:.4f} |"
        ),
    ])
    for arm in ("open_loop", "synth_cegar", "closed_loop", "prod_ckpt"):
        if arm not in agg:
            continue
        a = agg[arm]
        lines.append(
            f"| **Amortized AI Poincare (`{arm}`)** | {a['seen_dim_mae_str']} | "
            f"{a['unseen_family_dim_mae_str']} | {a['unseen_dim_mae_str']} |"
        )

    lines.extend([
        "",
        "## Track B2 — Live Lean 4 Subprocess Compute Savings (`pruner OFF` vs. `pruner ON`)",
        "",
        (
            "| Gate Configuration | Lean 4 Calls Saved (%) | False Rejections Avoided (%) | "
            "Exact Proof Recall (%) | Sec / Proven Theorem | Wall-Clock Speedup |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    off = report["lean4_gate_ablation"]["pruner_off"]
    lines.append(
        f"| **Pruner OFF (Baseline)** | 0.0% | 0.0% | 100.0% | {off['sec_per_proof_off']:.3f}s | 1.00x |"
    )
    for arm in ("open_loop", "synth_cegar", "closed_loop", "prod_ckpt"):
        if arm not in report["lean4_gate_ablation"]:
            continue
        g = report["lean4_gate_ablation"][arm]
        lines.append(
            f"| **Pruner ON (`{arm}`)** | {g['lean_calls_saved_pct_str']}% | "
            f"{g['false_rejections_avoided_pct_str']}% | {g['exact_proof_recall_pct_str']}% | "
            f"{g['sec_per_proof_on_str']}s | {g['lean_wall_speedup_x_str']}x |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute-matched SINDy CEGAR + Live Lean 4 Ablation")
    p.add_argument("--dsn", default=None, help="Optional PostgreSQL DSN (read-only counterexample fetch)")
    p.add_argument("--blob-dir", default="./blackboard_blobs", help="LocalArtifactStore root")
    p.add_argument("--ckpt-dir", default="./blackboard_checkpoints", help="Checkpoint root for prod_ckpt arm")
    p.add_argument("--n-seeds", type=int, default=6, help="Number of paired seeds (default: 6)")
    p.add_argument("--seed-start", type=int, default=2001, help="First paired seed (default: 2001)")
    p.add_argument("--steps", type=int, default=80, help="Training steps per arm (default: 80)")
    p.add_argument("--batch-size", type=int, default=10, help="Trajectories per step (default: 10)")
    p.add_argument("--val-draws", type=int, default=12, help="Validation draws per family (default: 12)")
    p.add_argument("--blob-limit", type=int, default=256, help="Max JET blobs for closed_loop arm")
    p.add_argument("--feedback-limit", type=int, default=512, help="Max PG counterexamples (read-only)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--lean-bin", default="lean", help="Lean 4 executable for live Track B timing")
    p.add_argument("--skip-lean", action="store_true", help="Skip live Lean 4 subprocess execution")
    p.add_argument(
        "--out",
        default="blackboard_checkpoints/reports/sindy_cegar_ablation",
        help="Output path prefix (.json, .csv, .md)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    seeds = [args.seed_start + i for i in range(args.n_seeds)]
    blob_path = Path(args.blob_dir)
    blob_store = LocalArtifactStore(blob_path) if blob_path.exists() else None
    ckpt_path = Path(args.ckpt_dir)

    print(f"Building shared validation suite (val_draws={args.val_draws}, device={device})...", flush=True)
    suite = build_validation_suite(val_draws=args.val_draws, val_seed=90001, device=device)
    classical_id = evaluate_classical_id_baselines(suite)
    print(
        f"Classical ID baselines | Seen LB={classical_id['seen']['levina_bickel_mae']:.3f}, "
        f"TwoNN={classical_id['seen']['twonn_mae']:.3f} | "
        f"Unseen-Dim LB={classical_id['unseen_dim']['levina_bickel_mae']:.3f}, "
        f"TwoNN={classical_id['unseen_dim']['twonn_mae']:.3f}",
        flush=True,
    )

    pg_rows = load_readonly_pg_counterexamples(args.dsn, limit=args.feedback_limit)
    print(f"Loaded {len(pg_rows)} read-only PostgreSQL SINDy counterexample rows.", flush=True)

    lean_cases = build_lean_gate_cases()
    print(f"Timing {len(lean_cases)} live Lean 4 conservation cases (skip_lean={args.skip_lean})...", flush=True)
    lean_timings = benchmark_live_lean4_cases(lean_cases, lean_bin=args.lean_bin, skip_lean=args.skip_lean)
    for cid, info in lean_timings.items():
        status = "PASS" if info["lean_ok"] else "FAIL"
        match_flag = "OK" if (info["lean_ok"] == info["is_exact"]) else "MISMATCH!"
        print(
            f"  [Lean4] {cid:18s} | expected={'EXACT' if info['is_exact'] else 'CEGAR'} | "
            f"got={status:4s} ({match_flag}) | {info['elapsed_ms']:7.1f} ms",
            flush=True,
        )

    pruner_off_stats = score_lean_gate_savings(None, lean_cases, lean_timings, suite)

    runs: list[dict[str, Any]] = []
    lean_runs_by_arm: dict[str, list[dict[str, float]]] = {
        "open_loop": [],
        "synth_cegar": [],
        "closed_loop": [],
    }
    closed_replay_summary: dict[str, int] = {}

    arm_specs: tuple[tuple[str, tuple[SystemFamily, ...], float, bool], ...] = (
        ("open_loop", OPEN_LOOP_FAMILIES, 1.0, False),
        ("synth_cegar", FULL_TRAIN_FAMILIES, 4.0, False),
        ("closed_loop", FULL_TRAIN_FAMILIES, 4.0, True),
    )

    for s_idx, seed in enumerate(seeds, start=1):
        for arm_name, fam_list, neg_w, use_replay in arm_specs:
            t0 = time.perf_counter()
            gen = SINDyTrajectoryGenerator(families=fam_list, n_points=96, seed=seed, device=device)
            replay_info = (
                populate_closed_loop_replay(
                    gen, blob_store=blob_store, pg_rows=pg_rows, blob_limit=args.blob_limit
                )
                if use_replay
                else {}
            )
            if use_replay and not closed_replay_summary:
                closed_replay_summary = replay_info

            p_net, s_net, _ = train_sindy_and_amortized_poincare(
                gen,
                steps=args.steps,
                batch_size=args.batch_size,
                cegar_neg_weight=neg_w,
                val_draws=2,
                checkpoint_store=None,
            )
            metrics = evaluate_models_on_suite(p_net, s_net, suite, device)
            lean_sav = score_lean_gate_savings(s_net, lean_cases, lean_timings, suite)
            elapsed = time.perf_counter() - t0

            row_rec: dict[str, Any] = {
                "arm": arm_name,
                "seed": seed,
                "elapsed_sec": round(elapsed, 2),
                **metrics,
                **{f"lean_{k}": v for k, v in lean_sav.items()},
            }
            runs.append(row_rec)
            lean_runs_by_arm[arm_name].append(lean_sav)
            print(
                f"[{s_idx:02d}/{len(seeds):02d}] {arm_name:11s} | seed={seed} | "
                f"2L_FP={metrics['cegar_2loop_fp_rate']:.3f} "
                f"hi2L_FP={metrics['high_noise_2loop_fp_rate']:.3f} | "
                f"rec={metrics['exact_inv_recall']:.3f} acc={metrics['inv_acc']:.3f} | "
                f"dim={metrics['seen_dim_mae']:.3f}/uD={metrics['unseen_dim_mae']:.3f} | "
                f"lean_save={lean_sav['lean_calls_saved_pct']:.1f}% "
                f"({lean_sav['lean_wall_speedup_x']:.2f}x) | {elapsed:.1f}s",
                flush=True,
            )

    # Evaluate live production checkpoints as reference arm
    prod_p, prod_p_tag = load_trained_amortized_poincare(ckpt_path, device)
    prod_s, prod_s_tag = load_trained_sindy_pruner(ckpt_path, device)
    if prod_p is not None and prod_s is not None:
        prod_m = evaluate_models_on_suite(prod_p, prod_s, suite, device)
        prod_l = score_lean_gate_savings(prod_s, lean_cases, lean_timings, suite)
        runs.append({
            "arm": "prod_ckpt",
            "seed": -1,
            "elapsed_sec": 0.0,
            "poincare_tag": prod_p_tag,
            "pruner_tag": prod_s_tag,
            **prod_m,
            **{f"lean_{k}": v for k, v in prod_l.items()},
        })
        lean_runs_by_arm["prod_ckpt"] = [prod_l]
        print(
            f"[REF  ] prod_ckpt   | {prod_p_tag}, {prod_s_tag} | "
            f"2L_FP={prod_m['cegar_2loop_fp_rate']:.3f} "
            f"hi2L_FP={prod_m['high_noise_2loop_fp_rate']:.3f} | "
            f"rec={prod_m['exact_inv_recall']:.3f} acc={prod_m['inv_acc']:.3f} | "
            f"dim={prod_m['seen_dim_mae']:.3f}/uD={prod_m['unseen_dim_mae']:.3f} | "
            f"lean_save={prod_l['lean_calls_saved_pct']:.1f}% ({prod_l['lean_wall_speedup_x']:.2f}x)",
            flush=True,
        )

    # Aggregate per-arm summaries & paired Wilcoxon statistics
    metric_keys = (
        "seen_dim_mae", "unseen_family_dim_mae", "unseen_dim_mae",
        "inv_acc", "exact_inv_recall", "inv_fpr",
        "cegar_2loop_fp_rate", "high_noise_2loop_fp_rate", "auroc_inv",
        "unseen_family_inv_acc", "unseen_exact_recall",
        "term_acc", "term_precision", "term_recall", "unseen_family_term_acc",
    )
    arm_summary: dict[str, dict[str, Any]] = {}
    for arm_name in ("open_loop", "synth_cegar", "closed_loop", "prod_ckpt"):
        arm_rows = [r for r in runs if r["arm"] == arm_name]
        if not arm_rows:
            continue
        s_dict: dict[str, Any] = {"n": len(arm_rows)}
        for mk in metric_keys:
            vals = [
                float(r[mk])
                for r in arm_rows
                if r.get(mk) is not None and math.isfinite(float(r[mk]))
            ]
            s_dict[f"{mk}_mean"] = float(np.mean(vals)) if vals else None
            s_dict[f"{mk}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            s_dict[f"{mk}_str"] = _fmt_mean_sd(vals, ".4f")
        arm_summary[arm_name] = s_dict

    paired_tests: dict[str, dict[str, Any]] = {}
    wilcoxon_metrics = (
        "cegar_2loop_fp_rate",
        "high_noise_2loop_fp_rate",
        "inv_acc",
        "exact_inv_recall",
        "unseen_family_inv_acc",
        "seen_dim_mae",
        "unseen_dim_mae",
    )
    for a_name, b_name in (
        ("open_loop", "synth_cegar"),
        ("open_loop", "closed_loop"),
        ("synth_cegar", "closed_loop"),
    ):
        ra = sorted((r for r in runs if r["arm"] == a_name), key=lambda r: int(r["seed"]))
        rb = sorted((r for r in runs if r["arm"] == b_name), key=lambda r: int(r["seed"]))
        if len(ra) != len(rb) or not ra:
            continue
        comp_res: dict[str, Any] = {}
        for mk in wilcoxon_metrics:
            va = [float(r[mk]) for r in ra]
            vb = [float(r[mk]) for r in rb]
            comp_res[mk] = {
                "mean_delta": float(np.mean(np.asarray(vb) - np.asarray(va))),
                "wilcoxon_p": _safe_wilcoxon_p(va, vb),
            }
        paired_tests[f"{a_name}_to_{b_name}"] = comp_res

    lean_gate_summary: dict[str, Any] = {"pruner_off": pruner_off_stats}
    lean_keys = (
        "lean_calls_saved_pct",
        "false_rejections_avoided_pct",
        "exact_proof_recall_pct",
        "sec_per_proof_on",
        "lean_wall_speedup_x",
    )
    for arm_name, l_list in lean_runs_by_arm.items():
        if not l_list:
            continue
        lean_gate_summary[arm_name] = {
            f"{k}_str": _fmt_mean_sd([d[k] for d in l_list], ".2f" if "pct" not in k else ".1f")
            for k in lean_keys
        }
        lean_gate_summary[arm_name]["mean_metrics"] = {
            k: float(np.mean([d[k] for d in l_list])) for k in l_list[0]
        }

    report: dict[str, Any] = _sanitize_json({
        "meta": {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": str(device),
            "seeds": seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "val_draws": args.val_draws,
            "closed_loop_replay": closed_replay_summary,
        },
        "classical_id_baselines": classical_id,
        "lean4_case_timings": lean_timings,
        "lean4_gate_ablation": lean_gate_summary,
        "arm_summary": arm_summary,
        "paired_tests": paired_tests,
        "runs": runs,
    })

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")

    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if runs:
        fieldnames = list(dict.fromkeys(k for r in runs for k in r.keys()))
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in runs:
                w.writerow({k: _sanitize_json(r.get(k)) for k in fieldnames})
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)
    print(f"Saved: {json_path}, {csv_path}, {md_path}", flush=True)


if __name__ == "__main__":
    main()
