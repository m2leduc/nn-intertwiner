from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner._shared import parse_neutrino_ordering_tag as _infer_ordering_from_label
from intertwiner.off_blackboard_store import BlobIntegrityError, LocalArtifactStore
from intertwiner.rg_gauge_yukawa import CoupledRGState, extract_low_energy_observables
from intertwiner.rg_gauge_yukawa_blackboard import (
    LowEnergyMZBenchmarks,
    score_mz_observables,
)
from intertwiner.spin10_leptogenesis_cosmo import (
    evaluate_cosmology_and_0nubb,
    evaluate_flavored_leptogenesis,
)
from intertwiner.spin10_unification_proton import (
    IntermediateChain,
    TwoStageUnificationResult,
    compute_proton_decay_e_pi0,
    solve_two_stage_unification,
)
from intertwiner.spin10_yukawa_observables import GUTTargetBenchmarks, NeutrinoOrdering

from .models import (
    DashboardSnapshot,
    YukawaFitRow,
    _classify_desi_tag,
    _classify_mbb_tag,
    _classify_proton_tag,
    _compute_no_vs_io_verdict,
    _compute_pheno_rollup,
    _finite_or_inf,
)

# =============================================================================
# 3. Offline LocalArtifactStore Collector (Zero-Database Inspection Mode)
# =============================================================================

def _infer_chain_from_label(
    label: str, default_chain: IntermediateChain = "PS_422"
) -> IntermediateChain:
    u = label.upper()
    chains: tuple[IntermediateChain, ...] = ("PS_422D", "LR_3221D", "PS_422", "LR_3221")
    for ch in chains:
        if ch in u:
            return ch
    return default_chain

def _score_gut_boundary_offline(
    b: GUTYukawaBoundaryExport, ordering: NeutrinoOrdering
) -> dict[str, Any]:
    """
    Pure-NumPy NO/IO GUT observable & chi2 scorer delegating flavor/Autonne-Takagi
    extraction directly to ``rg_gauge_yukawa.extract_low_energy_observables``.
    """
    tgt = GUTTargetBenchmarks.nufit60(ordering)
    v_ew = b.v_ew_gev

    M_nu_ev = b.M_nu_light_ev
    if float(np.max(np.abs(M_nu_ev))) < 1e-25 and float(np.linalg.norm(b.M_R_gev)) > 0:
        M_nu_D = v_ew * b.Y_nu
        U_r, s_r, Vh_r = np.linalg.svd(b.M_R_gev.astype(np.complex128))
        s_inv = s_r / (s_r * s_r + 1e-12)
        M_R_inv = (Vh_r.conj().T * s_inv[np.newaxis, :]) @ U_r.conj().T
        M_nu_gev = b.M_L_gev - M_nu_D @ M_R_inv @ M_nu_D.T
        M_nu_ev = 1e9 * 0.5 * (M_nu_gev + M_nu_gev.T)
    else:
        M_nu_ev = 0.5 * (M_nu_ev + M_nu_ev.T).astype(np.complex128)

    W_nu = -(M_nu_ev * 1e-9) / (v_ew ** 2)
    st = CoupledRGState(
        scale_log_mu=0.0,
        g1=0.0,
        g2=0.0,
        g3=0.0,
        lam=0.0,
        Y_u=b.Y_u.astype(np.complex128),
        Y_d=b.Y_d.astype(np.complex128),
        Y_e=b.Y_e.astype(np.complex128),
        Y_nu=np.zeros((3, 0), dtype=np.complex128),
        M_R=np.zeros((0, 0), dtype=np.complex128),
        W_nu=W_nu,
    )
    obs = extract_low_energy_observables(st, v_ew_gev=v_ew, ordering=ordering)
    mR = np.linalg.svd(b.M_R_gev.astype(np.complex128), compute_uv=False)[::-1]

    dm21_sq = float(obs["dm21_sq_ev2"])
    dm3l_sq = float(obs["dm3l_sq_ev2"])

    def _log_pull(pred: Sequence[float], ref: Sequence[float], rel: Sequence[float]) -> float:
        return sum(
            ((math.log(max(float(p), 1e-30)) - math.log(t)) / s) ** 2
            for p, t, s in zip(pred, ref, rel, strict=True)
        )

    # 18-observable flavor chi2 (matches verifier.score_mz_observables; delta_CP/J_PMNS is predicted).
    # Enforce non-tautological neutrino ordering-sign consistency so an inverted-sign spectrum
    # cannot score an artificially low chi2_gut offline.
    m_raw = [float(x) for x in obs["m_nu_ev"]]
    if all(math.isfinite(x) for x in m_raw):
        m_asc = sorted(m_raw)
        gap_low = m_asc[1] ** 2 - m_asc[0] ** 2
        gap_high = m_asc[2] ** 2 - m_asc[1] ** 2
        ord_sign_ok = (gap_high > gap_low > 0.0) if ordering == "NO" else (gap_low > gap_high > 0.0)
    else:
        ord_sign_ok = False

    ckm_delta_val = (
        float(obs["ckm_delta_rad"])
        if "ckm_delta_rad" in obs
        else math.radians(float(obs["ckm_delta_deg"]))
    )
    ckm_delta_diff = math.atan2(
        math.sin(ckm_delta_val - tgt.ckm_delta_rad),
        math.cos(ckm_delta_val - tgt.ckm_delta_rad),
    )
    chi2 = (
        _log_pull(obs["m_u_gev"], tgt.m_u_gev, tgt.rel_err_u)
        + _log_pull(obs["m_d_gev"], tgt.m_d_gev, tgt.rel_err_d)
        + _log_pull(obs["m_e_gev"], tgt.m_e_gev, tgt.rel_err_e)
        + ((float(obs["ckm_s12"]) - tgt.ckm_s12) / tgt.err_ckm_s12) ** 2
        + ((float(obs["ckm_s23"]) - tgt.ckm_s23) / tgt.err_ckm_s23) ** 2
        + ((float(obs["ckm_s13"]) - tgt.ckm_s13) / tgt.err_ckm_s13) ** 2
        + (ckm_delta_diff / max(tgt.err_ckm_delta_rad, 1e-6)) ** 2
        + ((math.log(max(dm21_sq, 1e-30)) - math.log(tgt.dm21_sq_ev2)) / (tgt.err_dm21_sq / tgt.dm21_sq_ev2)) ** 2
        + ((math.log(max(abs(dm3l_sq), 1e-30)) - math.log(abs(tgt.dm3l_sq_ev2))) / (tgt.err_dm3l_sq / abs(tgt.dm3l_sq_ev2))) ** 2
        + ((float(obs["pmns_sin2_12"]) - tgt.pmns_sin2_12) / tgt.err_pmns_sin2_12) ** 2
        + ((float(obs["pmns_sin2_23"]) - tgt.pmns_sin2_23) / tgt.err_pmns_sin2_23) ** 2
        + ((float(obs["pmns_sin2_13"]) - tgt.pmns_sin2_13) / tgt.err_pmns_sin2_13) ** 2
    )
    if not ord_sign_ok:
        chi2 += 1e6

    m_l_ev = b.M_L_gev * 1e9
    norm_l = float(np.linalg.norm(m_l_ev))
    norm_1 = float(np.linalg.norm(M_nu_ev - m_l_ev))
    max_y = max(
        float(np.max(np.abs(b.Y_u))),
        float(np.max(np.abs(b.Y_d))),
        float(np.max(np.abs(b.Y_e))),
        float(np.max(np.abs(b.Y_nu))),
    )
    return {
        "chi2_gut": chi2,
        "ordering_sign_ok": ord_sign_ok,
        "max_abs_y": max_y,
        "type_ii_frac": norm_l / (norm_l + norm_1 + 1e-30),
        "log10_mr1": math.log10(max(float(mR[0]), 1.0)),
        "sum_mnu_mev": 1e3 * float(sum(float(x) for x in obs["m_nu_ev"])),
        "m_bb_mev": 1e3 * float(obs["m_betabeta_ev"]),
        "delta_cp_deg": float(obs["pmns_delta_deg"]),
    }

def collect_offline_blob_snapshot(
    blob_dir: str | Path,
    *,
    top_k: int = 10,
    verify_blobs: bool = False,
    default_chain: IntermediateChain = "PS_422",
) -> DashboardSnapshot:
    store = LocalArtifactStore(blob_dir)
    hashes = store.list_blob_hashes()

    by_kind: dict[str, dict[str, int]] = {}
    total_bytes = 0
    corrupt_count = 0
    eval_error_count = 0
    all_no_fits: list[YukawaFitRow] = []
    all_io_fits: list[YukawaFitRow] = []
    rg_cert_summaries: list[dict[str, Any]] = []

    # Cache 2-loop unification solutions per intermediate chain across blobs
    unif_cache: dict[IntermediateChain, TwoStageUnificationResult] = {}

    def _get_unif(ch: IntermediateChain) -> TwoStageUnificationResult:
        if ch not in unif_cache:
            unif_cache[ch] = solve_two_stage_unification(chain=ch, loop_order=2)
        return unif_cache[ch]

    for h in hashes:
        blob_kind_label = "UNKNOWN"
        try:
            rec = store.get_record(h)
            blob_kind_label = rec.blob_kind
            k_key = f"{rec.blob_kind} ({rec.storage_format})"
            entry = by_kind.setdefault(k_key, {"count": 0, "bytes": 0})
            entry["count"] += 1
            entry["bytes"] += rec.byte_size
            total_bytes += rec.byte_size
            if rec.blob_kind == "GUT_YUKAWA_BOUNDARY":
                b = store.load_gut_boundary(h, verify_hash=verify_blobs)
                ordering = _infer_ordering_from_label(b.config_label)
                chain = _infer_chain_from_label(b.config_label, default_chain)
                sc = _score_gut_boundary_offline(b, ordering)

                unif = _get_unif(chain)
                pdecay = compute_proton_decay_e_pi0(unif, boundary=b)
                log10_taup = math.log10(max(pdecay.tau_e_pi0_yr, 1.0))

                eta_b_10: float | None = None
                lepto_reg: int | None = None
                if b.M_R_gev.shape == (3, 3) and b.Y_nu.shape == (3, 3) and float(np.linalg.norm(b.M_R_gev)) > 0:
                    lepto = evaluate_flavored_leptogenesis(b, solver_mode="boltzmann_ode")
                    eta_b_10 = lepto.eta_B_total * 1e10
                    lepto_reg = {"1_flavor": 1, "2_flavor": 2, "3_flavor": 3}[lepto.flavor_regime]

                cosmo = evaluate_cosmology_and_0nubb(b, ordering=ordering)
                sum_mnu_mev = cosmo.sum_m_nu_ev * 1e3
                m_bb_mev = cosmo.m_betabeta_mev

                row = YukawaFitRow(
                    artifact_hash=h,
                    ordering=ordering,
                    epistemic_state="OFFLINE_UV",
                    model_version=b.config_label.split("|")[0],
                    ood_regime_tag=b.config_label,
                    chi2_gut=sc["chi2_gut"],
                    chi2_mz=None,
                    max_abs_y=sc["max_abs_y"],
                    type_ii_frac=sc["type_ii_frac"],
                    log10_mr1=sc["log10_mr1"],
                    sum_mnu_mev=sum_mnu_mev,
                    m_bb_mev=m_bb_mev,
                    delta_cp_deg=sc["delta_cp_deg"],
                    min_lambda=None,
                    linked_blobs=1,
                    log10_m_i_gev=unif.log10_m_i_gev,
                    log10_m_gut_gev=unif.log10_m_gut_gev,
                    log10_tau_p_yr=log10_taup,
                    proton_status=_classify_proton_tag(log10_taup),
                    eta_b_x1e10=eta_b_10,
                    lepto_regime=lepto_reg,
                    desi_status=_classify_desi_tag(sum_mnu_mev, ordering=ordering),
                    mbb_status=_classify_mbb_tag(m_bb_mev),
                )
                (all_io_fits if ordering == "IO" else all_no_fits).append(row)

            elif rec.blob_kind == "COUPLED_RG_RESULT":
                rg = store.load_coupled_rg_result(h, verify_hash=verify_blobs)
                obs = rg.final_observables
                ordering_rg: NeutrinoOrdering = "IO" if obs.get("ordering") == "IO" else "NO"
                if "dm3l_sq_ev2" not in obs and "dm31_sq_ev2" in obs:
                    obs = {**obs, "ordering": ordering_rg, "dm3l_sq_ev2": obs["dm31_sq_ev2"]}
                chi2_mz_rg: float | None = None
                if not rg.hit_landau_pole and obs:
                    chi2_mz_val, _ = score_mz_observables(obs, LowEnergyMZBenchmarks.nufit60(ordering_rg))
                    chi2_mz_rg = chi2_mz_val
                if any(not math.isfinite(s.lam) for s in rg.states):
                    min_lam: float | None = None
                else:
                    min_lam = min((s.lam for s in rg.states if math.isfinite(s.lam)), default=None)

                m_nu_raw = obs.get("m_nu_ev") if not rg.hit_landau_pole else None
                sum_mnu_mev_rg: float | None = (
                    1e3 * sum(float(x) for x in m_nu_raw) if m_nu_raw else None
                )
                m_bb_raw = obs.get("m_betabeta_ev") if not rg.hit_landau_pole else None
                m_bb_mev_rg: float | None = (
                    1e3 * float(m_bb_raw) if m_bb_raw is not None else None
                )
                delta_cp_raw = obs.get("pmns_delta_deg") if not rg.hit_landau_pole else None
                delta_cp_rg: float | None = (
                    float(delta_cp_raw) if delta_cp_raw is not None else None
                )

                # Evaluate flavored leptogenesis from the lowest 3-RHN RG state if present & valid
                eta_b_10_rg: float | None = None
                lepto_reg_rg: int | None = None
                three_rhn = [s for s in rg.states if s.n_active_rhn == 3] if not rg.hit_landau_pole else []
                if three_rhn:
                    st3 = three_rhn[-1]
                    synth_b = GUTYukawaBoundaryExport(
                        bridge_hash=h, config_label=f"rg_{ordering_rg}", v_ew_gev=174.104,
                        Y_u=st3.Y_u, Y_d=st3.Y_d, Y_e=st3.Y_e, Y_nu=st3.Y_nu,
                        M_R_gev=st3.M_R, M_L_gev=np.zeros((3, 3), dtype=np.complex128),
                        M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
                    )
                    lepto_rg = evaluate_flavored_leptogenesis(synth_b, rg_result=rg, solver_mode="boltzmann_ode")
                    eta_b_10_rg = lepto_rg.eta_B_total * 1e10
                    lepto_reg_rg = {"1_flavor": 1, "2_flavor": 2, "3_flavor": 3}[lepto_rg.flavor_regime]

                # Do not mix unrelated default_chain M_I / tau_p with a standalone RG blob's M_GUT
                log10_mgut_rg: float | None = (
                    math.log10(max(rg.states[0].mu_gev, 1.0)) if rg.states and math.isfinite(rg.states[0].mu_gev) else None
                )

                row = YukawaFitRow(
                    artifact_hash=h,
                    ordering=ordering_rg,
                    epistemic_state=(
                        "OFFLINE_RG_LANDAU"
                        if rg.hit_landau_pole
                        else ("OFFLINE_RG2" if rg.loop_order == 2 else "OFFLINE_RG1")
                    ),
                    model_version=f"coupled_rg_{rg.loop_order}L",
                    ood_regime_tag=f"rhn={len(rg.thresholds)}|{ordering_rg}",
                    chi2_gut=None,
                    chi2_mz=chi2_mz_rg,
                    max_abs_y=None,
                    type_ii_frac=None,
                    log10_mr1=None,
                    sum_mnu_mev=sum_mnu_mev_rg,
                    m_bb_mev=m_bb_mev_rg,
                    delta_cp_deg=delta_cp_rg,
                    min_lambda=min_lam,
                    linked_blobs=1,
                    log10_m_i_gev=None,
                    log10_m_gut_gev=log10_mgut_rg,
                    log10_tau_p_yr=None,
                    proton_status="-",
                    eta_b_x1e10=eta_b_10_rg,
                    lepto_regime=lepto_reg_rg,
                    desi_status=_classify_desi_tag(sum_mnu_mev_rg, ordering=ordering_rg),
                    mbb_status=_classify_mbb_tag(m_bb_mev_rg),
                )
                (all_io_fits if ordering_rg == "IO" else all_no_fits).append(row)
                rg_cert_summaries.append({
                    "cert_id": len(rg_cert_summaries) + 1,
                    "target_hash": h,
                    "artifact_kind": "COUPLED_RG_RESULT",
                    "ood_regime_tag": f"{ordering_rg}|loop={rg.loop_order}|rhn={len(rg.thresholds)}",
                    "engine": "OFFLINE_SCRUB" if verify_blobs else "LOCAL_STORE",
                    "verdict": "FAIL" if rg.hit_landau_pole else "PASS",
                    "granted_state": (
                        "LANDAU_POLE"
                        if chi2_mz_rg is None
                        else f"chi2_MZ={chi2_mz_rg:.1f}"
                    ),
                    "axiom_count": len(rg.thresholds),
                    "elapsed_ms": None,
                })

            elif rec.blob_kind == "JET_TRAJECTORY_ENSEMBLE" and verify_blobs:
                store.load_jet_trajectories(h, verify_hash=True)
        except (BlobIntegrityError, json.JSONDecodeError, KeyError) as exc:
            corrupt_count += 1
            rg_cert_summaries.append({
                "cert_id": len(rg_cert_summaries) + 1,
                "target_hash": h,
                "artifact_kind": blob_kind_label,
                "ood_regime_tag": str(exc)[:40],
                "engine": "SHA256_SCRUB",
                "verdict": "FAIL",
                "granted_state": "CORRUPT",
                "axiom_count": 0,
                "elapsed_ms": None,
            })
        except (OSError, ValueError, TypeError, RuntimeError, ArithmeticError) as exc:
            eval_error_count += 1
            rg_cert_summaries.append({
                "cert_id": len(rg_cert_summaries) + 1,
                "target_hash": h,
                "artifact_kind": blob_kind_label,
                "ood_regime_tag": str(exc)[:40],
                "engine": "OFFLINE_EVAL",
                "verdict": "FAIL",
                "granted_state": "EVAL_ERROR",
                "axiom_count": 0,
                "elapsed_ms": None,
            })

    def _off_sort(row: YukawaFitRow) -> tuple[float, float]:
        return (_finite_or_inf(row.chi2_mz), _finite_or_inf(row.chi2_gut))

    all_no_fits = sorted(all_no_fits, key=_off_sort)
    all_io_fits = sorted(all_io_fits, key=_off_sort)
    no_fits = all_no_fits[:top_k]
    io_fits = all_io_fits[:top_k]

    return DashboardSnapshot(
        mode="offline_blobs",
        source_label=str(Path(blob_dir).resolve()),
        generated_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        artifact_matrix={k: {"STORED": v["count"]} for k, v in by_kind.items()},
        job_queue_counts={},
        unconsumed_feedback_by_code={},
        no_fits=no_fits,
        io_fits=io_fits,
        no_vs_io_verdict=_compute_no_vs_io_verdict(all_no_fits, all_io_fits),
        pheno_gate_rollup=_compute_pheno_rollup(all_no_fits, all_io_fits),
        recent_certificates=rg_cert_summaries[: max(12, top_k)],
        cross_model_matches=[],
        blob_summary={
            "available": True,
            "by_kind": by_kind,
            "total_bytes": total_bytes,
            "unlinked_blobs": 0,
            "verified_sha256": verify_blobs,
            "corrupt_count": corrupt_count,
            "eval_error_count": eval_error_count,
        },
    )
