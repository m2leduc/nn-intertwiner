from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import torch

from intertwiner.blackboard_ast import (
    ExprAST,
    Rat,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
    bridge_endpoint_hash,
    hash_bridge_morphism,
)
from intertwiner.clifford_spinor_bridge import (
    SpinorIrrepComponent,
    _snap_rational_clean,
    decompose_and_analyze_spinor_rep,
)

from .analyzer import FermionMassSectorReport
from .basis import Spin10YukawaBasis

# =============================================================================
# 5. Higgs Symmetry-Breaking Little-Group Solver & BridgeMorphism Emitter
# =============================================================================

@dataclass(frozen=True)
class HiggsBreakingReport:
    stage_name: str
    unbroken_dim: int
    goldstone_count: int
    u1_center_dim: int
    semisimple_dim: int
    unbroken_bivectors: np.ndarray                 # Shape (d_unb, 45) orthonormal in R^45
    stabilizer_residual: float
    lie_closure_residual: float
    irrep_components: tuple[SpinorIrrepComponent, ...]
    irrep_dims_sorted: tuple[int, ...]
    is_net_chiral: bool
    anomaly_grav_max: float
    anomaly_cubic_max: float
    is_anomaly_free: bool
    bridge: BridgeMorphism
    bridge_hash: str
    accepted: bool
    witten_su2_parity: int = 0
    schur_completeness_ok: bool = True

    def blackboard_payload(self) -> dict[str, Any]:
        """Encode a newly proposed bridge without changing the report or its hash."""
        payload = self.bridge.model_dump(mode="json")
        for side in ("source", "target"):
            field = f"{side}_hash"
            if payload[field] is None:
                label = payload[f"{side}_label"]
                if not isinstance(label, str) or label != label.strip():
                    raise ValueError(f"Invalid fallback label for {field}.")
                # Reserve the 64-character wire format for actual artifact digests.
                payload[field] = f"label:{label}" if len(label) == 64 else label
            bridge_endpoint_hash(payload[field], field=field)
        return payload


def analyze_higgs_breaking_pattern(
    basis: Spin10YukawaBasis,
    *,
    stage_name: str,
    yukawa_vev_matrices: Sequence[torch.Tensor] = (),
    adjoint_45_vevs: Sequence[torch.Tensor | np.ndarray | Sequence[Fraction]] = (),
    source_hash: str | None = None,
    target_hash: str | None = None,
    source_label: str | None = None,
    target_label: str | None = None,
    mass_report: FermionMassSectorReport | None = None,
    tol: float = 1e-8,
    seed: int = 42,
) -> HiggsBreakingReport:
    """
    Compute the exact unbroken gauge subalgebra h <= so(10) stabilizing a collection
    of Higgs VEVs in (10_H, 120_H, 126bar_H) and/or adjoint 45:
      1. Solves Re/Im(rho_+(X)^T M_k + M_k rho_+(X)) = 0 and [X, A_l]_spin = 0 over R^45.
      2. Verifies Lie closure [h, h] <= h and extracts Killing form eigenvalues to separate
         compact semisimple rank/dim from central U(1) factors.
      3. Delegates Schur-commutant decomposition, central U(1) charges, and local + Witten SU(2)
         global anomaly checks to clifford_spinor_bridge.decompose_and_analyze_spinor_rep, and
         emits a hashed UV_TO_IR_SYMMETRY_BREAKING BridgeMorphism.
    """
    if source_hash is None and source_label is None:
        source_label = "uv_spin10_cl10_0"

    alg = basis.alg
    rep = basis.rep
    sig_plus = rep.sector_sigmas(basis.sector).cpu().numpy()  # (45, 16, 16)
    S_np = alg.S_t.cpu().numpy()                              # (45, 45, 45)

    real_constraints: list[np.ndarray] = []

    # 1. Yukawa Higgs VEV stabilizer constraints: rho_+(X)^T M_k + M_k rho_+(X) = 0
    #    Normalize each non-zero VEV to unit Frobenius norm so multi-scale VEVs
    #    (e.g. 1e14 GeV Delta_R alongside 174 GeV EW or 1e-10 GeV Delta_L) are never dropped.
    for M_t in yukawa_vev_matrices:
        M_np = M_t.detach().cpu().numpy()
        if not np.all(np.isfinite(M_np)):
            raise ValueError("yukawa_vev_matrices contains non-finite entries.")
        m_norm = float(np.linalg.norm(M_np))
        if m_norm <= 1e-300:
            continue
        M_unit = M_np / m_norm
        act = np.einsum("aki,kj->aij", sig_plus, M_unit) + np.einsum("ik,akj->aij", M_unit, sig_plus)
        flat = act.reshape(alg.m, 256).T  # (256, 45) complex
        real_constraints.append(flat.real)
        real_constraints.append(flat.imag)

    # 2. Adjoint 45 VEV stabilizer constraints: [X, A_l]_spin = 0
    for A_raw in adjoint_45_vevs:
        if isinstance(A_raw, torch.Tensor):
            A_arr = A_raw.detach().cpu().numpy()
        elif isinstance(A_raw, np.ndarray):
            A_arr = A_raw
        else:
            A_arr = np.array([complex(x) if isinstance(x, complex) else float(x) for x in A_raw])
        if not np.all(np.isfinite(A_arr)):
            raise ValueError("adjoint_45_vevs contains non-finite entries.")
        if np.iscomplexobj(A_arr):
            max_imag = float(np.max(np.abs(A_arr.imag))) if A_arr.size > 0 else 0.0
            if max_imag > tol:
                raise ValueError(
                    f"adjoint_45_vevs must be real bivectors in so(10) = R^45, "
                    f"got non-negligible imaginary part max|Im|={max_imag:.3e}."
                )
            A_vec = A_arr.real.astype(np.float64)
        else:
            A_vec = A_arr.astype(np.float64)
        if A_vec.shape != (alg.m,):
            raise ValueError(f"Expected adjoint_45_vev of shape ({alg.m},), got {A_vec.shape}.")
        a_norm = float(np.linalg.norm(A_vec))
        if a_norm <= 1e-300:
            continue
        A_unit = A_vec / a_norm
        # [B_alpha, A_unit]^gamma = sum_beta S[alpha, beta, gamma] * A_unit[beta]
        comm_mat = np.einsum("abc,b->ca", S_np, A_unit)  # (45, 45) real
        real_constraints.append(comm_mat)

    if not real_constraints:
        W_unb = np.eye(alg.m, dtype=np.float64)
        stab_res = 0.0
    else:
        C_sys = np.vstack(real_constraints)
        _, svals, Vt = np.linalg.svd(C_sys, full_matrices=True)
        s_ref = max(float(svals[0]), 1.0)
        rank = int(np.sum(svals > 1e-8 * s_ref))
        W_unb = Vt[rank:]  # (d_unb, 45) orthonormal rows in R^45
        stab_res = float(np.max(np.abs(C_sys @ W_unb.T))) if W_unb.shape[0] > 0 else 0.0

    d_unb = int(W_unb.shape[0])
    goldstones = alg.m - d_unb

    # 3. Verify Lie-algebra closure & compute Killing form inertia on unbroken h
    closure_res = 0.0
    u1_center_dim = 0
    f_unb = np.zeros((d_unb, d_unb, d_unb), dtype=np.float64)
    if d_unb > 0:
        # Compute f_unb[a, b, c] = <[W_a, W_b], W_c> in R^45
        br_all = np.einsum("ai,bj,ijk->abk", W_unb, W_unb, S_np, optimize=True)  # (d, d, 45)
        f_unb = np.einsum("abk,ck->abc", br_all, W_unb)           # (d, d, d)
        recon = np.einsum("abc,ck->abk", f_unb, W_unb)
        closure_res = float(np.max(np.abs(br_all - recon)))

        # Killing matrix K_{ab} = Tr(ad(e_a) ad(e_b)) = sum_{c,d} f^c_{ad} f^d_{bc}
        K_mat = np.einsum("adc,bcd->ab", f_unb, f_unb)
        K_mat = 0.5 * (K_mat + K_mat.T)
        k_eigs = np.linalg.eigvalsh(K_mat)
        k_scale = max(float(np.max(np.abs(k_eigs))), 1.0)
        u1_center_dim = int(np.sum(np.abs(k_eigs) < 1e-7 * k_scale))
    semisimple_dim = d_unb - u1_center_dim

    # 4. Decompose Weyl 16 under unbroken h & evaluate all-channel 4D anomalies (shared engine)
    if d_unb == 0:
        rho_t = torch.zeros((0, 16, 16), dtype=torch.complex128, device=basis.device)
    else:
        rho_t = rep.lift_bivectors(W_unb, sector=basis.sector)  # (d_unb, 16, 16)
    gen_names = [f"h_{a}" for a in range(d_unb)]
    decomp = decompose_and_analyze_spinor_rep(rho_t, gen_names, f_unb, tol=tol, seed=seed)

    irrep_components = decomp.irrep_components
    is_net_chiral = decomp.is_net_chiral
    anom_grav_max = decomp.anomaly_grav_max
    anom_cubic_max = decomp.anomaly_cubic_max
    is_anom_free = decomp.is_anomaly_free

    # 5. Assemble canonical BridgeMorphism
    sym_dict: dict[str, ExprAST] = {
        "Unbroken_Gauge_Dim": Rat(d_unb),
        "Goldstone_Count": Rat(goldstones),
        "Semisimple_Dim": Rat(semisimple_dim),
        "U1_Center_Dim": Rat(u1_center_dim),
        "Weyl16_Irrep_Count": Rat(len(irrep_components)),
    }
    if mass_report is not None:
        for ratio, key_prefix in (
            (mass_report.ratio_nuD_over_u, "Mass_Ratio_NuD_Over_u"),
            (mass_report.ratio_e_over_d, "Mass_Ratio_e_Over_d"),
        ):
            if ratio is None or not (math.isfinite(ratio.real) and math.isfinite(ratio.imag)):
                continue
            if abs(ratio.imag) < 1e-7:
                sym_dict[key_prefix] = ExprAST(
                    op="rat", value=_snap_rational_clean(ratio.real)
                )
            else:
                sym_dict[f"{key_prefix}_Abs"] = ExprAST(
                    op="rat", value=_snap_rational_clean(abs(ratio))
                )
                sym_dict[f"{key_prefix}_Real"] = ExprAST(
                    op="rat", value=_snap_rational_clean(ratio.real)
                )
                sym_dict[f"{key_prefix}_Imag"] = ExprAST(
                    op="rat", value=_snap_rational_clean(ratio.imag)
                )

    checks = [
        CommutingCheck(
            source_op=f"higgs_stabilizer({stage_name})",
            target_op="rho_+(X)^T M + M rho_+(X) = 0",
            discrepancy_norm=stab_res,
            exact_symbolic_match=(stab_res < tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_lie_closure({stage_name})",
            target_op="[h, h] <= h",
            discrepancy_norm=closure_res,
            exact_symbolic_match=(closure_res < tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_grav_anomaly({stage_name})",
            target_op="Tr_16(T_a) = 0",
            discrepancy_norm=anom_grav_max,
            exact_symbolic_match=(anom_grav_max < decomp.grav_tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_cubic_anomaly({stage_name})",
            target_op="Tr_16(T_a {T_b, T_c}) = 0",
            discrepancy_norm=anom_cubic_max,
            exact_symbolic_match=(anom_cubic_max < decomp.cubic_tol),
        ),
        CommutingCheck(
            source_op=f"unbroken_witten_su2_anomaly({stage_name})",
            target_op="pi_4(SU(2)) doublet parity = 0 (mod 2)",
            discrepancy_norm=float(abs(decomp.witten_su2_parity)),
            exact_symbolic_match=(decomp.witten_su2_parity == 0),
        ),
    ]
    if not decomp.schur_completeness_ok:
        checks.append(
            CommutingCheck(
                source_op=f"unbroken_schur_decomposition({stage_name})",
                target_op="complete invariant Schur decomposition",
                discrepancy_norm=max(decomp.schur_invariance_err, 1e-3),
                exact_symbolic_match=False,
            )
        )

    if target_label is None:
        target_label = f"higgs_broken_{stage_name}_dim{d_unb}"
    bridge = BridgeMorphism(
        source_hash=source_hash,
        target_hash=target_hash,
        source_label=source_label,
        target_label=target_label,
        morphism_kind="UV_TO_IR_SYMMETRY_BREAKING",
        symbol_dictionary=sym_dict,
        commuting_checks=checks,
        validity_constraints=[],
        metric_axioms=alg.metric_validity_constraints(),
    )
    accepted = all(c.exact_symbolic_match for c in checks)

    return HiggsBreakingReport(
        stage_name=stage_name,
        unbroken_dim=d_unb,
        goldstone_count=goldstones,
        u1_center_dim=u1_center_dim,
        semisimple_dim=semisimple_dim,
        unbroken_bivectors=W_unb,
        stabilizer_residual=stab_res,
        lie_closure_residual=closure_res,
        irrep_components=irrep_components,
        irrep_dims_sorted=decomp.irrep_dims_sorted,
        is_net_chiral=is_net_chiral,
        anomaly_grav_max=anom_grav_max,
        anomaly_cubic_max=anom_cubic_max,
        is_anomaly_free=is_anom_free,
        bridge=bridge,
        bridge_hash=hash_bridge_morphism(bridge),
        accepted=accepted,
        witten_su2_parity=decomp.witten_su2_parity,
        schur_completeness_ok=decomp.schur_completeness_ok,
    )
