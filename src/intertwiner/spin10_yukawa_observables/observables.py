from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

from .benchmarks import ExtractedMassMatrices, GUTTargetBenchmarks, NeutrinoOrdering
from .takagi_contract import checked_neutrino_takagi
from .takagi_torch import (
    _io_perm_tensor,
    _svd_ascending,
    _takagi_ascending,
    _takagi_exact_batch,
    _takagi_neutrino_ordered,
    _TakagiAutogradFunction,
)

# =============================================================================
# 4. Phase-Invariant Flavor Observables (CKM, PMNS, Jarlskog, Seesaw) & Chi2
# =============================================================================


@dataclass(frozen=True)
class FlavorObservables:
    ordering: NeutrinoOrdering
    m_u_gev: torch.Tensor        # (..., 3) ascending
    m_d_gev: torch.Tensor        # (..., 3) ascending
    m_e_gev: torch.Tensor        # (..., 3) ascending
    m_nu_ev: torch.Tensor        # (..., 3) PDG mass-eigenstate order (m_1, m_2, m_3)
    m_R_gev: torch.Tensor        # (..., 3) ascending heavy RHN masses
    dm21_sq_ev2: torch.Tensor    # (...) m_2^2 - m_1^2 > 0
    dm31_sq_ev2: torch.Tensor    # (...) m_3^2 - m_1^2 (>0 NO, <0 IO)
    dm32_sq_ev2: torch.Tensor    # (...) m_3^2 - m_2^2 (>0 NO, <0 IO)
    dm3l_sq_ev2: torch.Tensor    # (...) dm31_sq (NO) or dm32_sq (IO)
    dm3l_sq_abs_ev2: torch.Tensor# (...) |dm3l_sq_ev2| > 0
    ckm_abs: torch.Tensor        # (..., 3, 3)
    ckm_s12: torch.Tensor
    ckm_s23: torch.Tensor
    ckm_s13: torch.Tensor
    ckm_J: torch.Tensor
    ckm_delta_rad: torch.Tensor
    pmns_abs: torch.Tensor       # (..., 3, 3) PDG column order (nu_1, nu_2, nu_3)
    pmns_sin2_12: torch.Tensor
    pmns_sin2_23: torch.Tensor
    pmns_sin2_13: torch.Tensor
    pmns_J: torch.Tensor
    pmns_delta_rad: torch.Tensor
    m_betabeta_ev: torch.Tensor
    majorana_alpha21_rad: torch.Tensor
    majorana_alpha31_rad: torch.Tensor


@functools.lru_cache(maxsize=64)
def _cached_target_log_pulls(
    m_u: tuple[float, ...],
    rel_u: tuple[float, ...],
    m_d: tuple[float, ...],
    rel_d: tuple[float, ...],
    m_e: tuple[float, ...],
    rel_e: tuple[float, ...],
    device_str: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached FP64 (log_m, rel_err) target tensors on `device_str`."""
    dev = torch.device(device_str)
    return (
        torch.log(torch.tensor(m_u, dtype=torch.float64, device=dev)),
        torch.tensor(rel_u, dtype=torch.float64, device=dev),
        torch.log(torch.tensor(m_d, dtype=torch.float64, device=dev)),
        torch.tensor(rel_d, dtype=torch.float64, device=dev),
        torch.log(torch.tensor(m_e, dtype=torch.float64, device=dev)),
        torch.tensor(rel_e, dtype=torch.float64, device=dev),
    )


def _wrap_rad_pi(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle tensor in radians to (-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _extract_mixing_invariants(U_mix: torch.Tensor) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """
    Phase-invariant mixing angles, Jarlskog J, and exact 4-quadrant PDG delta
    from a unitary 3x3 mixing matrix U_mix of shape (..., 3, 3).
    """
    abs_U = torch.abs(U_mix)
    s13 = torch.clamp(abs_U[..., 0, 2], 0.0, 1.0 - 1e-12)
    c13_sq = torch.clamp(1.0 - s13 * s13, min=1e-12)
    c13 = torch.sqrt(c13_sq)
    s12 = torch.clamp(abs_U[..., 0, 1] / c13, 0.0, 1.0)
    s23 = torch.clamp(abs_U[..., 1, 2] / c13, 0.0, 1.0)

    # Exact rephasing-invariant quartet Q = U_01 U_12 U_02^* U_11^*
    Q = (
        U_mix[..., 0, 1]
        * U_mix[..., 1, 2]
        * U_mix[..., 0, 2].conj()
        * U_mix[..., 1, 1].conj()
    )
    J = Q.imag
    cos_scaled = Q.real + (
        (abs_U[..., 0, 1] ** 2) * (abs_U[..., 1, 2] ** 2) * (abs_U[..., 0, 2] ** 2)
    ) / c13_sq
    delta = torch.atan2(J, cos_scaled)
    return abs_U, s12, s23, s13, J, delta


def compute_flavor_observables(
    masses: ExtractedMassMatrices,
    *,
    ordering: NeutrinoOrdering = "NO",
) -> FlavorObservables:
    """Compute all 18+ flavor & seesaw observables in exact PDG NO or IO convention."""
    if masses.M_nu_light_ev.shape != masses.M_e.shape:
        raise ValueError("Light neutrino and charged lepton matrices must have identical batch and matrix shapes.")
    U_nu, m_nu = checked_neutrino_takagi(masses.M_nu_light_ev, ordering)
    # Single stacked SVD across (M_u, M_d, M_e) avoids 3 separate batched SVD kernel launches
    U_ude, m_ude = _svd_ascending(torch.stack((masses.M_u, masses.M_d, masses.M_e), dim=0))
    U_u, U_d, U_e = U_ude[0], U_ude[1], U_ude[2]
    m_u, m_d, m_e = m_ude[0], m_ude[1], m_ude[2]
    m_R = masses.m_R_sv if masses.m_R_sv is not None else _svd_ascending(masses.M_R)[1]

    V_ckm = torch.matmul(U_u.transpose(-1, -2), U_d.conj())
    U_pmns = torch.matmul(U_e.transpose(-1, -2), U_nu.conj())

    ckm_abs, ckm_s12, ckm_s23, ckm_s13, ckm_J, ckm_delta = _extract_mixing_invariants(V_ckm)
    pmns_abs, pmns_s12, pmns_s23, pmns_s13, pmns_J, pmns_delta = _extract_mixing_invariants(U_pmns)

    # Exact PDG Majorana phases from first row of Takagi-aligned U_PMNS:
    #   alpha_21 = 2 arg(U_e2 U_e1^*),  alpha_31 = 2 (arg(U_e3 U_e1^*) + delta)
    u_e1 = U_pmns[..., 0, 0]
    u_e2 = U_pmns[..., 0, 1]
    u_e3 = U_pmns[..., 0, 2]
    phi_e1 = torch.angle(torch.where(torch.abs(u_e1) > 1e-30, u_e1, torch.ones_like(u_e1)))
    phi_e2 = torch.angle(torch.where(torch.abs(u_e2) > 1e-30, u_e2, torch.ones_like(u_e2)))
    phi_e3 = torch.angle(torch.where(torch.abs(u_e3) > 1e-30, u_e3, torch.ones_like(u_e3)))
    alpha21_rad = _wrap_rad_pi(2.0 * (phi_e2 - phi_e1))
    alpha31_rad = _wrap_rad_pi(2.0 * (phi_e3 - phi_e1 + pmns_delta))

    dm21_sq = m_nu[..., 1] ** 2 - m_nu[..., 0] ** 2
    dm31_sq = m_nu[..., 2] ** 2 - m_nu[..., 0] ** 2
    dm32_sq = m_nu[..., 2] ** 2 - m_nu[..., 1] ** 2
    dm3l_sq = dm31_sq if ordering == "NO" else dm32_sq
    dm3l_abs = dm31_sq if ordering == "NO" else (-dm32_sq)

    M_nu_flavor = torch.matmul(
        torch.matmul(U_e.conj().transpose(-1, -2), masses.M_nu_light_ev), U_e.conj()
    )
    m_bb = torch.abs(M_nu_flavor[..., 0, 0])

    return FlavorObservables(
        ordering=ordering,
        m_u_gev=m_u,
        m_d_gev=m_d,
        m_e_gev=m_e,
        m_nu_ev=m_nu,
        m_R_gev=m_R,
        dm21_sq_ev2=dm21_sq,
        dm31_sq_ev2=dm31_sq,
        dm32_sq_ev2=dm32_sq,
        dm3l_sq_ev2=dm3l_sq,
        dm3l_sq_abs_ev2=dm3l_abs,
        ckm_abs=ckm_abs,
        ckm_s12=ckm_s12,
        ckm_s23=ckm_s23,
        ckm_s13=ckm_s13,
        ckm_J=ckm_J,
        ckm_delta_rad=ckm_delta,
        pmns_abs=pmns_abs,
        pmns_sin2_12=pmns_s12 ** 2,
        pmns_sin2_23=pmns_s23 ** 2,
        pmns_sin2_13=pmns_s13 ** 2,
        pmns_J=pmns_J,
        pmns_delta_rad=pmns_delta,
        m_betabeta_ev=m_bb,
        majorana_alpha21_rad=alpha21_rad,
        majorana_alpha31_rad=alpha31_rad,
    )


def compute_gut_chi2_loss(
    obs: FlavorObservables,
    target: GUTTargetBenchmarks,
    *,
    yukawas: dict[str, torch.Tensor | None] | None = None,
    masses: ExtractedMassMatrices | None = None,
    reg_weight: float = 10.0,
    mr_reg_weight: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-candidate chi2 supporting both NO (dm31_sq > 0) and IO (dm32_sq < 0)."""
    if obs.ordering != target.ordering:
        raise ValueError(
            f"Ordering mismatch: obs.ordering={obs.ordering!r} vs target.ordering={target.ordering!r}."
        )
    dev = obs.m_u_gev.device
    eps = 1e-18

    log_m_u, rel_u_t, log_m_d, rel_d_t, log_m_e, rel_e_t = _cached_target_log_pulls(
        tuple(target.m_u_gev),
        tuple(target.rel_err_u),
        tuple(target.m_d_gev),
        tuple(target.rel_err_d),
        tuple(target.m_e_gev),
        tuple(target.rel_err_e),
        str(dev),
    )

    def _log_pull(pred: torch.Tensor, log_t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.sum(((torch.log(torch.clamp(pred, min=eps)) - log_t) / s) ** 2, dim=-1)

    chi2_u = _log_pull(obs.m_u_gev, log_m_u, rel_u_t)
    chi2_d = _log_pull(obs.m_d_gev, log_m_d, rel_d_t)
    chi2_e = _log_pull(obs.m_e_gev, log_m_e, rel_e_t)

    # Use 4-quadrant circular distance on delta_CKM rather than Jarlskog J alone
    # to eliminate the delta_CKM <-> pi - delta_CKM quadrant degeneracy (which flips |V_td| by >14 sigma).
    ckm_delta_diff = _wrap_rad_pi(obs.ckm_delta_rad - target.ckm_delta_rad)
    chi2_ckm = (
        ((obs.ckm_s12 - target.ckm_s12) / target.err_ckm_s12) ** 2
        + ((obs.ckm_s23 - target.ckm_s23) / target.err_ckm_s23) ** 2
        + ((obs.ckm_s13 - target.ckm_s13) / target.err_ckm_s13) ** 2
        + (ckm_delta_diff / max(target.err_ckm_delta_rad, 1e-6)) ** 2
    )

    dm3l_tgt_abs = abs(target.dm3l_sq_ev2)
    chi2_dm = (
        ((torch.log(torch.clamp(obs.dm21_sq_ev2, min=1e-20)) - math.log(target.dm21_sq_ev2))
         / (target.err_dm21_sq / target.dm21_sq_ev2)) ** 2
        + ((torch.log(torch.clamp(obs.dm3l_sq_abs_ev2, min=1e-20)) - math.log(dm3l_tgt_abs))
           / (target.err_dm3l_sq / dm3l_tgt_abs)) ** 2
    )

    chi2_pmns = (
        ((obs.pmns_sin2_12 - target.pmns_sin2_12) / target.err_pmns_sin2_12) ** 2
        + ((obs.pmns_sin2_23 - target.pmns_sin2_23) / target.err_pmns_sin2_23) ** 2
        + ((obs.pmns_sin2_13 - target.pmns_sin2_13) / target.err_pmns_sin2_13) ** 2
    )

    if target.weight_pmns_J > 0.0:
        # 4-quadrant circular distance on delta_CP (avoids delta <-> pi - delta
        # degeneracy and uses NuFIT's actual angular uncertainty rather than an
        # over-tight hardcoded sigma_J = 0.005).
        delta_diff = _wrap_rad_pi(obs.pmns_delta_rad - target.pmns_delta_cp_rad)
        chi2_pmns = chi2_pmns + target.weight_pmns_J * (
            delta_diff / max(target.err_pmns_delta_cp_rad, 1e-6)
        ) ** 2

    chi2_phys = chi2_u + chi2_d + chi2_e + chi2_ckm + chi2_dm + chi2_pmns

    pen = torch.zeros_like(chi2_phys)
    if yukawas is not None:
        for k in ("Y10", "Y126", "Y120"):
            Y = yukawas.get(k)
            if Y is not None:
                rep_bound = target.max_yukawa_for_rep(k)
                pen = pen + torch.sum(torch.relu(torch.abs(Y) - rep_bound) ** 2, dim=(-2, -1))
                # Representation-aware basis-invariant spectral norm perturbativity bound
                # (||Y10||_2, ||Y120||_2 <= max_yukawa_entry; ||Y126||_2 <= max_yukawa_126_spec).
                # Note ||E_R||_F = 1 conversion: Y10^{lit} = Y10/sqrt(8), Y126^{bidoublet} = Y126/sqrt(24),
                # while Y126 = f_R directly in M_R = Y126 * v_R.
                if k == "Y120":
                    if Y.shape[-2:] != (3, 3):
                        raise ValueError(
                            f"Y120 must have shape (..., 3, 3) for Youla identity, got {tuple(Y.shape)}."
                        )
                    # Youla canonical form for a 3x3 complex antisymmetric matrix (Y = -Y^T)
                    # guarantees singular values (sigma, sigma, 0), so ||Y||_F^2 = 2*sigma^2
                    # and ||Y||_2 = sigma = sqrt(0.5 * ||Y||_F^2).
                    if Y.device.type == "cpu":
                        asym_norm = torch.linalg.matrix_norm(Y + Y.transpose(-1, -2), ord="fro")
                        y_norm = torch.linalg.matrix_norm(Y, ord="fro")
                        if bool(torch.any(asym_norm > 1e-8 * torch.clamp(y_norm, min=1.0)).item()):
                            raise ValueError(
                                "Y120 must be antisymmetric (||Y + Y^T||_F <= 1e-8 * max(||Y||_F, 1))."
                            )
                    spec_norm = torch.sqrt(
                        0.5 * torch.sum(Y.real * Y.real + Y.imag * Y.imag, dim=(-2, -1)) + 1e-30
                    )
                else:
                    gram = torch.matmul(Y, Y.conj().transpose(-1, -2))
                    eig_max = torch.linalg.eigvalsh(gram)[..., -1]
                    spec_norm = torch.sqrt(torch.clamp(eig_max, min=0.0) + 1e-30)
                pen = pen + torch.relu(spec_norm - rep_bound) ** 2
    # Direct SM-level Yukawa perturbativity checks: ||Y_f||_2 <= max_sm_yukawa (f = u, d, e, nu)
    v_ew = max(float(target.v_ew_gev), 1e-12)
    sm_bound = target.max_sm_yukawa
    for m_sv in (obs.m_u_gev[..., -1], obs.m_d_gev[..., -1], obs.m_e_gev[..., -1]):
        pen = pen + torch.relu(m_sv / v_ew - sm_bound) ** 2
    if masses is not None:
        for mat_sm in (masses.M_u, masses.M_d, masses.M_e, masses.M_nu_D):
            y_sm = mat_sm / v_ew
            pen = pen + torch.sum(torch.relu(torch.abs(y_sm) - sm_bound) ** 2, dim=(-2, -1))
            gram_sm = torch.matmul(y_sm, y_sm.conj().transpose(-1, -2))
            spec_sm = torch.sqrt(torch.clamp(torch.linalg.eigvalsh(gram_sm)[..., -1], min=0.0) + 1e-30)
            pen = pen + torch.relu(spec_sm - sm_bound) ** 2
    mr1_def = torch.relu(
        math.log10(target.min_mr1_gev) - torch.log10(torch.clamp(obs.m_R_gev[..., 0], min=1.0))
    )
    mr3_exc = torch.relu(
        torch.log10(torch.clamp(obs.m_R_gev[..., 2], min=1.0)) - math.log10(target.max_mr3_gev)
    )
    # Steep C^1-smooth barrier on M_R3 > max_mr3_gev: margin between 0.90*sqrt(4*pi)*v_R and
    # the hard Stage-1 abort sqrt(4*pi)*v_R is only log10(1/0.90) = 0.0458 dex.
    # Weight 2000 inside mr_pen (= 20,000 * exc^2 at reg_weight=10) gives ~42 at 0.046 dex and
    # >45,000 at 1.5 dex, preventing Adam/L-BFGS from creeping past sqrt(4*pi)*v_R.
    mr_pen = (mr1_def ** 2) + 2000.0 * (mr3_exc ** 2)
    eff_mr_weight = reg_weight if mr_reg_weight is None else mr_reg_weight

    total_loss = chi2_phys + reg_weight * pen + eff_mr_weight * mr_pen
    return total_loss, {
        "chi2_total": chi2_phys,
        "chi2_u": chi2_u,
        "chi2_d": chi2_d,
        "chi2_e": chi2_e,
        "chi2_ckm": chi2_ckm,
        "chi2_dm": chi2_dm,
        "chi2_pmns": chi2_pmns,
        "penalty": pen + mr_pen,
    }


__all__ = [
    "FlavorObservables",
    "_TakagiAutogradFunction",
    "_io_perm_tensor",
    "_svd_ascending",
    "_takagi_ascending",
    "_takagi_exact_batch",
    "_takagi_neutrino_ordered",
    "compute_flavor_observables",
    "compute_gut_chi2_loss",
]
