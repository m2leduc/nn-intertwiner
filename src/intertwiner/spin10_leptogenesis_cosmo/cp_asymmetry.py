from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import CoupledRGResult, CoupledRGState, checked_takagi

from .constants import equilibrium_neutrino_mass_ev


@dataclass(frozen=True)
class FlavoredCPAsymmetryReport:
    m_R_gev: tuple[float, float, float]          # Ascending (M_1, M_2, M_3)
    gamma_R_gev: tuple[float, float, float]      # Total decay widths Gamma_i
    h_dirac_mass_basis: np.ndarray               # (3, 3) complex128 in (e,mu,tau) x (N1,N2,N3)
    eps_matrix: np.ndarray                       # (3, 3) float64: eps_matrix[i, alpha] = eps_{i, alpha}
    eps_1_by_flavor: dict[str, float]            # {"e", "mu", "tau"}
    eps_1_total: float                           # sum_alpha eps_{1, alpha}
    eps_2_by_flavor: dict[str, float]            # For N2-dominated diagnostic
    eps_2_total: float
    eps_1_eft_by_flavor: dict[str, float]        # Hierarchical EFT limit (M_1 << M_2, M_3)
    m_tilde_1_by_flavor_ev: dict[str, float]     # Effective neutrino masses m_tilde_{1, alpha} (eV)
    K_1_by_flavor: dict[str, float]              # Washout parameters K_{1, alpha} = m_tilde / m_*
    K_1_total: float
    K_2_by_flavor: dict[str, float]
    K_2_total: float
    is_resonant_regime: bool                     # True if min_{j!=1} |M_j - M_1| / M_1 < 0.05
    davidson_ibarra_bound: float | None
    m_delta_l_gev: float | None = None
    type_ii_eft_valid: bool = True


def _loop_g_and_r_regulated(x: float, a_j: float) -> tuple[float, float]:
    """
    Exact Breit-Wigner regulated leptogenesis loop functions for x = (M_j / M_i)^2
    and regulator a_j = Gamma_j / M_i:
      g_reg(x, a_j) = sqrt(x) * [ (1 - x)/((1 - x)^2 + a_j^2) + 1 - (1 + x) ln((1 + x)/x) ]
      r_reg(x, a_j) = (1 - x) / ((1 - x)^2 + a_j^2)   (lepton-number-conserving flavor term)
    Smooth across both hierarchical (x >> 1) and quasi-degenerate resonant (x -> 1) limits.
    """
    denom = (1.0 - x) ** 2 + (a_j ** 2)
    r_reg = (1.0 - x) / max(denom, 1e-300)
    if x > 1e4:
        u = 1.0 / x
        vertex = -0.5 * u + (1.0 / 6.0) * (u ** 2) - (1.0 / 12.0) * (u ** 3)
    else:
        vertex = 1.0 - (1.0 + x) * math.log((1.0 + x) / x)
    g_reg = math.sqrt(x) * (r_reg + vertex)
    return g_reg, r_reg


def _hambye_senjanovic_delta_loop(x_delta: float) -> float:
    """
    Exact Hambye-Senjanovic (2004) normalized virtual Delta_L triplet loop factor:
        f_Delta(x) = 2 * x * [1 - x * ln(1 + 1/x)],   x = (M_{Delta_L} / M_i)^2.
    Approaches 1 - 2/(3x) -> 1 in the EFT limit M_i << M_{Delta_L} (x >> 1), and
    decays smoothly as 2 * x -> 0 in the UV limit M_i >> M_{Delta_L} (x << 1).
    """
    if x_delta <= 0.0:
        return 0.0
    if x_delta > 1e4:
        u = 1.0 / x_delta
        return 1.0 - (2.0 / 3.0) * u + 0.5 * (u ** 2) - 0.4 * (u ** 3) + (1.0 / 3.0) * (u ** 4)
    return 2.0 * x_delta * (1.0 - x_delta * math.log1p(1.0 / x_delta))


def compute_active_rhn_cp_block(
    Y_e: np.ndarray,
    Y_nu: np.ndarray,
    M_R_gev: np.ndarray,
    *,
    v_ew_gev: float = 174.104,
    M_L_gev: np.ndarray | None = None,
    m_delta_l_gev: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Compute exact mass-basis (m_R, gamma_R, h, eps_mat, type_ii_eft_valid) for an
    arbitrary number ``n_R in {1, 2, 3}`` of active right-handed neutrinos.
    Here ``M_L_gev`` represents the effective heavy Weinberg contribution
    ``M_nu_heavy = -v^2 * W_nu`` (Type-II triplet and/or already-decoupled heavier RHNs).
    """
    n_R = int(M_R_gev.shape[0])
    if Y_e.shape != (3, 3) or n_R not in (1, 2, 3) or M_R_gev.shape != (n_R, n_R) or Y_nu.shape != (3, n_R):
        raise ValueError(
            f"Expected Y_e(3,3), Y_nu(3,n_R), M_R(n_R,n_R) with n_R in (1,2,3); "
            f"got {Y_e.shape}, {Y_nu.shape}, {M_R_gev.shape}."
        )
    if M_L_gev is not None and M_L_gev.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) M_L_gev when provided, got {M_L_gev.shape}.")
    if m_delta_l_gev is not None and ((not math.isfinite(m_delta_l_gev)) or m_delta_l_gev <= 0.0):
        raise ValueError(f"m_delta_l_gev must be finite and positive, got {m_delta_l_gev!r}.")

    U_e_desc, _, _ = np.linalg.svd(Y_e.astype(np.complex128))
    U_e = U_e_desc[:, ::-1]

    U_tak, m_R = checked_takagi(M_R_gev)
    if float(m_R[0]) <= 1e-6:
        raise ValueError(
            f"Rank-deficient heavy Majorana matrix M_R: lightest RHN mass {float(m_R[0]):.3e} GeV <= 1e-6 GeV."
        )
    m_R = np.maximum(m_R, 1e-30)

    Y_tilde = U_e.conj().T @ Y_nu.astype(np.complex128) @ U_tak.conj()
    h = Y_tilde.conj()
    H_R = h.conj().T @ h
    diag_HR = np.maximum(np.real(np.diag(H_R)), 1e-300)
    gamma_R = (diag_HR * m_R) / (8.0 * math.pi)

    eps_mat = np.zeros((n_R, 3), dtype=np.float64)
    for i in range(n_R):
        if diag_HR[i] <= 1e-30:
            continue
        pref = 1.0 / (8.0 * math.pi * diag_HR[i])
        for j in range(n_R):
            if j == i:
                continue
            x_ji = (m_R[j] / m_R[i]) ** 2
            a_j = (m_R[j] * gamma_R[j]) / (m_R[i] ** 2)
            g_val, r_val = _loop_g_and_r_regulated(x_ji, a_j)
            for alpha in range(3):
                c_ai_aj = np.conj(h[alpha, i]) * h[alpha, j]
                term_lv = float(np.imag(H_R[i, j] * c_ai_aj)) * g_val
                term_lc = float(np.imag(H_R[j, i] * c_ai_aj)) * r_val
                eps_mat[i, alpha] += pref * (term_lv + term_lc)

    type_ii_eft_valid = True
    if M_L_gev is not None and float(np.linalg.norm(M_L_gev)) > 1e-30:
        M_L_sym = 0.5 * (M_L_gev + M_L_gev.T).astype(np.complex128)
        M_L_mass = U_e.conj().T @ M_L_sym @ U_e.conj()
        M_L_mass_star = M_L_mass.conj()
        if m_delta_l_gev is not None:
            type_ii_eft_valid = bool(float(m_R[0]) <= 0.3 * m_delta_l_gev)
        for i in range(n_R):
            if diag_HR[i] <= 1e-30:
                continue
            f_delta = (
                _hambye_senjanovic_delta_loop((m_delta_l_gev / float(m_R[i])) ** 2)
                if m_delta_l_gev is not None
                else 1.0
            )
            pref_t2 = 3.0 * float(m_R[i]) * f_delta / (16.0 * math.pi * (v_ew_gev ** 2) * diag_HR[i])
            for alpha in range(3):
                contr_t2 = np.conj(h[alpha, i]) * np.dot(np.conj(h[:, i]), M_L_mass_star[alpha, :])
                t2_val = float(pref_t2 * np.imag(contr_t2))
                if m_delta_l_gev is None and abs(t2_val) > 0.5:
                    type_ii_eft_valid = False
                eps_mat[i, alpha] += t2_val

    return m_R, gamma_R, h, eps_mat, type_ii_eft_valid


def _assemble_cp_report(
    m_R_t: tuple[float, float, float],
    gam_t: tuple[float, float, float],
    h_full: np.ndarray,
    eps_full: np.ndarray,
    *,
    v_ew_gev: float,
    m_nu_light_ev: Sequence[float] | None,
    m_delta_l_gev: float | None,
    type_ii_eft_valid: bool,
    eps_1_eft_override: dict[str, float] | None = None,
) -> FlavoredCPAsymmetryReport:
    flavors = ("e", "mu", "tau")
    m_star_ev = equilibrium_neutrino_mass_ev(v_ew_gev=v_ew_gev)
    m_tilde_1_ev = {
        fl: float((abs(h_full[a, 0]) ** 2) * (v_ew_gev ** 2) / max(m_R_t[0], 1e-30) * 1e9)
        for a, fl in enumerate(flavors)
    }
    K_1_flav = {fl: m_tilde_1_ev[fl] / m_star_ev for fl in flavors}
    K_2_flav = {
        fl: float((abs(h_full[a, 1]) ** 2) * (v_ew_gev ** 2) / max(m_R_t[1], 1e-30) * 1e9) / m_star_ev
        for a, fl in enumerate(flavors)
    }
    min_split = min(
        abs(m_R_t[1] - m_R_t[0]) / max(m_R_t[0], 1e-30),
        abs(m_R_t[2] - m_R_t[0]) / max(m_R_t[0], 1e-30),
    )
    di_bound: float | None = None
    if m_nu_light_ev is not None and len(m_nu_light_ev) == 3:
        dm_max_gev = (max(m_nu_light_ev) - min(m_nu_light_ev)) * 1e-9
        di_bound = float(3.0 * m_R_t[0] * dm_max_gev / (16.0 * math.pi * (v_ew_gev ** 2)))
    eps_1_map = {fl: float(eps_full[0, a]) for a, fl in enumerate(flavors)}
    return FlavoredCPAsymmetryReport(
        m_R_gev=m_R_t,
        gamma_R_gev=gam_t,
        h_dirac_mass_basis=h_full,
        eps_matrix=eps_full,
        eps_1_by_flavor=eps_1_map,
        eps_1_total=float(np.sum(eps_full[0])),
        eps_2_by_flavor={fl: float(eps_full[1, a]) for a, fl in enumerate(flavors)},
        eps_2_total=float(np.sum(eps_full[1])),
        eps_1_eft_by_flavor=eps_1_eft_override if eps_1_eft_override is not None else dict(eps_1_map),
        m_tilde_1_by_flavor_ev=m_tilde_1_ev,
        K_1_by_flavor=K_1_flav,
        K_1_total=float(sum(K_1_flav.values())),
        K_2_by_flavor=K_2_flav,
        K_2_total=float(sum(K_2_flav.values())),
        is_resonant_regime=(min_split < 0.05),
        davidson_ibarra_bound=di_bound,
        m_delta_l_gev=m_delta_l_gev,
        type_ii_eft_valid=type_ii_eft_valid,
    )


def compute_flavored_cp_asymmetries(
    Y_e: np.ndarray,
    Y_nu: np.ndarray,
    M_R_gev: np.ndarray,
    *,
    v_ew_gev: float = 174.104,
    m_nu_light_ev: Sequence[float] | None = None,
    M_L_gev: np.ndarray | None = None,
    m_delta_l_gev: float | None = None,
) -> FlavoredCPAsymmetryReport:
    """
    Rotate (Y_e, Y_nu, M_R[, M_L]) from the Spin(10) flavor basis into the exact
    charged-lepton & heavy-Majorana mass basis and compute flavored CP asymmetries
    eps_{i, alpha} (including exact Hambye-Senjanovic virtual Delta_L triplet loop
    when M_L_gev != 0) and washout parameters K_{i, alpha}.
    """
    if Y_e.shape != (3, 3) or M_R_gev.shape != (3, 3) or Y_nu.shape != (3, 3):
        raise ValueError(
            "Flavored 3-RHN leptogenesis expects (3, 3) Y_e, Y_nu, and M_R, "
            f"got {Y_e.shape}, {Y_nu.shape}, {M_R_gev.shape}."
        )
    if M_L_gev is not None and M_L_gev.shape != (3, 3):
        raise ValueError(
            f"Flavored 3-RHN leptogenesis expects (3, 3) M_L_gev when provided, got {M_L_gev.shape}."
        )

    m_R, gamma_R, h, eps_mat, type_ii_eft_valid = compute_active_rhn_cp_block(
        Y_e,
        Y_nu,
        M_R_gev,
        v_ew_gev=v_ew_gev,
        M_L_gev=M_L_gev,
        m_delta_l_gev=m_delta_l_gev,
    )
    diag_HR = np.maximum(np.real(np.sum(np.abs(h) ** 2, axis=0)), 1e-300)
    W_heavy_star = np.outer(h[:, 1], h[:, 1]) / m_R[1] + np.outer(h[:, 2], h[:, 2]) / m_R[2]
    flavors = ("e", "mu", "tau")
    eps_1_eft = {
        fl: float(
            -3.0 * m_R[0] / (16.0 * math.pi * diag_HR[0])
            * np.imag(np.conj(h[a, 0]) * np.dot(np.conj(h[:, 0]), W_heavy_star[a, :]))
        )
        for a, fl in enumerate(flavors)
    }
    return _assemble_cp_report(
        (float(m_R[0]), float(m_R[1]), float(m_R[2])),
        (float(gamma_R[0]), float(gamma_R[1]), float(gamma_R[2])),
        h,
        eps_mat,
        v_ew_gev=v_ew_gev,
        m_nu_light_ev=m_nu_light_ev,
        m_delta_l_gev=m_delta_l_gev,
        type_ii_eft_valid=type_ii_eft_valid,
        eps_1_eft_override=eps_1_eft,
    )


def extract_rg_cp_report(
    boundary: GUTYukawaBoundaryExport,
    rg_result: CoupledRGResult,
    *,
    m_nu_ev_ref: Sequence[float] | None,
    m_delta_l_gev: float | None,
) -> tuple[float, FlavoredCPAsymmetryReport, float]:
    """
    Evaluate N_1 leptogenesis at mu = M_1^+ (lowest active 1-RHN state when hierarchical
    M_2 / M_1 >= 3, or lowest multi-RHN state right above M_1 when quasi-degenerate)
    so Y_e, Y_{nu,1}, M_1, and W_nu (carrying RG-evolved N_2, N_3, and Type-II M_L)
    are all evaluated at the physical leptogenesis scale without falling back to 2e16 GeV.
    Returns ``(eval_mu_gev, cp_report, c_scattering_dl1)``.
    """
    if rg_result.hit_landau_pole:
        raise ValueError(
            "Refusing to extract leptogenesis CP asymmetries from an RG trajectory "
            "that hit a Landau pole or unphysical hierarchy."
        )
    states_by_n: dict[int, list[CoupledRGState]] = {1: [], 2: [], 3: []}
    for s in rg_result.states:
        if s.n_active_rhn in states_by_n:
            states_by_n[s.n_active_rhn].append(s)

    st_1 = states_by_n[1][-1] if states_by_n[1] else None
    st_2 = states_by_n[2][-1] if states_by_n[2] else None
    st_3 = states_by_n[3][-1] if states_by_n[3] else None

    if st_1 is None and st_2 is None and st_3 is None:
        cp = compute_flavored_cp_asymmetries(
            boundary.Y_e,
            boundary.Y_nu,
            boundary.M_R_gev,
            v_ew_gev=boundary.v_ew_gev,
            m_nu_light_ev=m_nu_ev_ref,
            M_L_gev=boundary.M_L_gev,
            m_delta_l_gev=m_delta_l_gev,
        )
        return float(rg_result.states[0].mu_gev) if rg_result.states else 2.0e16, cp, 0.20

    def _c_scatt(st: CoupledRGState) -> float:
        yt_sq = float(np.linalg.svd(st.Y_u, compute_uv=False)[0] ** 2)
        return (3.0 * yt_sq + 1.5 * (st.g2 ** 2) + 0.5 * (st.g1 ** 2)) / (math.pi ** 2)

    m_th_desc = sorted((ev.threshold_mu_gev for ev in rg_result.thresholds), reverse=True)
    ref_multi = st_2 if st_2 is not None else st_3
    quasi_degenerate = False
    if ref_multi is not None:
        _, m_multi = checked_takagi(ref_multi.M_R)
        if m_multi.size >= 2 and float(m_multi[1]) < 3.0 * max(float(m_multi[0]), 1e-30):
            quasi_degenerate = True

    if st_1 is None or quasi_degenerate:
        use_st3 = st_3 is not None and st_2 is None
        if st_3 is not None and st_2 is not None:
            _, m_three = checked_takagi(st_3.M_R)
            use_st3 = float(m_three[2]) < 3.0 * max(float(m_three[0]), 1e-30)
        st_eval = st_3 if use_st3 else (st_2 if st_2 is not None else st_3)
        if st_eval is None:
            # Never rely on a bare assert (stripped under `python -O`): fail closed.
            raise ValueError("No valid RG state available for CP-asymmetry evaluation (all candidates None).")
        if st_eval.n_active_rhn == 3:
            cp3 = compute_flavored_cp_asymmetries(
                st_eval.Y_e,
                st_eval.Y_nu,
                st_eval.M_R,
                v_ew_gev=boundary.v_ew_gev,
                m_nu_light_ev=m_nu_ev_ref,
                M_L_gev=-(boundary.v_ew_gev ** 2) * st_eval.W_nu,
                m_delta_l_gev=m_delta_l_gev,
            )
            return st_eval.mu_gev, cp3, _c_scatt(st_eval)
        m2, gam2, h2, eps2, t2_ok = compute_active_rhn_cp_block(
            st_eval.Y_e,
            st_eval.Y_nu,
            st_eval.M_R,
            v_ew_gev=boundary.v_ew_gev,
            M_L_gev=-(boundary.v_ew_gev ** 2) * st_eval.W_nu,
            m_delta_l_gev=None,
        )
        m3_val = m_th_desc[0] if m_th_desc else max(float(m2[1]) * 10.0, float(m2[1]))
        h_full = np.zeros((3, 3), dtype=np.complex128)
        h_full[:, :2] = h2
        eps_full = np.zeros((3, 3), dtype=np.float64)
        eps_full[:2, :] = eps2
        return (
            st_eval.mu_gev,
            _assemble_cp_report(
                (float(m2[0]), float(m2[1]), float(m3_val)),
                (float(gam2[0]), float(gam2[1]), 0.0),
                h_full,
                eps_full,
                v_ew_gev=boundary.v_ew_gev,
                m_nu_light_ev=m_nu_ev_ref,
                m_delta_l_gev=m_delta_l_gev,
                type_ii_eft_valid=t2_ok,
            ),
            _c_scatt(st_eval),
        )

    m1_arr, gam1_arr, h1_arr, eps1_arr, t2_ok = compute_active_rhn_cp_block(
        st_1.Y_e,
        st_1.Y_nu,
        st_1.M_R,
        v_ew_gev=boundary.v_ew_gev,
        M_L_gev=-(boundary.v_ew_gev ** 2) * st_1.W_nu,
        m_delta_l_gev=None,
    )
    h_full = np.zeros((3, 3), dtype=np.complex128)
    h_full[:, 0] = h1_arr[:, 0]
    eps_full = np.zeros((3, 3), dtype=np.float64)
    eps_full[0, :] = eps1_arr[0, :]

    m1_val, gam1_val = float(m1_arr[0]), float(gam1_arr[0])
    m2_val = m_th_desc[1] if len(m_th_desc) >= 2 else (m_th_desc[0] if m_th_desc else m1_val * 10.0)
    m3_val = m_th_desc[0] if m_th_desc else m2_val * 10.0
    gam2_val, gam3_val = 0.0, 0.0

    if st_2 is not None:
        m2_arr, gam2_arr, h2_arr, eps2_arr, _ = compute_active_rhn_cp_block(
            st_2.Y_e,
            st_2.Y_nu,
            st_2.M_R,
            v_ew_gev=boundary.v_ew_gev,
            M_L_gev=-(boundary.v_ew_gev ** 2) * st_2.W_nu,
            m_delta_l_gev=None,
        )
        m2_val, gam2_val = float(m2_arr[1]), float(gam2_arr[1])
        h_full[:, 1] = h2_arr[:, 1]
        eps_full[1, :] = eps2_arr[1, :]
    if st_3 is not None:
        m3_arr, gam3_arr, h3_arr, eps3_arr, _ = compute_active_rhn_cp_block(
            st_3.Y_e,
            st_3.Y_nu,
            st_3.M_R,
            v_ew_gev=boundary.v_ew_gev,
            M_L_gev=-(boundary.v_ew_gev ** 2) * st_3.W_nu,
            m_delta_l_gev=m_delta_l_gev,
        )
        m3_val, gam3_val = float(m3_arr[2]), float(gam3_arr[2])
        h_full[:, 2] = h3_arr[:, 2]
        eps_full[2, :] = eps3_arr[2, :]
        if st_2 is None:
            m2_val, gam2_val = float(m3_arr[1]), float(gam3_arr[1])
            h_full[:, 1] = h3_arr[:, 1]
            eps_full[1, :] = eps3_arr[1, :]

    cp_rep = _assemble_cp_report(
        (m1_val, m2_val, m3_val),
        (gam1_val, gam2_val, gam3_val),
        h_full,
        eps_full,
        v_ew_gev=boundary.v_ew_gev,
        m_nu_light_ev=m_nu_ev_ref,
        m_delta_l_gev=m_delta_l_gev,
        type_ii_eft_valid=t2_ok,
    )
    return st_1.mu_gev, cp_rep, _c_scatt(st_1)
