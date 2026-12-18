from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
import torch

from intertwiner._contracts import GUTYukawaBoundaryExport
from intertwiner.rg_gauge_yukawa import takagi_factorization
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    FlavorObservables,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
)

# =============================================================================
# PART B: Amortized Spin(10) Yukawa Forward-Inverse Generator & Flow Prior
# =============================================================================

LEGACY_CONDITION_DIM = 20
CONDITION_DIM = 24
BINARY_CONDITION_INDICES: tuple[int, ...] = (18, 19, 20, 21, 22, 23)
DEFAULT_SIGN_SECTOR: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)


def _parse_sign_bit(val: object) -> float:
    """Validate a finite numeric sign indicator (rejecting bool/str/NaN) and map to +/-1.0."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected numeric sign indicator, got {type(val).__name__}: {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Sign indicator must be finite, got {val!r}.")
    return 1.0 if fval >= 0.0 else -1.0


def align_condition_array(
    cond: np.ndarray,
    *,
    target_dim: int = CONDITION_DIM,
    sign_sector: Sequence[float] | None = None,
) -> np.ndarray:
    """Align legacy 20-D or sign-conditioned 24-D condition vectors to `target_dim`."""
    arr = np.asarray(cond, dtype=np.float64).reshape(-1)
    if arr.shape[0] == target_dim:
        return arr
    if arr.shape[0] == LEGACY_CONDITION_DIM and target_dim == CONDITION_DIM:
        if (
            sign_sector is not None
            and not isinstance(sign_sector, (str, bytes))
            and len(sign_sector) == 4
        ):
            signs = np.asarray([_parse_sign_bit(v) for v in sign_sector], dtype=np.float64)
        else:
            signs = np.asarray(DEFAULT_SIGN_SECTOR, dtype=np.float64)
        return np.concatenate([arr, signs], axis=0)
    if arr.shape[0] == CONDITION_DIM and target_dim == LEGACY_CONDITION_DIM:
        return arr[:LEGACY_CONDITION_DIM].copy()
    raise ValueError(f"Cannot align condition vector of length {arr.shape[0]} to {target_dim}.")

def _parse_ordering_from_label(label: str) -> NeutrinoOrdering | None:
    """
    Parse neutrino mass ordering ('NO' or 'IO') from delimited config labels.

    Returns None when the label carries no explicit ordering token: NO/IO must be
    explicit, so callers must never silently default to 'NO'.
    """
    tokens = re.split(r"[^A-Z0-9]+", label.upper())
    if "IO" in tokens or "INVERTED" in tokens:
        return "IO"
    if "NO" in tokens:
        return "NO"
    return None

class TextureParameterCodec:
    """
    Lossless bijection between BatchedSpin10YukawaTexture active parameters
    (requires_grad=True) and flat FP64 vectors theta in R^{D_theta}.
    """

    _SPEC_CACHE: dict[
        tuple[TextureMode, bool],
        tuple[tuple[tuple[str, tuple[int, ...], int], ...], int, tuple[str, ...]],
    ] = {}

    def __init__(
        self,
        extractor: DifferentiableSpin10MassExtractor,
        *,
        mode: TextureMode = "M1_10_126",
        include_type_ii: bool = False,
    ) -> None:
        self.mode = mode
        self.include_type_ii = include_type_ii
        cache_key = (mode, bool(include_type_ii))
        cached = self._SPEC_CACHE.get(cache_key)
        if cached is None:
            probe = BatchedSpin10YukawaTexture(
                extractor, batch_size=1, mode=mode, include_type_ii=include_type_ii
            )
            specs: tuple[tuple[str, tuple[int, ...], int], ...] = tuple(
                (name, tuple(p.shape[1:]), int(p[0].numel()))
                for name, p in probe.named_parameters()
                if p.requires_grad
            )
            dim = sum(sz for _, _, sz in specs)
            names = tuple(name for name, _, _ in specs)
            cached = (specs, dim, names)
            self._SPEC_CACHE[cache_key] = cached
        self.param_specs, self.dim, self.param_names = cached

    def pack(self, model: BatchedSpin10YukawaTexture) -> torch.Tensor:
        """Pack active model parameters into shape (B, D_theta) float64."""
        B = model.batch_size
        p_map = dict(model.named_parameters())
        chunks = [p_map[name].detach().reshape(B, -1) for name, _, _ in self.param_specs]
        return torch.cat(chunks, dim=-1)

    def unpack_into(self, model: BatchedSpin10YukawaTexture, theta: torch.Tensor) -> None:
        """Load flat tensor theta of shape (B, D_theta) directly into `model`."""
        if theta.ndim == 1:
            theta = theta.unsqueeze(0)
        if theta.shape != (model.batch_size, self.dim):
            raise ValueError(f"Expected theta shape {(model.batch_size, self.dim)}, got {tuple(theta.shape)}.")
        p_map = dict(model.named_parameters())
        pos = 0
        with torch.no_grad():
            for name, tail_shape, sz in self.param_specs:
                sl = theta[:, pos : pos + sz].reshape((model.batch_size, *tail_shape))
                p_map[name].data.copy_(sl.to(device=p_map[name].device, dtype=p_map[name].dtype))
                pos += sz

def encode_observables_condition(
    obs: FlavorObservables,
    *,
    include_type_ii: bool = False,
    y126_diag_signs: torch.Tensor | None = None,
    vL_sign: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Encode batched FlavorObservables + discrete M3 Sylvester sign sector into a
    smooth, scale-balanced 24-D FP64 condition vector c for ConditionalYukawaFlowPrior.
    """
    eps = 1e-18
    ord_sign = 1.0 if obs.ordering == "NO" else -1.0
    t2_flag = 1.0 if include_type_ii else 0.0
    B_shape = obs.ckm_s12.shape
    dev = obs.ckm_s12.device

    if y126_diag_signs is None:
        s_y126 = torch.ones((*B_shape, 3), dtype=torch.float64, device=dev)
    else:
        s_raw = y126_diag_signs.to(device=dev, dtype=torch.float64)
        s_y126 = torch.where(
            torch.isfinite(s_raw),
            torch.where(s_raw >= 0.0, 1.0, -1.0),
            s_raw,
        ).reshape(*B_shape, 3)
    if (not include_type_ii) or vL_sign is None:
        s_vl = torch.ones((*B_shape, 1), dtype=torch.float64, device=dev)
    else:
        vl_raw = vL_sign.to(device=dev, dtype=torch.float64)
        s_vl = torch.where(
            torch.isfinite(vl_raw),
            torch.where(vl_raw >= 0.0, 1.0, -1.0),
            vl_raw,
        ).reshape(*B_shape, 1)

    parts = [
        torch.log10(torch.clamp(obs.m_u_gev, min=eps)),                           # 3
        torch.log10(torch.clamp(obs.m_d_gev, min=eps)),                           # 3
        torch.log10(torch.clamp(obs.m_e_gev, min=eps)),                           # 3
        obs.ckm_s12.unsqueeze(-1),                                                # 1
        obs.ckm_s23.unsqueeze(-1),                                                # 1
        obs.ckm_s13.unsqueeze(-1),                                                # 1
        obs.ckm_delta_rad.unsqueeze(-1),                                          # 1 (4-quadrant CKM phase)
        torch.log10(torch.clamp(obs.dm21_sq_ev2, min=1e-20)).unsqueeze(-1),       # 1
        torch.log10(torch.clamp(obs.dm3l_sq_abs_ev2, min=1e-20)).unsqueeze(-1),   # 1
        obs.pmns_sin2_12.unsqueeze(-1),                                           # 1
        obs.pmns_sin2_23.unsqueeze(-1),                                           # 1
        obs.pmns_sin2_13.unsqueeze(-1),                                           # 1
        torch.full((*B_shape, 1), ord_sign, dtype=torch.float64, device=dev),     # 1
        torch.full((*B_shape, 1), t2_flag, dtype=torch.float64, device=dev),      # 1
        s_y126,                                                                   # 3
        s_vl,                                                                     # 1
    ]
    return torch.cat(parts, dim=-1)  # (..., 24)

def encode_gut_target_condition(
    target: GUTTargetBenchmarks,
    *,
    include_type_ii: bool = False,
    y126_diag_signs: Sequence[float] | None = None,
    vL_sign: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Encode a PDG/NuFIT 6.0 GUTTargetBenchmarks + sign sector into the 24-D condition vector."""
    dev = device or torch.device("cpu")
    ord_sign = 1.0 if target.ordering == "NO" else -1.0
    if (
        y126_diag_signs is not None
        and not isinstance(y126_diag_signs, (str, bytes))
        and len(y126_diag_signs) == 3
    ):
        s3 = [_parse_sign_bit(s) for s in y126_diag_signs]
    else:
        s3 = [1.0, 1.0, 1.0]
    svl = _parse_sign_bit(vL_sign) if include_type_ii else 1.0
    vals = [
        *(math.log10(max(m, 1e-18)) for m in target.m_u_gev),
        *(math.log10(max(m, 1e-18)) for m in target.m_d_gev),
        *(math.log10(max(m, 1e-18)) for m in target.m_e_gev),
        target.ckm_s12,
        target.ckm_s23,
        target.ckm_s13,
        target.ckm_delta_rad,
        math.log10(max(target.dm21_sq_ev2, 1e-20)),
        math.log10(max(abs(target.dm3l_sq_ev2), 1e-20)),
        target.pmns_sin2_12,
        target.pmns_sin2_23,
        target.pmns_sin2_13,
        ord_sign,
        1.0 if include_type_ii else 0.0,
        *s3,
        svl,
    ]
    return torch.tensor(vals, dtype=torch.float64, device=dev)

def _measure_canonical_vev_constants(
    extractor: DifferentiableSpin10MassExtractor,
) -> dict[str, complex]:
    """Measure exact Brauer-Weyl scalar normalization factors for all 6 neutral M1 VEVs."""
    dev = extractor.basis.device
    I3 = torch.eye(3, dtype=torch.complex128, device=dev).unsqueeze(0)
    with torch.no_grad():
        m_10u = extractor.extract(extractor.contract_multi_gen(Y10=I3, v10=extractor.v10_Hu.unsqueeze(0)))
        m_10d = extractor.extract(extractor.contract_multi_gen(Y10=I3, v10=extractor.v10_Hd.unsqueeze(0)))
        m_su = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_Su.unsqueeze(0)))
        m_sd = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_Sd.unsqueeze(0)))
        m_dr = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_DR.unsqueeze(0)))
        m_dl = extractor.extract(extractor.contract_multi_gen(Y126=I3, v126=extractor.v126_DL.unsqueeze(0)))
    return {
        "k_10u": complex(m_10u.M_u[0, 0, 0].item()),
        "k_10d": complex(m_10d.M_d[0, 0, 0].item()),
        "k_126u": complex(m_su.M_u[0, 0, 0].item()),
        "k_126d": complex(m_sd.M_d[0, 0, 0].item()),
        "k_126R": complex(m_dr.M_R[0, 0, 0].item()),
        "k_126L": complex(m_dl.M_L[0, 0, 0].item()),
    }

def invert_m1_boundary_to_theta(
    boundary: GUTYukawaBoundaryExport,
    extractor: DifferentiableSpin10MassExtractor,
    codec: TextureParameterCodec,
    *,
    vev_consts: dict[str, complex] | None = None,
    max_rel_err: float = 1e-2,
) -> torch.Tensor | None:
    """
    Exact closed-form inversion of a minimal M1_10_126 GUTYukawaBoundaryExport
    into a canonical BatchedSpin10YukawaTexture parameter vector theta (D_theta,):
      1. Separates 10_S and 126bar_S via exact Georgi-Jarlskog projections
         H_u = (3 M_u + M_nuD)/4, S_u = (M_u - M_nuD)/4, etc.
      2. Autonne-Takagi diagonalizes M_R / k_126R to restore diagonal positive Y_126.
      3. Verifies M1 proportionality, phase compatibility (real H_d/H_u and S_u/D_R
         ratios), Type-II compatibility, and post-clamp reconstruction accuracy.
      4. Fixes scaling gauge on the physical EW VEV unit sphere and packs via `codec`.
    Returns None if the boundary is not faithfully representable in M1_10_126.
    """
    if codec.mode != "M1_10_126":
        return None
    if float(np.linalg.norm(boundary.M_R_gev)) < 1e-12:
        return None

    k = vev_consts or _measure_canonical_vev_constants(extractor)
    v_ew = boundary.v_ew_gev

    M_u = v_ew * boundary.Y_u.astype(np.complex128)
    M_d = v_ew * boundary.Y_d.astype(np.complex128)
    M_e = v_ew * boundary.Y_e.astype(np.complex128)
    M_nuD = v_ew * boundary.Y_nu.astype(np.complex128)
    M_R = boundary.M_R_gev.astype(np.complex128)
    M_L = boundary.M_L_gev.astype(np.complex128)

    if not codec.include_type_ii and float(np.linalg.norm(M_L)) > 1e-15:
        return None

    # Reject textures with non-negligible antisymmetric (120_A) part
    for mat in (M_u, M_d, M_e, M_nuD):
        asym = float(np.linalg.norm(mat - mat.T)) / max(1e-15, float(np.linalg.norm(mat)))
        if asym > 1e-3:
            return None

    # Exact Takagi rotation putting M_R / k_126R into positive diagonal form
    C_R = 0.5 * ((M_R / k["k_126R"]) + (M_R / k["k_126R"]).T)
    U_tak, m_diag = takagi_factorization(C_R)
    if float(m_diag[0]) <= 1e-30:
        return None

    def _rot(A: np.ndarray) -> np.ndarray:
        R = U_tak.conj().T @ A @ U_tak.conj()
        return np.asarray(0.5 * (R + R.T), dtype=np.complex128)

    M_u_r, M_d_r, M_e_r, M_nu_r = _rot(M_u), _rot(M_d), _rot(M_e), _rot(M_nuD)
    M_R_r = _rot(M_R)
    M_L_r = _rot(M_L)

    H_u = 0.25 * (3.0 * M_u_r + M_nu_r) / k["k_10u"]
    H_d = 0.25 * (3.0 * M_d_r + M_e_r) / k["k_10d"]
    S_u = 0.25 * (M_u_r - M_nu_r) / k["k_126u"]
    S_d = 0.25 * (M_d_r - M_e_r) / k["k_126d"]

    D_R = np.diag(m_diag.astype(np.complex128))
    norm_DR_sq = float(np.sum(m_diag ** 2))
    norm_Hu_sq = float(np.sum(np.abs(H_u) ** 2))
    if norm_Hu_sq < 1e-30 or norm_DR_sq < 1e-30:
        return None

    # Gauge-fix unphysical U(1)_Y (alpha_Y) and U(1)_{B-L} (alpha_BL, post-Takagi) phases:
    #   (M_u, M_nuD) -> e^{i(aY-aBL)}, (M_d, M_e) -> e^{i(-aY-aBL)}, M_L -> e^{2i(aY-aBL)}, M_R fixed.
    # Choosing alpha_Y to make H_d/H_u real and alpha_BL to make S_u/D_R real preserves all observables.
    ratio_10d_over_10u_raw = complex(np.vdot(H_u, H_d) / norm_Hu_sq)
    ratio_su_over_R_raw = complex(np.vdot(D_R, S_u) / norm_DR_sq)

    alpha_y = (
        0.0
        if abs(ratio_10d_over_10u_raw) <= 1e-15
        or abs(ratio_10d_over_10u_raw.imag) <= 1e-12 * abs(ratio_10d_over_10u_raw)
        else 0.5 * math.atan2(ratio_10d_over_10u_raw.imag, ratio_10d_over_10u_raw.real)
    )
    ratio_su_mid = ratio_su_over_R_raw * complex(math.cos(alpha_y), math.sin(alpha_y))
    alpha_bl = (
        0.0
        if abs(ratio_su_mid) <= 1e-15 or abs(ratio_su_mid.imag) <= 1e-12 * abs(ratio_su_mid)
        else math.atan2(ratio_su_mid.imag, ratio_su_mid.real)
    )
    if alpha_y != 0.0 or alpha_bl != 0.0:
        ph_u = complex(math.cos(alpha_y - alpha_bl), math.sin(alpha_y - alpha_bl))
        ph_d = complex(math.cos(-alpha_y - alpha_bl), math.sin(-alpha_y - alpha_bl))
        ph_l = ph_u * ph_u
        M_u_r = ph_u * M_u_r
        M_nu_r = ph_u * M_nu_r
        M_d_r = ph_d * M_d_r
        M_e_r = ph_d * M_e_r
        M_L_r = ph_l * M_L_r
        H_u = ph_u * H_u
        H_d = ph_d * H_d
        S_u = ph_u * S_u
        S_d = ph_d * S_d

    ratio_10d_over_10u_c = complex(np.vdot(H_u, H_d) / norm_Hu_sq)
    ratio_su_over_R_c = complex(np.vdot(D_R, S_u) / norm_DR_sq)
    ratio_sd_over_R_c = complex(np.vdot(D_R, S_d) / norm_DR_sq)

    ratio_10d_over_10u = float(ratio_10d_over_10u_c.real)
    ratio_su_over_R = float(ratio_su_over_R_c.real)

    # Verify M1 matrix proportionality after U(1)_Y x U(1)_{B-L} gauge fixing
    norm_Hd = float(np.linalg.norm(H_d))
    if norm_Hd > 1e-12:
        res_Hd = float(np.linalg.norm(H_d - ratio_10d_over_10u * H_u)) / norm_Hd
        if res_Hd > max_rel_err:
            return None
    norm_Su = float(np.linalg.norm(S_u))
    if norm_Su > 1e-12:
        res_Su = float(np.linalg.norm(S_u - ratio_su_over_R * D_R)) / norm_Su
        if res_Su > max_rel_err:
            return None
    norm_Sd = float(np.linalg.norm(S_d))
    if norm_Sd > 1e-12:
        res_Sd = float(np.linalg.norm(S_d - ratio_sd_over_R_c * D_R)) / norm_Sd
        if res_Sd > max_rel_err:
            return None

    # Choose v_R inside the feasible range so both m_diag[0]/v_R >= exp(-16) and
    # m_diag[-1]/v_R <= exp(2) hold AND (s126_u^2 + s126_d_mag^2) <= 0.95 on the unit EW sphere,
    # keeping ew_norm == 1.0 identically without post-clamp drift on v_R or y126_diag.
    y126_min = math.exp(-16.0)
    y126_max = math.exp(2.0)
    v_R_lo = max(1e9, float(m_diag[-1]) / (0.85 * y126_max))
    v_R_hi = min(10.0 ** 16.5, float(m_diag[0]) / (1.15 * y126_min))
    r126_sq = (ratio_su_over_R ** 2 + abs(ratio_sd_over_R_c) ** 2) / (v_ew ** 2)
    v_R_hi_sphere = min(v_R_hi, math.sqrt(0.95 / r126_sq)) if r126_sq > 0.0 else v_R_hi

    if v_R_lo <= v_R_hi_sphere:
        v_R = min(v_R_hi_sphere, max(v_R_lo, float(m_diag[-1]) / 0.2))
        y126_diag = np.clip(m_diag / v_R, y126_min, y126_max)
        s126_u = (ratio_su_over_R * v_R) / v_ew
        s126_d_c = (ratio_sd_over_R_c * v_R) / v_ew
        s126_d_mag = abs(s126_d_c)
        s126_d_ph = float(np.angle(s126_d_c)) if s126_d_mag > 1e-14 else 0.0
        rem_10_sq = max(1e-6, 1.0 - (s126_u ** 2 + s126_d_mag ** 2))
        s10_u = math.sqrt(rem_10_sq / (1.0 + ratio_10d_over_10u ** 2))
        s10_d = s10_u * ratio_10d_over_10u
        Y10_rec = H_u / (v_ew * s10_u)
    else:
        y10_scale = max(float(np.max(np.abs(H_u))) / (0.85 * v_ew), 1e-8)
        v10_u = float(np.max(np.abs(H_u))) / y10_scale
        s10_u = v10_u / v_ew
        s10_d = s10_u * ratio_10d_over_10u
        Y10_rec = H_u / v10_u
        if v_R_lo <= v_R_hi:
            v_R = min(v_R_hi, max(v_R_lo, float(m_diag[-1]) / 0.2))
        else:
            v_R = max(1e9, min(10.0 ** 16.5, math.sqrt(float(m_diag[0]) * float(m_diag[-1])) / math.exp(-7.0)))
        y126_diag = np.clip(m_diag / v_R, y126_min, y126_max)
        s126_u = (ratio_su_over_R * v_R) / v_ew
        s126_d_c = (ratio_sd_over_R_c * v_R) / v_ew
        s126_d_mag = abs(s126_d_c)
        s126_d_ph = float(np.angle(s126_d_c)) if s126_d_mag > 1e-14 else 0.0
        ew_norm = math.sqrt(s10_u ** 2 + s10_d ** 2 + s126_u ** 2 + s126_d_mag ** 2)
        if ew_norm > 1e-15:
            s10_u /= ew_norm
            s10_d /= ew_norm
            s126_u /= ew_norm
            s126_d_mag /= ew_norm
            Y10_rec = Y10_rec * ew_norm
            y126_diag = np.clip(y126_diag * ew_norm, y126_min, y126_max)
            v_R = v_R / ew_norm

    dev = extractor.basis.device
    single = BatchedSpin10YukawaTexture(
        extractor, batch_size=1, mode="M1_10_126", include_type_ii=codec.include_type_ii, v_ew_gev=v_ew
    ).to(dev)
    with torch.no_grad():
        single.log_y126_diag[0] = torch.tensor(np.log(y126_diag), dtype=torch.float64, device=dev)
        y10_6 = [Y10_rec[0, 0], Y10_rec[1, 1], Y10_rec[2, 2], Y10_rec[0, 1], Y10_rec[0, 2], Y10_rec[1, 2]]
        single.y10_re[0] = torch.tensor([z.real for z in y10_6], dtype=torch.float64, device=dev)
        single.y10_im[0] = torch.tensor([z.imag for z in y10_6], dtype=torch.float64, device=dev)
        single.v10_u_scale[0] = s10_u
        single.v10_d_scale[0] = s10_d
        single.v126_u_scale[0] = s126_u
        single.v126_d_scale[0] = s126_d_mag
        single.v126_d_phase[0] = s126_d_ph
        single.log10_vR[0] = math.log10(max(1e-30, v_R))
        if codec.include_type_ii:
            C_L = M_L_r / k["k_126L"]
            norm_CL = float(np.linalg.norm(C_L))
            if norm_CL < 1e-18:
                # Set to BatchedSpin10YukawaTexture's lower clamp floor (-14.0 -> 1e-14 GeV)
                # so vanishing M_L never inherits the -10.5 constructor default (~0.03 eV).
                single.log10_vL[0] = -14.0
                single.vL_phase[0] = 0.0
            else:
                ratio_L_over_R_c = complex(np.vdot(D_R, C_L) / norm_DR_sq)
                res_CL = float(np.linalg.norm(C_L - ratio_L_over_R_c * D_R)) / norm_CL
                if res_CL > max_rel_err:
                    return None
                vL_c = ratio_L_over_R_c * v_R
                if abs(vL_c) <= 1e-15:
                    single.log10_vL[0] = -14.0
                    single.vL_phase[0] = 0.0
                else:
                    single.log10_vL[0] = math.log10(max(1e-14, min(1e-6, abs(vL_c))))
                    single.vL_phase[0] = float(np.angle(vL_c))

        # Post-clamp reconstruction audit: verify fermion matrices, per-eigenvalue M_R,
        # and seesaw M_nu_light_ev so hierarchical clipping never passes silently.
        rec_masses = single()
        rec_mr = rec_masses.M_R[0].cpu().numpy()
        checks: list[tuple[np.ndarray, np.ndarray]] = [
            (M_u_r, rec_masses.M_u[0].cpu().numpy()),
            (M_d_r, rec_masses.M_d[0].cpu().numpy()),
            (M_e_r, rec_masses.M_e[0].cpu().numpy()),
            (M_nu_r, rec_masses.M_nu_D[0].cpu().numpy()),
            (M_R_r, rec_mr),
        ]
        if codec.include_type_ii and float(np.linalg.norm(M_L_r)) > 1e-15:
            checks.append((M_L_r, rec_masses.M_L[0].cpu().numpy()))
        for ref_mat, rec_mat in checks:
            ref_norm = float(np.linalg.norm(ref_mat))
            if ref_norm > 1e-15:
                rel = float(np.linalg.norm(rec_mat - ref_mat)) / ref_norm
                if not math.isfinite(rel) or rel > max_rel_err:
                    return None

        # Per-eigenvalue M_R check (catches light M_R1 clipping hidden by large M_R3)
        s_mr_ref = np.linalg.svd(M_R_r, compute_uv=False)[::-1]
        s_mr_rec = np.linalg.svd(rec_mr, compute_uv=False)[::-1]
        for s_ref_i, s_rec_i in zip(s_mr_ref, s_mr_rec, strict=True):
            if s_ref_i > 1e-30:
                if abs(float(s_rec_i) - float(s_ref_i)) / float(s_ref_i) > max_rel_err:
                    return None

        # Seesaw M_nu_light_ev check
        U_r, s_r, Vh_r = np.linalg.svd(M_R_r)
        s_inv = s_r / (s_r * s_r + 1e-12)
        M_R_inv_ref = (Vh_r.conj().T * s_inv[np.newaxis, :]) @ U_r.conj().T
        M_nu_ref_ev = 1e9 * 0.5 * ((M_L_r - M_nu_r @ M_R_inv_ref @ M_nu_r.T) + (M_L_r - M_nu_r @ M_R_inv_ref @ M_nu_r.T).T)
        ref_nu_norm = float(np.linalg.norm(M_nu_ref_ev))
        if ref_nu_norm > 1e-12:
            rec_nu_ev = rec_masses.M_nu_light_ev[0].cpu().numpy()
            if float(np.linalg.norm(rec_nu_ev - M_nu_ref_ev)) / ref_nu_norm > max_rel_err:
                return None

    return codec.pack(single)[0]
