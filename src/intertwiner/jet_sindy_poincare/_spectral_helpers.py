from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

MAX_STEP_NORM = 4.0

# Stop a pathological, non-stationary frame from requesting billions of QR
# factorizations in a single frozen interval. Never report a partial spectrum.
_MAX_QR_STEPS = 65_536


def _scaled_transition(generator: np.ndarray) -> tuple[np.ndarray, int]:
    """Build exp(generator / count), keeping each QR step well conditioned.

    Starting with ||generator / count||₂ <= 4 bounds both the exponential
    and its inverse by exp(4). Recover larger steps by squaring only while
    both bounds hold. This lets skew and shear flows take much larger steps
    than a bound based solely on the norm of the Jacobian would allow.
    """
    size = float(np.linalg.norm(generator, ord=2))
    if not math.isfinite(size):
        raise FloatingPointError("Non-finite tangent generator norm")
    levels = math.ceil(math.log2(max(1.0, size / MAX_STEP_NORM)))
    transition = np.asarray(expm(np.ldexp(generator, -levels)), dtype=np.float64)
    while levels:
        candidate = transition @ transition
        singular = np.linalg.svd(candidate, compute_uv=False)
        if singular[0] > math.exp(MAX_STEP_NORM) or singular[-1] < math.exp(-MAX_STEP_NORM):
            break
        transition = candidate
        levels -= 1
    return transition, 1 << levels


def propagate_stiff_schur_qr(
    Q: np.ndarray,
    J_mid: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Apply exp(dt * J_mid) to a tangent frame via repeated exponential QR.

    Retain the historical helper name for callers. Each QR contributes its
    log diagonal because the product of the R factors is upper triangular.
    The full transition retains shear, rotations and Jordan block terms.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        generator = dt * J_mid
    if not (np.all(np.isfinite(generator)) and np.all(np.isfinite(Q))):
        return None

    # In the coordinate frame, an upper triangular generator exponentiates
    # to an upper triangular R with positive diagonal. Keep widely separated
    # rates exactly, even when exp(slow_rate / count) would round to one.
    if not np.any(np.tril(generator, -1)) and np.array_equal(Q, np.eye(len(Q))):
        return Q.copy(), np.diag(generator).copy()

    # A common scalar rate commutes with the residual flow and contributes
    # directly in log space, even when its exponential is unrepresentable.
    diagonal = np.diag(generator)
    shift = float(np.clip(0.0, diagonal.min(), diagonal.max()))
    np.fill_diagonal(generator, diagonal - shift)
    transition, count = _scaled_transition(generator)
    frame = Q
    logs = np.zeros(len(Q), dtype=np.float64)
    compensation = np.zeros_like(logs)
    for index in range(count):
        if index >= _MAX_QR_STEPS:
            raise FloatingPointError("Stiff tangent QR exceeds step budget, refine the time grid")
        next_frame, upper = np.linalg.qr(transition @ frame)
        pivots = np.diag(upper)
        if not np.all(np.isfinite(pivots)) or np.any(pivots == 0.0):
            return None
        next_frame *= np.sign(pivots)
        increments = np.log(np.abs(pivots))
        # A fixed frame repeats the same triangular factor on every step.
        if np.array_equal(next_frame, frame):
            logs += (count - index) * increments
            break
        frame = next_frame
        # Kahan accumulation keeps small increments across long QR products.
        corrected = increments - compensation
        updated = logs + corrected
        compensation = (updated - logs) - corrected
        logs = updated
    logs += shift
    if not np.all(np.isfinite(logs)):
        return None
    return frame, logs


def filter_resdmd_eigenmodes(
    Psi_0: np.ndarray,
    Psi_1: np.ndarray,
    K: np.ndarray,
    *,
    dt_mean: float,
    max_modes: int,
    resdmd_max_residual: float = 0.25,
) -> list[tuple[float, float]]:
    """
    Colbrook ResDMD (2023/2024) residual-filtered continuous-time Koopman eigenvalues.

    For each EDMD eigenpair ``(mu_k, v_k)`` of ``K``, computes the exact snapshot-space
    relative residual ``res_k = ||Psi_1 v_k - mu_k Psi_0 v_k||_2 / ||Psi_0 v_k||_2``
    without forming squared normal-equation Gram matrices, rejecting spectrally polluted
    modes with ``res_k > resdmd_max_residual`` as well as Nyquist-aliased negative-real
    discrete eigenvalues.
    """
    eigs_disc, vecs_disc = np.linalg.eig(K)
    cont: list[tuple[float, float]] = []
    for k in range(len(eigs_disc)):
        mu_k = complex(eigs_disc[k])
        if abs(mu_k) < 1e-12:
            continue
        if mu_k.real < 0.0 and abs(mu_k.imag) < 1e-10 * max(1.0, abs(mu_k.real)):
            continue
        v_k = vecs_disc[:, k]
        phi_0 = Psi_0 @ v_k
        den = float(np.linalg.norm(phi_0))
        if (not math.isfinite(den)) or den <= 1e-12:
            continue
        phi_1 = Psi_1 @ v_k
        res_k = float(np.linalg.norm(phi_1 - mu_k * phi_0)) / den
        if (not math.isfinite(res_k)) or res_k > resdmd_max_residual:
            continue
        lam = np.log(mu_k) / dt_mean
        if not (math.isfinite(lam.real) and math.isfinite(lam.imag)):
            continue
        re_val = 0.0 if abs(lam.real) < 1e-10 else float(lam.real)
        im_val = 0.0 if abs(lam.imag) < 1e-10 else float(lam.imag)
        cont.append((re_val, im_val))

    cont.sort(key=lambda z: (round(abs(z[0]), 6), round(abs(z[1]), 6), -z[1]))
    return cont[:max_modes]
