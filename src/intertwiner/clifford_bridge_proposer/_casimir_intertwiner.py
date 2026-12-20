from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

import sympy as sp
from sympy.polys.matrices import DomainMatrix

_MAX_INTERTWINER_VARS = 400


def _solve_intertwiner_nullspace_exact(
    rho_mats: Sequence[sp.Matrix],
    ad_mats: Sequence[sp.Matrix],
    d: int,
    n_indep: int,
) -> list[sp.Matrix]:
    """
    Solve the exact rational intertwining system
        (I_d (x) rho_a + ad_a (x) I_{n_indep}) vec(U) = 0   for a = 0..d-1
    using incremental sparse DomainMatrix nullspace intersection over QQ,
    avoiding dense (d^2 * n_indep) x (d * n_indep) SymPy matrix blowup.
    """
    n_vars = d * n_indep
    if n_vars == 0 or n_vars > _MAX_INTERTWINER_VARS:
        return []

    V = DomainMatrix.eye(n_vars, sp.QQ)
    for a in range(d):
        if V.shape[1] == 0:
            return []
        rho_a = rho_mats[a]
        ad_a = ad_mats[a]
        rows_dict: dict[int, dict[int, object]] = {}
        # Collect sparse non-zero entries of I_d (x) rho_a + ad_a (x) I_{n_indep}
        for c in range(d):
            base_r = c * n_indep
            for r_idx in range(n_indep):
                row_idx = base_r + r_idx
                row_map: dict[int, object] = {}
                for j in range(n_indep):
                    val_rho = rho_a[r_idx, j]
                    if val_rho != 0:
                        col_idx = base_r + j
                        row_map[col_idx] = sp.QQ(int(val_rho.p), int(val_rho.q))
                for k in range(d):
                    val_ad = ad_a[c, k]
                    if val_ad != 0:
                        col_idx = k * n_indep + r_idx
                        prev = row_map.get(col_idx)
                        q_val = sp.QQ(int(val_ad.p), int(val_ad.q))
                        updated = q_val if prev is None else prev + q_val
                        if updated == 0:
                            row_map.pop(col_idx, None)
                        else:
                            row_map[col_idx] = updated
                if row_map:
                    rows_dict[row_idx] = row_map
        if not rows_dict:
            continue
        B_a = DomainMatrix(rows_dict, (n_vars, n_vars), sp.QQ)
        M_a = B_a * V
        K_a = M_a.nullspace().transpose()
        V = V * K_a

    if V.shape[1] == 0:
        return []
    V_mat = V.to_Matrix()
    return [V_mat.col(j) for j in range(V_mat.cols)]


def _poly_to_monomial_dict(expr: sp.Expr, syms: Sequence[sp.Symbol]) -> dict[tuple[int, ...], Fraction]:
    poly = sp.Poly(sp.expand(expr), *syms, domain=sp.QQ)
    return {
        exp: Fraction(int(c.numerator), int(c.denominator))
        for exp, c in poly.as_dict().items()
    }
