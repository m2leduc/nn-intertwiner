"""Independent matching of gauge operators I–III in Nath & Fileviez Pérez, hep-ph/0601023.

Only fixed expressions enter Cadabra. No imports from the production package or SymPy.
"""
from __future__ import annotations

import cadabra2 as c

__all__ = ["derive_coefficients"]

# Cadabra looks up this name in the calling module. Keep our properties local.
__cdbkernel__ = c.Kernel(True)
c.Indices(c.Ex("{i,j,k}"), c.Ex("Colour"))
c.Indices(c.Ex("{a,b}"), c.Ex("Weak"))
c.AntiSymmetric(c.Ex("eps_{i j k}"))
c.AntiSymmetric(c.Ex("weak_{a b}"))
c.ImaginaryI(c.Ex("I"))

# U,D,E are conjugate singlet fields. Q,P and N,L are the upper/lower
# quark and lepton doublet entries. Suffixes a,b denote the two Weyl components.
_COMPONENTS = c.Ex("{Ua,Ub,Da,Db,Ea,Eb,Qa,Qb,Pa,Pb,La,Lb,Na,Nb}")
c.AntiCommuting(_COMPONENTS)
c.SortOrder(_COMPONENTS)


def _exchange() -> int:
    """Eliminate a complex heavy vector at tree level, in units of g²/(2 M²)."""
    lagrangian = c.Ex("M M X Y + h (X J + Y K)")
    # X,Y are conjugate vector fields, J,K their Grassmann-even current sources.
    c.substitute(lagrangian, c.Ex("X -> -h K / (M M)"))
    c.substitute(lagrangian, c.Ex("Y -> -h J / (M M)"))
    c.distribute(lagrangian)
    c.sort_product(lagrangian)
    c.collect_factors(lagrangian)
    c.collect_terms(lagrangian)
    c.substitute(lagrangian, c.Ex("h**2 -> g**2/2"))
    residual = lagrangian + c.Ex("J K g**2 / (2 M**2)")
    c.sort_product(residual)
    c.collect_terms(residual)
    if residual != c.Ex("0"):
        raise ArithmeticError(f"Unexpected heavy-vector matching residual: {residual}")
    return -1


def _current(x: str, y: str) -> tuple[str, ...]:
    """Components of x bar-sigma^mu y, with bar-sigma = (1, -Pauli)."""
    return (
        f"({x}a {y}a + {x}b {y}b)",
        f"(-{x}a {y}b - {x}b {y}a)",
        f"(I {x}a {y}b - I {x}b {y}a)",
        f"(-{x}a {y}a + {x}b {y}b)",
    )


def _reduce(expr: c.Ex) -> c.Ex:
    c.distribute(expr)
    c.sort_product(expr)
    c.canonicalise(expr)
    c.collect_terms(expr)
    return expr


def _project(fields: str, colour: str, weak: str, scalar: str) -> int:
    """Compare all Grassmann monomials against a nonzero scalar-current basis."""
    x, y, z, w = tuple(fields)
    pairs = zip(_current(x, y), _current(z, w), strict=True)
    contraction = " - ".join(f"{left} {right}" for left, right in pairs)
    vector = _reduce(c.Ex(f"eps_{{{colour}}} weak_{{{weak}}} ({contraction})"))
    r, s, t, u = tuple(scalar)
    basis = _reduce(c.Ex(
        f"eps_{{i j k}} weak_{{a b}} ({r}a {s}b - {r}b {s}a) ({t}a {u}b - {t}b {u}a)"
    ))
    if basis == c.Ex("0") or vector == c.Ex("0"):
        raise ArithmeticError(f"Vacuous spinor projection for {fields}")
    for factor in (2, -2):
        if _reduce(vector - c.Ex(str(factor)) * basis) == c.Ex("0"):
            return factor
    raise ArithmeticError(f"Failed scalar projection for {fields}: {vector}")


def derive_coefficients() -> dict[str, int]:
    """Signed scalar coefficients in units of g²/M² for each exchanged boson."""
    # Eqs. (12)–(14). Relabel colour to the same external ordering for each pair.
    # In III the weak indices on Q and L are reversed relative to II.
    operators = {
        "I_up": ("UQEP", "i j k", "a b", "UEQP"),
        "I_down": ("UPEQ", "i k j", "b a", "UEQP"),
        "II_charged": ("UQDL", "i j k", "a b", "UDQL"),
        "III_charged": ("DQUL", "k j i", "b a", "UDQL"),
        "II_neutral": ("UPDN", "i j k", "b a", "UDPN"),
        "III_neutral": ("DPUN", "k j i", "a b", "UDPN"),
    }
    exchange = _exchange()
    return {name: exchange * _project(*args) // 2 for name, args in operators.items()}
