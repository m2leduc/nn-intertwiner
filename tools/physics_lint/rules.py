"""Repository-specific physics & numerics lint rules (pure functions over source text).

Each rule encodes a defect class that has actually occurred in this repository
(see ``review-pass-1.md``) or a non-negotiable rule from ``AGENTS.md``:

- ``PL001`` complex SVD nullspace rows taken from ``Vh`` without ``.conj()``.
- ``PL002`` left singular vectors kept while ``Vh`` is discarded (``U, s, _ = svd(M)``):
  for complex *symmetric* mass matrices this is not an Autonne-Takagi factor.
- ``PL003`` explicit matrix inversion (``linalg.inv`` / ``torch.inverse``).
- ``PL004`` fail-open ``COALESCE(x, d) <op> c`` SQL predicates (NULL silently passes).
- ``PL005`` ``torch.load`` without ``weights_only=True``.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "RULE_MESSAGES",
    "Finding",
    "check_python_source",
    "check_sql_source",
]

RULE_MESSAGES: dict[str, str] = {
    "PL001": (
        "Complex SVD nullspace rows taken from Vh without .conj(): ker(A) is spanned by "
        "Vh[rank:].conj() (columns of V = Vh^H)."
    ),
    "PL002": (
        "Left singular vectors kept while Vh is discarded: for complex symmetric matrices "
        "(M_nu, M_R, M_L) use takagi_factorization; allow-list only Yukawa left rotations or real inputs."
    ),
    "PL003": "Explicit matrix inverse: prefer linalg.solve / lstsq / a guarded pseudo-inverse.",
    "PL004": "Fail-open SQL COALESCE predicate: a NULL field satisfies the gate (gates must fail closed).",
    "PL005": "torch.load without weights_only=True permits arbitrary pickle code execution.",
}

_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_CONJ_ATTRS = frozenset({"conj", "conjugate", "mH", "H"})
_DETAIL_MAX = 80


@dataclass(frozen=True, order=True)
class Finding:
    """A single rule violation, keyed for allow-listing by (rule_id, path, scope, detail)."""

    rule_id: str
    path: str
    line: int
    scope: str
    detail: str

    @property
    def message(self) -> str:
        return RULE_MESSAGES[self.rule_id]


def _short(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _DETAIL_MAX else flat[: _DETAIL_MAX - 3] + "..."


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base is not None else None
    return None


def _iter_scope(node: ast.AST) -> Iterator[ast.AST]:
    """Yield descendants of ``node`` without descending into nested function/class scopes."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        yield child
        if not isinstance(child, _SCOPE_NODES):
            stack.extend(ast.iter_child_nodes(child))


def _scopes(tree: ast.Module) -> list[tuple[str, ast.AST]]:
    out: list[tuple[str, ast.AST]] = [("<module>", tree)]

    def rec(node: ast.AST, prefix: str) -> None:
        for child in _iter_scope(node):
            if isinstance(child, _SCOPE_NODES):
                qual = f"{prefix}.{child.name}" if prefix else child.name
                out.append((qual, child))
                rec(child, qual)

    rec(tree, "")
    return out


def _is_svd_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "svd"


def _is_tail_slice(node: ast.AST) -> bool:
    return isinstance(node, ast.Slice) and node.lower is not None and node.upper is None and node.step is None


def _is_conj_wrapped(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    parent = parents.get(node)
    if isinstance(parent, ast.Attribute) and parent.value is node and parent.attr in _CONJ_ATTRS:
        return True
    if isinstance(parent, ast.Call) and node in parent.args:
        name = _dotted(parent.func)
        return name is not None and name.rsplit(".", 1)[-1] in {"conj", "conjugate"}
    return False


def _nullspace_slice_var(node: ast.Subscript, vt_names: set[str]) -> str | None:
    """Return the SVD ``Vh`` name if ``node`` is ``Vh[r:]``, ``Vh[r:, ...]`` or ``Vh.T[:, r:]``."""
    value, sl = node.value, node.slice
    if isinstance(value, ast.Name) and value.id in vt_names:
        first = sl.elts[0] if isinstance(sl, ast.Tuple) and sl.elts else sl
        return value.id if _is_tail_slice(first) else None
    if (
        isinstance(value, ast.Attribute)
        and value.attr == "T"
        and isinstance(value.value, ast.Name)
        and value.value.id in vt_names
        and isinstance(sl, ast.Tuple)
        and len(sl.elts) >= 2
        and _is_tail_slice(sl.elts[1])
    ):
        return value.value.id
    return None


def _check_svd_scope(path: str, scope: str, node: ast.AST, parents: dict[ast.AST, ast.AST]) -> list[Finding]:
    findings: list[Finding] = []
    vt_names: set[str] = set()
    scope_nodes = list(_iter_scope(node))
    for stmt in scope_nodes:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and _is_svd_call(stmt.value)):
            continue
        target = stmt.targets[0]
        if not (isinstance(target, ast.Tuple) and len(target.elts) == 3):
            continue
        u_elt, _, vt_elt = target.elts
        if isinstance(vt_elt, ast.Name) and vt_elt.id != "_":
            vt_names.add(vt_elt.id)
        u_kept = isinstance(u_elt, ast.Name) and u_elt.id != "_"
        if u_kept and isinstance(vt_elt, ast.Name) and vt_elt.id == "_":
            assert isinstance(stmt.value, ast.Call)
            arg = ast.unparse(stmt.value.args[0]) if stmt.value.args else "<no-arg>"
            findings.append(Finding("PL002", path, stmt.lineno, scope, _short(arg)))
    if not vt_names:
        return findings
    for sub in scope_nodes:
        if not isinstance(sub, ast.Subscript):
            continue
        var = _nullspace_slice_var(sub, vt_names)
        if var is None:
            continue
        if not _is_conj_wrapped(sub, parents):
            findings.append(Finding("PL001", path, sub.lineno, scope, var))
    return findings


def _check_calls(path: str, scope: str, node: ast.AST) -> list[Finding]:
    findings: list[Finding] = []
    for call in _iter_scope(node):
        if not isinstance(call, ast.Call):
            continue
        name = _dotted(call.func)
        if name is None:
            continue
        if name.endswith("linalg.inv") or name == "torch.inverse":
            arg = ast.unparse(call.args[0]) if call.args else "<no-arg>"
            findings.append(Finding("PL003", path, call.lineno, scope, _short(arg)))
        elif name == "torch.load":
            safe = any(
                kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in call.keywords
            )
            if not safe:
                findings.append(Finding("PL005", path, call.lineno, scope, "torch.load"))
    return findings


def check_python_source(source: str, path: str) -> list[Finding]:
    """Run all Python rules on ``source`` (reported under repository-relative ``path``)."""
    tree = ast.parse(source, filename=path)
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    findings: list[Finding] = []
    for scope, node in _scopes(tree):
        findings.extend(_check_svd_scope(path, scope, node, parents))
        findings.extend(_check_calls(path, scope, node))
    return sorted(findings)


# ----------------------------------------------------------------------------- SQL

_SQL_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_COALESCE_RE = re.compile(r"\bCOALESCE\s*\(", re.IGNORECASE)
_CMP_RE = re.compile(r"\s*(=|<>|!=)\s*(-?\d+(?:\.\d+)?)(?![\d.])")


def _blank_comments(text: str) -> str:
    """Replace SQL comments by spaces while preserving newlines (stable line numbers)."""
    return _SQL_COMMENT_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def _split_call_args(text: str, open_idx: int) -> tuple[list[str], int] | None:
    """Split the balanced argument list starting after ``text[open_idx] == '('``."""
    depth, start, args = 0, open_idx + 1, []
    in_str = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "'":
            in_str = not in_str
        elif in_str:
            continue
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                args.append(text[start:i])
                return args, i
        elif ch == "," and depth == 1:
            args.append(text[start:i])
            start = i + 1
    return None


def _numeric(text: str) -> Fraction | None:
    stripped = text.strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", stripped) is None:
        return None
    return Fraction(stripped)


def check_sql_source(source: str, path: str) -> list[Finding]:
    """Flag ``COALESCE(x, d) = c`` with ``d == c`` and ``COALESCE(x, d) <> c`` with ``d != c``."""
    text = _blank_comments(source)
    findings: list[Finding] = []
    for match in _COALESCE_RE.finditer(text):
        parsed = _split_call_args(text, match.end() - 1)
        if parsed is None:
            continue
        args, close_idx = parsed
        default = _numeric(args[-1]) if len(args) >= 2 else None
        cmp_match = _CMP_RE.match(text, close_idx + 1)
        if default is None or cmp_match is None:
            continue
        op, rhs = cmp_match.group(1), Fraction(cmp_match.group(2))
        fail_open = (default == rhs) if op == "=" else (default != rhs)
        if fail_open:
            line = text.count("\n", 0, match.start()) + 1
            findings.append(Finding("PL004", path, line, "<sql>", _short(args[0])))
    return sorted(findings)
