"""Architecture and dependency layering invariant tests."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from tools.physics_lint import scan_repository


def _package_name(src_root: Path, path: Path) -> str:
    rel = path.relative_to(src_root)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def test_no_package_dependency_cycles() -> None:
    """Enforce an acyclic package dependency graph across src/intertwiner."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    assert src_root.is_dir()

    pkg_deps: dict[str, set[str]] = defaultdict(set)
    for path in sorted(src_root.rglob("*.py")):
        me = _package_name(src_root, path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("intertwiner."):
                target = node.module.split(".")[1]
                if target != me:
                    pkg_deps[me].add(target)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("intertwiner."):
                        parts = alias.name.split(".")
                        if len(parts) > 1 and parts[1] != me:
                            pkg_deps[me].add(parts[1])

    cycles: list[list[str]] = []
    state: dict[str, int] = {}

    def _dfs(node: str, stack: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(pkg_deps.get(node, ())):
            if state.get(nxt) == 1:
                cycles.append(stack[stack.index(nxt) :] + [nxt])
            elif state.get(nxt, 0) == 0:
                _dfs(nxt, [*stack, nxt])
        state[node] = 2

    for pkg in sorted(pkg_deps):
        if state.get(pkg, 0) == 0:
            _dfs(pkg, [pkg])

    assert cycles == [], f"Package dependency cycles detected: {cycles}"


def test_all_json_dumps_disallow_nan() -> None:
    """Enforce allow_nan=False on every json.dumps() call in src/intertwiner."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    violations: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "dumps"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
            ):
                allow_nan_kw = next((kw for kw in node.keywords if kw.arg == "allow_nan"), None)
                if (
                    allow_nan_kw is None
                    or not isinstance(allow_nan_kw.value, ast.Constant)
                    or allow_nan_kw.value.value is not False
                ):
                    violations.append(f"{path.relative_to(src_root)}:{node.lineno}")
    assert violations == [], f"json.dumps calls missing allow_nan=False: {violations}"


def test_no_type_ignore_in_src() -> None:
    """Enforce zero `# type: ignore` escape hatches across src/intertwiner."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    hits: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if "type: ignore" in line:
                hits.append(f"{path.relative_to(src_root)}:{lineno}")
    assert hits == [], f"Found # type: ignore comments in src/intertwiner: {hits}"


def test_no_library_prints_in_src() -> None:
    """Enforce logging instead of print() outside CLI and dashboard renderer modules."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    allowed = {
        "cli/commands.py",
        "cli/train.py",
        "blackboard_dashboard/render.py",
    }
    hits: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root).as_posix()
        if rel in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                hits.append(f"{rel}:{node.lineno}")
    assert hits == [], f"Found print() calls in library modules: {hits}"


def test_no_bare_or_broad_excepts_in_src() -> None:
    """Enforce narrow exception handling outside top-level CLI/dashboard retry loops."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    allowed_broad = {
        "cli/train.py",
        "blackboard_dashboard/render.py",
    }
    hits: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    hits.append(f"{rel}:{node.lineno} (bare except)")
                elif isinstance(node.type, ast.Name) and node.type.id == "Exception" and rel not in allowed_broad:
                    hits.append(f"{rel}:{node.lineno} (except Exception)")
    assert hits == [], f"Found unapproved broad except handlers in src/intertwiner: {hits}"


def test_module_loc_ceiling() -> None:
    """Enforce cohesive module size (<= 500 LOC) across src/intertwiner."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    max_loc = 500
    oversized: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        loc = len(path.read_text(encoding="utf-8").splitlines())
        if loc > max_loc:
            oversized.append(f"{path.relative_to(src_root)} ({loc} LOC)")
    assert oversized == [], f"Found modules exceeding {max_loc} LOC: {oversized}"


def _iter_test_asts() -> list[tuple[str, ast.AST]]:
    tests_root = Path(__file__).resolve().parent
    out: list[tuple[str, ast.AST]] = []
    for path in sorted(tests_root.rglob("*.py")):
        rel = path.relative_to(tests_root).as_posix()
        if rel == "test_architecture_invariants.py":
            continue
        out.append((rel, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))))
    return out


def test_no_raw_allclose_or_hasattr_in_tests() -> None:
    """Enforce specialized NumPy/PyTorch assertions and forbid hasattr() in tests."""
    hits: list[str] = []
    for rel, tree in _iter_test_asts():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "hasattr":
                hits.append(f"{rel}:{node.lineno} (hasattr)")
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "allclose"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"np", "torch"}
            ):
                hits.append(f"{rel}:{node.lineno} ({node.func.value.id}.allclose)")
    assert hits == [], f"Found forbidden assertion helpers in tests: {hits}"


def test_no_global_rng_seed_in_tests() -> None:
    """Enforce local RNGs instead of global RNG seeding in tests."""
    hits: list[str] = []
    for rel, tree in _iter_test_asts():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            val = node.func.value
            if node.func.attr == "manual_seed" and isinstance(val, ast.Name) and val.id == "torch":
                hits.append(f"{rel}:{node.lineno} (torch.manual_seed)")
            elif node.func.attr == "seed" and isinstance(val, ast.Name) and val.id == "random":
                hits.append(f"{rel}:{node.lineno} (random.seed)")
            elif (
                node.func.attr == "seed"
                and isinstance(val, ast.Attribute)
                and val.attr == "random"
                and isinstance(val.value, ast.Name)
                and val.value.id == "np"
            ):
                hits.append(f"{rel}:{node.lineno} (np.random.seed)")
    assert hits == [], f"Found global RNG seeding in tests: {hits}"


def test_no_bare_pytest_raises_in_tests() -> None:
    """Enforce explicit match= regex on every pytest.raises() call in tests."""
    hits: list[str] = []
    for rel, tree in _iter_test_asts():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "raises"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "pytest"
            ):
                if not any(kw.arg == "match" for kw in node.keywords):
                    hits.append(f"{rel}:{node.lineno}")
    assert hits == [], f"Found pytest.raises() calls missing match=: {hits}"


def test_no_catchall_test_filenames() -> None:
    """Enforce domain-scoped test filenames rather than chronological catch-alls."""
    tests_root = Path(__file__).resolve().parent
    bad = [
        p.relative_to(tests_root).as_posix()
        for p in sorted(tests_root.rglob("test_*.py"))
        if p.name.startswith(("test_review_pass_", "test_coverage_", "test_section"))
    ]
    assert bad == [], f"Found forbidden catch-all test files: {bad}"


_PACKAGE_LAYERS: dict[str, int] = {
    # Layer 0: Core foundations
    "__init__": 0,
    "_shared": 0,
    "_shared_pg": 0,
    "_contracts": 0,
    "blackboard_ast": 0,
    # Layer 1: Storage & Schema
    "sql": 1,
    "off_blackboard_store": 1,
    # Layer 2: Domain Physics / Math / Simulators
    "gap_lie_verifier": 2,
    "gap_sla_branching": 2,
    "gap_sla_chain": 2,
    "rg_beta_generator": 2,
    "rg_gauge_yukawa": 2,
    "clifford_bridge_proposer": 2,
    "clifford_spinor_bridge": 2,
    "clifford_yukawa_higgs": 2,
    "equivariant_simplicial_gnn": 2,
    "jet_sindy_poincare": 2,
    "spin10_unification_proton": 2,
    "spin10_yukawa_observables": 2,
    "spin10_leptogenesis_cosmo": 2,
    "rg_gauge_yukawa_blackboard": 2,
    # Layer 3: Verifiers, Trainers & Optimizers
    "training_generators_base": 3,
    "clifford_yukawa_generator": 3,
    "spin10_yukawa_optimizer": 3,
    "gnn_training_generator": 3,
    "sindy_training_generator": 3,
    "blackboard_worker": 3,
    "lean4_verifier_plugin": 3,
    "lean4_sindy_conservation": 3,
    # Layer 4: Controllers, Unified Worker, Dashboard & CLI
    "blackboard_controller": 4,
    "spin10_yukawa_blackboard": 4,
    "unified_blackboard_worker": 4,
    "blackboard_dashboard": 4,
    "cli": 4,
}

_ALLOWED_LAZY_UPWARD_IMPORTS: frozenset[tuple[str, str]] = frozenset({
    ("off_blackboard_store/serializers_jet.py", "rg_beta_generator"),
    ("off_blackboard_store/serializers_physics.py", "rg_gauge_yukawa"),
})


def test_strict_layered_import_hierarchy() -> None:
    """Enforce L0 -> L1 -> L2 -> L3 -> L4 layered imports and dashboard controller decoupling."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    unmapped: set[str] = set()
    top_violations: list[str] = []
    lazy_violations: list[str] = []
    dashboard_violations: list[str] = []
    forbidden_dashboard_deps = {
        "blackboard_controller",
        "spin10_yukawa_blackboard",
        "unified_blackboard_worker",
    }

    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root).as_posix()
        me = _package_name(src_root, path)
        if me not in _PACKAGE_LAYERS:
            unmapped.add(me)
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def _visit(stmts: list[ast.stmt], *, is_top: bool, rel: str = rel, me: str = me) -> None:
            for st in stmts:
                if isinstance(st, ast.If):
                    is_tc = (isinstance(st.test, ast.Name) and st.test.id == "TYPE_CHECKING") or (
                        isinstance(st.test, ast.Attribute) and st.test.attr == "TYPE_CHECKING"
                    )
                    if is_tc:
                        continue
                    _visit(st.body, is_top=is_top)
                    _visit(st.orelse, is_top=is_top)
                elif isinstance(st, (ast.Try, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                    _visit(st.body, is_top=is_top)
                    if isinstance(st, ast.Try):
                        for h in st.handlers:
                            _visit(h.body, is_top=is_top)
                        _visit(st.orelse, is_top=is_top)
                        _visit(st.finalbody, is_top=is_top)
                elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    _visit(st.body, is_top=False)
                else:
                    targets: list[str] = []
                    if isinstance(st, ast.ImportFrom) and st.module and st.module.startswith("intertwiner."):
                        targets.append(st.module.split(".")[1])
                    elif isinstance(st, ast.Import):
                        for alias in st.names:
                            if alias.name.startswith("intertwiner."):
                                parts = alias.name.split(".")
                                if len(parts) > 1:
                                    targets.append(parts[1])
                    for tgt in targets:
                        if tgt == me or tgt not in _PACKAGE_LAYERS:
                            continue
                        if me == "blackboard_dashboard" and tgt in forbidden_dashboard_deps:
                            dashboard_violations.append(f"{rel}:{st.lineno} -> {tgt}")
                        if _PACKAGE_LAYERS[tgt] > _PACKAGE_LAYERS[me]:
                            desc = f"{rel}:{st.lineno} ({me}:L{_PACKAGE_LAYERS[me]} -> {tgt}:L{_PACKAGE_LAYERS[tgt]})"
                            if is_top:
                                top_violations.append(desc)
                            elif (rel, tgt) not in _ALLOWED_LAZY_UPWARD_IMPORTS:
                                lazy_violations.append(desc)

        _visit(tree.body, is_top=True)

    assert unmapped == set(), f"Unmapped packages in _PACKAGE_LAYERS: {sorted(unmapped)}"
    assert top_violations == [], f"Upward top-level layer imports: {top_violations}"
    assert lazy_violations == [], f"Unapproved upward lazy imports: {lazy_violations}"
    assert dashboard_violations == [], f"Dashboard must not depend on controllers: {dashboard_violations}"


def test_cold_interpreter_import_isolation() -> None:
    """Verify lightweight layers, CLI, and dashboard cold-import without heavy unwanted dependencies."""
    checks: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("intertwiner", ("torch", "scipy", "sympy", "psycopg", "pyarrow", "numpy")),
        ("intertwiner._contracts", ("torch", "scipy", "sympy", "psycopg", "pyarrow", "numpy")),
        ("intertwiner._shared", ("torch", "scipy", "sympy", "psycopg", "pyarrow", "numpy")),
        ("intertwiner.cli", ("torch", "scipy", "sympy", "psycopg", "pyarrow", "numpy")),
        ("intertwiner.cli.args", ("torch", "scipy", "sympy", "psycopg", "pyarrow", "numpy")),
        ("intertwiner.blackboard_ast", ("torch", "scipy", "psycopg", "pyarrow")),
        ("intertwiner.off_blackboard_store", ("torch", "scipy", "sympy")),
        ("intertwiner.gap_lie_verifier", ("torch", "scipy", "psycopg")),
        ("intertwiner.rg_gauge_yukawa", ("torch", "scipy", "psycopg")),
        ("intertwiner.blackboard_dashboard", ("torch",)),
    )
    for mod_name, forbidden in checks:
        script = (
            f"import json, sys, {mod_name}; "
            f"print(json.dumps([m for m in {list(forbidden)!r} if m in sys.modules]))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            timeout=30.0,
        )
        assert proc.stdout.strip() == "[]", (
            f"Cold import of {mod_name} unexpectedly loaded forbidden modules: {proc.stdout.strip()}"
        )


def test_no_raw_subprocess_outside_shared() -> None:
    """Enforce all subprocess execution goes through _shared.run_sandboxed_subprocess."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "intertwiner"
    forbidden_attrs = {"run", "Popen", "call", "check_call", "check_output"}
    hits: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root).as_posix()
        if rel == "_shared.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in forbidden_attrs
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
            ):
                hits.append(f"{rel}:{node.lineno} (subprocess.{node.func.attr})")
    assert hits == [], f"Found raw subprocess calls outside _shared.py: {hits}"


def test_physics_lint_rules_clean() -> None:
    """Enforce repo-specific physics/numerics lint rules (tools/physics_lint, reviewed allow-list)."""
    report = scan_repository(Path(__file__).resolve().parents[1])
    assert (report.violations, report.stale_entries, report.invalid_entries) == ((), (), ()), (
        "physics-lint failures (run `python -m tools.physics_lint` for details): "
        f"violations={report.violations}, stale={report.stale_entries}, invalid={report.invalid_entries}"
    )


def test_verifier_engine_enum_parity() -> None:
    """Enforce exact parity across VerificationCertificate, VerifierEngine, and SQL enum (RFR-3.1)."""
    import re
    from typing import get_args

    from intertwiner.blackboard_worker.models import VerifierEngine
    from intertwiner.gap_lie_verifier.models import VerificationCertificate

    cert_engines = set(get_args(VerificationCertificate.model_fields["verifier_engine"].annotation))
    worker_engines = set(get_args(VerifierEngine))

    sql_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "intertwiner"
        / "sql"
        / "01_blackboard_schema.sql"
    )
    sql_text = sql_path.read_text(encoding="utf-8")
    m = re.search(r"CREATE TYPE verifier_engine_enum AS ENUM \((.*?)\);", sql_text, re.DOTALL)
    assert m is not None, "verifier_engine_enum not found in 01_blackboard_schema.sql"
    sql_engines = set(re.findall(r"'([^']+)'", m.group(1)))

    assert "SAGEMATH" not in cert_engines
    assert cert_engines == worker_engines == sql_engines
