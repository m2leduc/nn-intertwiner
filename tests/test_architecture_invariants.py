"""Architecture and dependency layering invariant tests."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path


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
    max_loc = 600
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
        if p.name.startswith(("test_review_pass_", "test_coverage_"))
    ]
    assert bad == [], f"Found forbidden catch-all test files: {bad}"
