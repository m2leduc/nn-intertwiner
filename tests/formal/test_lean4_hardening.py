from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import sympy as sp

import intertwiner.lean4_verifier_plugin.dispatcher as lean_disp_mod
import intertwiner.lean4_verifier_plugin.lake_verify as lake_verify_mod
from intertwiner._shared import SubprocessExecutionResult
from intertwiner.blackboard_ast import ExactRational, Op, Rat, Sym, sympy_to_ast
from intertwiner.cli import build_parser
from intertwiner.cli import main as cli_main
from intertwiner.clifford_bridge_proposer import BridgeMorphism, CommutingCheck
from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
from intertwiner.jet_sindy_poincare import (
    DynamicalInvariantSpec,
    SymbolDecl,
    SymmetryGenerator,
)
from intertwiner.lean4_sindy_conservation import (
    Lean4ConservationPlugin,
    compile_sindy_conservation_bundle,
)
from intertwiner.lean4_verifier_plugin import (
    APPROVED_MAX_HEARTBEATS,
    APPROVED_MAX_REC_DEPTH,
    LEAN4_CORE_PRELUDE,
    LEAN4_PUBLICATION_AUDITOR_SOURCE,
    LEAN_TOOLCHAIN,
    Lean4VerifierPlugin,
    LeanObligationBundle,
    LeanRunReport,
    _detect_lean_toolchain,
    compile_algebraic_spec_obligations,
    compile_discrete_complex_obligations,
    compile_dynamical_invariant_obligations,
    export_formally_proven_to_lake,
    render_lakefile_toml,
    scan_lean_source_static,
    strip_lean_comments_and_strings,
    validate_artifact_kind,
    validate_canonical_hash,
    validate_lean_header_field,
    validate_lean_toolchain,
    verify_lake_project,
    verify_umbrella_imports,
)


def test_lean_header_and_metadata_anti_injection_validators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert validate_canonical_hash("0123456789abcdef" * 4) == "0123456789abcdef" * 4
    assert validate_artifact_kind("DISCRETE_COMPLEX") == "DISCRETE_COMPLEX"
    assert validate_lean_header_field("henon_heiles_4d_L8", "ood_regime_tag") == "henon_heiles_4d_L8"
    assert validate_lean_toolchain(LEAN_TOOLCHAIN) == LEAN_TOOLCHAIN

    with pytest.raises(ValueError, match="canonical_hash"):
        validate_canonical_hash("not-a-hash")
    with pytest.raises(ValueError, match="artifact_kind"):
        validate_artifact_kind("BAD KIND\n#eval 1")
    with pytest.raises(ValueError, match="ood_regime_tag"):
        validate_lean_header_field('ok\n#eval IO.println "pwn"', "ood_regime_tag")
    with pytest.raises(ValueError, match="producer_module"):
        validate_lean_header_field("jet sindy", "producer_module")
    with pytest.raises(ValueError, match="toolchain"):
        validate_lean_toolchain("leanprover/lean4:v4.35.0\n#eval 1")

    # End-to-end export fails closed on injected ood_regime_tag and writes ZERO .lean files
    class _InjectCur:
        async def __aenter__(self) -> _InjectCur:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, _sql: str, _params: Any = None) -> None:
            return None

        async def fetchall(self) -> list[Any]:
            return [
                (
                    "a" * 64,
                    "DISCRETE_COMPLEX",
                    "equivariant_gnn",
                    'L4\n#eval IO.println "injected"',
                    {},
                )
            ]

    class _InjectConn:
        async def __aenter__(self) -> _InjectConn:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def cursor(self) -> _InjectCur:
            return _InjectCur()

    async def _fake_open(_pg: Any, _dsn: str) -> _InjectConn:
        return _InjectConn()

    monkeypatch.setattr(lean_disp_mod, "psycopg", object())
    monkeypatch.setattr(lean_disp_mod, "open_async_pg_connection", _fake_open)
    out_dir = tmp_path / "injected_export"
    with pytest.raises(ValueError, match="ood_regime_tag"):
        asyncio.run(
            export_formally_proven_to_lake(
                dsn="postgresql://fake/db",
                out_dir=out_dir,
                toolchain=LEAN_TOOLCHAIN,
                verify=False,
            )
        )
    assert list(out_dir.rglob("*.lean")) == []


def test_toolchain_pin_and_strict_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    assert LEAN_TOOLCHAIN == "leanprover/lean4:v4.35.0"

    monkeypatch.setattr(
        lake_verify_mod,
        "run_sandboxed_subprocess",
        lambda *_a, **_kw: SubprocessExecutionResult(returncode=1, stdout="", stderr="missing", timed_out=False),
    )
    assert _detect_lean_toolchain("lean", strict=False) == LEAN_TOOLCHAIN
    with pytest.raises(ValueError, match="Unable to detect local Lean 4 toolchain"):
        _detect_lean_toolchain("lean", strict=True)

    monkeypatch.setattr(
        lake_verify_mod,
        "run_sandboxed_subprocess",
        lambda *_a, **_kw: SubprocessExecutionResult(
            returncode=0, stdout="Lean (version 4.12.0, x86_64-unknown-linux-gnu)\n", stderr="", timed_out=False
        ),
    )
    assert _detect_lean_toolchain("lean", strict=False) == "leanprover/lean4:v4.12.0"
    with pytest.raises(ValueError, match="does not match pinned"):
        _detect_lean_toolchain("lean", strict=True)


def test_render_lakefile_toml_strict_options_and_auditor() -> None:
    toml = render_lakefile_toml()
    assert 'defaultTargets = ["IntertwinerProofs"]' in toml
    assert "autoImplicit = false" in toml
    assert "relaxedAutoImplicit = false" in toml
    assert "linter.unusedVariables = true" in toml
    assert 'name = "publication_audit"' in toml
    assert 'root = "Audit.PublicationAudit"' in toml
    assert "supportInterpreter = true" in toml


@pytest.mark.parametrize(
    ("snippet", "expected_token"),
    [
        ("theorem t : True := by sorry", "sorry"),
        ("theorem t : True := sorryAx True false", "sorryAx"),
        ("theorem t : 1 = 1 := by native_decide", "native_decide"),
        ("unsafe def bad : Nat := 0", "unsafe"),
        ("@[implemented_by foo] def bar : Nat := 0", "implemented_by"),
        ('@[extern "c_fn"] opaque foo : Nat', "extern"),
        ("axiom backdoor : False", "axiom"),
        ("def x := Lean.trustCompiler", "Lean.trustCompiler"),
        ("def x := Lean.ofReduceBool", "Lean.ofReduceBool"),
        ("#eval 1 + 1", "#eval"),
        ("set_option maxHeartbeats 2000000", "set_option maxHeartbeats 2000000"),
        ("set_option maxHeartbeats 0", "set_option maxHeartbeats 0"),
        ("set_option maxRecDepth 16384", "set_option maxRecDepth 16384"),
        ("set_option\n  maxHeartbeats\n  999999", "set_option maxHeartbeats 999999"),
        ("set_option autoImplicit true", "set_option autoImplicit true"),
        ("set_option relaxedAutoImplicit true", "set_option relaxedAutoImplicit true"),
        ("set_option linter.unusedVariables false", "set_option linter.unusedVariables false"),
        ("set_option warningAsError false", "set_option warningAsError false"),
        ("set_option debug.skipKernelTC true in\ntheorem t : False := by decide", "set_option debug.skipKernelTC true"),
        ("set_option debug.byAsSorry true in\ntheorem t : False := by decide", "set_option debug.byAsSorry true"),
        ("set_option warn.sorry false", "set_option warn.sorry false"),
        ("set_option pp.all true", "set_option pp.all true"),
        ("theorem t : (0 : BitVec 8) ^^^ 0 = 0 := by bv_decide", "bv_decide"),
        ("@[csimp] theorem bad : f = g := rfl", "csimp"),
        ("run_cmd IO.println \"hi\"", "run_cmd"),
        ("elab \"bad\" : tactic => pure ()", "elab"),
        ("macro \"bad\" : tactic => `(tactic| sorry)", "macro"),
        ("syntax \"bad\" : tactic", "syntax"),
        ("import Lean\nimport Lean.Elab", "import Lean"),
        ('def s := f!"{sorry}"', "sorry"),
        ('def s := m!"{by native_decide}"', "native_decide"),
        ('def s := s! "{sorry}"', "sorry"),
        ('def s := s!"{""} {sorry}"', "sorry"),
        ('def s := s! -- comment\n  "{sorry}"', "sorry"),
        ('theorem «a"» : False := by sorry', "sorry"),
        ('theorem «a--» : False := by sorry', "sorry"),
        ('theorem «a/-» : False := by sorry', "sorry"),
        ("theorem «plain» : True := trivial", "guillemet"),
    ],
)
def test_gate1_static_scanner_rejects_forbidden_tokens(snippet: str, expected_token: str) -> None:
    viols = scan_lean_source_static(snippet, file_label="Bad.lean")
    assert len(viols) >= 1
    assert any(v["token"] == expected_token for v in viols)
    assert all(v["file"] == "Bad.lean" and v["line"] >= 1 for v in viols)


def test_gate1_static_scanner_ignores_comments_strings_and_allows_approved_limits() -> None:
    clean_src = (
        "-- sorry native_decide unsafe axiom #eval\n"
        "/- outer /- nested sorry axiom -/ implemented_by extern -/\n"
        'def label : String := "sorry native_decide axiom #eval"\n'
        "def ch : Char := 'a'\n"
        "def x' : Nat := 1\n"
        f"set_option maxRecDepth {APPROVED_MAX_REC_DEPTH} in\n"
        f"set_option maxHeartbeats {APPROVED_MAX_HEARTBEATS} in\n"
        "theorem ok : 1 + 1 = 2 := by decide\n"
        "#print axioms ok\n"
    )
    stripped = strip_lean_comments_and_strings(clean_src)
    assert len(stripped.splitlines()) == len(clean_src.splitlines())
    assert scan_lean_source_static(clean_src, allow_approved_limits=True) == []
    # When approved limits are disallowed, those two set_options are flagged
    strict_viols = scan_lean_source_static(clean_src, allow_approved_limits=False)
    assert {v["token"] for v in strict_viols} == {
        f"set_option maxRecDepth {APPROVED_MAX_REC_DEPTH}",
        f"set_option maxHeartbeats {APPROVED_MAX_HEARTBEATS}",
    }


def test_plugin_rejects_static_violation_and_warning_without_granting_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = Lean4VerifierPlugin()
    monkeypatch.setattr(plugin, "is_available", lambda: True)

    # Gate 1 must reject BEFORE spawning Lean
    bad_bundle = LeanObligationBundle(
        lean_source="theorem t : False := by sorry\n#print axioms t\n",
        theorem_names=("t",),
        checked_axioms=("AX",),
    )
    rep_static = plugin.run_lean_bundle(bad_bundle)
    assert rep_static.ok is False
    assert len(rep_static.static_violations) == 1
    assert rep_static.static_violations[0]["token"] == "sorry"

    monkeypatch.setattr(plugin, "compile_artifact_bundle", lambda *_a: bad_bundle)
    res_static = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload={}
    )
    assert res_static.verdict == "FAIL"
    assert res_static.granted_state is None
    assert res_static.counterexample_witness is not None
    assert res_static.counterexample_witness["violation"] == "LEAN4_FORBIDDEN_TOKEN"

    # Warning diagnostic triggers LEAN4_WARNING_REJECTED
    warn_report = LeanRunReport(
        ok=False,
        timed_out=False,
        returncode=1,
        theorem_axioms={},
        forbidden_axioms_found={},
        missing_theorems=("t",),
        diagnostics=[
            {"line": 3, "col": 7, "severity": "warning", "message": "Variable name `x` is not explicitly referenced."}
        ],
        stdout="",
        stderr="",
        proof_log_hash="1" * 64,
    )
    monkeypatch.setattr(plugin, "run_lean_bundle", lambda _b: warn_report)
    res_warn = plugin.verify_artifact(
        current_epistemic_state="SYMBOLIC_PASS",
        canonical_hash="a" * 64, artifact_kind="ALGEBRAIC_SPEC", payload={}
    )
    assert res_warn.verdict == "FAIL"
    assert res_warn.granted_state is None
    assert res_warn.counterexample_witness is not None
    assert res_warn.counterexample_witness["violation"] == "LEAN4_WARNING_REJECTED"


def _create_minimal_lake_dir(root: Path, *, include_proof_import: bool = True, inject_sorry: bool = False) -> Path:
    (root / "IntertwinerProofs").mkdir(parents=True)
    (root / "Audit").mkdir(parents=True)
    (root / "lean-toolchain").write_text(LEAN_TOOLCHAIN + "\n", encoding="utf-8")
    (root / "lakefile.toml").write_text(render_lakefile_toml(), encoding="utf-8")
    (root / "Audit" / "PublicationAudit.lean").write_text(LEAN4_PUBLICATION_AUDITOR_SOURCE, encoding="utf-8")
    (root / "IntertwinerProofs" / "Prelude.lean").write_text("namespace PhysicsBlackboard\nend PhysicsBlackboard\n", encoding="utf-8")
    proof_body = "theorem t : True := by sorry\n" if inject_sorry else "theorem t : 1 + 1 = 2 := by decide\n"
    (root / "IntertwinerProofs" / "Proof_sample.lean").write_text(
        f"import IntertwinerProofs.Prelude\nnamespace IntertwinerProof_sample\n{proof_body}end IntertwinerProof_sample\n",
        encoding="utf-8",
    )
    imports = ["import IntertwinerProofs.Prelude"]
    if include_proof_import:
        imports.append("import IntertwinerProofs.Proof_sample")
    (root / "IntertwinerProofs.lean").write_text("\n".join(imports) + "\n", encoding="utf-8")
    (root / "AuditAxioms.lean").write_text(
        "import IntertwinerProofs\n#print axioms IntertwinerProof_sample.t\n", encoding="utf-8"
    )
    return root


def test_umbrella_sync_and_verify_lake_project_offline_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hermetic offline gates: mock the sandboxed subprocess runner (including the strict
    # `lean --version` toolchain detection that runs before Gate 1) so this test does not
    # depend on a local Lean 4 toolchain being installed on the host.
    monkeypatch.setattr(lake_verify_mod.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _mock_subproc(cmd: list[str], **_kw: Any) -> SubprocessExecutionResult:
        if cmd[1] == "--version":
            return SubprocessExecutionResult(0, "Lean (version 4.35.0)\n", "", False)
        if cmd[1:3] == ["exe", "publication_audit"]:
            return SubprocessExecutionResult(
                0,
                json.dumps(
                    {
                        "ok": True,
                        "root": "IntertwinerProofs",
                        "strict_guards": True,
                        "checked_declarations": 1,
                        "checked_theorems": 1,
                        "axioms_used": [],
                        "forbidden_axioms": {},
                        "junk_value_findings": [],
                    },
                    allow_nan=False,
                )
                + "\n",
                "",
                False,
            )
        if cmd[1:3] == ["env", "lean"]:
            return SubprocessExecutionResult(0, "'IntertwinerProof_sample.t' does not depend on any axioms\n", "", False)
        if cmd[1:3] == ["check", "--paranoid"]:
            if "--inadvisably-no-sandbox" in cmd:
                return SubprocessExecutionResult(0, "leanchecker-paranoid OK\nlean4lean OK\n", "", False)
            return SubprocessExecutionResult(
                1, "", "bwrap: No permissions to create new namespace\nerror: Child exited with 1\n", False
            )
        return SubprocessExecutionResult(0, "", "", False)

    monkeypatch.setattr(lake_verify_mod, "run_sandboxed_subprocess", _mock_subproc)

    # Missing umbrella import detected in Gate 1
    bad_umb = _create_minimal_lake_dir(tmp_path / "missing_umb", include_proof_import=False)
    assert verify_umbrella_imports(bad_umb) == ["IntertwinerProofs.Proof_sample"]
    r_umb = verify_lake_project(bad_umb, paranoid=True)
    assert r_umb["ok"] is False
    assert list(r_umb["gates"]) == ["gate1_static"]
    assert r_umb["elapsed_ms"] >= r_umb["gates"]["gate1_static"]["elapsed_ms"]
    assert r_umb["gates"]["gate1_static"]["missing_umbrella_imports"] == ["IntertwinerProofs.Proof_sample"]

    # Gate 1 static scan failure short-circuits before Lake
    bad_src = _create_minimal_lake_dir(tmp_path / "bad_src", inject_sorry=True)
    r_src = verify_lake_project(bad_src, paranoid=True)
    assert r_src["ok"] is False
    assert r_src["gates"]["gate1_static"]["static_violations"][0]["token"] == "sorry"

    # Mocked 4-gate pipeline: bwrap blocked -> UNDECIDED_SANDBOX_UNAVAILABLE; allow_no_sandbox -> PASS
    good_dir = _create_minimal_lake_dir(tmp_path / "good_proj")

    r_blocked = verify_lake_project(good_dir, paranoid=True, allow_no_sandbox=False)
    assert r_blocked["ok"] is False
    assert r_blocked["elapsed_ms"] >= sum(g["elapsed_ms"] for g in r_blocked["gates"].values())
    assert r_blocked["gates"]["gate4_paranoid"]["status"] == "UNDECIDED_SANDBOX_UNAVAILABLE"
    assert r_blocked["sandbox_disabled"] is False

    r_nosandbox = verify_lake_project(good_dir, paranoid=True, allow_no_sandbox=True)
    assert r_nosandbox["ok"] is True
    assert r_nosandbox["gates"]["gate4_paranoid"]["status"] == "PASS"
    assert r_nosandbox["sandbox_disabled"] is True

    r_noparanoid = verify_lake_project(good_dir, paranoid=False)
    assert r_noparanoid["ok"] is True
    assert "elapsed_ms" not in r_noparanoid["gates"]["gate4_paranoid"]
    assert r_noparanoid["gates"]["gate4_paranoid"]["status"] == "SKIPPED"

    # CLI parser & verify-lean command dispatch
    parser = build_parser()
    ns = parser.parse_args(["verify-lean", str(good_dir), "--no-paranoid", "--json"])
    assert ns.command == "verify-lean"
    assert ns.no_paranoid is True
    cli_main(["verify-lean", str(good_dir), "--no-paranoid", "--json"])


def test_statement_fidelity_no_tautologies_and_polymorphic_commring() -> None:
    # 1. SINDy polynomial + Laurent + symmetry: no closed-numeral denom_pos, polymorphic CommRingLaw, joint domain
    a1, a2 = sp.symbols("a1 a2")
    vf = {"a1": sympy_to_ast(-14 * a1**2), "a2": sympy_to_ast(sp.Rational(-19, 3) * a2**2)}
    laurent_b = compile_sindy_conservation_bundle(
        vf,
        [sympy_to_ast(a1**(-1) - sp.Rational(42, 19) * a2**(-1))],
        phase_symbol_order=["a1", "a2"],
    )
    assert "sindy_vf_common_denom_pos" not in laurent_b.theorem_names
    assert "LEAN4_ALGEBRAIC_Z_VF_DENOM_POS" not in laurent_b.checked_axioms
    assert laurent_b.theorem_names == (
        "sindy_vf_nonzero",
        "sindy_inv_0_subden_0_nonzero",
        "sindy_inv_0_subden_1_nonzero",
        "sindy_inv_0_den_nonzero",
        "sindy_inv_0_nonconstant",
        "sindy_inv_0_domain_nonempty",
        "sindy_quot_conservation_inv_0",
    )
    assert "theorem sindy_quot_conservation_inv_0 {α : Type} [CommRingLaw α]" in laurent_b.lean_source
    assert "quot_conservation_of_norm_ring" in laurent_b.lean_source
    assert "allDensNonZero" in laurent_b.lean_source

    x, y = sp.symbols("x y")
    gen = SymmetryGenerator(
        name="Rot",
        vector_field_ast={"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
        commutator_residual_inf=0.0,
    )
    poly_b = compile_sindy_conservation_bundle(
        {"x": sympy_to_ast(y), "y": sympy_to_ast(-x)},
        [sympy_to_ast(x**2 + y**2)],
        phase_symbol_order=["x", "y"],
        symmetry_generators=[gen],
        structure_constants={},
    )
    assert not any(t.endswith("_denom_pos") for t in poly_b.theorem_names)
    assert "theorem sindy_conservation_inv_0 {α : Type} [CommRingLaw α]" in poly_b.lean_source
    assert "conservation_of_norm_ring" in poly_b.lean_source
    assert "symmetry_commutator_of_norm_ring" in poly_b.lean_source

    # 2. DISCRETE_COMPLEX binds payload's exact CSR matrix dimensions and scoped approved limits
    cplx = TorusCellComplex2D(3)
    disc_payload = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
    ).model_dump(mode="json")
    disc_b = compile_discrete_complex_obligations(disc_payload)
    assert f"set_option maxRecDepth {APPROVED_MAX_REC_DEPTH} in" in disc_b.lean_source
    assert f"set_option maxHeartbeats {APPROVED_MAX_HEARTBEATS} in" in disc_b.lean_source
    assert f"{cplx.d1_z.shape[1]} = mat_d1_2_B.size" in disc_b.lean_source
    assert scan_lean_source_static(disc_b.lean_source) == []

    # 3. ALGEBRAIC_SPEC runs at default limits (no raised heartbeat/rec-depth) and binds multiplet terms
    eq_ok = Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2)).model_dump(mode="json")
    alg_payload = {
        "clifford_signature": [3, 0, 0],
        "cartan_type": "A1",
        "subgroup_cartan": None,
        "symbols": [{"name": "x", "domain": "real"}, {"name": "y", "domain": "real"}],
        "invariant_basis": [{"label": "id", "grade": 0, "degree": 2, "expr": eq_ok}],
        "anomaly_cubic_gauge": {"p": 0, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": 0,
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "dim": 2, "cubic_gauge": {"p": 1, "q": 2}, "mixed_grav": {"p": 1, "q": 1}, "witten_2t": 1},
            {"multiplicity": 1, "dim": 2, "cubic_gauge": {"p": -1, "q": 2}, "mixed_grav": {"p": -1, "q": 1}, "witten_2t": 1},
        ],
    }
    alg_b = compile_algebraic_spec_obligations(alg_payload)
    assert scan_lean_source_static(alg_b.lean_source, allow_approved_limits=False) == []
    assert "def algebraic_cubic_sum : Int := ((1 : Int) * (1 : Int) * (1 : Int)) + ((1 : Int) * (-1 : Int) * (1 : Int))" in alg_b.lean_source

    # 4. Lie structure constants bind exact dim=3 table and scoped limits
    lie_payload = DynamicalInvariantSpec(
        source_complex_hash="b" * 64,
        phase_symbols=[SymbolDecl(name="x")],
        jet_order=1,
        ambient_dim=1,
        intrinsic_dim_est=1.0,
        invariant_count_gap=0,
        noise_scale_plateau=(0.01, 0.1),
        structure_constants={
            "T1,T2->T3": ExactRational(p=1, q=1),
            "T2,T3->T1": ExactRational(p=1, q=1),
            "T3,T1->T2": ExactRational(p=1, q=1),
        },
    ).model_dump(mode="json")
    lie_b = compile_dynamical_invariant_obligations(lie_payload)
    assert "def lie_dim : Nat := 3" in lie_b.lean_source
    assert scan_lean_source_static(lie_b.lean_source) == []

    # 5. BRIDGE_MORPHISM substitutes exact symbol_dictionary definitions into theorem
    bridge_payload = BridgeMorphism(
        source_hash="e" * 64,
        target_hash="f" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"a": Op("add", Sym("t"), Rat(1)), "b": Op("add", Sym("t"), Rat(-1))},
        commuting_checks=[
            CommutingCheck(
                source_op="a*b",
                target_op="t^2 - 1",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", Op("mul", Sym("a"), Sym("b")), Op("add", Op("pow", Sym("t"), Rat(2)), Rat(-1))),
            )
        ],
    ).model_dump(mode="json")
    br_b = Lean4ConservationPlugin().compile_artifact_bundle("BRIDGE_MORPHISM", bridge_payload)
    assert (
        "def id_commuting_check_0_lhs : PExpr := "
        "(PExpr.mul (PExpr.add (PExpr.v 0) (PExpr.c 1)) (PExpr.add (PExpr.v 0) (PExpr.c (-1))))"
    ) in br_b.lean_source
    assert (
        "def id_commuting_check_0_rhs : PExpr := "
        "(PExpr.add (PExpr.pow (PExpr.v 0) 2) (PExpr.c (-1)))"
    ) in br_b.lean_source
    assert "theorem id_commuting_check_0 {α : Type} [CommRingLaw α] : ∀ (v_t : α)," in br_b.lean_source
    assert "peq_of_norm_ring id_commuting_check_0_lhs id_commuting_check_0_rhs" in br_b.lean_source
    assert scan_lean_source_static(br_b.lean_source, allow_approved_limits=False) == []
    assert "#guard csrProductIsZeroChecked" in LEAN4_CORE_PRELUDE
    assert "#guard checkLieJacobi" in LEAN4_CORE_PRELUDE


def test_n1_gate3_gate4_bridge_provenance_and_olean_cache_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intertwiner.lean4_verifier_plugin.lake_verify import _parse_paranoid_checkers
    from intertwiner.lean4_verifier_plugin.olean_cache import _ensure_olean_module
    from intertwiner.lean4_verifier_plugin.plugin import parse_lean_axioms_and_diagnostics

    # 1. parse_lean_axioms_and_diagnostics catches forbidden axioms even when expected_theorems=()
    found, forb, miss, _ = parse_lean_axioms_and_diagnostics(
        "'IntertwinerProof_x.t' depends on axioms: [sorryAx, Lean.ofReduceBool, backdoor]\n",
        "",
        (),
    )
    assert "IntertwinerProof_x.t" in found
    assert forb["IntertwinerProof_x.t"] == ["Lean.ofReduceBool", "backdoor", "sorryAx"]
    assert miss == ()

    # 2. Gate 3 fails closed when either PublicationAudit.lean or AuditAxioms.lean is missing
    missing_aud = _create_minimal_lake_dir(tmp_path / "no_auditor")
    (missing_aud / "Audit" / "PublicationAudit.lean").unlink()
    monkeypatch.setattr(lake_verify_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        lake_verify_mod,
        "run_sandboxed_subprocess",
        lambda cmd, **_kw: SubprocessExecutionResult(
            0,
            "Lean (version 4.35.0)\n"
            if cmd[1] == "--version"
            else "'IntertwinerProof_sample.t' does not depend on any axioms\n",
            "",
            False,
        ),
    )
    res_no_aud = verify_lake_project(missing_aud, paranoid=False)
    assert res_no_aud["ok"] is False

    # 3. Gate 4 never fabricates PASS for unobserved kernels
    k_stat = _parse_paranoid_checkers("leanchecker-paranoid OK\nlean4lean OK\n", overall_ok=True)
    assert k_stat["leanchecker-paranoid"] == "PASS"
    assert k_stat["lean4lean"] == "PASS"
    assert k_stat["nanoda"] == "NOT_OBSERVED"
    assert k_stat["con-leche"] == "NOT_OBSERVED"
    assert k_stat["con-ron"] == "NOT_OBSERVED"

    # 4. bridge_compiler rejects non-polynomial symbol_dictionary entries & trivial validity_constraints
    x, y = sp.symbols("x y")
    bad_nonpoly_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Op("trace", Sym("F")), "y": Sym("y")},
        commuting_checks=[
            CommutingCheck(
                source_op="lhs",
                target_op="rhs",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2)),
            )
        ],
    ).model_dump(mode="json")
    with pytest.raises(ValueError, match="non-polynomial"):
        Lean4VerifierPlugin().compile_artifact_bundle("BRIDGE_MORPHISM", bad_nonpoly_bridge)

    bad_triv_vc_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x"), "y": Sym("y"), "Fabricated_Mass": Sym("Fabricated_Mass")},
        commuting_checks=[
            CommutingCheck(
                source_op="lhs",
                target_op="rhs",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2)),
            )
        ],
        validity_constraints=[Op("eq", Sym("Fabricated_Mass"), Sym("Fabricated_Mass"))],
    ).model_dump(mode="json")
    with pytest.raises(ValueError, match="syntactically trivial"):
        Lean4VerifierPlugin().compile_artifact_bundle("BRIDGE_MORPHISM", bad_triv_vc_bridge)

    # 5. ALGEBRAIC_SPEC GAP provenance gate blocks unparented promotion when require_gap_provenance=True
    res_no_prov = Lean4VerifierPlugin().verify_artifact(
        canonical_hash="a" * 64,
        artifact_kind="ALGEBRAIC_SPEC",
        payload={},
        current_epistemic_state="SYMBOLIC_PASS",
        parents=(),
        require_gap_provenance=True,
    )
    assert res_no_prov.verdict == "UNDECIDED"
    assert res_no_prov.counterexample_witness is not None
    assert res_no_prov.counterexample_witness["violation"] == "MISSING_GAP_SLA_PROVENANCE"

    # 6. olean_cache rejects tampered .olean via SHA-256 digest mismatch and triggers rebuild
    import intertwiner.lean4_verifier_plugin.olean_cache as olean_mod

    cache_root = tmp_path / "olean_tamper_test"
    rebuilds: list[list[str]] = []

    def _fake_compile(cmd: list[str], **_kw: Any) -> SubprocessExecutionResult:
        rebuilds.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"clean_olean_bytes")
        return SubprocessExecutionResult(0, "", "", False)

    monkeypatch.setattr(olean_mod, "run_sandboxed_subprocess", _fake_compile)
    p1 = _ensure_olean_module(lean_exe="lean", cache_root=cache_root, module_name="Core", source_text="def ok := 1\n")
    assert p1 is not None and len(rebuilds) == 1
    # Cache hit on unmodified .olean does not recompile
    p2 = _ensure_olean_module(lean_exe="lean", cache_root=cache_root, module_name="Core", source_text="def ok := 1\n")
    assert p2 == p1 and len(rebuilds) == 1
    # Tamper Core.olean bytes -> mismatch triggers rebuild
    p1.write_bytes(b"poisoned_olean_bytes")
    p3 = _ensure_olean_module(lean_exe="lean", cache_root=cache_root, module_name="Core", source_text="def ok := 1\n")
    assert p3 == p1 and len(rebuilds) == 2 and p1.read_bytes() == b"clean_olean_bytes"


def test_sindy_symmetry_linear_independence_and_polymorphic_pexpr() -> None:
    import sympy as sp

    from intertwiner.blackboard_ast import Rat, Sym, sympy_to_ast
    from intertwiner.jet_sindy_poincare import SymmetryGenerator
    from intertwiner.lean4_sindy_conservation import compile_sindy_conservation_bundle
    from intertwiner.lean4_verifier_plugin import emit_lean_expr_identity_obligation

    # 1. Duplicate/linearly dependent symmetry generators are rejected
    x, y = sp.symbols("x y")
    vf_2d = {"x": sympy_to_ast(y), "y": sympy_to_ast(-x)}
    g1 = SymmetryGenerator(name="Rot1", vector_field_ast={"x": Sym("y"), "y": sympy_to_ast(-x)}, commutator_residual_inf=0.0)
    g2_dup = SymmetryGenerator(name="Rot2", vector_field_ast={"x": sympy_to_ast(2 * y), "y": sympy_to_ast(-2 * x)}, commutator_residual_inf=0.0)
    with pytest.raises(ValueError, match="linearly dependent"):
        compile_sindy_conservation_bundle(vf_2d, [], phase_symbol_order=["x", "y"], symmetry_generators=[g1, g2_dup])

    # 2. Genuine 3D SO(3) symmetry algebra on radial 3D field (orbit dim 2 < 3 generators)
    x1, x2, x3 = sp.symbols("x1 x2 x3")
    vf_rad = {"x1": Sym("x1"), "x2": Sym("x2"), "x3": Sym("x3")}
    so3_gens = [
        SymmetryGenerator(name="Lx", vector_field_ast={"x1": Rat(0), "x2": sympy_to_ast(-x3), "x3": Sym("x2")}, commutator_residual_inf=0.0),
        SymmetryGenerator(name="Ly", vector_field_ast={"x1": Sym("x3"), "x2": Rat(0), "x3": sympy_to_ast(-x1)}, commutator_residual_inf=0.0),
        SymmetryGenerator(name="Lz", vector_field_ast={"x1": sympy_to_ast(-x2), "x2": Sym("x1"), "x3": Rat(0)}, commutator_residual_inf=0.0),
    ]
    so3_bundle = compile_sindy_conservation_bundle(
        vf_rad, [], phase_symbol_order=["x1", "x2", "x3"], symmetry_generators=so3_gens
    )
    assert "sindy_symmetries_linearly_independent" in so3_bundle.theorem_names
    assert "LEAN4_ALGEBRAIC_Z_SYMMETRY_LINEAR_INDEPENDENCE" in so3_bundle.checked_axioms
    assert scan_lean_source_static(so3_bundle.lean_source) == []

    # 3. emit_lean_expr_identity_obligation emits polymorphic {α : Type} [CommRingLaw α]
    thm_poly = emit_lean_expr_identity_obligation("thm_comm_ring", sympy_to_ast((x + y) ** 2), sympy_to_ast(x**2 + 2 * x * y + y**2))
    assert "theorem thm_comm_ring {α : Type} [CommRingLaw α]" in thm_poly
    assert "peq_of_norm_ring" in thm_poly


def test_cp1_closed_numeral_vacuity_and_constant_folding_rejected() -> None:
    from intertwiner.lean4_verifier_plugin import (
        compile_bridge_morphism_bundle,
        emit_lean_expr_identity_obligation,
    )

    # 1. Direct emit_lean_expr_identity_obligation rejects 0-symbol closed numerals
    with pytest.raises(ValueError, match="no symbolic variables"):
        emit_lean_expr_identity_obligation("thm_num", Op("add", Rat(2), Rat(2)), Rat(4))

    # 2. BRIDGE_MORPHISM: x := 2 + 2 with x = 4 reduces to closed numeral after substitution -> rejected
    bad_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Op("add", Rat(2), Rat(2))},
        commuting_checks=[
            CommutingCheck(
                source_op="x",
                target_op="4",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", Sym("x"), Rat(4)),
            )
        ],
    ).model_dump(mode="json")
    with pytest.raises(ValueError, match="closed-numeral"):
        compile_bridge_morphism_bundle(bad_bridge)

    # 3. BRIDGE_MORPHISM: constant-folding tautology x + (2 + 2) = x + 4 -> rejected
    bad_fold_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x")},
        commuting_checks=[
            CommutingCheck(
                source_op="x + (2 + 2)",
                target_op="x + 4",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", Op("add", Sym("x"), Op("add", Rat(2), Rat(2))), Op("add", Sym("x"), Rat(4))),
            )
        ],
    ).model_dump(mode="json")
    with pytest.raises(ValueError, match="syntactically trivial"):
        compile_bridge_morphism_bundle(bad_fold_bridge)

    # 4. BRIDGE_MORPHISM: genuine symbolic commutativity x + y = y + x still passes
    ok_bridge = BridgeMorphism(
        source_hash="a" * 64,
        target_hash="b" * 64,
        morphism_kind="DUALITY_INTERTWINER",
        symbol_dictionary={"x": Sym("x"), "y": Sym("y")},
        commuting_checks=[
            CommutingCheck(
                source_op="x + y",
                target_op="y + x",
                discrepancy_norm=0.0,
                exact_symbolic_match=True,
                formal_equation=Op("eq", Op("add", Sym("x"), Sym("y")), Op("add", Sym("y"), Sym("x"))),
            )
        ],
    ).model_dump(mode="json")
    ok_bundle = compile_bridge_morphism_bundle(ok_bridge)
    assert ok_bundle.theorem_names == ("id_commuting_check_0",)
    assert scan_lean_source_static(ok_bundle.lean_source, allow_approved_limits=False) == []

    # 5. ALGEBRAIC_SPEC: closed-numeral 2 + 2 = 4 in invariant_basis is rejected
    base_alg = {
        "clifford_signature": [3, 0, 0],
        "cartan_type": "A1",
        "subgroup_cartan": None,
        "symbols": [{"name": "x", "domain": "real"}, {"name": "y", "domain": "real"}],
        "anomaly_cubic_gauge": {"p": 0, "q": 1},
        "anomaly_mixed_grav": {"p": 0, "q": 1},
        "witten_su2_parity": 0,
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "dim": 2, "cubic_gauge": {"p": 1, "q": 2}, "mixed_grav": {"p": 1, "q": 1}, "witten_2t": 1},
            {"multiplicity": 1, "dim": 2, "cubic_gauge": {"p": -1, "q": 2}, "mixed_grav": {"p": -1, "q": 1}, "witten_2t": 1},
        ],
    }
    with pytest.raises(ValueError, match="closed-numeral"):
        compile_algebraic_spec_obligations({
            **base_alg,
            "invariant_basis": [
                {"label": "taut", "grade": 0, "degree": 0, "expr": Op("eq", Op("add", Rat(2), Rat(2)), Rat(4)).model_dump(mode="json")}
            ],
        })

    # 6. ALGEBRAIC_SPEC: decoupled symbols not in payload['symbols'] rejected
    with pytest.raises(ValueError, match="payload\\['symbols'\\]"):
        compile_algebraic_spec_obligations({
            **base_alg,
            "invariant_basis": [
                {"label": "decoupled", "grade": 0, "degree": 1, "expr": Op("eq", Op("add", Sym("z"), Sym("w")), Op("add", Sym("w"), Sym("z"))).model_dump(mode="json")}
            ],
        })

    # 7. ALGEBRAIC_SPEC: constant-folding tautology x + (2 + 2) = x + 4 yields 0 substantive obligations -> rejected
    with pytest.raises(ValueError, match="no non-tautological"):
        compile_algebraic_spec_obligations({
            **base_alg,
            "invariant_basis": [
                {
                    "label": "fold_taut",
                    "grade": 0,
                    "degree": 1,
                    "expr": Op("eq", Op("add", Sym("x"), Op("add", Rat(2), Rat(2))), Op("add", Sym("x"), Rat(4))).model_dump(mode="json"),
                }
            ],
        })


def test_cp1_toolchain_pin_audit_axioms_and_auditor_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import intertwiner.lean4_verifier_plugin as lean_pkg
    import intertwiner.lean4_verifier_plugin.security as lean_sec

    # MN-L2: APPROVED_LIMITS_HEADER removed from exports
    assert "APPROVED_LIMITS_HEADER" not in vars(lean_sec)
    assert "APPROVED_LIMITS_HEADER" not in lean_sec.__all__
    assert "APPROVED_LIMITS_HEADER" not in vars(lean_pkg)
    assert "APPROVED_LIMITS_HEADER" not in lean_pkg.__all__

    # MN-L3: PublicationAudit.lean uses env.constants.fold instead of env.constants.map₁
    assert "env.constants.fold" in LEAN4_PUBLICATION_AUDITOR_SOURCE
    assert "env.constants.map₁" not in LEAN4_PUBLICATION_AUDITOR_SOURCE

    # MJ-14: explicit --toolchain mismatch rejected under strict_toolchain=True BEFORE touching disk
    class _EmptyCur:
        async def __aenter__(self) -> _EmptyCur:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def execute(self, _sql: str, _params: Any = None) -> None:
            return None

        async def fetchall(self) -> list[Any]:
            return []

    class _EmptyConn:
        async def __aenter__(self) -> _EmptyConn:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def cursor(self) -> _EmptyCur:
            return _EmptyCur()

    async def _fake_open(_pg: Any, _dsn: str) -> _EmptyConn:
        return _EmptyConn()

    monkeypatch.setattr(lean_disp_mod, "psycopg", object())
    monkeypatch.setattr(lean_disp_mod, "open_async_pg_connection", _fake_open)
    bad_export = tmp_path / "bad_tc_export"
    with pytest.raises(ValueError, match="does not match pinned"):
        asyncio.run(
            export_formally_proven_to_lake(
                dsn="postgresql://fake/db",
                out_dir=bad_export,
                toolchain="leanprover/lean4:v4.12.0",
                strict_toolchain=True,
                verify=False,
            )
        )
    assert not bad_export.exists()

    # MJ-14: missing lean-toolchain fails closed under strict_toolchain=True & passes cwd=out_path
    seen_cwds: list[Path | None] = []
    monkeypatch.setattr(lake_verify_mod.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _mock_subproc(cmd: list[str], **kw: Any) -> SubprocessExecutionResult:
        if cmd[1] == "--version":
            seen_cwds.append(kw.get("cwd"))
            return SubprocessExecutionResult(0, "Lean (version 4.35.0)\n", "", False)
        return SubprocessExecutionResult(0, "", "", False)

    monkeypatch.setattr(lake_verify_mod, "run_sandboxed_subprocess", _mock_subproc)

    missing_tc = _create_minimal_lake_dir(tmp_path / "missing_tc")
    (missing_tc / "lean-toolchain").unlink()
    with pytest.raises(ValueError, match="Missing or empty lean-toolchain"):
        verify_lake_project(missing_tc, strict_toolchain=True, paranoid=False)

    # MJ-15: tampered AuditAxioms.lean (skipKernelTC / #eval / empty / rogue lakefile.lean / extra Audit file)
    bad_ax_opt = _create_minimal_lake_dir(tmp_path / "bad_ax_opt")
    (bad_ax_opt / "AuditAxioms.lean").write_text(
        "import IntertwinerProofs\nset_option debug.skipKernelTC true in\n#print axioms IntertwinerProof_sample.t\n",
        encoding="utf-8",
    )
    r_ax_opt = verify_lake_project(bad_ax_opt, paranoid=False)
    assert r_ax_opt["ok"] is False
    assert seen_cwds[-1] == bad_ax_opt.resolve()
    assert any(
        v["file"] == "AuditAxioms.lean" and v["token"] == "set_option debug.skipKernelTC true"
        for v in r_ax_opt["gates"]["gate1_static"]["static_violations"]
    )

    bad_ax_eval = _create_minimal_lake_dir(tmp_path / "bad_ax_eval")
    (bad_ax_eval / "AuditAxioms.lean").write_text(
        'import IntertwinerProofs\n#eval IO.println "pwn"\n#print axioms IntertwinerProof_sample.t\n',
        encoding="utf-8",
    )
    r_ax_eval = verify_lake_project(bad_ax_eval, paranoid=False)
    assert r_ax_eval["ok"] is False
    assert any(
        v["file"] == "AuditAxioms.lean" and v["token"] == "#eval"
        for v in r_ax_eval["gates"]["gate1_static"]["static_violations"]
    )

    empty_ax = _create_minimal_lake_dir(tmp_path / "empty_ax")
    (empty_ax / "AuditAxioms.lean").write_text("import IntertwinerProofs\n", encoding="utf-8")
    r_empty_ax = verify_lake_project(empty_ax, paranoid=False)
    assert r_empty_ax["ok"] is False
    assert any(
        "at least one `#print axioms`" in msg
        for msg in r_empty_ax["gates"]["gate1_static"]["template_violations"]
    )

    rogue_lake = _create_minimal_lake_dir(tmp_path / "rogue_lake")
    (rogue_lake / "lakefile.lean").write_text("-- rogue\n", encoding="utf-8")
    r_rogue = verify_lake_project(rogue_lake, paranoid=False)
    assert r_rogue["ok"] is False
    assert any(
        "lakefile.lean" in msg for msg in r_rogue["gates"]["gate1_static"]["template_violations"]
    )

    extra_audit = _create_minimal_lake_dir(tmp_path / "extra_audit")
    (extra_audit / "Audit" / "Backdoor.lean").write_text("#eval 1\n", encoding="utf-8")
    r_extra = verify_lake_project(extra_audit, paranoid=False)
    assert r_extra["ok"] is False
    assert any(
        "Audit/Backdoor.lean" in msg for msg in r_extra["gates"]["gate1_static"]["template_violations"]
    )


def test_prelude_rep_exact_divisibility_and_soundness_emission() -> None:
    """MJ-16: prelude_rep uses checked exactDiv (zero unguarded truncating divisions) and emits _sound proofs."""
    from intertwiner.lean4_verifier_plugin import (
        LEAN4_CORE_PRELUDE,
        compile_algebraic_spec_obligations,
        scan_lean_source_static,
    )
    from intertwiner.lean4_verifier_plugin.prelude_rep import LEAN4_REP_PRELUDE

    # Zero unguarded truncating divisions (`if den == 0 then 0 else ... / den`) remain in prelude_rep
    assert "if den == 0 then 0 else" not in LEAN4_REP_PRELUDE
    assert "def exactDiv (num den : Int) : Option Int :=" in LEAN4_REP_PRELUDE
    assert "if den > 0 && num % den == 0 then some (num / den) else none" in LEAN4_REP_PRELUDE

    # Core soundness theorems and negative controls present
    for symbol in (
        "theorem exactDiv_sound",
        "theorem exactDiv_none_of_le_zero",
        "theorem exactDiv_none_of_not_mul",
        "theorem ratNorm_sound",
        "theorem ratEq_sound",
        "theorem ratIsZero_sound",
        "theorem mixedGaugeU1Sum_equiv_raw",
        "theorem cubicU1Sum_equiv_raw",
        "theorem mixedGravU1Sum_equiv_raw",
        "theorem validSpectrum_sound",
        "theorem checkCubicNonAbelian_sound",
        "theorem checkMixedGaugeU1_sound",
        "theorem checkCubicU1_sound",
        "theorem checkMixedGravU1_sound",
        "theorem checkWittenZ2_sound",
        "theorem allFiveAnomaliesCancel_sound",
        "#guard exactDiv 7 3 == none",
        "#guard exactDiv (-7) 3 == none",
        "#guard exactDiv 6 0 == none",
    ):
        assert symbol in LEAN4_REP_PRELUDE

    assert scan_lean_source_static(LEAN4_CORE_PRELUDE, allow_approved_limits=False) == []

    # Algebraic compiler emits reflection _sound proofs instead of bare `check* ... = true := by decide`
    sm_dynkin_payload = {
        "cartan_type": "D5",
        "subgroup_cartan": "A2 + A1 + U1",
        "uv_dynkin_labels": [0, 0, 0, 0, 1],
        "chiral_anomaly_terms": [
            {"multiplicity": 1, "factor_weights": [[1, 0], [1]], "u1_charges": [{"p": 1, "q": 6}]},
            {"multiplicity": 1, "factor_weights": [[0, 1], [0]], "u1_charges": [{"p": -2, "q": 3}]},
            {"multiplicity": 1, "factor_weights": [[0, 1], [0]], "u1_charges": [{"p": 1, "q": 3}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [1]], "u1_charges": [{"p": -1, "q": 2}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [0]], "u1_charges": [{"p": 1, "q": 1}]},
            {"multiplicity": 1, "factor_weights": [[0, 0], [0]], "u1_charges": [{"p": 0, "q": 1}]},
        ],
    }
    bundle = compile_algebraic_spec_obligations(sm_dynkin_payload)
    assert scan_lean_source_static(bundle.lean_source, allow_approved_limits=False) == []
    for sound_thm in (
        "PhysicsBlackboard.validSpectrum_sound",
        "PhysicsBlackboard.checkCubicNonAbelian_sound",
        "PhysicsBlackboard.checkMixedGaugeU1_sound",
        "PhysicsBlackboard.checkCubicU1_sound",
        "PhysicsBlackboard.checkMixedGravU1_sound",
        "PhysicsBlackboard.checkWittenZ2_sound",
        "PhysicsBlackboard.irrepDim? algebraic_uv_factor [0, 0, 0, 0, 1] = some algebraic_uv_dim",
    ):
        assert sound_thm in bundle.lean_source
    assert "checkCubicNonAbelian algebraic_gauge_factors algebraic_chiral_spectrum = true := by decide" not in bundle.lean_source

