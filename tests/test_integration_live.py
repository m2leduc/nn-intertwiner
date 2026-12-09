from __future__ import annotations

import asyncio
import os
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

# =============================================================================
# 10. Optional Live External-Service Integration Tests (--run-live)
# =============================================================================

@pytest.mark.gap
def test_live_gap_lie_and_sla_e6_chain() -> None:
    from intertwiner.blackboard_ast import ExactRational
    from intertwiner.gap_lie_verifier import (
        AlgebraicSpecRef,
        DynamicalSpecRef,
        verify_structure_constants_against_algebraic_spec,
    )
    from intertwiner.gap_sla_branching import ChiralMultiplet, CosetEmbeddingSpec
    from intertwiner.gap_sla_chain import (
        ChainStepSpec,
        SymmetryBreakingChainSpec,
        verify_symmetry_breaking_chain,
    )

    su2_sc = {
        "T1,T2->T3": ExactRational(p=1, q=1),
        "T2,T3->T1": ExactRational(p=1, q=1),
        "T3,T1->T2": ExactRational(p=1, q=1),
    }
    cert, an = verify_structure_constants_against_algebraic_spec(
        DynamicalSpecRef(canonical_hash="live_su2", generator_names=["T1", "T2", "T3"], structure_constants=su2_sc),
        AlgebraicSpecRef(canonical_hash="live_a1", cartan_type="A1"),
        real_form_policy="compact",
    )
    assert cert.verdict == "PASS" and an is not None and an.killing_signature == (0, 3, 0)

    e6_spec = SymmetryBreakingChainSpec(
        canonical_hash="live_e6_chain",
        uv_cartan_type="E6",
        steps=[
            ChainStepSpec(
                step_name="E6_to_SO10_x_U1psi",
                target_factor_index=0,
                target_subgroup_cartan="D5 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[6]),
                u1_labels=["U1_psi"],
            ),
            ChainStepSpec(
                step_name="SO10_to_SU5_x_U1chi",
                target_factor_index=0,
                target_subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                u1_labels=["U1_chi"],
            ),
            ChainStepSpec(
                step_name="SU5_to_SM",
                target_factor_index=0,
                target_subgroup_cartan="A2 + A1 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                u1_labels=["U1_Y"],
            ),
        ],
        chiral_spectrum=[ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=1)],
        normalize_u1_primitive=True,
    )
    c_cert, c_an = verify_symmetry_breaking_chain(e6_spec)
    assert c_cert.verdict == "PASS" and c_an is not None

@pytest.mark.lean4
def test_live_lean4_formal_proof_upgrades_and_rejection() -> None:
    from intertwiner.blackboard_ast import sympy_to_ast
    from intertwiner.blackboard_worker import canonical_payload_hash
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
    from intertwiner.jet_sindy_poincare import CandidateInvariant, DynamicalInvariantSpec, SymbolDecl
    from intertwiner.lean4_sindy_conservation import compile_sindy_conservation_bundle
    from intertwiner.unified_blackboard_worker import UnifiedGateDispatcher

    dispatcher = UnifiedGateDispatcher()

    # 1. boundary_sq == 0 formal proof
    cplx = TorusCellComplex2D(4)
    disc_payload = DiscreteComplexSpec(
        complex_type="CELL_GAUGE_COMPLEX",
        canonical_graph_hash=cplx.canonical_graph_hash,
        max_dim=2,
        boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
    ).model_dump(mode="json")
    h_disc = canonical_payload_hash("DISCRETE_COMPLEX", disc_payload)
    r_lean = dispatcher.evaluate(
        canonical_hash=h_disc,
        artifact_kind="DISCRETE_COMPLEX",
        payload=disc_payload,
        requested_gate="LEAN4",
        current_epistemic_state="SYMBOLIC_PASS",
    )
    assert r_lean.verdict == "PASS" and r_lean.granted_state == "FORMALLY_PROVEN"

    # 2. Exact Laurent RG conservation dh/dt = 0 formal proof + false-claim rejection
    a1, a2 = sp.symbols("a1 a2")
    vf = {"a1": sympy_to_ast(-14 * a1**2), "a2": sympy_to_ast(sp.Rational(-19, 3) * a2**2)}
    dyn_payload = DynamicalInvariantSpec(
        source_complex_hash=h_disc,
        phase_symbols=[SymbolDecl(name="a1"), SymbolDecl(name="a2")],
        jet_order=1, ambient_dim=2, intrinsic_dim_est=1.0, invariant_count_gap=1,
        noise_scale_plateau=(0.01, 0.1),
        conserved_invariants=[
            CandidateInvariant(expr=sympy_to_ast(a1**(-1) - sp.Rational(42, 19) * a2**(-1)), complexity_nodes=6, max_drift_dh_dt=0.0)
        ],
    ).model_dump(mode="json")
    dyn_payload["vector_field_ast"] = {k: v.model_dump(mode="json") for k, v in vf.items()}
    h_dyn = canonical_payload_hash("DYNAMICAL_INVARIANT", dyn_payload)
    r_rg = dispatcher.evaluate(
        canonical_hash=h_dyn,
        artifact_kind="DYNAMICAL_INVARIANT",
        payload=dyn_payload,
        requested_gate="LEAN4",
        current_epistemic_state="SYMBOLIC_PASS",
    )
    assert r_rg.verdict == "PASS" and r_rg.granted_state == "FORMALLY_PROVEN"

    bad_bundle = compile_sindy_conservation_bundle(vf, [sympy_to_ast(a1 + a2)], phase_symbol_order=["a1", "a2"])
    assert not dispatcher.lean_plugin.run_lean_bundle(bad_bundle).ok

@pytest.mark.postgres
def test_live_postgres_two_stage_worker_and_blob_registration(tmp_path: Path) -> None:
    import psycopg

    from intertwiner.blackboard_worker import BlackboardGateway
    from intertwiner.equivariant_simplicial_gnn import DiscreteComplexSpec, TorusCellComplex2D
    from intertwiner.off_blackboard_store import LocalArtifactStore, register_blob_in_postgres
    from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
    from intertwiner.unified_blackboard_worker import UnifiedAsyncBlackboardWorker, UnifiedGateDispatcher

    dsn = os.environ["BLACKBOARD_TEST_DSN"]

    async def _run_pg() -> None:
        # Submit a valid DISCRETE_COMPLEX, process Stage-1 AUTO (and optional Stage-2 LEAN4)
        gw = BlackboardGateway(dsn)
        cplx = TorusCellComplex2D(4)
        disc_spec = DiscreteComplexSpec(
            complex_type="CELL_GAUGE_COMPLEX",
            canonical_graph_hash=cplx.canonical_graph_hash,
            max_dim=2,
            boundary_ops={1: cplx.d1_z, 2: cplx.d2_z},
        )
        h_disc = await gw.submit_artifact(
            artifact_kind="DISCRETE_COMPLEX",
            payload_obj=disc_spec,
            producer_module="equivariant_gnn",
            model_version="pytest_pg_v1",
            precision_mode="fp64",
            ood_regime_tag="pytest_L4",
            invariance_class="STRICT_INVARIANT",
        )

        worker = UnifiedAsyncBlackboardWorker(
            dsn, dispatcher=UnifiedGateDispatcher(), auto_enqueue_lean4=True
        )
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            while await worker.process_one_job(conn):
                pass
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT epistemic_state FROM blackboard_artifacts WHERE canonical_hash = %s",
                    (h_disc,),
                )
                state = (await cur.fetchone())[0]
        assert state in ("SYMBOLIC_PASS", "FORMALLY_PROVEN")

        # Register a LocalArtifactStore blob linked to h_disc in PostgreSQL
        b_store = LocalArtifactStore(tmp_path / "pg_blobs")
        dummy_b = GUTYukawaBoundaryExport(
            bridge_hash=h_disc, config_label="pg_test", v_ew_gev=174.104,
            Y_u=np.eye(3, dtype=np.complex128), Y_d=np.eye(3, dtype=np.complex128),
            Y_e=np.eye(3, dtype=np.complex128), Y_nu=np.eye(3, dtype=np.complex128),
            M_R_gev=np.eye(3, dtype=np.complex128) * 1e12,
            M_L_gev=np.zeros((3, 3), dtype=np.complex128),
            M_nu_light_ev=np.zeros((3, 3), dtype=np.complex128),
        )
        rec = b_store.put_gut_boundary(dummy_b)
        await register_blob_in_postgres(dsn, rec, artifact_hash=h_disc, link_role="gut_boundary")

    asyncio.run(_run_pg())
