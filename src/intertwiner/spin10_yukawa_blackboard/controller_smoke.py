from __future__ import annotations

import logging
import tempfile

import numpy as np
import torch

from intertwiner.blackboard_controller import (
    InMemoryBlackboardStore,
)
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
)
from intertwiner.off_blackboard_store import (
    LocalArtifactStore,
)
from intertwiner.spin10_yukawa_optimizer import (
    OptimizerConfig,
)

from .controller import YukawaOuterSearchController
from .dispatcher import YukawaAwareGateDispatcher
from .models import _rat_ast
from .shooting_helpers import YukawaAdaptiveHyperparams

logger = logging.getLogger(__name__)

# =============================================================================
# 5. End-to-End Smoke Test: 16 NO/IO Grid, Blob Store, 2-Loop Shooting & RG Repair
# =============================================================================

async def _run_full_shooting_and_blob_test(rounds: int = 6) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dispatcher = YukawaAwareGateDispatcher()
    store = InMemoryBlackboardStore(dispatcher=dispatcher)

    with tempfile.TemporaryDirectory(prefix="yukawa_ctrl_blobs_") as tmpdir:
        blob_store = LocalArtifactStore(tmpdir)
        fast_hp = YukawaAdaptiveHyperparams(
            batch_size=10,
            adam_steps=140,
            top_k_polish=2,
            lbfgs_steps=25,
            basin_hops=1,
            shooting_rounds=2,
            rg_points_per_segment=20,
            lam_gut=0.04,
            max_chi2_accept=500.0,     # Loose smoke-test budget; tighten to 25.0 in production
            max_mz_chi2_accept=1000.0, # Loose smoke-test budget; tighten to 35.0 in production
        )
        ctrl = YukawaOuterSearchController(
            store,
            blob_store=blob_store,
            yukawa_hyperparams=fast_hp,
            seed=42,
            device=dev,
        )

        # 1. Confirm complete 16-configuration NO/IO sweep grid
        assert len(ctrl.yukawa_addon._grid) == 16
        assert {k[1] for k in ctrl.yukawa_addon._grid} == {"NO", "IO"}
        logger.info("[PASS] 16-configuration NO/IO grid verified (device=%s).", dev)

        # 2. Inject a deliberate RG_HIGGS_INSTABILITY counterexample -> verify automatic repair
        bad_rg_bridge = BridgeMorphism(
            source_hash="uv_spin10_cl10_0",
            target_hash="ir_mz_NO_loop2_bad_lambda",
            morphism_kind="RG_FLOW_LIFT",
            symbol_dictionary={"RG_Min_Higgs_Lambda": _rat_ast(-0.25)},
            commuting_checks=[
                CommutingCheck(
                    source_op="coupled_rg_higgs_stability_bound",
                    target_op="min_mu lambda(mu) >= -0.050",
                    discrepancy_norm=0.20,
                    exact_symbolic_match=False,
                )
            ],
        )
        bad_h = await store.submit(
            artifact_kind="BRIDGE_MORPHISM",
            payload=bad_rg_bridge.model_dump(mode="json"),
            producer_module="rg_generator",
            model_version="deliberate_instability_test",
            precision_mode="fp64",
            ood_regime_tag="seed_rg_instability",
            invariance_class="STRICT_INVARIANT",
        )
        assert store.artifacts[bad_h].epistemic_state == "REFUTED"
        assert store.feedback_rows[0][0].violation_code == "RG_HIGGS_INSTABILITY"
        ctrl.yukawa_addon.config_by_hash[bad_h] = OptimizerConfig(mode="M1_10_126", ordering="IO")

        # 3. Run 4-arm controller: Round 1 repairs RG_HIGGS_INSTABILITY (escalating lam_gut)
        #    and executes 2-loop UV->IR shooting on IO, persisting all 3 blobs!
        summaries = await ctrl.run(max_rounds=rounds)
        assert summaries[0].was_repair and summaries[0].selected_arm == "yukawa_fit"
        assert len(summaries[0].submitted_hashes) == 2
        assert ctrl.yukawa_addon.hp.lam_gut > 0.04, "Repair failed to raise lam_gut!"

        # 4. Verify LocalArtifactStore integrity & linked blobs
        scrub = blob_store.verify_all()
        assert scrub["verified_count"] >= 3 and scrub["corrupt_count"] == 0, scrub
        h_uv_0, h_rg_0 = summaries[0].submitted_hashes
        assert ("gut_boundary" in [r for r, _ in ctrl.blob_links[h_uv_0]])
        rg_roles = {r for r, _ in ctrl.blob_links[h_rg_0]}
        assert rg_roles == {"rg_states", "sindy_jets"}, rg_roles

        # Reload persisted GUT boundary and verify exact matrix preservation
        b_hash_0 = ctrl.blob_links[h_uv_0][0][1]
        loaded_b = blob_store.load_gut_boundary(b_hash_0, verify_hash=True)
        assert np.array_equal(loaded_b.Y_u, ctrl.yukawa_addon.last_boundary_exports[h_uv_0].Y_u)

        logger.info("--- Updated YukawaOuterSearchController Summary ---")
        logger.info(
            "[PASS] Repaired RG_HIGGS_INSTABILITY (lam_gut: 0.04 -> %.2f); "
            "shooting refined %d config target(s).",
            ctrl.yukawa_addon.hp.lam_gut,
            len(ctrl.yukawa_addon.targets_by_config),
        )
        logger.info(
            "[PASS] LocalArtifactStore verified %d blobs (corrupt=%d); linked artifacts=%d",
            scrub["verified_count"],
            scrub["corrupt_count"],
            len(ctrl.blob_links),
        )
        for arm_name, st in ctrl.memory.arms.items():
            logger.info(
                "  Arm %11s: pulls=%d, passes=%d, fails=%d, reward=%.2f",
                arm_name,
                st.pulls,
                st.passes,
                st.fails,
                st.reward_sum,
            )
