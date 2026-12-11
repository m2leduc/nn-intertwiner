from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from intertwiner.blackboard_controller import (
    ArmStats,
    BlackboardArtifactRow,
    BlackboardStore,
    ControllerRoundSummary,
    CounterexampleRow,
    InMemoryBlackboardStore,
    OuterSearchController,
    PostgresBlackboardStore,
    RepairTicket,
)
from intertwiner.blackboard_worker import canonical_payload_hash
from intertwiner.clifford_bridge_proposer import (
    BridgeMorphism,
    CommutingCheck,
    hash_bridge_morphism,
)
from intertwiner.clifford_yukawa_generator import TextureParameterCodec
from intertwiner.off_blackboard_store import (
    LocalArtifactStore,
    register_blob_in_postgres,
)
from intertwiner.spin10_yukawa_observables import BatchedSpin10YukawaTexture
from intertwiner.spin10_yukawa_optimizer import (
    OptimizerConfig,
)

if TYPE_CHECKING:
    from intertwiner.off_blackboard_store import BlobRecord
from .dispatcher import _YUKAWA_OP_TO_VIOLATION, YukawaAwareGateDispatcher
from .models import _rat_ast
from .proposal import YukawaAdaptiveHyperparams, YukawaProposalAddon

logger = logging.getLogger(__name__)

# =============================================================================
# 4. 4-Arm YukawaOuterSearchController (16 NO/IO + Blob Store + 2-Loop Shooting)
# =============================================================================

class YukawaOuterSearchController(OuterSearchController):
    """
    4-arm outer search controller unifying:
      - All 16 Spin(10) (M1/M3 x NO/IO x Type-I/Type-I+II x delta_pred/Jcp) configs
      - Automatic 2-loop UV-to-IR target shooting & RG_FLOW_LIFT BridgeMorphism emission
      - Content-addressed LocalArtifactStore persistence (GUT boundary, RG states, Jets)
      - Automatic PostgreSQL artifact_blobs/artifact_blob_links registration when DSN active
    """

    def __init__(
        self,
        store: BlackboardStore,
        *,
        blob_store: LocalArtifactStore | None = None,
        blob_root_dir: str | Path | None = None,
        ckpt_root_dir: str | Path | None = None,
        pg_dsn: str | None = None,
        yukawa_hyperparams: YukawaAdaptiveHyperparams | None = None,
        exploration_c: float = 1.35,
        seed: int = 42,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            store,
            exploration_c=exploration_c,
            seed=seed,
            device=device,
            ckpt_root_dir=ckpt_root_dir,
        )
        self.memory.arms["yukawa_fit"] = ArmStats()
        self.yukawa_addon = YukawaProposalAddon(
            hyperparams=yukawa_hyperparams,
            ckpt_root_dir=self.ckpt_root_dir,
            seed=seed,
            device=device,
        )

        # Auto-resolve PostgreSQL DSN from PostgresBlackboardStore when not passed explicitly
        if pg_dsn is None and isinstance(store, PostgresBlackboardStore):
            pg_dsn = store.dsn
        self.pg_dsn = pg_dsn

        if blob_store is not None:
            self.blob_store: LocalArtifactStore | None = blob_store
        elif blob_root_dir is not None:
            self.blob_store = LocalArtifactStore(blob_root_dir)
        else:
            self.blob_store = None

        # Tracks (artifact_hash -> [(link_role, blob_hash)]) for inspection & offline tests
        self.blob_links: dict[str, list[tuple[str, str]]] = {}
        self._pending_round_signals: tuple[list[BlackboardArtifactRow], int, int] | None = None
        self._pending_round_selection: tuple[Any, RepairTicket | None] | None = None
        self._pending_yukawa_niches: dict[str, tuple[Any, ...]] = {}

    def _compile_repair_ticket(
        self, fb: CounterexampleRow, failed_row: BlackboardArtifactRow | None
    ) -> RepairTicket | None:
        code = fb.violation_code
        yukawa_rg_codes = set(_YUKAWA_OP_TO_VIOLATION.values())

        if code not in yukawa_rg_codes:
            for f in fb.witness.get("failures", []):
                src_op = f.get("source_op")
                if isinstance(src_op, str) and src_op in _YUKAWA_OP_TO_VIOLATION:
                    code = _YUKAWA_OP_TO_VIOLATION[src_op]
                    break

        if code in yukawa_rg_codes:
            patch_hint: dict[str, Any] = {"witness": fb.witness}
            if failed_row is not None:
                tag_u = f"{failed_row.ood_regime_tag}".upper()
                if "M3_10_126_120_SCPV" in tag_u:
                    patch_hint["mode"] = "M3_10_126_120_scpv"
                elif "FULL_10_126_120" in tag_u:
                    patch_hint["mode"] = "full_10_126_120"
                elif "M1_10_126" in tag_u:
                    patch_hint["mode"] = "M1_10_126"
                if "_IO_" in tag_u or "|IO|" in tag_u or tag_u.endswith("_IO"):
                    patch_hint["ordering"] = "IO"
                elif "_NO_" in tag_u or "|NO|" in tag_u or tag_u.endswith("_NO"):
                    patch_hint["ordering"] = "NO"
                if "TYPEI+II" in tag_u:
                    patch_hint["include_type_ii"] = True
                elif "TYPEI_" in tag_u or "|TYPEI|" in tag_u:
                    patch_hint["include_type_ii"] = False
                if "JCP" in tag_u:
                    patch_hint["weight_pmns_J"] = 1.0
                elif "DELTA_PRED" in tag_u:
                    patch_hint["weight_pmns_J"] = 0.0
            return RepairTicket(
                source_feedback_id=fb.feedback_id,
                failed_hash=fb.target_hash,
                violation_code=code,
                target_arm="yukawa_fit",
                patch_hint=patch_hint,
            )

        return super()._compile_repair_ticket(fb, failed_row)

    async def _persist_and_link_blob(
        self,
        rec: BlobRecord,
        artifact_hash: str,
        link_role: str,
        *,
        conn: Any = None,
    ) -> None:
        self.blob_links.setdefault(artifact_hash, []).append((link_role, rec.blob_hash))
        if self.pg_dsn is not None or conn is not None:
            await register_blob_in_postgres(
                self.pg_dsn, rec, artifact_hash=artifact_hash, link_role=link_role, conn=conn
            )

    def _extra_tracked_hashes(self) -> Sequence[str]:
        return list(self._pending_yukawa_niches.keys())

    async def ingest_blackboard_signals(self) -> tuple[list[BlackboardArtifactRow], int, int]:
        if self._pending_round_signals is not None:
            cached = self._pending_round_signals
            self._pending_round_signals = None
            return cached
        verified, n_fb, n_matches = await super().ingest_blackboard_signals()
        # Deduplicate repair tickets by (arm, violation, config) and cap queue depth so
        # repeated NO failures cannot starve IO or other search arms.
        if len(self.memory.repair_queue) > 1:
            seen_keys: set[tuple[Any, ...]] = set()
            deduped: list[RepairTicket] = []
            for tkt in self.memory.repair_queue:
                h = tkt.patch_hint
                sig: tuple[Any, ...] = (
                    (tkt.target_arm, h.get("mode"), h.get("ordering"), h.get("include_type_ii"))
                    if tkt.target_arm == "yukawa_fit"
                    else (
                        tkt.target_arm,
                        tkt.violation_code,
                        h.get("mode"),
                        h.get("ordering"),
                        h.get("include_type_ii"),
                    )
                )
                if sig not in seen_keys:
                    seen_keys.add(sig)
                    deduped.append(tkt)
            self.memory.repair_queue.clear()
            self.memory.repair_queue.extend(deduped[-4:])
        by_hash = getattr(self, "_last_by_hash", {})
        verified_hashes = {r.canonical_hash for r in verified} | {
            h
            for h, row in by_hash.items()
            if row.epistemic_state in ("NUMERICAL_PASS", "SYMBOLIC_PASS", "FORMALLY_PROVEN")
        }
        for h_y in list(self._pending_yukawa_niches.keys()):
            if h_y in verified_hashes:
                niche = self._pending_yukawa_niches.pop(h_y)
                if niche not in self.memory.discovered_niches:
                    self.memory.discovered_niches.add(niche)
                    self.memory.arms["yukawa_fit"].reward_sum += 0.5
            elif h_y in self.memory.refuted_hashes or (
                h_y in by_hash and by_hash[h_y].epistemic_state == "REFUTED"
            ):
                self._pending_yukawa_niches.pop(h_y, None)
        return verified, n_fb, n_matches

    def _select_arm(self) -> tuple[Any, RepairTicket | None]:
        if self._pending_round_selection is not None:
            cached = self._pending_round_selection
            self._pending_round_selection = None
            return cached
        return super()._select_arm()

    async def run_one_round(self, round_index: int) -> ControllerRoundSummary:
        verified, n_fb, n_matches = await self.ingest_blackboard_signals()
        arm_name, repair = self._select_arm()

        if arm_name != "yukawa_fit":
            # Delegate base arms cleanly to OuterSearchController (no DRY drift)
            self._pending_round_signals = (verified, n_fb, n_matches)
            self._pending_round_selection = (arm_name, repair)
            try:
                return await super().run_one_round(round_index)
            finally:
                self._pending_round_signals = None
                self._pending_round_selection = None

        # --- Execute 'yukawa_fit' Arm (16 NO/IO + 2-Loop Shooting + Off-Blackboard Blobs) ---
        shot = await asyncio.to_thread(
            self.yukawa_addon.propose_with_shooting,
            verified,
            self.memory.refuted_hashes,
            repair=repair,
        )

        pkg = shot.uv_package
        fit = shot.fit
        rt = shot.round_trip

        # Precompute deterministic hashes and write local blobs BEFORE DB submission so
        # no committed blackboard artifact is ever observed without its linked local blobs.
        uv_model_ver = (
            self.yukawa_addon._last_flow_version_tag
            or f"spin10_yukawa_{fit.config.mode}_{fit.config.ordering}"
        )
        uv_payload = pkg.bridge.model_dump(mode="json")
        h_uv_pre = canonical_payload_hash("BRIDGE_MORPHISM", uv_payload)
        anchored_rg_bridge = rt.bridge.model_copy(update={"source_hash": h_uv_pre})
        rt = dataclasses.replace(
            rt,
            bridge=anchored_rg_bridge,
            bridge_hash=hash_bridge_morphism(anchored_rg_bridge),
        )
        rg_bridge_payload = anchored_rg_bridge.model_dump(mode="json")
        h_rg_pre = canonical_payload_hash("BRIDGE_MORPHISM", rg_bridge_payload)
        anchored_boundary = dataclasses.replace(pkg.boundary_export, bridge_hash=h_uv_pre)

        staged_blobs: list[tuple[BlobRecord, str, str]] = []
        if self.blob_store is not None:
            extra_meta: dict[str, Any] = {
                "texture_mode": fit.config.mode,
                "include_type_ii": bool(fit.config.include_type_ii),
            }
            if math.isfinite(fit.chi2_total):
                extra_meta["chi2_gut"] = float(fit.chi2_total)
            if math.isfinite(rt.chi2_mz_total):
                extra_meta["chi2_mz"] = float(rt.chi2_mz_total)
            try:
                extractor = self.yukawa_addon._ensure_engine()
                single_tex = BatchedSpin10YukawaTexture(
                    extractor,
                    batch_size=1,
                    mode=fit.config.mode,
                    include_type_ii=fit.config.include_type_ii,
                    v_ew_gev=anchored_boundary.v_ew_gev,
                ).to(self.yukawa_addon.device)
                single_tex.load_state_dict(fit.state_dict, strict=True)
                codec = TextureParameterCodec(
                    extractor, mode=fit.config.mode, include_type_ii=fit.config.include_type_ii
                )
                with torch.no_grad():
                    theta_np = codec.pack(single_tex)[0].detach().cpu().numpy()
                if np.all(np.isfinite(theta_np)):
                    extra_meta["theta"] = [float(x) for x in theta_np.tolist()]
                extra_meta["y126_diag_signs"] = [
                    float(x) for x in single_tex.y126_diag_signs[0].detach().cpu().tolist()
                ]
                extra_meta["vL_sign"] = float(single_tex.vL_sign[0].detach().cpu().item())
            except (RuntimeError, KeyError, ValueError) as exc:
                logger.warning("Skipping raw theta sidecar metadata on GUT boundary blob: %s", exc)

            rec_b = await asyncio.to_thread(
                self.blob_store.put_gut_boundary, anchored_boundary, extra_metadata=extra_meta
            )
            rec_rg = await asyncio.to_thread(self.blob_store.put_coupled_rg_result, rt.rg_result)
            staged_blobs.append((rec_b, h_uv_pre, "gut_boundary"))
            staged_blobs.append((rec_rg, h_rg_pre, "rg_states"))
            jet_segs = [list(seg) for seg in rt.jet_segments if seg]
            if not jet_segs and rt.jet_samples:
                jet_segs = [list(rt.jet_samples)]
            if jet_segs:
                rec_j = await asyncio.to_thread(self.blob_store.put_jet_trajectories, jet_segs)
                staged_blobs.append((rec_j, h_rg_pre, "sindy_jets"))

        # Submit h_uv, h_rg, and all PostgreSQL blob registrations atomically on one connection
        if isinstance(self.store, PostgresBlackboardStore):
            async with self.store._acquire_conn() as pg_conn:
                async with pg_conn.transaction():
                    h_uv = await self.store.submit(
                        artifact_kind="BRIDGE_MORPHISM",
                        payload=uv_payload,
                        producer_module="bridge_opt",
                        model_version=uv_model_ver,
                        precision_mode="fp64",
                        ood_regime_tag=shot.ood_regime_tag,
                        invariance_class="STRICT_INVARIANT",
                        parent_hashes=shot.parent_hashes,
                        residual_l2=(fit.chi2_total if math.isfinite(fit.chi2_total) else None),
                        conn=pg_conn,
                    )
                    h_rg = await self.store.submit(
                        artifact_kind="BRIDGE_MORPHISM",
                        payload=rg_bridge_payload,
                        producer_module="rg_generator",
                        model_version=f"coupled_rg_loop{rt.rg_result.loop_order}_{fit.config.ordering}",
                        precision_mode="fp64",
                        ood_regime_tag=f"{shot.ood_regime_tag}_mz",
                        invariance_class="STRICT_INVARIANT",
                        parent_hashes=[h_uv],
                        residual_l2=(rt.chi2_mz_total if math.isfinite(rt.chi2_mz_total) else None),
                        conn=pg_conn,
                    )
                    for rec_item, target_h, role_name in staged_blobs:
                        await self._persist_and_link_blob(rec_item, target_h, role_name, conn=pg_conn)
        else:
            h_uv = await self.store.submit(
                artifact_kind="BRIDGE_MORPHISM",
                payload=uv_payload,
                producer_module="bridge_opt",
                model_version=uv_model_ver,
                precision_mode="fp64",
                ood_regime_tag=shot.ood_regime_tag,
                invariance_class="STRICT_INVARIANT",
                parent_hashes=shot.parent_hashes,
                residual_l2=(fit.chi2_total if math.isfinite(fit.chi2_total) else None),
            )
            h_rg = await self.store.submit(
                artifact_kind="BRIDGE_MORPHISM",
                payload=rg_bridge_payload,
                producer_module="rg_generator",
                model_version=f"coupled_rg_loop{rt.rg_result.loop_order}_{fit.config.ordering}",
                precision_mode="fp64",
                ood_regime_tag=f"{shot.ood_regime_tag}_mz",
                invariance_class="STRICT_INVARIANT",
                parent_hashes=[h_uv],
                residual_l2=(rt.chi2_mz_total if math.isfinite(rt.chi2_mz_total) else None),
            )
            for rec_item, target_h, role_name in staged_blobs:
                await self._persist_and_link_blob(rec_item, target_h, role_name)

        # Match OuterSearchController duplicate pull accounting: increment pulls only on novel hashes
        if (h_uv not in self.memory.submitted_by_arm) or (h_rg not in self.memory.submitted_by_arm):
            self.memory.arms["yukawa_fit"].pulls += 1

        self._pending_yukawa_niches[h_uv] = pkg.niche
        self.memory.submitted_by_arm[h_uv] = "yukawa_fit"
        self.memory.submitted_by_arm[h_rg] = "yukawa_fit"
        weight_map: dict[str, float] | None = getattr(self.memory, "submitted_weight_by_hash", None)
        if weight_map is not None:
            weight_map[h_uv] = 0.5
            weight_map[h_rg] = 0.5
        self.yukawa_addon.config_by_hash[h_uv] = fit.config
        self.yukawa_addon.config_by_hash[h_rg] = fit.config
        self.yukawa_addon.last_boundary_exports[h_uv] = anchored_boundary
        # Bound long-running daemon caches to 2048 entries (FIFO eviction)
        cache_maps: tuple[dict[str, Any], ...] = (
            self.yukawa_addon.config_by_hash,
            self.yukawa_addon.last_boundary_exports,
            self.blob_links,
        )
        for cache_map in cache_maps:
            while len(cache_map) > 2048:
                cache_map.pop(next(iter(cache_map)))

        return ControllerRoundSummary(
            round_index=round_index,
            selected_arm="yukawa_fit",
            was_repair=(repair is not None),
            submitted_hashes=(h_uv, h_rg),
            counterexamples_ingested=n_fb,
            cross_model_matches=n_matches,
            discovered_niches_total=len(self.memory.discovered_niches),
        )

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
