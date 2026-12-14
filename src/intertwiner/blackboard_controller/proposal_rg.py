from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from intertwiner._shared import canonical_sha256
from intertwiner.equivariant_simplicial_gnn import (
    run_qec_tanner_rg_experiment,
    run_su2_simplicial_rg_experiment,
)
from intertwiner.gap_lie_verifier import AlgebraicSpecRef
from intertwiner.jet_sindy_poincare import (
    InvariantScorerFn,
    analyze_jet_trajectories,
    pack_jet_trajectories,
)
from intertwiner.lean4_sindy_conservation.plugin import attach_sindy_vector_field

from .models import BlackboardArtifactRow, RepairTicket, SearchMemory
from .proposal_sindy_advisory import (
    estimate_amortized_intrinsic_dim,
    make_pruner_invariant_scorer,
)


class _RgAndSindyProposalMixin:
    """RG lattice, QEC Tanner, and Jet-SINDy experiment proposal builders."""

    rng: random.Random
    np_rng: np.random.Generator
    device: torch.device
    seed: int
    ckpt_root_dir: Path | None
    _last_rg_model_version: str
    _rg_mode_cursor: int = 0

    def _load_trained_su2_layer(self) -> tuple[Any | None, str]:
        raise NotImplementedError

    def _load_trained_qec_decoder(self) -> tuple[Any | None, str]:
        raise NotImplementedError

    def _load_trained_sindy_pruner(self) -> tuple[Any | None, str]:
        raise NotImplementedError

    def _load_trained_amortized_poincare(self) -> tuple[Any | None, str]:
        raise NotImplementedError

    # -------------------------------------------------------------------------
    # Proposal Track C: Equivariant Lattice RG -> Jet-Space SINDy Discovery
    # -------------------------------------------------------------------------
    def build_rg_and_sindy_experiment(
        self,
        memory: SearchMemory,
        verified_parents: Sequence[BlackboardArtifactRow],
        *,
        repair: RepairTicket | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], list[str], str, tuple[Any, ...]]:
        """
        Run a multi-basin SU(2) simplicial RG or Z2 QEC Tanner experiment conditioned
        on verified AlgebraicSpec parents, then pass trajectories straight into
        jet_sindy_poincare.analyze_jet_trajectories.
        """
        if repair is not None:
            if repair.violation_code == "INVARIANT_DRIFT_EXCEEDED":
                memory.rg_flow_dt = max(0.08, memory.rg_flow_dt * 0.65)
                memory.sindy_poly_degree = min(3, memory.sindy_poly_degree + 1)
            elif repair.violation_code == "JACOBI_IDENTITY_FAILED":
                # Tighten STLSQ sparsity threshold to suppress spurious bracket terms
                memory.sindy_threshold = min(5e-2, memory.sindy_threshold * 2.0)
                memory.rg_flow_dt = max(0.08, memory.rg_flow_dt * 0.8)
            elif repair.violation_code == "NON_COMPACT_REAL_FORM":
                # Refine lattice step size and keep compact SU(2) regime well-conditioned
                memory.rg_flow_dt = max(0.08, memory.rg_flow_dt * 0.75)
                memory.sindy_threshold = max(1e-4, memory.sindy_threshold * 0.5)
            elif repair.violation_code == "EMPTY_DYNAMICAL_INVARIANT":
                memory.sindy_threshold = max(1e-4, memory.sindy_threshold * 0.5)
            elif repair.violation_code == "LEAN4_PROOF_REJECTED":
                memory.sindy_threshold = min(5e-2, memory.sindy_threshold * 1.5)
                memory.sindy_poly_degree = min(3, memory.sindy_poly_degree + 1)

        # Look for a verified A1 (SU(2)) AlgebraicSpec on the blackboard
        a1_parent = next(
            (
                p
                for p in verified_parents
                if p.artifact_kind == "ALGEBRAIC_SPEC"
                and (
                    p.payload.get("cartan_type") == "A1"
                    or "A1" in str(p.payload.get("subgroup_cartan") or "")
                )
                and p.canonical_hash not in memory.refuted_hashes
            ),
            None,
        )

        mode_cycle = (
            "coupled_rg_1loop_7d",
            "qec_z2",
            "exact_rg_2loop",
            "henon_heiles_4d",
            "su2",
            "exact_rg_1loop",
            "ps422_rg_1loop",
            "iso_anharm_6d",
        )
        mode = mode_cycle[self._rg_mode_cursor % len(mode_cycle)]
        self._rg_mode_cursor += 1
        L_val = memory.rg_lattice_L

        exact_family_map: dict[
            str,
            Literal[
                "sm_rg_1loop_3d",
                "sm_rg_2loop_3d",
                "ps422_rg_1loop_3d",
                "coupled_sm_rg_1loop_7d",
                "henon_heiles_4d",
                "iso_anharm_6d",
            ],
        ] = {
            "exact_rg_1loop": "sm_rg_1loop_3d",
            "exact_rg_2loop": "sm_rg_2loop_3d",
            "ps422_rg_1loop": "ps422_rg_1loop_3d",
            "coupled_rg_1loop_7d": "coupled_sm_rg_1loop_7d",
            "henon_heiles_4d": "henon_heiles_4d",
            "iso_anharm_6d": "iso_anharm_6d",
        }
        if mode in exact_family_map:
            from intertwiner.sindy_training_generator import SINDyTrajectoryGenerator

            rg_family = exact_family_map[mode]
            alg_ref = AlgebraicSpecRef(canonical_hash=canonical_sha256("alg_a1_compact"), cartan_type="A1")
            trained_layer, su2_ver = self._load_trained_su2_layer()
            self._last_rg_model_version = su2_ver
            last_art = run_su2_simplicial_rg_experiment(
                alg_ref,
                L=L_val,
                beta_bare=2.4,
                batch_size=4,
                flow_steps=12,
                flow_dt=memory.rg_flow_dt,
                coarse_steps=1,
                layer=trained_layer,
                seed=self.rng.randint(1, 50_000),
                device=self.device,
            )
            sample_proto = last_art.jet_samples[0]
            sample_cls = type(sample_proto)
            base_dump = sample_proto.model_dump()
            has_jet_order = "jet_order" in base_dump
            sindy_gen = SINDyTrajectoryGenerator(
                families=(rg_family,),
                n_points=96,
                seed=self.rng.randint(1, 50_000),
                device=self.device,
            )
            n_exact_trajs = 12 if mode in ("coupled_rg_1loop_7d", "iso_anharm_6d") else 3
            jet_trajs = []
            sym_order: list[str] = []
            for _ in range(n_exact_trajs):
                tr = sindy_gen.generate_family_sample(rg_family, noise_level=0.0)
                sym_order = list(tr.symbol_names)
                traj_samples = []
                for k_pt in range(len(tr.t_grid)):
                    upd: dict[str, Any] = {
                        "scale_log_mu": float(tr.t_grid[k_pt]),
                        "jets": {
                            sym: [float(tr.X_clean[k_pt, j]), float(tr.dX_clean[k_pt, j])]
                            for j, sym in enumerate(sym_order)
                        },
                    }
                    if has_jet_order:
                        upd["jet_order"] = 1
                    traj_samples.append(sample_cls.model_validate({**base_dump, **upd}))
                jet_trajs.append(traj_samples)
            ood_tag = f"{mode}_L{L_val}"
            parent_hashes: list[str] = []
        elif mode == "su2":
            alg_hash = a1_parent.canonical_hash if a1_parent is not None else canonical_sha256("alg_a1_compact")
            alg_ref = AlgebraicSpecRef(canonical_hash=alg_hash, cartan_type="A1")
            trained_layer, su2_ver = self._load_trained_su2_layer()
            self._last_rg_model_version = su2_ver
            betas = [round(float(self.np_rng.uniform(1.8, 3.2)), 2) for _ in range(3)]
            jet_trajs = []
            last_art = None
            for idx, b0 in enumerate(betas):
                art = run_su2_simplicial_rg_experiment(
                    alg_ref,
                    L=L_val,
                    beta_bare=b0,
                    batch_size=10,
                    flow_steps=36,
                    flow_dt=memory.rg_flow_dt,
                    coarse_steps=1,
                    layer=trained_layer,
                    seed=self.rng.randint(1, 50_000) + idx,
                    device=self.device,
                )
                jet_trajs.append(art.jet_samples)
                last_art = art
            assert last_art is not None
            sym_order = ["a_su2_plaq", "a_su2_rect"]
            ood_tag = f"su2_L{L_val}_dt{memory.rg_flow_dt:.2f}"
            parent_hashes = [a1_parent.canonical_hash] if a1_parent is not None else []
        else:
            alg_ref = AlgebraicSpecRef(canonical_hash=canonical_sha256("alg_z2_toric"), cartan_type="U1")
            trained_decoder, qec_ver = self._load_trained_qec_decoder()
            self._last_rg_model_version = qec_ver
            qec_art = run_qec_tanner_rg_experiment(
                alg_ref,
                L=L_val,
                n_shots=128,
                decoder=trained_decoder,
                seed=self.rng.randint(1, 50_000),
                device=self.device,
            )
            last_art = qec_art
            jet_trajs = [qec_art.jet_samples]
            sym_order = ["K_z2_eff", "syn_clear_eff"]
            ood_tag = f"qec_d{L_val}_zero_shot"
            parent_hashes = []

        assert last_art is not None
        if mode in ("coupled_rg_1loop_7d", "exact_rg_1loop", "ps422_rg_1loop", "henon_heiles_4d"):
            poly_deg = 2
            eff_thresh = max(1e-3, memory.sindy_threshold)
            min_invs = 1 if mode == "henon_heiles_4d" else 2
        elif mode == "iso_anharm_6d":
            poly_deg = 3
            eff_thresh = max(1e-2, memory.sindy_threshold)
            min_invs = 4
        elif mode == "exact_rg_2loop":
            poly_deg = max(3, memory.sindy_poly_degree)
            eff_thresh = max(1e-3, memory.sindy_threshold)
            min_invs = 2
        else:
            poly_deg = memory.sindy_poly_degree
            eff_thresh = memory.sindy_threshold
            min_invs = 0
        if mode == "iso_anharm_6d":
            inv_deg = 4
        elif mode == "henon_heiles_4d":
            inv_deg = 3
        else:
            inv_deg = 2
        use_inv = mode not in ("henon_heiles_4d", "iso_anharm_6d", "qec_z2")

        # Advisory neural hooks on noisy lattice/QEC trajectories only (never overriding
        # exact nullspace SVD, symbolic drift checks, or Lean 4 formal verification).
        invariant_scorer: InvariantScorerFn | None = None
        pruner_min_prob: float | None = None
        amortized_dim_hint: float | None = None
        if mode in ("su2", "qec_z2"):
            pruner_net, _ = self._load_trained_sindy_pruner()
            if pruner_net is not None:
                invariant_scorer = make_pruner_invariant_scorer(pruner_net, self.device)
                pruner_min_prob = 0.25
        if mode == "su2":
            poincare_net, _ = self._load_trained_amortized_poincare()
            if poincare_net is not None and jet_trajs:
                x_su2 = pack_jet_trajectories([jet_trajs[0]], symbol_order=sym_order).x_list[0]
                amortized_dim_hint = estimate_amortized_intrinsic_dim(
                    poincare_net, x_su2, self.device
                )

        dyn_art = analyze_jet_trajectories(
            jet_trajs,
            source_complex_hash=last_art.canonical_hash,
            symbol_order=sym_order,
            manifold_traj_index=0,
            sindy_poly_degree=poly_deg,
            sindy_threshold=eff_thresh,
            invariant_poly_degree=inv_deg,
            include_inverse_invariants=use_inv,
            min_invariants=min_invs,
            sym_poly_degree=1,
            ai_poincare_steps=600,
            amortized_dim_hint=amortized_dim_hint,
            invariant_scorer=invariant_scorer,
            pruner_min_prob=pruner_min_prob,
            seed=self.rng.randint(1, 50_000),
            device=self.device,
        )

        # Alternate lattice scale across rounds to probe OOD scale invariance
        memory.rg_lattice_L = 8 if memory.rg_lattice_L == 6 else 6
        niche = (
            f"rg_{mode}",
            L_val,
            dyn_art.spec.invariant_count_gap,
            len(dyn_art.spec.symmetry_generators),
        )
        return (
            last_art.spec.model_dump(mode="json"),
            attach_sindy_vector_field(dyn_art),
            parent_hashes,
            ood_tag,
            niche,
        )
