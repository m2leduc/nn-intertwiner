from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intertwiner.equivariant_simplicial_gnn import (
    run_qec_tanner_rg_experiment,
    run_su2_simplicial_rg_experiment,
)
from intertwiner.gap_lie_verifier import AlgebraicSpecRef
from intertwiner.jet_sindy_poincare import analyze_jet_trajectories

from .models import BlackboardArtifactRow, RepairTicket, SearchMemory


class _RgAndSindyProposalMixin:
    """RG lattice, QEC Tanner, and Jet-SINDy experiment proposal builders."""

    rng: random.Random
    np_rng: np.random.Generator
    device: torch.device
    seed: int
    ckpt_root_dir: Path | None
    _last_rg_model_version: str

    def _load_trained_su2_layer(self) -> tuple[Any | None, str]:
        raise NotImplementedError

    def _load_trained_qec_decoder(self) -> tuple[Any | None, str]:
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

        mode = "su2" if (a1_parent is not None or self.rng.random() < 0.7) else "qec_z2"
        L_val = memory.rg_lattice_L

        if mode == "su2":
            alg_hash = a1_parent.canonical_hash if a1_parent is not None else "alg_a1_compact"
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
            alg_ref = AlgebraicSpecRef(canonical_hash="alg_z2_toric", cartan_type="U1")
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

        dyn_art = analyze_jet_trajectories(
            jet_trajs,
            source_complex_hash=last_art.canonical_hash,
            symbol_order=sym_order,
            manifold_traj_index=0,
            sindy_poly_degree=memory.sindy_poly_degree,
            sindy_threshold=memory.sindy_threshold,
            invariant_poly_degree=2,
            include_inverse_invariants=False,
            sym_poly_degree=1,
            ai_poincare_steps=600,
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
            dyn_art.spec.model_dump(mode="json"),
            parent_hashes,
            ood_tag,
            niche,
        )
