from __future__ import annotations

import json
import logging
import random
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intertwiner._contracts import ProducerName
from intertwiner.blackboard_worker import (
    ArtifactKind,
)
from intertwiner.clifford_spinor_bridge import build_spin10_u5_or_sm_bivectors
from intertwiner.clifford_yukawa_higgs import (
    Spin10SMMassAnalyzer,
    Spin10YukawaBasis,
    analyze_higgs_breaking_pattern,
)
from intertwiner.equivariant_simplicial_gnn import (
    EquivariantTannerNeuralBP,
    GaugeEquivariantSimplicialLayer,
)
from intertwiner.gap_sla_branching import (
    ChiralMultiplet,
    CosetAlgebraicSpec,
    CosetEmbeddingSpec,
)
from intertwiner.gap_sla_chain import ChainStepSpec, SymmetryBreakingChainSpec
from intertwiner.training_generators_base import (
    CheckpointIntegrityError,
    ContentAddressedCheckpointStore,
)

from .models import BlackboardArtifactRow, RepairTicket, SearchMemory
from .proposal_rg import _RgAndSindyProposalMixin
from .proposal_sindy_advisory import (
    load_trained_amortized_poincare,
    load_trained_sindy_pruner,
)

logger = logging.getLogger(__name__)

# =============================================================================
# 3. Domain Proposal Engines (Cosets/Chains, Spin(10) Higgs VEVs, RG + SINDy)
# =============================================================================

class ProposalEngine(_RgAndSindyProposalMixin):
    """Generates executable physics hypotheses backed by the 9-module local stack."""

    def __init__(
        self,
        *,
        seed: int = 42,
        device: torch.device | None = None,
        ckpt_root_dir: str | Path | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_root_dir: Path | None = Path(ckpt_root_dir) if ckpt_root_dir is not None else None
        self._last_rg_model_version: str = "simplicial_gnn_v1"

        # Lazy-initialized Spin(10) Yukawa/Higgs engine (reused across rounds)
        self._spin10_basis: Spin10YukawaBasis | None = None
        self._spin10_sm: Spin10SMMassAnalyzer | None = None
        self._adjoint_45_library: dict[str, list[Fraction]] | None = None

        # Structured catalog of candidate coset embeddings & symmetry-breaking chains
        self._coset_catalog: list[dict[str, Any]] = [
            {
                "tag": "su5_sm_gen1",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "A4",
                "subgroup_cartan": "A2 + A1 + U1",
                "omit_roots": [3],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[0, 0, 0, 1], multiplicity=1),
                    ChiralMultiplet(parent_irrep=[0, 1, 0, 0], multiplicity=1),
                ],
            },
            {
                "tag": "so10_su5_u1x",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "D5",
                "subgroup_cartan": "A4 + U1",
                "omit_roots": [5],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[0, 0, 0, 1, 0], multiplicity=1),
                ],
            },
            {
                "tag": "e6_so10_u1psi",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "E6",
                "subgroup_cartan": "D5 + U1",
                "omit_roots": [6],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=1),
                ],
            },
            {
                "tag": "e6_full_3step_chain",
                "kind": "SYMMETRY_CHAIN",
                "uv_cartan_type": "E6",
                "steps": [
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
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[1, 0, 0, 0, 0, 0], multiplicity=3),
                ],
            },
            {
                "tag": "su3_to_su2_u1_seed",
                "kind": "ALGEBRAIC_SPEC",
                "cartan_type": "A2",
                "subgroup_cartan": "A1 + U1",
                "omit_roots": [2],
                "chiral_spectrum": [
                    ChiralMultiplet(parent_irrep=[1, 0], multiplicity=1),
                    ChiralMultiplet(parent_irrep=[0, 1], multiplicity=1),
                ],
            },
        ]
        self._coset_cursor = 0

        # Structured Spin(10) Higgs VEV texture templates (mutated by the controller)
        self._higgs_templates: list[dict[str, Any]] = [
            {"name": "DeltaR_126_only", "yuk": ["Delta_R_126"], "adj": []},
            {"name": "DeltaR_126_plus_45Y", "yuk": ["Delta_R_126"], "adj": ["U1_Y"]},
            {"name": "LeftRight_45BL", "yuk": [], "adj": ["B_minus_L"]},
            {"name": "LeftRight_plus_T3R", "yuk": [], "adj": ["B_minus_L", "T3R"]},
            {"name": "Flipped_SU5_45", "yuk": [], "adj": ["U1_X_flipped"]},
            {"name": "Full_EW_10_126", "yuk": ["Delta_R_126", "Hu_10", "Hd_10", "Sigma_d_126"], "adj": ["U1_Y"]},
            {"name": "GeorgiJarlskog_126_EW", "yuk": ["Delta_R_126", "Sigma_u_126", "Sigma_d_126"], "adj": ["U1_Y"]},
        ]
        self._higgs_cursor = 0

    def _ensure_spin10(self) -> tuple[Spin10YukawaBasis, Spin10SMMassAnalyzer, dict[str, list[Fraction]]]:
        if self._spin10_basis is None:
            self._spin10_basis = Spin10YukawaBasis(device=self.device)
            self._spin10_sm = Spin10SMMassAnalyzer(self._spin10_basis)
            alg, sm_names, sm_W, _ = build_spin10_u5_or_sm_bivectors("sm_u1x")
            F = Fraction

            def _biv(terms: dict[tuple[int, int], Fraction]) -> list[Fraction]:
                vec = [F(0)] * alg.m
                for (i, j), val in terms.items():
                    vec[alg.pair_to_idx[(i, j)]] += val
                return vec

            self._adjoint_45_library = {
                "U1_Y": sm_W[sm_names.index("U1_Y")],
                "U1_X": sm_W[sm_names.index("U1_X")],
                # Centralizer of B-L = SU(3)_C x SU(2)_L x SU(2)_R x U(1)_{B-L} (dim 15)
                "B_minus_L": _biv({(0, 1): F(2, 3), (2, 3): F(2, 3), (4, 5): F(2, 3)}),
                # Breaks SU(2)_R -> U(1)_{T3R}
                "T3R": _biv({(6, 7): F(-1, 2), (8, 9): F(-1, 2)}),
                # Flipped U(1)_X orientation (flips plane 4 relative to standard SU(5))
                "U1_X_flipped": _biv(
                    {(0, 1): F(-2, 1), (2, 3): F(-2, 1), (4, 5): F(-2, 1), (6, 7): F(-2, 1), (8, 9): F(2, 1)}
                ),
            }
        assert self._spin10_sm is not None and self._adjoint_45_library is not None
        return self._spin10_basis, self._spin10_sm, self._adjoint_45_library

    def _load_trained_su2_layer(self) -> tuple[Any | None, str]:
        if self.ckpt_root_dir is None or not self.ckpt_root_dir.exists():
            return None, "simplicial_gnn_v1"

        try:
            cstore = ContentAddressedCheckpointStore(self.ckpt_root_dir)
            latest_h = cstore.get_latest_hash("su2_simplicial_rg")
            if latest_h is None:
                return None, "simplicial_gnn_v1"
            meta = cstore.load_metadata(latest_h)
            arch = meta.get("arch_config", {})
            layer = GaugeEquivariantSimplicialLayer(hidden_dim=int(arch.get("hidden_dim", 16)))
            man = cstore.load_into(layer, latest_h, device=self.device, verify_hash=True)
            layer.eval()
            return layer, man.model_version_tag
        except CheckpointIntegrityError:
            raise
        except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError) as exc:
            logger.warning("Skipping optional su2_simplicial_rg checkpoint: %s", exc)
            return None, "simplicial_gnn_v1"

    def _load_trained_qec_decoder(self) -> tuple[Any | None, str]:
        if self.ckpt_root_dir is None or not self.ckpt_root_dir.exists():
            return None, "tanner_bp_v1"

        try:
            cstore = ContentAddressedCheckpointStore(self.ckpt_root_dir)
            latest_h = cstore.get_latest_hash("qec_tanner_neural_bp")
            if latest_h is None:
                return None, "tanner_bp_v1"
            meta = cstore.load_metadata(latest_h)
            arch = meta.get("arch_config", {})
            bp = EquivariantTannerNeuralBP(n_iters=int(arch.get("n_iters", 8)))
            man = cstore.load_into(bp, latest_h, device=self.device, verify_hash=True)
            bp.eval()
            return bp, man.model_version_tag
        except CheckpointIntegrityError:
            raise
        except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError) as exc:
            logger.warning("Skipping optional qec_tanner_neural_bp checkpoint: %s", exc)
            return None, "tanner_bp_v1"

    def _load_trained_sindy_pruner(self) -> tuple[Any | None, str]:
        return load_trained_sindy_pruner(self.ckpt_root_dir, self.device)

    def _load_trained_amortized_poincare(self) -> tuple[Any | None, str]:
        return load_trained_amortized_poincare(self.ckpt_root_dir, self.device)

    # -------------------------------------------------------------------------
    # Proposal Track A: Coset Embeddings & Symmetry-Breaking Chains
    # -------------------------------------------------------------------------
    def build_coset_or_chain_proposal(
        self,
        memory: SearchMemory,
        *,
        repair: RepairTicket | None = None,
    ) -> tuple[ArtifactKind, dict[str, Any], ProducerName, str]:
        # Deterministic repair for anomalous AlgebraicSpec / SymmetryChain counterexamples
        if repair is not None and repair.violation_code in {
            "ANOMALY_CANCELLATION_FAILED",
            "STAGE_ANOMALY_CANCELLATION_FAILED",
            "NONZERO_ANOMALY_CUBIC_GAUGE",
            "NONZERO_ANOMALY_MIXED_GRAV",
            "NONZERO_WITTEN_SU2_PARITY",
        }:
            hint_cartan = repair.patch_hint.get("cartan_type", "A4")
            if hint_cartan == "A4":
                # Complete unbalanced SU(5) spectrum with exact anomaly-free 5bar + 10
                repaired = CosetAlgebraicSpec(
                    canonical_hash="pending",
                    cartan_type="A4",
                    subgroup_cartan="A2 + A1 + U1",
                    embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[3]),
                    chiral_spectrum=[
                        ChiralMultiplet(parent_irrep=[0, 0, 0, 1], multiplicity=1),
                        ChiralMultiplet(parent_irrep=[0, 1, 0, 0], multiplicity=1),
                    ],
                ).model_dump(mode="json")
                return "ALGEBRAIC_SPEC", repaired, "clifford_gatr", "repair_su5_anomaly_free"

            # Safe fallback: automatically anomaly-free Spin(10) -> SU(5) x U(1)_chi 16 coset
            repaired_d5 = CosetAlgebraicSpec(
                canonical_hash="pending",
                cartan_type="D5",
                subgroup_cartan="A4 + U1",
                embedding=CosetEmbeddingSpec(mode="regular_levi", omit_bourbaki_roots=[5]),
                chiral_spectrum=[
                    ChiralMultiplet(parent_irrep=[0, 0, 0, 1, 0], multiplicity=1),
                ],
            ).model_dump(mode="json")
            return "ALGEBRAIC_SPEC", repaired_d5, "clifford_gatr", "repair_lift_to_d5_anomaly_free"

        # Explore catalog across physically distinct 1-gen and 3-gen chiral spectra only
        # (do not harvest unbounded UCB1 rewards by scaling multiplicities by cycle_idx + 1).
        cycle_idx = self._coset_cursor // len(self._coset_catalog)
        entry = self._coset_catalog[self._coset_cursor % len(self._coset_catalog)]
        self._coset_cursor += 1
        use_3gen = (cycle_idx % 2) == 1
        gen_scale = 3 if use_3gen else 1

        scaled_spectrum = [
            ChiralMultiplet(
                parent_irrep=list(m.parent_irrep),
                multiplicity=3 if (use_3gen and m.multiplicity == 1) else m.multiplicity,
            )
            for m in entry["chiral_spectrum"]
        ]

        if entry["kind"] == "SYMMETRY_CHAIN":
            spec = SymmetryBreakingChainSpec(
                canonical_hash="pending",
                uv_cartan_type=entry["uv_cartan_type"],
                steps=entry["steps"],
                chiral_spectrum=scaled_spectrum,
                normalize_u1_primitive=True,
            ).model_dump(mode="json")
            return "SYMMETRY_CHAIN", spec, "clifford_gatr", f"{entry['tag']}_g{gen_scale}"

        spec = CosetAlgebraicSpec(
            canonical_hash="pending",
            cartan_type=entry["cartan_type"],
            subgroup_cartan=entry["subgroup_cartan"],
            embedding=CosetEmbeddingSpec(
                mode="regular_levi", omit_bourbaki_roots=list(entry["omit_roots"])
            ),
            chiral_spectrum=scaled_spectrum,
        ).model_dump(mode="json")
        return "ALGEBRAIC_SPEC", spec, "clifford_gatr", f"{entry['tag']}_g{gen_scale}"

    # -------------------------------------------------------------------------
    # Proposal Track B: Spin(10) Higgs VEV Textures -> BridgeMorphism
    # -------------------------------------------------------------------------
    def build_higgs_vev_proposal(
        self,
        memory: SearchMemory,
        verified_parents: Sequence[BlackboardArtifactRow],
        *,
        repair: RepairTicket | None = None,
    ) -> tuple[dict[str, Any], list[str], str, tuple[Any, ...]]:
        basis, sm_ana, adj_lib = self._ensure_spin10()

        yuk_map = {
            "Hu_10": sm_ana.M_Hu_10,
            "Hd_10": sm_ana.M_Hd_10,
            "Sigma_u_126": sm_ana.M_Sigma_u_126,
            "Sigma_d_126": sm_ana.M_Sigma_d_126,
            "Delta_R_126": sm_ana.M_Delta_R_126,
            "Delta_L_126": sm_ana.M_Delta_L_126,
        }

        if repair is not None:
            # Repair broken bridge by reverting to canonical SM-preserving Delta_R + 45_Y
            tpl: dict[str, Any] = {"name": "repair_SO10_to_SM", "yuk": ["Delta_R_126"], "adj": ["U1_Y"]}
        elif self._higgs_cursor < len(self._higgs_templates):
            tpl = self._higgs_templates[self._higgs_cursor]
            self._higgs_cursor += 1
        else:
            # Evolutionary mutation: combine Delta_R + random neutral Higgs texture + 1-2 adjoints
            ew_choices = ["Hu_10", "Hd_10", "Sigma_u_126", "Sigma_d_126", "Delta_L_126"]
            picked_yuk = ["Delta_R_126"] + self.rng.sample(ew_choices, k=self.rng.choice([1, 2]))
            picked_adj = self.rng.sample(list(adj_lib.keys()), k=self.rng.choice([0, 1, 2]))
            tpl = {
                "name": f"mut_{'_'.join(picked_yuk[:2])}_{self._higgs_cursor}",
                "yuk": picked_yuk,
                "adj": picked_adj,
            }
            self._higgs_cursor += 1

        yuk_mats: list[torch.Tensor] = []
        combined_ew = torch.zeros((16, 16), dtype=torch.complex128, device=self.device)
        for y_name in tpl["yuk"]:
            # Assign realistic hierarchical scales so mass ratios & seesaw remain well-conditioned
            if y_name == "Delta_R_126":
                scale = 1e14
            elif y_name == "Delta_L_126":
                scale = float(10.0 ** float(self.np_rng.uniform(-11.5, -9.5)))
            else:
                scale = float(self.np_rng.uniform(1.0, 175.0))
            mat = scale * yuk_map[y_name]
            yuk_mats.append(mat)
            combined_ew = combined_ew + mat

        adj_vevs = [adj_lib[a_name] for a_name in tpl["adj"]]
        mass_rep = sm_ana.extract_fermion_masses(combined_ew) if yuk_mats else None

        # Anchor provenance to a verified Spin(10) (D5) AlgebraicSpec parent when available
        alg_parent_rows = [
            p
            for p in verified_parents
            if p.artifact_kind in ("ALGEBRAIC_SPEC", "SYMMETRY_CHAIN")
            and p.canonical_hash not in memory.refuted_hashes
        ]
        d5_parent = next(
            (
                p.canonical_hash
                for p in alg_parent_rows
                if p.payload.get("cartan_type") == "D5" or p.payload.get("uv_cartan_type") == "D5"
            ),
            None,
        )
        src_hash = d5_parent or (alg_parent_rows[0].canonical_hash if alg_parent_rows else None)

        stage_name = str(tpl["name"])
        higgs_rep = analyze_higgs_breaking_pattern(
            basis,
            stage_name=stage_name,
            yukawa_vev_matrices=yuk_mats,
            adjoint_45_vevs=adj_vevs,
            source_hash=src_hash,
            source_label="uv_spin10_cl10_0" if src_hash is None else None,
            mass_report=mass_rep,
            seed=self.rng.randint(1, 10_000),
        )
        niche = (
            "D5_higgs",
            higgs_rep.unbroken_dim,
            higgs_rep.u1_center_dim,
            higgs_rep.is_net_chiral,
        )
        parent_hashes = [src_hash] if src_hash is not None else []
        return higgs_rep.bridge.model_dump(mode="json"), parent_hashes, f"higgs_{stage_name}", niche
