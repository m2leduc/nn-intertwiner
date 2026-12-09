from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from intertwiner.blackboard_controller import CounterexampleRow
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.spin10_yukawa_blackboard import GUTYukawaBoundaryExport
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
    compute_flavor_observables,
)
from intertwiner.training_generators_base import (
    BaseTrainingGenerator,
    ReplaySample,
)

from .codec import (
    CONDITION_DIM,
    TextureParameterCodec,
    _measure_canonical_vev_constants,
    _parse_ordering_from_label,
    encode_gut_target_condition,
    encode_observables_condition,
    invert_m1_boundary_to_theta,
)


@dataclass(frozen=True)
class YukawaForwardPair:
    theta: np.ndarray        # (D_theta,) active BatchedSpin10YukawaTexture parameters
    condition: np.ndarray    # (20,) encoded flavor + ordering + seesaw condition
    ordering: NeutrinoOrdering
    max_abs_y: float

_HANDLED_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        "NON_PERTURBATIVE_YUKAWA",
        "LEPTOGENESIS_SCALE_TOO_LOW",
        "SUB_GUT_MR_EXCEEDED",
        "LEPTOGENESIS_WRONG_BARYON_SIGN",
        "LEPTOGENESIS_INSUFFICIENT_ETA_B",
        "COSMO_DESI_SUM_MNU_EXCEEDED",
        "COSMO_PLANCK_SUM_MNU_EXCEEDED",
        "COSMO_KAMLAND_ZEN_MBB_EXCLUDED",
        "COSMO_LEGEND_200_MBB_EXCLUDED",
        "HIGH_CHI2_FIT",
        "RG_MZ_CHI2_TOO_HIGH",
        "RG_LANDAU_POLE_HIT",
        "RG_HIGGS_INSTABILITY",
        "RG_ORDERING_SIGN_FLIP",
        "PROTON_DECAY_SUPER_K_EXCLUDED",
        "PROTON_DECAY_HYPER_K_EXCLUDED",
    }
)

class Spin10YukawaForwardGenerator(BaseTrainingGenerator[YukawaForwardPair]):
    """
    Batched forward-inverse Spin(10) Yukawa generator:
      - Samples perturbative, unit-sphere EW VEV textures in complex128.
      - Evaluates exact Cl(10,0) mass extraction & NO/IO flavor observables forward.
      - Ingests verified GUT_YUKAWA_BOUNDARY blobs via exact M1 Takagi/GJ inversion.
      - Translates PostgreSQL counterexample_feedback into contrastive hard negatives.
    """

    def __init__(
        self,
        extractor: DifferentiableSpin10MassExtractor,
        *,
        mode: TextureMode = "M1_10_126",
        include_type_ii: bool = False,
        orderings: Sequence[NeutrinoOrdering] = ("NO", "IO"),
        max_replay_chi2: float | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            model_family=f"yukawa_flow_{mode}_{'t2' if include_type_ii else 't1'}",
            producer_modules=("bridge_opt", "rg_generator"),
            seed=seed,
        )
        self.extractor = extractor
        self.device = extractor.basis.device
        self.mode = mode
        self.include_type_ii = include_type_ii
        self.orderings = tuple(orderings)
        self.max_replay_chi2 = max_replay_chi2
        self.last_skipped_mode_blobs = 0
        self.last_skipped_high_chi2_blobs = 0
        self.codec = TextureParameterCodec(extractor, mode=mode, include_type_ii=include_type_ii)
        self.vev_consts = _measure_canonical_vev_constants(extractor)
        self.rng = np.random.default_rng(seed)
        self._torch_gen = torch.Generator(device=self.device).manual_seed(seed)

    def _sample_random_model(
        self,
        batch_size: int,
        *,
        difficulty: float = 0.0,
        ordering: NeutrinoOrdering = "NO",
        violation_bias: str | None = None,
    ) -> BatchedSpin10YukawaTexture:
        """Sample a physically structured (or deliberately violating) batched texture."""
        dev = self.device
        g = self._torch_gen
        spread = 0.75 - 0.35 * difficulty  # Narrows toward realistic hierarchies as curriculum advances

        model = BatchedSpin10YukawaTexture(
            self.extractor,
            batch_size=batch_size,
            mode=self.mode,
            include_type_ii=self.include_type_ii,
            seed=int(self.rng.integers(1, 100_000)),
        ).to(dev)

        with torch.no_grad():
            # Hierarchical diagonal Y126: for IO, place two near-degenerate seesaw scales
            # so m_3 << m_1 ~ m_2 (dm2_21 << |dm2_32| with dm2_32 < 0) is well represented.
            if ordering == "IO":
                base_l126 = torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev)
                io_spread = torch.tensor(
                    [spread * 0.45, spread * 0.45, spread], dtype=torch.float64, device=dev
                )
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0)
                    + io_spread.unsqueeze(0)
                    * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            else:
                base_l126 = torch.tensor([-5.8, -3.6, -1.6], dtype=torch.float64, device=dev)
                model.log_y126_diag.copy_(
                    base_l126.unsqueeze(0)
                    + spread * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            # Hierarchical symmetric Y10 with random signs & phases
            base_y10 = torch.tensor(
                [1.5e-4, 5e-3, 0.42, 1.2e-3, 2.5e-3, 2.2e-2], dtype=torch.float64, device=dev
            )
            signs = torch.where(
                torch.rand((batch_size, 6), device=dev, generator=g) < 0.5, -1.0, 1.0
            ).to(torch.float64)
            mag = base_y10.unsqueeze(0) * torch.exp(
                spread * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
            )
            model.y10_re.copy_(signs * mag)
            if model.y10_im.requires_grad:
                model.y10_im.copy_(
                    0.4 * mag * torch.randn((batch_size, 6), dtype=torch.float64, device=dev, generator=g)
                )
            if model.y126_off_re.requires_grad:
                off_scale = torch.exp(
                    0.5 * (model.log_y126_diag[:, [0, 0, 1]] + model.log_y126_diag[:, [1, 2, 2]])
                )
                model.y126_off_re.copy_(
                    0.25 * off_scale * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
                model.y126_off_im.copy_(
                    0.25 * off_scale * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
            if model.y120_re.requires_grad or model.y120_im.requires_grad:
                base_y120 = torch.tensor([1.0e-3, 3.0e-3, 2.0e-2], dtype=torch.float64, device=dev)
                m120 = base_y120.unsqueeze(0) * torch.exp(
                    spread * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                )
                if model.y120_re.requires_grad:
                    model.y120_re.copy_(
                        m120 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                if model.y120_im.requires_grad:
                    model.y120_im.copy_(
                        m120 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )

            # Unit-sphere normalized EW VEV scales (including active 120_A VEVs)
            raw_ew_parts: list[torch.Tensor] = [
                torch.stack(
                    [
                        0.85 + 0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.06 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.25 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                        0.05 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g),
                    ],
                    dim=-1,
                )
            ]
            if model.v120_re.requires_grad:
                raw_ew_parts.append(
                    0.08 * torch.randn((batch_size, 4), dtype=torch.float64, device=dev, generator=g)
                )
            if model.v120_im.requires_grad:
                raw_ew_parts.append(
                    0.08 * torch.randn((batch_size, 4), dtype=torch.float64, device=dev, generator=g)
                )
            raw_ew = torch.cat(raw_ew_parts, dim=-1)
            ew_u = raw_ew / torch.clamp(torch.linalg.norm(raw_ew, dim=-1, keepdim=True), min=1e-6)
            model.v10_u_scale.copy_(ew_u[:, 0])
            model.v10_d_scale.copy_(ew_u[:, 1])
            model.v126_u_scale.copy_(ew_u[:, 2])
            model.v126_d_scale.copy_(torch.abs(ew_u[:, 3]))
            col_off = 4
            if model.v120_re.requires_grad:
                model.v120_re.copy_(ew_u[:, col_off : col_off + 4])
                col_off += 4
            if model.v120_im.requires_grad:
                model.v120_im.copy_(ew_u[:, col_off : col_off + 4])
            if model.v126_d_phase.requires_grad:
                model.v126_d_phase.copy_(
                    (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    - math.pi
                )

            model.log10_vR.copy_(
                13.2 + 1.0 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
            )
            if self.include_type_ii:
                model.log10_vL.copy_(
                    -10.5 + 0.8 * torch.randn(batch_size, dtype=torch.float64, device=dev, generator=g)
                )
                if model.vL_phase.requires_grad:
                    model.vL_phase.copy_(
                        (2.0 * math.pi) * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                        - math.pi
                    )

            # Targeted hard-negative perturbation matching a PostgreSQL counterexample violation
            if violation_bias is not None:
                if violation_bias == "NON_PERTURBATIVE_YUKAWA":
                    model.y10_re[:, 2] = (
                        4.2 + torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g) * 2.0
                    )
                elif violation_bias in {"LEPTOGENESIS_SCALE_TOO_LOW", "LEPTOGENESIS_INSUFFICIENT_ETA_B"}:
                    model.log10_vR.copy_(
                        9.5 + 0.6 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 0] = -7.5
                elif violation_bias == "SUB_GUT_MR_EXCEEDED":
                    model.log10_vR.copy_(
                        15.6 + 0.8 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 2] = (
                        0.5 + 0.8 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias == "LEPTOGENESIS_WRONG_BARYON_SIGN":
                    # Explicitly enforce eta_B < 0 via exact CP-phase conjugation whenever
                    # a sampled texture lands on the positive baryon-asymmetry branch.
                    from intertwiner.spin10_leptogenesis_cosmo import evaluate_flavored_leptogenesis

                    masses_chk = model()
                    v_ew_chk = model.v_ew_gev
                    for b_i in range(batch_size):
                        b_chk = GUTYukawaBoundaryExport(
                            bridge_hash="neg_sign_chk",
                            config_label="neg_sign_chk",
                            v_ew_gev=v_ew_chk,
                            Y_u=masses_chk.M_u[b_i].cpu().numpy() / v_ew_chk,
                            Y_d=masses_chk.M_d[b_i].cpu().numpy() / v_ew_chk,
                            Y_e=masses_chk.M_e[b_i].cpu().numpy() / v_ew_chk,
                            Y_nu=masses_chk.M_nu_D[b_i].cpu().numpy() / v_ew_chk,
                            M_R_gev=masses_chk.M_R[b_i].cpu().numpy(),
                            M_L_gev=masses_chk.M_L[b_i].cpu().numpy(),
                            M_nu_light_ev=masses_chk.M_nu_light_ev[b_i].cpu().numpy(),
                        )
                        rep_chk = evaluate_flavored_leptogenesis(
                            b_chk, solver_mode="analytic_bdp", include_n2_contribution=False
                        )
                        if abs(rep_chk.eta_B_n1) < 1e-30:
                            # Break accidental CP conservation before checking/flipping baryon sign
                            for p_cp in (model.y10_im, model.y120_im):
                                if p_cp.requires_grad:
                                    p_cp.data[b_i].add_(0.05)
                            rep_chk = evaluate_flavored_leptogenesis(b_chk, solver_mode="analytic_bdp", include_n2_contribution=False)
                        if rep_chk.eta_B_n1 >= 0.0:
                            for p_cp in (
                                model.y10_im,
                                model.y126_off_im,
                                model.y120_im,
                                model.v126_d_phase,
                                model.vL_phase,
                                model.v120_im,
                            ):
                                if p_cp.requires_grad:
                                    p_cp.data[b_i].neg_()
                elif violation_bias in {"COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_PLANCK_SUM_MNU_EXCEEDED"}:
                    # Lower v_R pushes light neutrino masses above 0.064 eV
                    model.log10_vR.copy_(
                        10.8 + 0.4 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias in {"COSMO_KAMLAND_ZEN_MBB_EXCLUDED", "COSMO_LEGEND_200_MBB_EXCLUDED"}:
                    # Quasi-degenerate heavy light-neutrino spectrum pushing m_bb above KamLAND-Zen bound
                    model.log10_vR.copy_(
                        10.2 + 0.5 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    qd_l126 = torch.tensor([-4.2, -4.1, -3.9], dtype=torch.float64, device=dev)
                    model.log_y126_diag.copy_(
                        qd_l126.unsqueeze(0)
                        + 0.15 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                    if self.include_type_ii:
                        model.log10_vL.copy_(
                            -9.2 + 0.3 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                        )
                elif violation_bias in {"HIGH_CHI2_FIT", "RG_MZ_CHI2_TOO_HIGH", "PROTON_DECAY_SUPER_K_EXCLUDED", "PROTON_DECAY_HYPER_K_EXCLUDED"}:
                    # Flattened / inverted fermion mass hierarchy guaranteeing poor flavor chi2
                    flat_y10 = 0.12 + 0.18 * torch.rand(
                        (batch_size, 6), dtype=torch.float64, device=dev, generator=g
                    )
                    model.y10_re.copy_(flat_y10)
                    model.log_y126_diag.copy_(
                        -2.4 + 0.25 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                    model.v10_u_scale.copy_(torch.full((batch_size,), 0.65, dtype=torch.float64, device=dev))
                    model.v10_d_scale.copy_(torch.full((batch_size,), 0.65, dtype=torch.float64, device=dev))
                elif violation_bias in {"RG_LANDAU_POLE_HIT", "RG_HIGGS_INSTABILITY"}:
                    # Large O(3) Yukawas triggering a 1-loop/2-loop RG Landau pole below M_GUT
                    model.y10_re[:, 2] = (
                        2.8 + 0.9 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                    model.log_y126_diag[:, 2] = (
                        1.0 + 0.45 * torch.rand(batch_size, dtype=torch.float64, device=dev, generator=g)
                    )
                elif violation_bias == "RG_ORDERING_SIGN_FLIP":
                    # Deliberately inverted seesaw hierarchy relative to requested ordering
                    wrong_l126 = (
                        torch.tensor([-4.3, -4.1, -1.7], dtype=torch.float64, device=dev)
                        if ordering == "NO"
                        else torch.tensor([-5.8, -3.6, -1.6], dtype=torch.float64, device=dev)
                    )
                    model.log_y126_diag.copy_(
                        wrong_l126.unsqueeze(0)
                        + 0.2 * torch.randn((batch_size, 3), dtype=torch.float64, device=dev, generator=g)
                    )
                else:
                    raise ValueError(f"Unsupported violation_bias: {violation_bias!r}")

        return model

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[YukawaForwardPair]:
        """
        Sample a synthetic batch balanced across `self.orderings` (e.g. 50/50 NO & IO)
        so flow normalizers and training batches always observe all active orderings.
        """
        if batch_size <= 0 or not self.orderings:
            return []
        diff = self.curriculum.difficulty if difficulty is None else float(difficulty)
        max_y_cap = math.sqrt(4.0 * math.pi)

        n_ord = len(self.orderings)
        base_q, rem = divmod(batch_size, n_ord)
        ord_perm = self.rng.permutation(n_ord)
        quotas: list[tuple[NeutrinoOrdering, int]] = [
            (self.orderings[int(idx_o)], base_q + (1 if rank < rem else 0))
            for rank, idx_o in enumerate(ord_perm)
        ]

        collected: list[YukawaForwardPair] = []
        for ordering, target_count in quotas:
            if target_count <= 0:
                continue
            ord_collected: list[YukawaForwardPair] = []
            attempts = 0
            while len(ord_collected) < target_count and attempts < 4:
                attempts += 1
                need = max(8, (target_count - len(ord_collected)) * 2)
                model = self._sample_random_model(need, difficulty=diff, ordering=ordering)
                with torch.no_grad():
                    masses, d = model.forward_with_yukawas()
                    y10 = d["Y10"]
                    y126 = d["Y126"]
                    if y10 is None or y126 is None:
                        continue
                    obs = compute_flavor_observables(masses, ordering=ordering)
                    cond = encode_observables_condition(obs, include_type_ii=self.include_type_ii)
                    theta = self.codec.pack(model)

                    max_y = torch.maximum(
                        torch.amax(torch.abs(y10), dim=(-2, -1)),
                        torch.amax(torch.abs(y126), dim=(-2, -1)),
                    )
                    y120 = d["Y120"]
                    if y120 is not None:
                        max_y = torch.maximum(max_y, torch.amax(torch.abs(y120), dim=(-2, -1)))
                    valid = (
                        torch.isfinite(cond).all(dim=-1)
                        & torch.isfinite(theta).all(dim=-1)
                        & (max_y <= max_y_cap)
                        & (obs.dm21_sq_ev2 > 1e-12)
                        & (obs.dm3l_sq_abs_ev2 > 1e-10)
                    )
                    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1).cpu().tolist()
                    theta_np = theta.cpu().numpy()
                    cond_np = cond.cpu().numpy()
                    max_y_np = max_y.cpu().numpy()

                for idx in valid_idx:
                    ord_collected.append(
                        YukawaForwardPair(
                            theta=theta_np[idx],
                            condition=cond_np[idx],
                            ordering=ordering,
                            max_abs_y=float(max_y_np[idx]),
                        )
                    )
                    if len(ord_collected) >= target_count:
                        break
            collected.extend(ord_collected)

        if len(collected) > 1:
            perm = self.rng.permutation(len(collected))
            collected = [collected[int(i)] for i in perm]
        return collected

    def ingest_verified_blobs(
        self,
        blob_store: LocalArtifactStore,
        *,
        limit: int = 64,
        max_replay_chi2: float | None = None,
    ) -> int:
        """Recover canonical (theta, condition) pairs from stored GUT_YUKAWA_BOUNDARY blobs."""
        from intertwiner.spin10_yukawa_observables import compute_gut_chi2_loss

        chi2_cap = self.max_replay_chi2 if max_replay_chi2 is None else max_replay_chi2
        ingested = 0
        skipped_mode = 0
        skipped_chi2 = 0
        for h in blob_store.list_blob_hashes():
            if ingested >= limit:
                break
            rec = blob_store.get_record(h)
            if rec.blob_kind != "GUT_YUKAWA_BOUNDARY":
                continue
            b = blob_store.load_gut_boundary(h, verify_hash=True)
            theta_t = invert_m1_boundary_to_theta(
                b, self.extractor, self.codec, vev_consts=self.vev_consts
            )
            if theta_t is None:
                skipped_mode += 1
                continue

            ordering = _parse_ordering_from_label(b.config_label)
            single = BatchedSpin10YukawaTexture(
                self.extractor,
                batch_size=1,
                mode=self.mode,
                include_type_ii=self.include_type_ii,
                v_ew_gev=b.v_ew_gev,
            ).to(self.device)
            self.codec.unpack_into(single, theta_t.unsqueeze(0))
            with torch.no_grad():
                masses_b, d = single.forward_with_yukawas()
                obs = compute_flavor_observables(masses_b, ordering=ordering)
                cond_t = encode_observables_condition(obs, include_type_ii=self.include_type_ii)[0]
                y10 = d["Y10"]
                y126 = d["Y126"]
                if y10 is None or y126 is None:
                    skipped_mode += 1
                    continue
                max_y_t = torch.maximum(torch.max(torch.abs(y10)), torch.max(torch.abs(y126)))
                y120 = d["Y120"]
                if y120 is not None:
                    max_y_t = torch.maximum(max_y_t, torch.max(torch.abs(y120)))
                max_y = float(max_y_t.item())
                if chi2_cap is not None:
                    tgt = GUTTargetBenchmarks.nufit60(ordering)
                    chi2_v, _ = compute_gut_chi2_loss(obs, tgt, yukawas=d, reg_weight=0.0)
                    chi2_scalar = float(chi2_v[0].item())
                    sum_mnu_ev = float(torch.sum(obs.m_nu_ev[0]).item())
                    floor_ev = 0.097 if ordering == "IO" else 0.057
                    if (not math.isfinite(chi2_scalar)) or chi2_scalar > chi2_cap or sum_mnu_ev < floor_ev:
                        skipped_chi2 += 1
                        continue

            if torch.isfinite(cond_t).all():
                self.replay.add_positive(
                    sample_id=f"blob:{h}",
                    payload={
                        "theta": theta_t.cpu().numpy().tolist(),
                        "condition": cond_t.cpu().numpy().tolist(),
                        "ordering": ordering,
                        "max_abs_y": max_y,
                    },
                    priority=2.0,
                )
                ingested += 1
        self.last_skipped_mode_blobs = skipped_mode
        self.last_skipped_high_chi2_blobs = skipped_chi2
        return ingested

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        """
        Convert a Yukawa/RG/Leptogenesis/Cosmo CounterexampleRow into a hard-negative
        (theta, condition) pair for contrastive margin regularization of the flow prior.
        """
        if row.violation_code not in _HANDLED_VIOLATION_CODES:
            return None

        # Use explicit theta if provided in witness, else synthesize localized violating texture
        if "theta" in row.witness and "condition" in row.witness:
            try:
                th_arr = np.asarray(row.witness["theta"], dtype=np.float64)
                c_arr = np.asarray(row.witness["condition"], dtype=np.float64)
            except (TypeError, ValueError):
                return None
            if (
                th_arr.ndim != 1
                or th_arr.shape[0] != self.codec.dim
                or c_arr.ndim != 1
                or c_arr.shape[0] != CONDITION_DIM
                or not np.all(np.isfinite(th_arr))
                or not np.all(np.isfinite(c_arr))
            ):
                return None
            return {
                "theta": th_arr.tolist(),
                "condition": c_arr.tolist(),
                "violation_code": row.violation_code,
            }

        witness_ord = row.witness.get("ordering")
        if isinstance(witness_ord, str) and witness_ord.upper() in {"NO", "IO"}:
            ordering: NeutrinoOrdering = "IO" if witness_ord.upper() == "IO" else "NO"
        elif row.violation_code in {"COSMO_DESI_SUM_MNU_EXCEEDED", "COSMO_KAMLAND_ZEN_MBB_EXCLUDED"}:
            ordering = "IO"
        else:
            ordering = "NO"
        bad_model = self._sample_random_model(
            1, difficulty=0.5, ordering=ordering, violation_bias=row.violation_code
        )
        with torch.no_grad():
            # Condition hard-negative texture on the physical target condition (where warm-start
            # queries p(theta | c_target)) so contrastive margin directly suppresses bad draws.
            cond = encode_gut_target_condition(
                GUTTargetBenchmarks.nufit60(ordering),
                include_type_ii=self.include_type_ii,
                device=self.device,
            )
            theta = self.codec.pack(bad_model)[0]
        if not (torch.isfinite(cond).all() and torch.isfinite(theta).all()):
            return None
        return {
            "theta": theta.cpu().numpy().tolist(),
            "condition": cond.cpu().numpy().tolist(),
            "violation_code": row.violation_code,
        }

    def decode_positive_replay(self, sample: ReplaySample) -> YukawaForwardPair:
        p = sample.payload
        return YukawaForwardPair(
            theta=np.asarray(p["theta"], dtype=np.float64),
            condition=np.asarray(p["condition"], dtype=np.float64),
            ordering=p["ordering"],
            max_abs_y=float(p.get("max_abs_y", 1.0)),
        )
