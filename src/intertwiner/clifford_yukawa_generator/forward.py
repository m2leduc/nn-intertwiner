from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from intertwiner._contracts import CounterexampleRow
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    NeutrinoOrdering,
    TextureMode,
    compute_flavor_observables,
    compute_gut_chi2_loss,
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
from .forward_sampler import _YukawaForwardSamplerMixin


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

class Spin10YukawaForwardGenerator(_YukawaForwardSamplerMixin, BaseTrainingGenerator[YukawaForwardPair]):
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

    def _recover_theta_from_record(self, blob_store: LocalArtifactStore, blob_hash: str) -> tuple[torch.Tensor | None, Any]:
        """Recover canonical `theta` for a stored GUT_YUKAWA_BOUNDARY blob if mode-compatible."""
        rec = blob_store.get_record(blob_hash)
        if rec.blob_kind != "GUT_YUKAWA_BOUNDARY":
            return None, None
        meta_mode = rec.metadata.get("texture_mode")
        if isinstance(meta_mode, str) and meta_mode != self.mode:
            return None, None
        meta_t2 = rec.metadata.get("include_type_ii")
        if isinstance(meta_t2, bool) and meta_t2 != self.include_type_ii:
            return None, None

        b = blob_store.load_gut_boundary(blob_hash, verify_hash=True)
        theta_t: torch.Tensor | None = None
        raw_theta = rec.metadata.get("theta")
        if isinstance(raw_theta, list) and len(raw_theta) == self.codec.dim:
            try:
                cand = torch.tensor(raw_theta, dtype=torch.float64, device=self.device)
                if bool(torch.isfinite(cand).all()):
                    theta_t = cand
            except (TypeError, ValueError):
                theta_t = None
        if theta_t is None:
            theta_t = invert_m1_boundary_to_theta(
                b, self.extractor, self.codec, vev_consts=self.vev_consts
            )
        return theta_t, b

    def ingest_verified_blobs(
        self,
        blob_store: LocalArtifactStore,
        *,
        limit: int = 64,
        max_replay_chi2: float | None = None,
    ) -> int:
        """Recover canonical (theta, condition) pairs from stored GUT_YUKAWA_BOUNDARY blobs."""
        chi2_cap = self.max_replay_chi2 if max_replay_chi2 is None else max_replay_chi2
        ingested = 0
        skipped_mode = 0
        skipped_chi2 = 0
        cand_records: list[tuple[float, str, Any]] = []
        for h in blob_store.list_blob_hashes():
            rec = blob_store.get_record(h)
            if rec.blob_kind != "GUT_YUKAWA_BOUNDARY":
                continue
            raw_c2 = rec.metadata.get("chi2_mz")
            sort_key = (
                float(raw_c2)
                if isinstance(raw_c2, (int, float))
                and not isinstance(raw_c2, bool)
                and math.isfinite(float(raw_c2))
                else float("inf")
            )
            cand_records.append((sort_key, h, rec))
        cand_records.sort(key=lambda item: (item[0], item[1]))
        for _, h, rec in cand_records:
            if ingested >= limit:
                break
            theta_t, b = self._recover_theta_from_record(blob_store, h)
            if theta_t is None or b is None:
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
            raw_signs = rec.metadata.get("y126_diag_signs")
            if (
                isinstance(raw_signs, list)
                and len(raw_signs) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_signs)
            ):
                single.y126_diag_signs.copy_(
                    torch.tensor(
                        [[1.0 if float(v) >= 0.0 else -1.0 for v in raw_signs]],
                        dtype=torch.float64,
                        device=self.device,
                    )
                )
            elif self.mode == "M3_10_126_120_scpv":
                n_sec = 16 if self.include_type_ii else 8
                probe = BatchedSpin10YukawaTexture(
                    self.extractor,
                    batch_size=n_sec,
                    mode=self.mode,
                    include_type_ii=self.include_type_ii,
                    v_ew_gev=b.v_ew_gev,
                ).to(self.device)
                self.codec.unpack_into(probe, theta_t.unsqueeze(0).expand(n_sec, -1))
                with torch.no_grad():
                    m_probe = probe()
                    ref_d = torch.tensor(b.Y_d * b.v_ew_gev, dtype=torch.complex128, device=self.device)
                    ref_e = torch.tensor(b.Y_e * b.v_ew_gev, dtype=torch.complex128, device=self.device)
                    err = torch.sum(torch.abs(m_probe.M_d - ref_d.unsqueeze(0)), dim=(-2, -1)) + torch.sum(
                        torch.abs(m_probe.M_e - ref_e.unsqueeze(0)), dim=(-2, -1)
                    )
                    best_sec = int(torch.argmin(err).item())
                single.y126_diag_signs.copy_(probe.y126_diag_signs[best_sec : best_sec + 1])
                single.vL_sign.copy_(probe.vL_sign[best_sec : best_sec + 1])
            raw_vl_sign = rec.metadata.get("vL_sign")
            if isinstance(raw_vl_sign, (int, float)) and not isinstance(raw_vl_sign, bool):
                single.vL_sign.fill_(1.0 if float(raw_vl_sign) >= 0.0 else -1.0)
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
                    meta_chi2_mz = rec.metadata.get("chi2_mz")
                    if isinstance(meta_chi2_mz, (int, float)) and not isinstance(meta_chi2_mz, bool):
                        chi2_scalar = float(meta_chi2_mz)
                    else:
                        tgt = GUTTargetBenchmarks.nufit60(ordering)
                        chi2_v, _ = compute_gut_chi2_loss(obs, tgt, yukawas=d, reg_weight=0.0)
                        chi2_scalar = float(chi2_v[0].item())
                    sum_mnu_ev = float(torch.sum(obs.m_nu_ev[0]).item())
                    floor_ev = 0.097 if ordering == "IO" else 0.057
                    if (
                        (not math.isfinite(chi2_scalar))
                        or chi2_scalar > chi2_cap
                        or max_y > math.sqrt(4.0 * math.pi)
                        or sum_mnu_ev < floor_ev
                    ):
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

    def format_counterexample_with_store(
        self,
        row: CounterexampleRow,
        blob_store: LocalArtifactStore | None = None,
    ) -> dict[str, Any] | None:
        """
        Prefer explicit witness parameters; if absent and `blob_store` holds the
        refuted GUT_YUKAWA_BOUNDARY artifact (matched by `blob_hash` or `bridge_hash`),
        recover its exact `theta` before falling back to synthetic violation augmentation.
        """
        if row.violation_code not in _HANDLED_VIOLATION_CODES:
            return None
        if "theta" in row.witness and "condition" in row.witness:
            return self.format_counterexample(row)
        if blob_store is not None:
            cand_hashes: list[str] = []
            w_bh = row.witness.get("blob_hash")
            if isinstance(w_bh, str) and len(w_bh) == 64:
                cand_hashes.append(w_bh)
            if isinstance(row.target_hash, str) and len(row.target_hash) == 64:
                cand_hashes.append(row.target_hash)
            matched_hash: str | None = None
            for ch in cand_hashes:
                try:
                    if blob_store.exists(ch):
                        rec_c = blob_store.get_record(ch)
                        if rec_c.blob_kind == "GUT_YUKAWA_BOUNDARY":
                            matched_hash = ch
                            break
                except (ValueError, OSError):
                    continue
            if matched_hash is None:
                for h in blob_store.list_blob_hashes():
                    rec_h = blob_store.get_record(h)
                    if (
                        rec_h.blob_kind == "GUT_YUKAWA_BOUNDARY"
                        and rec_h.metadata.get("bridge_hash") == row.target_hash
                    ):
                        matched_hash = h
                        break
            if matched_hash is not None:
                theta_t, b = self._recover_theta_from_record(blob_store, matched_hash)
                if theta_t is not None and b is not None:
                    ordering = _parse_ordering_from_label(b.config_label)
                    with torch.no_grad():
                        cond = encode_gut_target_condition(
                            GUTTargetBenchmarks.nufit60(ordering),
                            include_type_ii=self.include_type_ii,
                            device=self.device,
                        )
                    if torch.isfinite(cond).all() and torch.isfinite(theta_t).all():
                        return {
                            "theta": theta_t.cpu().numpy().tolist(),
                            "condition": cond.cpu().numpy().tolist(),
                            "violation_code": row.violation_code,
                            "replay_source": "blob_lookup",
                        }
        return self.format_counterexample(row)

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
                "replay_source": "witness",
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
            "replay_source": "synthetic_violation_augmentation",
        }

    def decode_positive_replay(self, sample: ReplaySample) -> YukawaForwardPair:
        p = sample.payload
        return YukawaForwardPair(
            theta=np.asarray(p["theta"], dtype=np.float64),
            condition=np.asarray(p["condition"], dtype=np.float64),
            ordering=p["ordering"],
            max_abs_y=float(p.get("max_abs_y", 1.0)),
        )

    def positive_replay_counts_by_ordering(self) -> dict[str, int]:
        """Count persisted + newly ingested positive replays separately for NO and IO."""
        counts: dict[str, int] = {"NO": 0, "IO": 0}
        raw_items: Any = None
        to_dict = getattr(self.replay, "to_dict", None)
        if callable(to_dict):
            d = to_dict()
            if isinstance(d, dict):
                raw_items = d.get("positives")
        if not isinstance(raw_items, (list, dict)):
            raw_items = getattr(self.replay, "_positives", None)
        if isinstance(raw_items, dict):
            raw_items = list(raw_items.values())
        if isinstance(raw_items, list):
            for item in raw_items:
                payload = (
                    item.get("payload", item)
                    if isinstance(item, dict)
                    else getattr(item, "payload", None)
                )
                if isinstance(payload, dict):
                    ord_val = payload.get("ordering")
                    if ord_val in counts:
                        counts[str(ord_val)] += 1
        return counts
