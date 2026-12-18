from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from intertwiner._contracts import CounterexampleRow
from intertwiner._shared import validate_sha256_hex
from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.spin10_yukawa_observables import (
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
    LEGACY_CONDITION_DIM,
    TextureParameterCodec,
    _measure_canonical_vev_constants,
    _parse_ordering_from_label,
    align_condition_array,
    encode_gut_target_condition,
    encode_observables_condition,
)
from .forward_replay import (
    _is_finite_real,
    _parse_meta_sign_sector,
    _YukawaBlobIngestionMixin,
)
from .forward_sampler import _YukawaForwardSamplerMixin


@dataclass(frozen=True)
class YukawaForwardPair:
    theta: np.ndarray        # (D_theta,) active BatchedSpin10YukawaTexture parameters
    condition: np.ndarray    # (24,) encoded flavor + ordering + seesaw + sign-sector condition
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


class Spin10YukawaForwardGenerator(
    _YukawaBlobIngestionMixin, _YukawaForwardSamplerMixin, BaseTrainingGenerator[YukawaForwardPair]
):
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
        # Stratify positive replay uniformly across (ordering, Sylvester sign sector)
        self.replay.positive_stratify_key = self._positive_stratum_key

    def _positive_stratum_key(self, sample: ReplaySample) -> tuple[str, tuple[int, ...]]:
        p = sample.payload
        ordering = str(p.get("ordering", "NO"))
        raw_sec = p.get("sign_sector")
        if (
            isinstance(raw_sec, Sequence)
            and not isinstance(raw_sec, (str, bytes))
            and len(raw_sec) == 4
            and all(_is_finite_real(v) for v in raw_sec)
        ):
            s_vals = [1 if float(v) >= 0.0 else -1 for v in raw_sec]
        else:
            raw_c = p.get("condition")
            if (
                isinstance(raw_c, Sequence)
                and not isinstance(raw_c, (str, bytes))
                and len(raw_c) >= CONDITION_DIM
                and all(_is_finite_real(v) for v in raw_c[20:24])
            ):
                s_vals = [1 if float(v) >= 0.0 else -1 for v in raw_c[20:24]]
            else:
                s_vals = [1, 1, 1, 1]
        if not self.include_type_ii:
            s_vals[3] = 1
        return (ordering, (s_vals[0], s_vals[1], s_vals[2], s_vals[3]))

    def sample_synthetic(
        self, batch_size: int, *, difficulty: float | None = None
    ) -> list[YukawaForwardPair]:
        """Sample a synthetic batch balanced across `self.orderings` and M3 sign sectors."""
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
                need = max(16, (target_count - len(ord_collected)) * 2)
                model = self._sample_random_model(need, difficulty=diff, ordering=ordering)
                with torch.no_grad():
                    masses, d = model.forward_with_yukawas()
                    y10 = d["Y10"]
                    y126 = d["Y126"]
                    if y10 is None or y126 is None:
                        continue
                    obs = compute_flavor_observables(masses, ordering=ordering)
                    cond = encode_observables_condition(
                        obs,
                        include_type_ii=self.include_type_ii,
                        y126_diag_signs=model.y126_diag_signs,
                        vL_sign=model.vL_sign,
                    )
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
                    if len(valid_idx) > 1:
                        perm_v = self.rng.permutation(len(valid_idx))
                        valid_idx = [valid_idx[int(i)] for i in perm_v]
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

    def format_counterexample_with_store(
        self,
        row: CounterexampleRow,
        blob_store: LocalArtifactStore | None = None,
    ) -> dict[str, Any] | None:
        """Resolve refuted GUT_YUKAWA_BOUNDARY blobs before synthetic violation fallback."""
        if row.violation_code not in _HANDLED_VIOLATION_CODES:
            return None
        if "theta" in row.witness and "condition" in row.witness:
            return self.format_counterexample(row)
        if blob_store is not None:
            cand_hashes: list[str] = []
            w_bh = row.witness.get("blob_hash")
            if isinstance(w_bh, str):
                try:
                    cand_hashes.append(validate_sha256_hex(w_bh, label="witness blob_hash"))
                except ValueError:
                    pass
            if isinstance(row.target_hash, str):
                try:
                    cand_hashes.append(validate_sha256_hex(row.target_hash, label="target_hash"))
                except ValueError:
                    pass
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
                    if ordering is None:
                        raise ValueError(
                            f"GUT boundary blob {matched_hash} config_label {b.config_label!r} "
                            "carries no explicit NO/IO ordering token; refusing to guess."
                        )
                    rec_m = blob_store.get_record(matched_hash).metadata
                    ce_signs, ce_vl_opt = _parse_meta_sign_sector(
                        rec_m, include_type_ii=self.include_type_ii
                    )
                    ce_vl = ce_vl_opt if ce_vl_opt is not None else 1.0
                    with torch.no_grad():
                        cond = encode_gut_target_condition(
                            GUTTargetBenchmarks.nufit60(ordering),
                            include_type_ii=self.include_type_ii,
                            y126_diag_signs=ce_signs,
                            vL_sign=ce_vl,
                            device=self.device,
                        )
                    if torch.isfinite(cond).all() and torch.isfinite(theta_t).all():
                        sec_ce = [int(v) for v in (ce_signs or [1.0, 1.0, 1.0])] + [int(ce_vl)]
                        return {
                            "theta": theta_t.cpu().numpy().tolist(),
                            "condition": cond.cpu().numpy().tolist(),
                            "sign_sector": sec_ce,
                            "violation_code": row.violation_code,
                            "replay_source": "blob_lookup",
                        }
        return self.format_counterexample(row)

    def format_counterexample(self, row: CounterexampleRow) -> dict[str, Any] | None:
        """Convert a Yukawa/RG/Leptogenesis/Cosmo CounterexampleRow into a hard negative."""
        if row.violation_code not in _HANDLED_VIOLATION_CODES:
            return None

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
                or c_arr.shape[0] not in {LEGACY_CONDITION_DIM, CONDITION_DIM}
                or not np.all(np.isfinite(th_arr))
                or not np.all(np.isfinite(c_arr))
            ):
                return None
            try:
                c_aligned = align_condition_array(
                    c_arr, target_dim=CONDITION_DIM, sign_sector=row.witness.get("sign_sector")
                )
            except ValueError:
                return None
            if not self.include_type_ii:
                c_aligned[23] = 1.0
            return {
                "theta": th_arr.tolist(),
                "condition": c_aligned.tolist(),
                "sign_sector": [1 if float(v) >= 0.0 else -1 for v in c_aligned[20:24]],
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
        # Randomize M3 Sylvester sign sector so synthetic hard negatives cover all 8/16 sectors
        if self.mode == "M3_10_126_120_scpv":
            rand_s3 = [1.0 if bool(b) else -1.0 for b in self.rng.integers(0, 2, size=3)]
            rand_vl = (1.0 if int(self.rng.integers(0, 2)) == 1 else -1.0) if self.include_type_ii else 1.0
            with torch.no_grad():
                bad_model.y126_diag_signs.copy_(
                    torch.tensor([rand_s3], dtype=torch.float64, device=self.device)
                )
                bad_model.vL_sign.fill_(rand_vl)
        with torch.no_grad():
            s3_vals = bad_model.y126_diag_signs[0].detach().cpu().tolist()
            vl_val = float(bad_model.vL_sign[0].item()) if self.include_type_ii else 1.0
            cond = encode_gut_target_condition(
                GUTTargetBenchmarks.nufit60(ordering),
                include_type_ii=self.include_type_ii,
                y126_diag_signs=s3_vals,
                vL_sign=vl_val,
                device=self.device,
            )
            theta = self.codec.pack(bad_model)[0]
        if not (torch.isfinite(cond).all() and torch.isfinite(theta).all()):
            return None
        sec_syn = [1 if float(v) >= 0.0 else -1 for v in s3_vals] + [1 if vl_val >= 0.0 else -1]
        return {
            "theta": theta.cpu().numpy().tolist(),
            "condition": cond.cpu().numpy().tolist(),
            "sign_sector": sec_syn,
            "violation_code": row.violation_code,
            "replay_source": "synthetic_violation_augmentation",
        }

    def decode_positive_replay(self, sample: ReplaySample) -> YukawaForwardPair:
        p = sample.payload
        cond_arr = align_condition_array(
            np.asarray(p["condition"], dtype=np.float64),
            target_dim=CONDITION_DIM,
            sign_sector=p.get("sign_sector"),
        )
        if not self.include_type_ii:
            cond_arr = cond_arr.copy()
            cond_arr[23] = 1.0
        return YukawaForwardPair(
            theta=np.asarray(p["theta"], dtype=np.float64),
            condition=cond_arr,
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

    def positive_replay_sector_counts(self) -> dict[str, int]:
        """Count distinct (ordering, sign_sector) strata represented in positive replay."""
        seen: dict[str, set[tuple[int, ...]]] = {"NO": set(), "IO": set()}
        raw_items = getattr(self.replay, "_positives", {})
        items = list(raw_items.values()) if isinstance(raw_items, dict) else []
        for item in items:
            ord_val, sec = self._positive_stratum_key(item)
            if ord_val in seen:
                seen[ord_val].add(sec)
        return {k: len(v) for k, v in seen.items()}


__all__ = [
    "Spin10YukawaForwardGenerator",
    "YukawaForwardPair",
    "_HANDLED_VIOLATION_CODES",
]
