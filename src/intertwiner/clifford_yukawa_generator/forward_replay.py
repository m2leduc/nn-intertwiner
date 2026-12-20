from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

import torch

from intertwiner.off_blackboard_store import LocalArtifactStore
from intertwiner.spin10_yukawa_observables import (
    BatchedSpin10YukawaTexture,
    DifferentiableSpin10MassExtractor,
    GUTTargetBenchmarks,
    TextureMode,
    compute_flavor_observables,
    compute_gut_chi2_loss,
)
from intertwiner.training_generators_base import CounterexampleReplayBuffer

from .codec import (
    TextureParameterCodec,
    _parse_ordering_from_label,
    encode_observables_condition,
    invert_m1_boundary_to_theta,
)


def _is_finite_real(val: object) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_meta_sign_sector(
    meta: Mapping[str, Any], *, include_type_ii: bool
) -> tuple[list[float] | None, float | None]:
    """Safely parse `(y126_diag_signs, vL_sign)` from blob sidecar metadata."""
    raw_signs = meta.get("y126_diag_signs")
    signs: list[float] | None = None
    if (
        isinstance(raw_signs, Sequence)
        and not isinstance(raw_signs, (str, bytes))
        and len(raw_signs) == 3
        and all(_is_finite_real(v) for v in raw_signs)
    ):
        signs = [1.0 if float(v) >= 0.0 else -1.0 for v in raw_signs]

    if not include_type_ii:
        return signs, 1.0

    raw_vl = meta.get("vL_sign")
    vl: float | None = (1.0 if float(raw_vl) >= 0.0 else -1.0) if _is_finite_real(raw_vl) else None
    return signs, vl


def _order_candidates_sector_balanced(
    cand_records: list[tuple[float, str, Any]],
    *,
    include_type_ii: bool,
) -> list[tuple[float, str, Any]]:
    """Round-robin interleave blob records by `(ordering, sign_sector)` sorted by `chi2_mz`."""
    buckets: dict[tuple[str, tuple[int, ...] | None], list[tuple[float, str, Any]]] = {}
    for item in cand_records:
        _, _, rec = item
        meta = rec.metadata
        label = meta.get("config_label")
        parsed_ord = _parse_ordering_from_label(label) if isinstance(label, str) else None
        ord_hint = parsed_ord if parsed_ord is not None else "UNK"
        s3, vl = _parse_meta_sign_sector(meta, include_type_ii=include_type_ii)
        sec_hint: tuple[int, ...] | None = (
            (int(s3[0]), int(s3[1]), int(s3[2]), int(vl if vl is not None else 1.0))
            if s3 is not None
            else None
        )
        buckets.setdefault((ord_hint, sec_hint), []).append(item)

    for items in buckets.values():
        items.sort(key=lambda it: (it[0], it[1]))

    ordered_keys = sorted(buckets.keys(), key=lambda k: (buckets[k][0][0], buckets[k][0][1]))
    out: list[tuple[float, str, Any]] = []
    depth = 0
    while len(out) < len(cand_records):
        added = False
        for k in ordered_keys:
            items = buckets[k]
            if depth < len(items):
                out.append(items[depth])
                added = True
        if not added:
            break
        depth += 1
    return out


class _YukawaBlobIngestionMixin:
    """Verified GUT boundary blob recovery, M3 sign-sector probing, and balanced ingestion."""

    extractor: DifferentiableSpin10MassExtractor
    device: torch.device
    mode: TextureMode
    include_type_ii: bool
    max_replay_chi2: float | None
    last_skipped_mode_blobs: int
    last_skipped_high_chi2_blobs: int
    codec: TextureParameterCodec
    vev_consts: dict[str, complex]
    replay: CounterexampleReplayBuffer

    def _recover_theta_from_record(
        self, blob_store: LocalArtifactStore, blob_hash: str
    ) -> tuple[torch.Tensor | None, Any]:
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

    def _restore_m3_sign_buffers(
        self,
        single: BatchedSpin10YukawaTexture,
        theta_t: torch.Tensor,
        b: Any,
        meta: Mapping[str, Any],
    ) -> None:
        """Restore `(y126_diag_signs, vL_sign)` from metadata or probe M3 sign sectors."""
        signs_meta, vl_meta = _parse_meta_sign_sector(meta, include_type_ii=self.include_type_ii)
        if signs_meta is not None:
            single.y126_diag_signs.copy_(
                torch.tensor([signs_meta], dtype=torch.float64, device=self.device)
            )
        if vl_meta is not None:
            single.vL_sign.fill_(vl_meta)

        needs_probe = self.mode == "M3_10_126_120_scpv" and (
            signs_meta is None or (self.include_type_ii and vl_meta is None)
        )
        if needs_probe:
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
                ref_mr = torch.tensor(b.M_R_gev, dtype=torch.complex128, device=self.device)
                md_scale = max(float(torch.linalg.norm(ref_d).item()), 1e-12)
                me_scale = max(float(torch.linalg.norm(ref_e).item()), 1e-12)
                mr_scale = max(float(torch.linalg.norm(ref_mr).item()), 1.0)
                err = (
                    torch.sum(torch.abs(m_probe.M_d - ref_d.unsqueeze(0)), dim=(-2, -1)) / md_scale
                    + torch.sum(torch.abs(m_probe.M_e - ref_e.unsqueeze(0)), dim=(-2, -1)) / me_scale
                    + torch.sum(torch.abs(m_probe.M_R - ref_mr.unsqueeze(0)), dim=(-2, -1)) / mr_scale
                )
                if self.include_type_ii:
                    ref_l = torch.tensor(b.M_L_gev, dtype=torch.complex128, device=self.device)
                    ml_scale = max(float(torch.linalg.norm(ref_l).item()), 1e-12)
                    err = err + torch.sum(
                        torch.abs(m_probe.M_L - ref_l.unsqueeze(0)), dim=(-2, -1)
                    ) / ml_scale
                best_sec = int(torch.argmin(err).item())
            if signs_meta is None:
                single.y126_diag_signs.copy_(probe.y126_diag_signs[best_sec : best_sec + 1])
            if vl_meta is None:
                single.vL_sign.copy_(probe.vL_sign[best_sec : best_sec + 1])
        if not self.include_type_ii:
            single.vL_sign.fill_(1.0)

    def ingest_verified_blobs(
        self,
        blob_store: LocalArtifactStore,
        *,
        limit: int = 256,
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
            sort_key = float(raw_c2) if _is_finite_real(raw_c2) else float("inf")
            cand_records.append((sort_key, h, rec))
        ordered_records = _order_candidates_sector_balanced(
            cand_records, include_type_ii=self.include_type_ii
        )
        for _, h, rec in ordered_records:
            if ingested >= limit:
                break
            theta_t, b = self._recover_theta_from_record(blob_store, h)
            if theta_t is None or b is None:
                skipped_mode += 1
                continue

            ordering = _parse_ordering_from_label(b.config_label)
            if ordering is None:
                # Fail closed: a boundary blob without an explicit NO/IO token is skipped,
                # never silently ingested as NO.
                skipped_mode += 1
                continue
            single = BatchedSpin10YukawaTexture(
                self.extractor,
                batch_size=1,
                mode=self.mode,
                include_type_ii=self.include_type_ii,
                v_ew_gev=b.v_ew_gev,
            ).to(self.device)
            self.codec.unpack_into(single, theta_t.unsqueeze(0))
            self._restore_m3_sign_buffers(single, theta_t, b, rec.metadata)

            with torch.no_grad():
                masses_b, d = single.forward_with_yukawas()
                obs = compute_flavor_observables(masses_b, ordering=ordering)
                cond_t = encode_observables_condition(
                    obs,
                    include_type_ii=self.include_type_ii,
                    y126_diag_signs=single.y126_diag_signs,
                    vL_sign=single.vL_sign,
                )[0]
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
                    if _is_finite_real(meta_chi2_mz):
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
                vl_bit = (
                    (1 if float(single.vL_sign[0].item()) >= 0.0 else -1)
                    if self.include_type_ii
                    else 1
                )
                sec_list = [
                    1 if float(x) >= 0.0 else -1
                    for x in single.y126_diag_signs[0].detach().cpu().tolist()
                ] + [vl_bit]
                self.replay.add_positive(
                    sample_id=f"blob:{h}",
                    payload={
                        "theta": theta_t.cpu().numpy().tolist(),
                        "condition": cond_t.cpu().numpy().tolist(),
                        "ordering": ordering,
                        "sign_sector": sec_list,
                        "max_abs_y": max_y,
                    },
                    priority=2.0,
                )
                ingested += 1
        self.last_skipped_mode_blobs = skipped_mode
        self.last_skipped_high_chi2_blobs = skipped_chi2
        return ingested
