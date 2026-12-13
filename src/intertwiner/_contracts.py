"""Shared core data contracts used across physics, ML, storage, and blackboard layers."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from intertwiner._shared import canonical_le_bytes

if TYPE_CHECKING:
    import numpy as np

ProducerName = Literal[
    "clifford_gatr", "equivariant_gnn", "jet_sindy", "rg_generator", "bridge_opt", "verifier"
]


@dataclass(frozen=True)
class CounterexampleRow:
    """Blackboard counterexample feedback record consumed by training and search loops."""

    feedback_id: int
    target_hash: str
    target_producer: ProducerName
    violation_code: str
    witness: dict[str, Any]


@dataclass(frozen=True)
class GUTYukawaBoundaryExport:
    """
    Off-blackboard numerical boundary artifact persisted via LocalArtifactStore
    and linked to the symbolic BridgeMorphism via `bridge_hash`.
    """

    bridge_hash: str
    config_label: str
    v_ew_gev: float
    Y_u: np.ndarray          # (3, 3) dimensionless M_u / v_ew
    Y_d: np.ndarray          # (3, 3) dimensionless M_d / v_ew
    Y_e: np.ndarray          # (3, 3) dimensionless M_e / v_ew
    Y_nu: np.ndarray         # (3, 3) dimensionless M_nu_D / v_ew
    M_R_gev: np.ndarray      # (3, 3) heavy RHN Majorana matrix in GeV
    M_L_gev: np.ndarray      # (3, 3) Type-II triplet Majorana matrix in GeV
    M_nu_light_ev: np.ndarray

    def content_hash(self) -> str:
        """Compute canonical SHA-256 hash of the GUT boundary matrices."""
        import numpy as np

        v_ew = float(self.v_ew_gev)
        if not math.isfinite(v_ew):
            raise ValueError(f"Non-finite v_ew_gev cannot be content-hashed: {v_ew!r}")
        header = struct.pack("<d", 0.0 if v_ew == 0.0 else v_ew)
        h = hashlib.sha256(b"gut_yukawa_boundary:v2:" + header)
        for arr in (
            self.Y_u,
            self.Y_d,
            self.Y_e,
            self.Y_nu,
            self.M_R_gev,
            self.M_L_gev,
            self.M_nu_light_ev,
        ):
            c = np.ascontiguousarray(arr, dtype="<c16")
            raw_bytes = canonical_le_bytes(c, "<c16")
            h.update(struct.pack("<I", c.ndim))
            for dim_s in c.shape:
                h.update(struct.pack("<Q", dim_s))
            h.update(raw_bytes)
        return h.hexdigest()


class BlobSidecarMetaDict(TypedDict):
    """Typed contract for off-blackboard `.meta.json` blob sidecar files."""

    schema_version: int
    blob_hash: str
    blob_kind: str
    storage_format: str
    rel_path: str
    byte_size: int
    metadata: dict[str, Any]


class CheckpointMetaDict(TypedDict):
    """Typed contract for content-addressed checkpoint `.meta.json` sidecar files."""

    checkpoint_hash: str
    model_family: str
    producer_module: ProducerName
    model_version_tag: str
    step: int
    metrics: dict[str, float]
    curriculum: dict[str, Any]
    arch_config: dict[str, Any]
    rel_path: str
    byte_size: int
    already_existed: bool


class TrainBufferSizesDict(TypedDict, total=False):
    """Replay buffer sizes reported by `intertwiner train`."""

    positives: int
    negatives: int


class TrainTargetResultDict(TypedDict):
    """Per-family result dictionary returned by `_train_*_target`."""

    ingested: dict[str, int]
    metrics: dict[str, Any]
    manifests: dict[str, dict[str, Any]]
    elapsed_sec: float
    buffer_sizes: NotRequired[TrainBufferSizesDict]


class TrainReportDict(TypedDict):
    """Top-level report dictionary returned by `run_training_targets`."""

    target: str
    device: str
    ckpt_dir: str
    blob_dir: str | None
    total_elapsed_sec: float
    results: dict[str, TrainTargetResultDict]


__all__ = [
    "BlobSidecarMetaDict",
    "CheckpointMetaDict",
    "CounterexampleRow",
    "GUTYukawaBoundaryExport",
    "ProducerName",
    "TrainBufferSizesDict",
    "TrainReportDict",
    "TrainTargetResultDict",
]
