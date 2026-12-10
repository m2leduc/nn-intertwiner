"""Shared core data contracts used across physics, ML, storage, and blackboard layers."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from intertwiner._shared import canonical_le_bytes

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


__all__ = [
    "CounterexampleRow",
    "GUTYukawaBoundaryExport",
    "ProducerName",
]
