from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

from intertwiner.blackboard_controller import ProducerName

SampleT = TypeVar("SampleT")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MODEL_FAMILY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_sha256_hex(h: str, label: str = "checkpoint_hash") -> str:
    if not isinstance(h, str) or not _SHA256_RE.match(h):
        raise ValueError(f"Invalid {label}: expected 64 lowercase hex chars, got {h!r}.")
    return h


def _validate_model_family(name: str) -> str:
    if not isinstance(name, str) or not _MODEL_FAMILY_RE.match(name) or ".." in name:
        raise ValueError(
            f"Invalid model_family {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}$ without '..'."
        )
    return name

# =============================================================================
# 1. Core Replay, Curriculum & Checkpoint Dataclasses
# =============================================================================

class CheckpointIntegrityError(RuntimeError):
    """Raised when a loaded model checkpoint fails SHA-256 verification."""

@dataclass(frozen=True)
class ReplaySample:
    sample_id: str
    source: Literal["synthetic", "verified_blob", "counterexample"]
    priority: float
    violation_code: str | None
    payload: dict[str, Any]
    created_step: int = 0

@dataclass
class CurriculumState:
    stage: int = 0
    max_stage: int = 4
    difficulty: float = 0.0
    steps_completed: int = 0
    steps_in_stage: int = 0
    ema_loss: float | None = None
    ema_pass_rate: float = 0.0
    last_feedback_id: int = 0

    def update(
        self,
        *,
        loss: float,
        pass_rate: float | None = None,
        promote_pass_threshold: float = 0.80,
        min_steps_per_stage: int = 10,
        ema_alpha: float = 0.15,
    ) -> bool:
        """Update EMA stats and advance curriculum stage when pass rate crosses threshold."""
        self.steps_completed += 1
        self.steps_in_stage += 1
        if math.isfinite(loss):
            self.ema_loss = loss if self.ema_loss is None else (
                (1.0 - ema_alpha) * self.ema_loss + ema_alpha * loss
            )
        if pass_rate is not None and math.isfinite(pass_rate):
            self.ema_pass_rate = (1.0 - ema_alpha) * self.ema_pass_rate + ema_alpha * pass_rate

        promoted = False
        if (
            self.stage < self.max_stage
            and self.steps_in_stage >= max(1, int(min_steps_per_stage))
            and self.ema_pass_rate >= promote_pass_threshold
        ):
            self.stage += 1
            self.steps_in_stage = 0
            self.ema_pass_rate = 0.0
            self.difficulty = self.stage / max(1, self.max_stage)
            promoted = True
        else:
            self.difficulty = min(1.0, self.stage / max(1, self.max_stage))
        return promoted

    def restore_from_dict(self, data: dict[str, Any] | None) -> None:
        """Restore curriculum state from a CheckpointManifest.curriculum dictionary."""
        if not data:
            return
        self.stage = int(data.get("stage", self.stage))
        self.max_stage = int(data.get("max_stage", self.max_stage))
        self.difficulty = float(data.get("difficulty", self.stage / max(1, self.max_stage)))
        self.steps_completed = int(data.get("steps_completed", self.steps_completed))
        self.steps_in_stage = int(data.get("steps_in_stage", self.steps_in_stage))
        ema_loss = data.get("ema_loss")
        self.ema_loss = None if ema_loss is None else float(ema_loss)
        self.ema_pass_rate = float(data.get("ema_pass_rate", self.ema_pass_rate))
        self.last_feedback_id = int(data.get("last_feedback_id", self.last_feedback_id))

@dataclass(frozen=True)
class MixedBatch(Generic[SampleT]):
    synthetic: list[SampleT]
    verified_positives: list[SampleT]
    counterexamples: list[ReplaySample]
    curriculum_stage: int
    curriculum_difficulty: float

    @property
    def total_positive_count(self) -> int:
        return len(self.synthetic) + len(self.verified_positives)

@dataclass(frozen=True)
class CheckpointManifest:
    checkpoint_hash: str
    model_family: str
    producer_module: ProducerName
    model_version_tag: str
    step: int
    metrics: dict[str, float]
    curriculum: dict[str, Any]
    rel_path: str
    byte_size: int
    already_existed: bool

# =============================================================================
# 2. Prioritized Counterexample & Verified-Blob Replay Buffer
# =============================================================================

DEFAULT_VIOLATION_PRIORITIES: dict[str, float] = {
    "NON_COMPACT_REAL_FORM": 3.0,
    "JACOBI_IDENTITY_FAILED": 3.0,
    "BOUNDARY_SQUARED_NONZERO": 3.0,
    "LEAN4_PROOF_REJECTED": 3.0,
    "NON_PERTURBATIVE_YUKAWA": 2.5,
    "PROTON_DECAY_SUPER_K_EXCLUDED": 2.5,
    "LEPTOGENESIS_WRONG_BARYON_SIGN": 2.5,
    "LEPTOGENESIS_INSUFFICIENT_ETA_B": 2.0,
    "COSMO_DESI_SUM_MNU_EXCEEDED": 2.0,
    "COSMO_KAMLAND_ZEN_MBB_EXCLUDED": 2.0,
    "INVARIANT_DRIFT_EXCEEDED": 2.0,
    "RG_HIGGS_INSTABILITY": 1.8,
    "RG_LANDAU_POLE_HIT": 2.2,
    "HIGH_CHI2_FIT": 1.5,
}
