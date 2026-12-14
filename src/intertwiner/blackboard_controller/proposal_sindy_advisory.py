from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intertwiner.jet_sindy_poincare import CandidateInvariant, InvariantScorerFn
from intertwiner.sindy_training_generator import (
    INVARIANT_FEATURE_DIM,
    MAX_AMBIENT_DIM,
    POINCARE_ENCODER_TYPE,
    SCALE_SUMMARY_DIM,
    SPECTRAL_TOKEN_DIM,
    TERM_FEATURE_DIM,
    AmortizedAIPoincareEstimator,
    SINDyPrunerNet,
    extract_invariant_pruner_features,
)
from intertwiner.training_generators_base import (
    CheckpointIntegrityError,
    ContentAddressedCheckpointStore,
)

logger = logging.getLogger(__name__)

__all__ = [
    "estimate_amortized_intrinsic_dim",
    "load_trained_amortized_poincare",
    "load_trained_sindy_pruner",
    "make_pruner_invariant_scorer",
]


def load_trained_sindy_pruner(
    ckpt_root_dir: Path | None,
    device: torch.device,
) -> tuple[SINDyPrunerNet | None, str]:
    """Load the latest verified ``sindy_cegar_pruner`` checkpoint in ``.eval()`` mode."""
    if ckpt_root_dir is None or not ckpt_root_dir.exists():
        return None, "sindy_pruner_untrained"

    try:
        cstore = ContentAddressedCheckpointStore(ckpt_root_dir)
        latest_h = cstore.get_latest_hash("sindy_cegar_pruner")
        if latest_h is None:
            return None, "sindy_pruner_untrained"
        meta = cstore.load_metadata(latest_h)
        arch = meta.get("arch_config", {})
        inv_dim = int(arch.get("inv_in_dim", INVARIANT_FEATURE_DIM))
        term_dim = int(arch.get("term_in_dim", TERM_FEATURE_DIM))
        if inv_dim != INVARIANT_FEATURE_DIM or term_dim != TERM_FEATURE_DIM:
            logger.warning("Skipping incompatible sindy_cegar_pruner checkpoint arch: %s", arch)
            return None, "sindy_pruner_untrained"
        net = SINDyPrunerNet(
            inv_in_dim=inv_dim,
            term_in_dim=term_dim,
            hidden_dim=int(arch.get("hidden_dim", 64)),
        )
        man = cstore.load_into(net, latest_h, device=device, verify_hash=True)
        net.eval()
        return net, man.model_version_tag
    except CheckpointIntegrityError:
        raise
    except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError) as exc:
        logger.warning("Skipping optional sindy_cegar_pruner checkpoint: %s", exc)
        return None, "sindy_pruner_untrained"


def load_trained_amortized_poincare(
    ckpt_root_dir: Path | None,
    device: torch.device,
) -> tuple[AmortizedAIPoincareEstimator | None, str]:
    """Load the latest verified dimension-agnostic ``amortized_ai_poincare`` checkpoint in ``.eval()`` mode."""
    if ckpt_root_dir is None or not ckpt_root_dir.exists():
        return None, "amortized_poincare_untrained"

    try:
        cstore = ContentAddressedCheckpointStore(ckpt_root_dir)
        latest_h = cstore.get_latest_hash("amortized_ai_poincare")
        if latest_h is None:
            return None, "amortized_poincare_untrained"
        meta = cstore.load_metadata(latest_h)
        arch = meta.get("arch_config", {})
        if arch.get("encoder_type") != POINCARE_ENCODER_TYPE:
            logger.warning(
                "Skipping legacy amortized_ai_poincare checkpoint (encoder_type=%r != %r).",
                arch.get("encoder_type"),
                POINCARE_ENCODER_TYPE,
            )
            return None, "amortized_poincare_untrained"
        net = AmortizedAIPoincareEstimator(
            max_dim=int(arch.get("max_dim", MAX_AMBIENT_DIM)),
            tok_dim=int(arch.get("tok_dim", SPECTRAL_TOKEN_DIM)),
            summary_dim=int(arch.get("summary_dim", SCALE_SUMMARY_DIM)),
            ctx_dim=int(arch.get("ctx_dim", 32)),
            hidden_dim=int(arch.get("hidden_dim", 96)),
        )
        man = cstore.load_into(net, latest_h, device=device, verify_hash=True)
        net.eval()
        return net, man.model_version_tag
    except CheckpointIntegrityError:
        raise
    except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError) as exc:
        logger.warning("Skipping optional amortized_ai_poincare checkpoint: %s", exc)
        return None, "amortized_poincare_untrained"


def make_pruner_invariant_scorer(
    pruner_net: SINDyPrunerNet,
    device: torch.device,
) -> InvariantScorerFn:
    """
    Build a Layer-2-compatible advisory invariant scorer backed by a trained
    ``SINDyPrunerNet`` running in ``.eval()`` mode.
    """
    pruner_net.eval()

    def _score(
        cand: CandidateInvariant,
        h_vals: np.ndarray,
        dh_dt_vals: np.ndarray,
        grad_h_norms: np.ndarray,
        vf_norms: np.ndarray,
        t_grid: np.ndarray,
    ) -> float:
        feats, _ = extract_invariant_pruner_features(
            h_vals,
            dh_dt_vals,
            grad_h_norms,
            vf_norms,
            t_grid,
            complexity_nodes=int(cand.complexity_nodes),
            is_laurent=not bool(cand.is_hilbert_weyl_basis),
        )
        if not np.all(np.isfinite(feats)):
            return 0.5
        t_in = torch.tensor(feats, dtype=torch.float64, device=device)
        prob = float(pruner_net.predict_invariant_exact_prob(t_in)[0])
        return prob if math.isfinite(prob) else 0.5

    return _score


def estimate_amortized_intrinsic_dim(
    poincare_net: AmortizedAIPoincareEstimator,
    X_manifold: np.ndarray,
    device: torch.device,
) -> float | None:
    """Evaluate a trained ``AmortizedAIPoincareEstimator`` for fast intrinsic-dim warm-start/cross-check."""
    if X_manifold.ndim != 2 or X_manifold.shape[0] < 4 or X_manifold.shape[1] < 1:
        return None
    if not np.all(np.isfinite(X_manifold)):
        return None
    poincare_net.eval()
    est: dict[str, Any] = poincare_net.estimate_trajectory_manifold(X_manifold, device=device)
    d_est = float(est["intrinsic_dim_est"])
    if not math.isfinite(d_est):
        return None
    return float(np.clip(d_est, 0.0, float(X_manifold.shape[1])))
