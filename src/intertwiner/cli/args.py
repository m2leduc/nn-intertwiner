from __future__ import annotations

import argparse
import os
from typing import Any, Literal

from intertwiner._shared import (
    non_negative_float as _non_negative_float,
)
from intertwiner._shared import (
    non_negative_int as _non_negative_int,
)
from intertwiner._shared import (
    positive_float as _positive_float,
)
from intertwiner._shared import (
    positive_int as _positive_int,
)

TrainTarget = Literal["clifford", "yukawa", "su2_gnn", "qec_bp", "sindy", "all"]
SingleTrainTarget = Literal["clifford", "yukawa", "su2_gnn", "qec_bp", "sindy"]
ALL_TRAIN_TARGETS: tuple[SingleTrainTarget, ...] = (
    "clifford",
    "yukawa",
    "su2_gnn",
    "qec_bp",
    "sindy",
)


def _device_arg(value: str) -> str:
    if value in ("auto", "cpu", "cuda"):
        return value
    if value.startswith("cuda:") and value[5:].isdigit():
        return value
    raise argparse.ArgumentTypeError(
        f"invalid device {value!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'"
    )

def _resolve_device(device_arg: str) -> Any:
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device_arg}', but CUDA is not available.")
        if device_arg.startswith("cuda:"):
            idx = int(device_arg.split(":", 1)[1])
            count = int(torch.cuda.device_count())
            if idx < 0 or idx >= count:
                raise ValueError(
                    f"Requested device '{device_arg}' is out of range (cuda device_count={count})."
                )
    return torch.device(device_arg)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="intertwiner", description="Symbolic Physics Blackboard CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    default_dsn = os.environ.get("INTERTWINER_DSN") or os.environ.get("DATABASE_URL")

    p_init = sub.add_parser("init-db", help="Apply PostgreSQL DDL and blob migration")
    p_init.add_argument(
        "--dsn",
        default=default_dsn,
        help="PostgreSQL DSN (defaults to INTERTWINER_DSN or DATABASE_URL)",
    )
    p_init.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any constraint remains unvalidated (NOT VALID) in pg_constraint after migrations",
    )

    p_work = sub.add_parser("worker", help="Run UnifiedAsyncBlackboardWorker daemon")
    p_work.add_argument(
        "--dsn",
        default=default_dsn,
        help="PostgreSQL DSN (defaults to INTERTWINER_DSN or DATABASE_URL)",
    )
    p_work.add_argument("--worker-id", default=None, help="Explicit worker ID for optimistic lock fencing")
    p_work.add_argument("--gap-bin", default="gap")
    p_work.add_argument("--lean-bin", default="lean")
    p_work.add_argument("--lake-dir", default=None)
    p_work.add_argument("--poll-interval", type=_positive_float, default=2.0)
    p_work.add_argument("--stale-lock-timeout", type=_positive_float, default=300.0)
    p_work.add_argument("--no-auto-lean4", action="store_true")

    p_search = sub.add_parser("search", help="Run 4-arm NO/IO shooting outer controller")
    p_search.add_argument("--dsn", default=None, help="PostgreSQL DSN (omit for in-memory test)")
    p_search.add_argument("--blob-dir", default="./blackboard_blobs")
    p_search.add_argument("--ckpt-dir", default="./blackboard_checkpoints")
    p_search.add_argument("--rounds", type=_non_negative_int, default=0, help="0 = infinite in PG mode")
    p_search.add_argument("--sleep", type=_non_negative_float, default=2.0)
    p_search.add_argument("--device", default="auto", type=_device_arg)
    p_search.add_argument("--seed", type=int, default=42)
    p_search.add_argument("--batch-size", type=_positive_int, default=64)
    p_search.add_argument("--adam-steps", type=_non_negative_int, default=600)
    p_search.add_argument("--shooting-rounds", type=_positive_int, default=8)
    p_search.add_argument("--max-chi2", type=_positive_float, default=25.0)
    p_search.add_argument("--max-mz-chi2", type=_positive_float, default=35.0)
    p_search.add_argument(
        "--chain",
        default="PS_422",
        choices=["PS_422", "PS_422D", "LR_3221", "LR_3221D", "none"],
        help="Two-stage intermediate breaking chain (or 'none' for 1-stage SM)",
    )
    p_search.add_argument(
        "--threshold-eta",
        type=_non_negative_float,
        default=0.0,
        help="Weinberg-Hall heavy-scalar log-mass splitting budget max_S |ln(M_S/M_scale)| (0.0 = strict zero-threshold)",
    )
    p_search.add_argument(
        "--sum-mnu-policy",
        default="desi_dr2_lcdm",
        choices=["desi_dr2_lcdm", "desi_dr2_lensing", "planck_2018", "desi_dr2_w0wa"],
    )
    p_search.add_argument(
        "--sum-mnu-policy-io",
        default="planck_2018",
        choices=["desi_dr2_lcdm", "desi_dr2_lensing", "planck_2018", "desi_dr2_w0wa"],
    )

    p_dash = sub.add_parser("dashboard", help="Inspect PostgreSQL blackboard or offline blobs")
    p_dash.add_argument(
        "--dsn",
        default=default_dsn,
        help="PostgreSQL DSN (defaults to INTERTWINER_DSN or DATABASE_URL)",
    )
    p_dash.add_argument("--blob-dir", default=None)
    p_dash.add_argument("--chain", default="PS_422", choices=["PS_422", "PS_422D", "LR_3221", "LR_3221D"])
    p_dash.add_argument("--top", type=_positive_int, default=10)
    p_dash.add_argument("--include-refuted", action="store_true")
    p_dash.add_argument("--verify-blobs", action="store_true")
    p_dash.add_argument("--json", action="store_true")
    p_dash.add_argument("--watch", type=_non_negative_float, default=0.0)

    p_train = sub.add_parser(
        "train",
        help="Train neural generators (clifford, yukawa, su2_gnn, qec_bp, sindy, or all)",
    )
    p_train.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=["clifford", "yukawa", "su2_gnn", "qec_bp", "sindy", "all"],
        help="Model family to train (default: all)",
    )
    p_train.add_argument("--dsn", default=None, help="Optional PostgreSQL DSN to read counterexample_feedback")
    p_train.add_argument("--blob-dir", default=None, help="Optional LocalArtifactStore root for positive blob replay")
    p_train.add_argument("--ckpt-dir", default="./blackboard_checkpoints", help="Content-addressed checkpoint root")
    p_train.add_argument("--steps", type=_non_negative_int, default=None, help="Override training steps per family")
    p_train.add_argument("--batch-size", type=_positive_int, default=None, help="Override batch size per family")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default="auto", type=_device_arg)
    p_train.add_argument(
        "--mode",
        default="M1_10_126",
        choices=["M1_10_126", "M3_10_126_120_scpv", "full_10_126_120"],
        help="Spin(10) Yukawa texture mode (for target=yukawa|all)",
    )
    p_train.add_argument("--type-ii", action="store_true", help="Include Type-II seesaw in Yukawa flow prior")
    p_train.add_argument(
        "--qec-iters",
        type=_positive_int,
        default=None,
        help="BP iterations for QEC Tanner Neural BP (default: adopt checkpoint on --resume, else 8)",
    )
    p_train.add_argument(
        "--clifford-sig",
        nargs="+",
        default=None,
        help=(
            "Clifford signature(s) for SpinEquivariantBivectorLayer (target=clifford|all): "
            "omit for default (2,1)/sl2r, 'cycle' to rotate canonical signatures, 'all' for full "
            "catalog, or explicit p,q / p,q:subalgebra pairs (e.g. 3,0 3,1 10,0)."
        ),
    )
    p_train.add_argument(
        "--clifford-subalgebra",
        default=None,
        choices=["su2", "sl2r", "so4", "so31", "so22"],
        help="Optional real subalgebra override for explicit --clifford-sig pairs",
    )
    p_train.add_argument("--feedback-limit", type=_positive_int, default=64, help="Max counterexample rows per cycle")
    p_train.add_argument("--resume", action="store_true", help="Resume from latest checkpoint when available")
    p_train.add_argument(
        "--loop-interval",
        type=_non_negative_float,
        default=0.0,
        help="Background trainer sleep seconds (0 = one-shot)",
    )
    p_train.add_argument("--json", action="store_true", help="Emit JSON report")

    p_export = sub.add_parser(
        "export-lean",
        help="Export FORMALLY_PROVEN artifacts into a standalone Lean 4 Lake project",
    )
    p_export.add_argument(
        "--dsn",
        default=default_dsn,
        help="PostgreSQL DSN (defaults to INTERTWINER_DSN or DATABASE_URL)",
    )
    p_export.add_argument("--out-dir", default="./lean4_exported_proofs", help="Target Lake project directory")
    p_export.add_argument("--lean-bin", default="lean", help="Path to Lean 4 binary")
    p_export.add_argument(
        "--toolchain",
        default=None,
        help="Explicit lean-toolchain string (must match pinned LEAN_TOOLCHAIN unless --no-strict-toolchain is passed; auto-detected if omitted)",
    )
    p_export.add_argument("--limit", type=_positive_int, default=500, help="Max FORMALLY_PROVEN artifacts to export")
    p_export.add_argument(
        "--verify",
        action="store_true",
        help="Run the 4-gate pipeline (static scan, lake --wfail build, native auditor, lake check --paranoid)",
    )
    p_export.add_argument("--no-paranoid", action="store_true", help="Skip Gate 4 `lake check --paranoid` replay")
    p_export.add_argument(
        "--allow-no-sandbox",
        action="store_true",
        help="Pass --inadvisably-no-sandbox to `lake check --paranoid` (recorded in manifest)",
    )
    p_export.add_argument(
        "--no-strict-guards",
        action="store_true",
        help="Do not fail Gate 3 on junk-value guard warnings",
    )
    p_export.add_argument(
        "--no-strict-toolchain",
        action="store_true",
        help="Do NOT fail if local/project Lean toolchain differs from pinned LEAN_TOOLCHAIN "
        "(enforced by default; opt out explicitly)",
    )
    p_export.add_argument("--timeout", type=_positive_float, default=180.0, help="Per-gate timeout seconds")
    p_export.add_argument("--json", action="store_true", help="Emit JSON export report")

    p_verify = sub.add_parser(
        "verify-lean",
        help="Run the 4-gate Lean 4 verification pipeline on an exported Lake project",
    )
    p_verify.add_argument(
        "lake_dir",
        nargs="?",
        default="./lean4_exported_proofs",
        help="Path to exported Lean 4 Lake project directory",
    )
    p_verify.add_argument("--lean-bin", default="lean", help="Path to Lean 4 binary")
    p_verify.add_argument("--no-paranoid", action="store_true", help="Skip Gate 4 `lake check --paranoid` replay")
    p_verify.add_argument(
        "--allow-no-sandbox",
        action="store_true",
        help="Pass --inadvisably-no-sandbox to `lake check --paranoid` (recorded in report)",
    )
    p_verify.add_argument(
        "--no-strict-guards",
        action="store_true",
        help="Do not fail Gate 3 on junk-value guard warnings",
    )
    p_verify.add_argument(
        "--no-strict-toolchain",
        action="store_true",
        help="Do NOT fail if local/project Lean toolchain differs from pinned LEAN_TOOLCHAIN "
        "(enforced by default; opt out explicitly)",
    )
    p_verify.add_argument("--timeout", type=_positive_float, default=180.0, help="Per-gate timeout seconds")
    p_verify.add_argument("--json", action="store_true", help="Emit JSON verification report")

    return parser
