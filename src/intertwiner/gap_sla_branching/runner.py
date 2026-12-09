from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from intertwiner.gap_lie_verifier import (
    canonicalize_cartan_spec,
)

from .anomalies import parse_simple_cartan, validate_simple_cartan
from .models import (
    BranchingTerm,
    CosetEmbeddingSpec,
    GapSlaDefinitiveRejectionError,
    SlaBranchingAnalysis,
    StepGapResult,
)
from .scripts import _canonicalize_step_factor_order, build_gap_sla_step_script


def _pair_to_frac(pair: Sequence[int]) -> Fraction:
    return Fraction(int(pair[0]), int(pair[1]))

def run_gap_sla_step(
    parent_family: str,
    parent_rank: int,
    subgroup_cartan_type: str,
    embedding: CosetEmbeddingSpec,
    parent_hws_bourbaki: Sequence[Sequence[int]],
    *,
    gap_binary: str = "gap",
    timeout_sec: float = 60.0,
) -> StepGapResult:
    """Run GAP SLA in batch mode for one breaking step and return canonical Bourbaki data."""
    fam, rk = validate_simple_cartan(parent_family, parent_rank)
    resolved_bin = shutil.which(gap_binary)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"GAP executable {gap_binary!r} not found on PATH. "
            "Install GAP with the SLA package."
        )

    target_simple, _ = canonicalize_cartan_spec(subgroup_cartan_type)

    with tempfile.TemporaryDirectory(prefix="gap_sla_step_") as tmpdir:
        out_path = Path(tmpdir) / "step_result.json"
        script_path = Path(tmpdir) / "step.g"
        script_text = build_gap_sla_step_script(
            fam,
            rk,
            embedding,
            target_simple,
            parent_hws_bourbaki,
            str(out_path),
        )
        script_path.write_text(script_text, encoding="utf-8")

        proc = subprocess.Popen(
            [resolved_bin, "-q", "-b", "--quitonbreak", str(script_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        if proc.returncode != 0 or not out_path.exists():
            combined_out = f"{stdout.strip()}\n{stderr.strip()}".strip()
            if "SLA package" in combined_out:
                raise RuntimeError(
                    "GAP SLA package is not installed or failed to load.\n" + combined_out
                )
            raise RuntimeError(
                f"GAP SLA exited with code {proc.returncode}.\n"
                f"STDOUT: {stdout.strip()}\nSTDERR: {stderr.strip()}"
            )
        raw_json = out_path.read_text(encoding="utf-8")
        data = json.loads(raw_json)

    if not data.get("ok", False):
        err_code = str(data.get("error") or "GAP_SLA_SCRIPT_ERROR")
        if err_code in {
            "SUBALGEBRA_NOT_FOUND_IN_SLA_DB",
            "SUBALGEBRA_DYNKIN_INDEX_NOT_FOUND_IN_SLA_DB",
        }:
            raise GapSlaDefinitiveRejectionError(err_code, detail=data)
        raise RuntimeError(f"GAP SLA script reported error: {err_code}")

    parent_b_mat = [[_pair_to_frac(c) for c in row] for row in data["parent_bilinear_mat"]]
    child_factors = tuple((str(f[0]), int(f[1])) for f in data["simple_factors"])
    dynkin_indices = tuple(_pair_to_frac(p) for p in data["dynkin_indices"])
    proj_mat = [[_pair_to_frac(c) for c in row] for row in data["projection_matrix"]]
    child_b_mats = tuple(
        [[_pair_to_frac(c) for c in row] for row in mat]
        for mat in data["factor_bilinear_mats"]
    )

    branching_map: dict[tuple[int, ...], list[BranchingTerm]] = {}
    parent_dims: dict[tuple[int, ...], int] = {}
    for entry in data["branchings"]:
        p_hw = tuple(int(x) for x in entry["parent_hw"])
        parent_dims[p_hw] = int(entry["parent_dim"])
        branching_map[p_hw] = [
            BranchingTerm(
                factor_weights=tuple(tuple(int(x) for x in fw) for fw in t["factor_weights"]),
                factor_dims=tuple(int(d) for d in t["factor_dims"]),
                u1_charges=tuple(_pair_to_frac(q) for q in t["u1_charges"]),
                multiplicity=int(t["mult"]),
            )
            for t in entry["terms"]
        ]

    (
        child_factors,
        dynkin_indices,
        proj_mat,
        child_b_mats,
        branching_map,
    ) = _canonicalize_step_factor_order(
        child_factors, dynkin_indices, proj_mat, child_b_mats, branching_map
    )

    return StepGapResult(
        parent_type=str(data["parent_type"]),
        parent_bilinear_mat=parent_b_mat,
        parent_dims_by_hw=parent_dims,
        subgroup_semisimple_type_raw=str(data["subgroup_semisimple_type"]),
        child_simple_factors=child_factors,
        child_u1_dim=int(data["u1_dim"]),
        dynkin_embedding_indices=dynkin_indices,
        local_projection_matrix=proj_mat,
        child_bilinear_mats=child_b_mats,
        branching_by_parent_hw=branching_map,
        raw_json=raw_json,
        gap_script=script_text,
    )

def run_gap_sla_branching(
    parent_cartan_type: str,
    subgroup_cartan_type: str,
    embedding: CosetEmbeddingSpec,
    parent_hws_bourbaki: Sequence[Sequence[int]],
    *,
    gap_binary: str = "gap",
    timeout_sec: float = 60.0,
) -> SlaBranchingAnalysis:
    """Run GAP SLA in batch mode and parse Bourbaki-canonical branching & projection data."""
    parent_fam, parent_rk = parse_simple_cartan(parent_cartan_type)
    step = run_gap_sla_step(
        parent_fam,
        parent_rk,
        subgroup_cartan_type,
        embedding,
        parent_hws_bourbaki,
        gap_binary=gap_binary,
        timeout_sec=timeout_sec,
    )
    return SlaBranchingAnalysis(
        parent_type=step.parent_type,
        subgroup_semisimple_type_raw=step.subgroup_semisimple_type_raw,
        simple_factors=step.child_simple_factors,
        u1_dim=step.child_u1_dim,
        dynkin_embedding_indices=step.dynkin_embedding_indices,
        projection_matrix_bourbaki=step.local_projection_matrix,
        factor_bilinear_mats=step.child_bilinear_mats,
        branching_by_parent_hw=step.branching_by_parent_hw,
        raw_json=step.raw_json,
        gap_script=step.gap_script,
    )
