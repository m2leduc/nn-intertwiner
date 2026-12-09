from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

# =============================================================================
# 1. training_generators_base.py — Replay Buffer, Curriculum & Checkpointing
# =============================================================================

def test_replay_buffer_curriculum_and_checkpoint_integrity(tmp_path: Path) -> None:
    from intertwiner.training_generators_base import (
        CheckpointIntegrityError,
        ContentAddressedCheckpointStore,
        CounterexampleReplayBuffer,
        CurriculumState,
    )

    # Priority-based eviction & histogram
    buf = CounterexampleReplayBuffer(max_negatives=4, max_positives=3, seed=7)
    for idx in range(6):
        buf.add_negative(
            f"neg_{idx}",
            "NON_PERTURBATIVE_YUKAWA" if idx % 2 == 0 else "LEAN4_PROOF_REJECTED",
            {"idx": idx},
            priority=float(idx + 1),
        )
    assert buf.num_negatives == 4
    assert {s.payload["idx"] for s in buf._negatives.values()} == {2, 3, 4, 5}
    assert sum(buf.violation_histogram().values()) == 4
    assert len(buf.sample_negatives(2)) == 2

    # Curriculum stage promotion once pass rate exceeds threshold
    cur = CurriculumState(stage=0, max_stage=3)
    promoted = False
    for _ in range(15):
        promoted = cur.update(loss=0.2, pass_rate=0.95) or promoted
    assert promoted and cur.stage >= 1 and cur.difficulty > 0.0

    # Content-addressed checkpointing: deduplication, exact reload & tamper rejection
    cstore = ContentAddressedCheckpointStore(tmp_path)
    m1 = nn.Sequential(
        nn.Linear(4, 8, dtype=torch.float64),
        nn.SiLU(),
        nn.Linear(8, 2, dtype=torch.float64),
    )
    man1 = cstore.save(
        m1,
        model_family="unit_net",
        producer_module="bridge_opt",
        step=5,
        metrics={"loss": 0.12},
        curriculum=cur,
        arch_config={"hidden": 8},
    )
    man2 = cstore.save(
        m1,
        model_family="unit_net",
        producer_module="bridge_opt",
        step=5,
        metrics={"loss": 0.12},
        curriculum=cur,
        arch_config={"hidden": 8},
    )
    assert (not man1.already_existed) and man2.already_existed
    assert man1.checkpoint_hash == man2.checkpoint_hash
    assert man1.model_version_tag == f"unit_net@{man1.checkpoint_hash[:8]}"
    assert cstore.get_latest_hash("unit_net") == man1.checkpoint_hash

    m2 = nn.Sequential(
        nn.Linear(4, 8, dtype=torch.float64),
        nn.SiLU(),
        nn.Linear(8, 2, dtype=torch.float64),
    )
    cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    # Tamper with stored weights -> CheckpointIntegrityError
    pt_path = cstore.root / man1.rel_path
    bundle = torch.load(pt_path, map_location="cpu", weights_only=True)
    bundle["state_dict"]["0.weight"][0, 0] += 1e-4
    torch.save(bundle, pt_path)
    with pytest.raises(CheckpointIntegrityError):
        cstore.load_into(m2, man1.checkpoint_hash, verify_hash=True)

# =============================================================================
# 3. gnn_training_generator.py — SU(2) 2-Loop RG & Multi-Code CSS/qLDPC Tanner BP
# =============================================================================

