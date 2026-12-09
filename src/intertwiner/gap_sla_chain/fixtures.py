from __future__ import annotations

from fractions import Fraction

from intertwiner.gap_sla_branching import (
    BranchingTerm,
    StepGapResult,
)

# =============================================================================
# 5. Self-Test: Full E6 -> SO(10)xU(1)_psi -> SU(5)xU(1)^2 -> SM x U(1)^2 Chain
# =============================================================================

def _make_offline_e6_chain_steps() -> list[StepGapResult]:
    """
    Exact analytical StepGapResult fixtures for the canonical 3-step chain:
      E6 -> D5 x U(1)_psi -> A4 x U(1)_chi x U(1)_psi -> A2 x A1 x U(1)_Y x U(1)^2
    acting on the 27 = [1,0,0,0,0,0] representation of E6.
    """
    F = Fraction
    b_e6 = [
        [F(2), F(0), F(-1), F(0), F(0), F(0)],
        [F(0), F(2), F(0), F(-1), F(0), F(0)],
        [F(-1), F(0), F(2), F(-1), F(0), F(0)],
        [F(0), F(-1), F(-1), F(2), F(-1), F(0)],
        [F(0), F(0), F(0), F(-1), F(2), F(-1)],
        [F(0), F(0), F(0), F(0), F(-1), F(2)],
    ]
    b_d5 = [
        [F(2), F(-1), F(0), F(0), F(0)],
        [F(-1), F(2), F(-1), F(0), F(0)],
        [F(0), F(-1), F(2), F(-1), F(-1)],
        [F(0), F(0), F(-1), F(2), F(0)],
        [F(0), F(0), F(-1), F(0), F(2)],
    ]
    b_a4 = [
        [F(2), F(-1), F(0), F(0)],
        [F(-1), F(2), F(-1), F(0)],
        [F(0), F(-1), F(2), F(-1)],
        [F(0), F(0), F(-1), F(2)],
    ]
    b_a2 = [[F(2), F(-1)], [F(-1), F(2)]]
    b_a1 = [[F(2)]]

    # Step 1: E6 -> D5 x U(1)_psi (omit E6 root 6; D5 nodes [1,2,3,4,5] = E6 [1,3,4,2,5])
    p1 = [
        [F(1), F(0), F(0), F(0), F(0), F(0)],
        [F(0), F(0), F(1), F(0), F(0), F(0)],
        [F(0), F(0), F(0), F(1), F(0), F(0)],
        [F(0), F(1), F(0), F(0), F(0), F(0)],
        [F(0), F(0), F(0), F(0), F(1), F(0)],
        [F(-2), F(-3), F(-4), F(-6), F(-5), F(-4)],  # Q_psi = -3 * omega_6
    ]
    step1 = StepGapResult(
        parent_type="E6",
        parent_bilinear_mat=b_e6,
        parent_dims_by_hw={(1, 0, 0, 0, 0, 0): 27},
        subgroup_semisimple_type_raw="D5",
        child_simple_factors=(("D", 5),),
        child_u1_dim=1,
        dynkin_embedding_indices=(F(1),),
        local_projection_matrix=p1,
        child_bilinear_mats=(b_d5,),
        branching_by_parent_hw={
            (1, 0, 0, 0, 0, 0): [
                BranchingTerm(((1, 0, 0, 0, 0),), (10,), (F(-2),), 1),
                BranchingTerm(((0, 0, 0, 1, 0),), (16,), (F(1),), 1),
                BranchingTerm(((0, 0, 0, 0, 0),), (1,), (F(4),), 1),
            ]
        },
        raw_json="offline_step1",
        gap_script="offline_step1",
    )

    # Step 2: D5 -> A4 x U(1)_chi (omit D5 root 5; Q_chi = +4 * omega_5)
    p2 = [
        [F(1), F(0), F(0), F(0), F(0)],
        [F(0), F(1), F(0), F(0), F(0)],
        [F(0), F(0), F(1), F(0), F(0)],
        [F(0), F(0), F(0), F(1), F(0)],
        [F(2), F(4), F(6), F(3), F(5)],  # Q_chi
    ]
    step2 = StepGapResult(
        parent_type="D5",
        parent_bilinear_mat=b_d5,
        parent_dims_by_hw={(1, 0, 0, 0, 0): 10, (0, 0, 0, 1, 0): 16, (0, 0, 0, 0, 0): 1},
        subgroup_semisimple_type_raw="A4",
        child_simple_factors=(("A", 4),),
        child_u1_dim=1,
        dynkin_embedding_indices=(F(1),),
        local_projection_matrix=p2,
        child_bilinear_mats=(b_a4,),
        branching_by_parent_hw={
            (1, 0, 0, 0, 0): [
                BranchingTerm(((1, 0, 0, 0),), (5,), (F(2),), 1),
                BranchingTerm(((0, 0, 0, 1),), (5,), (F(-2),), 1),
            ],
            (0, 0, 0, 1, 0): [
                BranchingTerm(((0, 1, 0, 0),), (10,), (F(-1),), 1),
                BranchingTerm(((0, 0, 0, 1),), (5,), (F(3),), 1),
                BranchingTerm(((0, 0, 0, 0),), (1,), (F(-5),), 1),
            ],
            (0, 0, 0, 0, 0): [
                BranchingTerm(((0, 0, 0, 0),), (1,), (F(0),), 1),
            ],
        },
        raw_json="offline_step2",
        gap_script="offline_step2",
    )

    # Step 3: A4 -> A2 x A1 x U(1)_Y (omit A4 root 3; standard hypercharge Y)
    p3 = [
        [F(1), F(0), F(0), F(0)],
        [F(0), F(1), F(0), F(0)],
        [F(0), F(0), F(0), F(1)],
        [F(-1, 3), F(-2, 3), F(-1, 1), F(-1, 2)],  # Standard Y
    ]
    step3 = StepGapResult(
        parent_type="A4",
        parent_bilinear_mat=b_a4,
        parent_dims_by_hw={(1, 0, 0, 0): 5, (0, 0, 0, 1): 5, (0, 1, 0, 0): 10, (0, 0, 0, 0): 1},
        subgroup_semisimple_type_raw="A2 A1",
        child_simple_factors=(("A", 2), ("A", 1)),
        child_u1_dim=1,
        dynkin_embedding_indices=(F(1), F(1)),
        local_projection_matrix=p3,
        child_bilinear_mats=(b_a2, b_a1),
        branching_by_parent_hw={
            (1, 0, 0, 0): [
                BranchingTerm(((1, 0), (0,)), (3, 1), (F(-1, 3),), 1),
                BranchingTerm(((0, 0), (1,)), (1, 2), (F(1, 2),), 1),
            ],
            (0, 0, 0, 1): [
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(1, 3),), 1),
                BranchingTerm(((0, 0), (1,)), (1, 2), (F(-1, 2),), 1),
            ],
            (0, 1, 0, 0): [
                BranchingTerm(((1, 0), (1,)), (3, 2), (F(1, 6),), 1),
                BranchingTerm(((0, 1), (0,)), (3, 1), (F(-2, 3),), 1),
                BranchingTerm(((0, 0), (0,)), (1, 1), (F(1, 1),), 1),
            ],
            (0, 0, 0, 0): [
                BranchingTerm(((0, 0), (0,)), (1, 1), (F(0),), 1),
            ],
        },
        raw_json="offline_step3",
        gap_script="offline_step3",
    )
    return [step1, step2, step3]
