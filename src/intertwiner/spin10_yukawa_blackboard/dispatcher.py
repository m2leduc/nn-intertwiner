from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from intertwiner.blackboard_worker import (
    GateEvaluationResult,
    VerificationGateDispatcher,
)

# =============================================================================
# 2. Granular Yukawa + Coupled-RG Verification-Gate Dispatcher
# =============================================================================

_YUKAWA_OP_TO_VIOLATION: dict[str, str] = {
    # UV Spin(10) Yukawa gates
    "yukawa_perturbativity_gate": "NON_PERTURBATIVE_YUKAWA",
    "yukawa_leptogenesis_mr1_gate": "LEPTOGENESIS_SCALE_TOO_LOW",
    "yukawa_sub_gut_mr3_gate": "SUB_GUT_MR_EXCEEDED",
    "yukawa_chi2_acceptance_gate": "HIGH_CHI2_FIT",
    "yukawa_unbroken_su3_u1em_gate": "UNBROKEN_LITTLE_GROUP_MISMATCH",
    "yukawa_color_universality_gate": "COLOR_UNIVERSALITY_VIOLATED",
    # IR 2-loop RG round-trip gates
    "coupled_rg_no_landau_pole": "RG_LANDAU_POLE_HIT",
    "coupled_rg_rhn_threshold_continuity": "RG_THRESHOLD_DISCONTINUITY",
    "coupled_rg_neutrino_ordering_sign": "RG_ORDERING_SIGN_FLIP",
    "coupled_rg_higgs_stability_bound": "RG_HIGGS_INSTABILITY",
    "coupled_rg_mz_chi2_gate": "RG_MZ_CHI2_TOO_HIGH",
    # Two-stage Spin(10) gauge unification & d=6 proton decay gates
    "unification_two_stage_convergence": "UNIFICATION_NON_CONVERGENT",
    "unification_sub_planck_hierarchy": "UNIFICATION_UNPHYSICAL_HIERARCHY",
    "proton_decay_super_k_gate": "PROTON_DECAY_SUPER_K_EXCLUDED",
    "proton_decay_hyper_k_gate": "PROTON_DECAY_HYPER_K_EXCLUDED",
    # Flavored leptogenesis & neutrino cosmology / 0nu2beta gates
    "leptogenesis_eta_b_sign_gate": "LEPTOGENESIS_WRONG_BARYON_SIGN",
    "leptogenesis_eta_b_magnitude_gate": "LEPTOGENESIS_INSUFFICIENT_ETA_B",
    "cosmo_desi_sum_mnu_gate": "COSMO_DESI_SUM_MNU_EXCEEDED",
    "cosmo_planck_sum_mnu_gate": "COSMO_PLANCK_SUM_MNU_EXCEEDED",
    "cosmo_kamland_zen_mbb_gate": "COSMO_KAMLAND_ZEN_MBB_EXCLUDED",
    "cosmo_legend_200_mbb_gate": "COSMO_LEGEND_200_MBB_EXCLUDED",
}

class YukawaAwareGateDispatcher(VerificationGateDispatcher):
    """Maps UV Yukawa and IR coupled-RG BridgeMorphism checks to granular violation codes."""

    def _verify_bridge_morphism(
        self,
        target_hash: str,
        payload: dict[str, Any],
        *,
        parents: Sequence[dict[str, Any]] = (),
    ) -> GateEvaluationResult:
        res = super()._verify_bridge_morphism(target_hash, payload, parents=parents)
        if res.verdict != "FAIL" or res.counterexample_witness is None:
            return res

        failures = res.counterexample_witness.get("failures", [])
        mapped_failures: list[dict[str, Any]] = []
        primary_violation: str | None = None

        for f in failures:
            f_copy = dict(f)
            src_op = f_copy.get("source_op")
            if isinstance(src_op, str) and src_op in _YUKAWA_OP_TO_VIOLATION:
                f_copy["violation"] = _YUKAWA_OP_TO_VIOLATION[src_op]
                if primary_violation is None:
                    primary_violation = f_copy["violation"]
            mapped_failures.append(f_copy)

        if primary_violation is None:
            return res

        witness = dict(res.counterexample_witness)
        witness["violation"] = primary_violation
        witness["failures"] = mapped_failures
        return GateEvaluationResult(
            target_hash=res.target_hash,
            verifier_engine=res.verifier_engine,
            verdict=res.verdict,
            granted_state=res.granted_state,
            checked_axioms=res.checked_axioms + ["YUKAWA_AND_RG_VIABILITY_GATES"],
            proof_or_log_hash=res.proof_or_log_hash,
            counterexample_witness=witness,
            elapsed_ms=res.elapsed_ms,
            derived_exprs=res.derived_exprs,
        )
