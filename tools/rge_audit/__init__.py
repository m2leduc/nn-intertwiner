"""Independent symbolic & tensor-contraction RGE audit package (CP-9 / MN-R7).

Zero imports from ``intertwiner``. Derives:
  - Universal 1-loop & 2-loop Machacek-Vaughn (1983-1985) / Luo-Wang-Xiao (2003) betas.
  - Independent N=1 SUSY & Majorana self-certification oracles.
  - Full 1-loop & 2-loop SM + nuSM (3 RHN) gauge, Higgs quartic, Yukawa, M_R, and 1-loop W_nu betas.
  - Stage-1 LR (3221/3221D) & PS (422/422D) 1-loop Yukawa/fR/fL betas and 2-loop gauge Y4.
"""
from __future__ import annotations

from .mv_engine import (
    GaugeGroupSpec,
    MV1LoopResult,
    MV2LoopResult,
    QFTModelSpec,
    compute_mv_1loop_betas,
    compute_mv_2loop_betas,
    sym24,
    verify_model_invariants,
)
from .sm_nusm import (
    SMNuSMBetaAudit,
    build_sm_nusm_model,
    derive_sm_nusm_betas,
    derive_weinberg_1loop_adklr,
    sympy_buttazzo_quartic_coefficients,
)
from .stage1_models import (
    LRStage1BetaAudit,
    PSStage1BetaAudit,
    derive_lr_stage1_betas,
    derive_ps_stage1_betas,
)
from .susy_oracles import (
    run_all_susy_oracles,
    verify_1majorana_real_scalar_oracle,
    verify_sqed_dterm_quartic_oracle,
    verify_sqed_singlet_majorana_mass_oracle,
    verify_su2_susy_gaugino_oracle,
    verify_wess_zumino_oracle,
)

__all__ = [
    "GaugeGroupSpec",
    "LRStage1BetaAudit",
    "MV1LoopResult",
    "MV2LoopResult",
    "PSStage1BetaAudit",
    "QFTModelSpec",
    "SMNuSMBetaAudit",
    "build_sm_nusm_model",
    "compute_mv_1loop_betas",
    "compute_mv_2loop_betas",
    "derive_lr_stage1_betas",
    "derive_ps_stage1_betas",
    "derive_sm_nusm_betas",
    "derive_weinberg_1loop_adklr",
    "run_all_susy_oracles",
    "sym24",
    "sympy_buttazzo_quartic_coefficients",
    "verify_1majorana_real_scalar_oracle",
    "verify_model_invariants",
    "verify_sqed_dterm_quartic_oracle",
    "verify_sqed_singlet_majorana_mass_oracle",
    "verify_su2_susy_gaugino_oracle",
    "verify_wess_zumino_oracle",
]
