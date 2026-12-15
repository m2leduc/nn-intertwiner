#!/usr/bin/env bash
set -euo pipefail

export DSN="${DSN:-postgresql://blackboard:blackboard_dev@127.0.0.1:5432/physics_blackboard}"
STAMP="$(date -u +%Y%m%d_%H%M)"
OUT_DIR="blackboard_checkpoints/reports/overnight_${STAMP}"
mkdir -p "${OUT_DIR}"

echo "=== Overnight Consolidation & Balanced Search (${STAMP}) ===" | tee "${OUT_DIR}/driver.log"

retrain_priors() {
  local label="$1"
  local yk_steps="$2"
  local cl_sig="$3"
  local fb_lim="$4"
  local yk_resume_flag="$5"  # "--resume" or ""

  echo "" | tee -a "${OUT_DIR}/driver.log"
  echo "--- [TRAIN ${label}] all(cl=${cl_sig}, fb=${fb_lim}) + 4x yukawa(steps=${yk_steps}, resume='${yk_resume_flag}') ---" | tee -a "${OUT_DIR}/driver.log"

  # 1. Consolidate clifford, su2_gnn, qec_bp, sindy (+ default M1|t1) & drain feedback queue
  .venv/bin/intertwiner train all \
    --dsn "${DSN}" \
    --blob-dir ./blackboard_blobs \
    --ckpt-dir ./blackboard_checkpoints \
    --qec-iters 12 \
    --clifford-sig "${cl_sig}" \
    --feedback-limit "${fb_lim}" \
    --resume \
    2>&1 | tee "${OUT_DIR}/train_${label}_all.log"

  # 2. Explicitly consolidate all 4 Spin(10) Yukawa sectors (M1/M3 x TypeI/TypeI+II)
  for mode in M1_10_126 M3_10_126_120_scpv; do
    # shellcheck disable=SC2086
    .venv/bin/intertwiner train yukawa \
      --dsn "${DSN}" \
      --blob-dir ./blackboard_blobs \
      --ckpt-dir ./blackboard_checkpoints \
      --mode "${mode}" \
      --steps "${yk_steps}" \
      --feedback-limit "${fb_lim}" \
      ${yk_resume_flag} \
      2>&1 | tee "${OUT_DIR}/train_${label}_${mode}_t1.log"

    # shellcheck disable=SC2086
    .venv/bin/intertwiner train yukawa \
      --dsn "${DSN}" \
      --blob-dir ./blackboard_blobs \
      --ckpt-dir ./blackboard_checkpoints \
      --mode "${mode}" \
      --type-ii \
      --steps "${yk_steps}" \
      --feedback-limit "${fb_lim}" \
      ${yk_resume_flag} \
      2>&1 | tee "${OUT_DIR}/train_${label}_${mode}_t2.log"
  done
}

run_search_block() {
  local label="$1"
  local chain="$2"
  local seed="$3"
  local rounds="$4"
  local policy="$5"

  echo "" | tee -a "${OUT_DIR}/driver.log"
  echo "--- [SEARCH ${label}] chain=${chain} seed=${seed} rounds=${rounds} policy=${policy} ---" | tee -a "${OUT_DIR}/driver.log"

  .venv/bin/intertwiner search \
    --dsn "${DSN}" \
    --blob-dir ./blackboard_blobs \
    --ckpt-dir ./blackboard_checkpoints \
    --device cuda \
    --seed "${seed}" \
    --rounds "${rounds}" \
    --sleep 1.0 \
    --batch-size 96 \
    --adam-steps 800 \
    --shooting-rounds 8 \
    --chain "${chain}" \
    --sum-mnu-policy "${policy}" \
    --sum-mnu-policy-io planck_2018 \
    2>&1 | tee "${OUT_DIR}/search_${label}.log"
}

# === Phase 0: Idempotent DB migration (04), blob audit, clean N1.1 Yukawa reset & deep consolidation ===
.venv/bin/intertwiner init-db --dsn "${DSN}" \
  2>&1 | tee "${OUT_DIR}/init_db_phase0.log"

.venv/bin/intertwiner dashboard --dsn "${DSN}" --blob-dir ./blackboard_blobs --verify-blobs \
  2>&1 | tee "${OUT_DIR}/dashboard_phase0_pre.txt"

if ls blackboard_checkpoints/replay/yukawa_flow_*.json >/dev/null 2>&1; then
  mkdir -p "${OUT_DIR}/legacy_yukawa_replay_backup"
  mv blackboard_checkpoints/replay/yukawa_flow_*.json "${OUT_DIR}/legacy_yukawa_replay_backup/"
  echo "Backed up pre-N1.1 yukawa replay JSONs -> ${OUT_DIR}/legacy_yukawa_replay_backup/" | tee -a "${OUT_DIR}/driver.log"
fi

# Fresh Phase-0 Yukawa normalizers (no --resume on yukawa) + full 6-signature Clifford catalog + 512 feedback drain
retrain_priors "phase0_consolidate" 600 "all" 512 ""

# Extra 250-step pass on SINDy so the new dimension-agnostic spectral-token Poincare encoder converges cleanly
.venv/bin/intertwiner train sindy \
  --dsn "${DSN}" \
  --blob-dir ./blackboard_blobs \
  --ckpt-dir ./blackboard_checkpoints \
  --steps 250 \
  --feedback-limit 512 \
  --resume \
  2>&1 | tee "${OUT_DIR}/train_phase0_sindy_deep.log"

# === Blocks 1–4: Balanced PS_422 / LR_3221 interleaved search + prior consolidation ===
# Note: proposal_policy.py auto-aborts stalled >5000 chi2_mz IO/M1 trajectories and enriches s1*s2=-1 on lepto repairs
run_search_block "b1_ps422_s6101"       "PS_422"  6101 120 "desi_dr2_lcdm"
retrain_priors "after_b1" 400 "cycle" 256 "--resume"

run_search_block "b2_lr3221_s6202"      "LR_3221" 6202 120 "desi_dr2_lcdm"
retrain_priors "after_b2" 400 "cycle" 256 "--resume"

run_search_block "b3_ps422_s6303"       "PS_422"  6303 120 "desi_dr2_lcdm"
retrain_priors "after_b3" 400 "cycle" 256 "--resume"

run_search_block "b4_lr3221_lens_s6404" "LR_3221" 6404 120 "desi_dr2_lensing"
retrain_priors "final_consolidate" 800 "cycle" 512 "--resume"

# === Morning Sign-Off: Dashboards, 4-Gate Lean 4 Export & Full Checkpoint Report ===
.venv/bin/intertwiner dashboard --dsn "${DSN}" --blob-dir ./blackboard_blobs --verify-blobs \
  2>&1 | tee "${OUT_DIR}/dashboard_final_strict.txt"
.venv/bin/intertwiner dashboard --dsn "${DSN}" --blob-dir ./blackboard_blobs --include-refuted --top 12 \
  2>&1 | tee "${OUT_DIR}/dashboard_final_full.txt"
.venv/bin/intertwiner export-lean --dsn "${DSN}" --out-dir ./lean4_exported_proofs --limit 2000 --timeout 300 --verify \
  2>&1 | tee "${OUT_DIR}/export_lean_verify.txt"

.venv/bin/python - <<'PY' 2>&1 | tee "${OUT_DIR}/checkpoint_summary.txt"
from pathlib import Path
from intertwiner.training_generators_base.checkpoint import ContentAddressedCheckpointStore

store = ContentAddressedCheckpointStore(Path("blackboard_checkpoints"))
fams = [
    "yukawa_flow_M1_10_126_t1",
    "yukawa_flow_M1_10_126_t2",
    "yukawa_flow_M3_10_126_120_scpv_t1",
    "yukawa_flow_M3_10_126_120_scpv_t2",
    "amortized_ai_poincare",
    "sindy_cegar_pruner",
    "su2_simplicial_rg",
    "qec_tanner_neural_bp",
    "clifford_feasibility",
    "clifford_biv_2_1_sl2r",
    "clifford_biv_3_0_su2",
    "clifford_biv_3_1_so31",
    "clifford_biv_2_2_so22",
    "clifford_biv_4_0_so4",
    "clifford_biv_10_0_so4",
]
for fam in fams:
    h = store.get_latest_hash(fam)
    if not h:
        print(f"=== {fam}: (none) ===")
        continue
    m = store.load_metadata(h)
    print(f"=== {fam} @ {h[:8]} (step={m.get('step')}, arch={m.get('arch_config')}) ===")
    for k in sorted(m.get("metrics", {})):
        print(f"  {k:34s}: {m['metrics'][k]}")
PY

echo "=== Overnight run complete: ${OUT_DIR} ===" | tee -a "${OUT_DIR}/driver.log"

