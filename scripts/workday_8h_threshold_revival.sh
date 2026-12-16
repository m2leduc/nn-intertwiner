#!/usr/bin/env bash
set -uo pipefail

export DSN="${DSN:-postgresql://blackboard:blackboard_dev@127.0.0.1:5432/physics_blackboard}"
STAMP="$(date -u +%Y%m%d_%H%M)"
START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
OUT_DIR="blackboard_checkpoints/reports/workday8h_${STAMP}"
mkdir -p "${OUT_DIR}"

# --- Preflight: require live worker WITHOUT --lake-dir ---
WORKER_CMD="$(pgrep -af 'intertwiner.*worker' || true)"
if [[ -z "${WORKER_CMD}" ]]; then
  echo "ERROR: intertwiner worker is not running. Start it in another terminal/tmux first:" >&2
  echo "  .venv/bin/intertwiner worker --dsn \"\$DSN\"" >&2
  exit 1
fi
if [[ "${WORKER_CMD}" == *"--lake-dir"* ]]; then
  echo "ERROR: running worker uses --lake-dir, which conflicts with standalone Lean 4 verification:" >&2
  echo "  ${WORKER_CMD}" >&2
  echo "Restart it WITHOUT --lake-dir: .venv/bin/intertwiner worker --dsn \"\$DSN\"" >&2
  exit 1
fi

echo "=== Workday 8h Threshold-Revived Search & Consolidation (${STAMP}) ===" | tee "${OUT_DIR}/driver.log"
echo "Worker OK: ${WORKER_CMD}" | tee -a "${OUT_DIR}/driver.log"

run_step() {
  local label="$1"; shift
  echo "" | tee -a "${OUT_DIR}/driver.log"
  echo "[$(date -u +%H:%M:%SZ)] START: ${label}" | tee -a "${OUT_DIR}/driver.log"
  if "$@"; then
    echo "[$(date -u +%H:%M:%SZ)] DONE:  ${label}" | tee -a "${OUT_DIR}/driver.log"
  else
    echo "[$(date -u +%H:%M:%SZ)] WARN:  ${label} exited with status $?" | tee -a "${OUT_DIR}/driver.log"
  fi
}

wait_for_queue_drain() {
  local max_wait="${1:-300}"
  local waited=0
  while (( waited < max_wait )); do
    local rem
    rem="$(psql "${DSN}" -tAq -c "SELECT COUNT(*) FROM verification_jobs WHERE status IN ('PENDING','RUNNING');" 2>/dev/null || echo "0")"
    if [[ "${rem}" == "0" ]]; then
      echo "[$(date -u +%H:%M:%SZ)] Verification queue drained (PENDING/RUNNING=0)." | tee -a "${OUT_DIR}/driver.log"
      return 0
    fi
    sleep 10
    waited=$(( waited + 10 ))
  done
  echo "[$(date -u +%H:%M:%SZ)] Queue wait cap (${max_wait}s) reached; continuing." | tee -a "${OUT_DIR}/driver.log"
}

retrain_priors() {
  local label="$1"
  local yk_steps="$2"
  local cl_sig="$3"

  run_step "Train all (${label}, cl=${cl_sig})" bash -c \
    ".venv/bin/intertwiner train all \
      --dsn \"${DSN}\" --blob-dir ./blackboard_blobs --ckpt-dir ./blackboard_checkpoints \
      --device cuda --qec-iters 12 --clifford-sig \"${cl_sig}\" --feedback-limit 2000 --resume \
      2>&1 | tee \"${OUT_DIR}/train_${label}_all.log\""

  for mode in M1_10_126 M3_10_126_120_scpv; do
    run_step "Train yukawa ${mode} t1 (${label}, steps=${yk_steps})" bash -c \
      ".venv/bin/intertwiner train yukawa \
        --dsn \"${DSN}\" --blob-dir ./blackboard_blobs --ckpt-dir ./blackboard_checkpoints \
        --device cuda --mode \"${mode}\" --steps \"${yk_steps}\" --feedback-limit 2000 --resume \
        2>&1 | tee \"${OUT_DIR}/train_${label}_${mode}_t1.log\""

    run_step "Train yukawa ${mode} t2 (${label}, steps=${yk_steps})" bash -c \
      ".venv/bin/intertwiner train yukawa \
        --dsn \"${DSN}\" --blob-dir ./blackboard_blobs --ckpt-dir ./blackboard_checkpoints \
        --device cuda --mode \"${mode}\" --type-ii --steps \"${yk_steps}\" --feedback-limit 2000 --resume \
        2>&1 | tee \"${OUT_DIR}/train_${label}_${mode}_t2.log\""
  done
}

run_search_block() {
  local label="$1"
  local chain="$2"
  local eta="$3"
  local seed="$4"
  local rounds="$5"
  local bsize="$6"
  local adam="$7"
  local policy="$8"

  run_step "Search ${label} (chain=${chain}, eta=${eta}, seed=${seed}, r=${rounds}, B=${bsize})" bash -c \
    ".venv/bin/intertwiner search \
      --dsn \"${DSN}\" --blob-dir ./blackboard_blobs --ckpt-dir ./blackboard_checkpoints \
      --device cuda --seed \"${seed}\" --rounds \"${rounds}\" --sleep 1.0 \
      --batch-size \"${bsize}\" --adam-steps \"${adam}\" --shooting-rounds 8 \
      --chain \"${chain}\" --threshold-eta \"${eta}\" \
      --sum-mnu-policy \"${policy}\" --sum-mnu-policy-io planck_2018 \
      2>&1 | tee \"${OUT_DIR}/search_${label}.log\""
}

run_today_sql_summary() {
  psql "${DSN}" <<SQL 2>&1 | tee "${OUT_DIR}/today_threshold_summary.txt"
SELECT a.artifact_kind, a.producer_module, a.epistemic_state,
       COALESCE(f.violation_code, '-') AS violation,
       COUNT(DISTINCT a.canonical_hash) AS n,
       ROUND(MIN(a.residual_l2)::numeric, 2) AS best_res
FROM blackboard_artifacts a
LEFT JOIN counterexample_feedback f ON f.target_hash = a.canonical_hash
WHERE a.created_at >= '${START_UTC}'::timestamptz
GROUP BY 1, 2, 3, 4
ORDER BY 1, 2, 3, 5 DESC;

SELECT LEFT(uv.canonical_hash, 8) AS uv_h,
       LEFT(rg.canonical_hash, 8) AS rg_h,
       uv.epistemic_state AS uv_st,
       rg.epistemic_state AS rg_st,
       uv.ood_regime_tag,
       ROUND(uv.residual_l2::numeric, 2) AS c2_gut,
       ROUND(rg.residual_l2::numeric, 2) AS c2_mz,
       ROUND(((rg.payload->'symbol_dictionary'->'Lepto_Eta_B_x1e10'->'value'->>'p')::numeric /
              NULLIF((rg.payload->'symbol_dictionary'->'Lepto_Eta_B_x1e10'->'value'->>'q')::numeric, 0)), 2) AS etaB,
       ROUND(((rg.payload->'symbol_dictionary'->'Cosmo_Sum_Mnu_meV'->'value'->>'p')::numeric /
              NULLIF((rg.payload->'symbol_dictionary'->'Cosmo_Sum_Mnu_meV'->'value'->>'q')::numeric, 0)), 1) AS sum_meV,
       ROUND(((rg.payload->'symbol_dictionary'->'Proton_Log10_Tau_e_pi0_Yr'->'value'->>'p')::numeric /
              NULLIF((rg.payload->'symbol_dictionary'->'Proton_Log10_Tau_e_pi0_Yr'->'value'->>'q')::numeric, 0)), 2) AS lgTau,
       ROUND(((rg.payload->'symbol_dictionary'->'Unification_Threshold_Eta_Budget'->'value'->>'p')::numeric /
              NULLIF((rg.payload->'symbol_dictionary'->'Unification_Threshold_Eta_Budget'->'value'->>'q')::numeric, 0)), 2) AS eta_bgt
FROM blackboard_artifacts rg
JOIN blackboard_artifacts uv ON uv.canonical_hash = rg.payload->>'source_hash'
WHERE rg.producer_module = 'rg_generator'
  AND rg.created_at >= '${START_UTC}'::timestamptz
  AND rg.residual_l2 <= 45.0
ORDER BY rg.residual_l2 ASC
LIMIT 25;
SQL
}

run_checkpoint_summary() {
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
}

# === Phase 0: Idempotent DB check + stamp val_*_median_log10_mr3 on existing Yukawa checkpoints ===
run_step "Init DB (idempotent)" .venv/bin/intertwiner init-db --dsn "${DSN}"
for mode in M1_10_126 M3_10_126_120_scpv; do
  run_step "Stamp mr3 metadata ${mode} t1" .venv/bin/intertwiner train yukawa \
    --dsn "${DSN}" --blob-dir ./blackboard_blobs --ckpt-dir ./blackboard_checkpoints \
    --device cuda --mode "${mode}" --steps 120 --feedback-limit 2000 --resume
  run_step "Stamp mr3 metadata ${mode} t2" .venv/bin/intertwiner train yukawa \
    --dsn "${DSN}" --blob-dir ./blackboard_blobs --ckpt-dir ./blackboard_checkpoints \
    --device cuda --mode "${mode}" --type-ii --steps 120 --feedback-limit 2000 --resume
done

# === Block 1: PS_422 + Sigma(15,2,2) at eta=0.50 (M_R3_cap=1.27e13, lgTauP~34.97) ===
run_search_block "b1_ps422_eta050_s8101" "PS_422"  "0.50" 8101 112 96  800 "desi_dr2_lcdm"
wait_for_queue_drain 180
retrain_priors "after_b1" 300 "cycle"

# === Block 2: LR_3221 at eta=0.50 (M_R3_cap=3.33e12, lgTauP~34.97) ===
run_search_block "b2_lr3221_eta050_s8202" "LR_3221" "0.50" 8202 112 96  800 "desi_dr2_lcdm"
wait_for_queue_drain 180
retrain_priors "after_b2" 300 "cycle"

# === Block 3: PS_422 near-minimal threshold probe at eta=0.35 (wide B=128) ===
run_search_block "b3_ps422_eta035_s8303" "PS_422"  "0.35" 8303 104 128 900 "desi_dr2_lcdm"
wait_for_queue_drain 180
retrain_priors "after_b3" 300 "cycle"

# === Block 4: PS_422 at eta=0.50 wide-batch multi-sector deepening ===
run_search_block "b4_ps422_eta050_s8404" "PS_422"  "0.50" 8404 104 128 900 "desi_dr2_lcdm"
wait_for_queue_drain 180
retrain_priors "after_b4" 300 "cycle"

# === Block 5: LR_3221 at eta=0.65 + DESI lensing (0.072 eV) boundary-sector harvest ===
run_search_block "b5_lr3221_eta065_lens_s8505" "LR_3221" "0.65" 8505 88 128 800 "desi_dr2_lensing"
wait_for_queue_drain 300

# === Final Deep Consolidation & Evening Sign-Off ===
retrain_priors "final_consolidate" 600 "all"

run_step "Dashboard strict + verify-blobs" bash -c \
  ".venv/bin/intertwiner dashboard --dsn \"${DSN}\" --blob-dir ./blackboard_blobs --verify-blobs \
    2>&1 | tee \"${OUT_DIR}/dashboard_final_strict.txt\""

run_step "Dashboard full (--include-refuted)" bash -c \
  ".venv/bin/intertwiner dashboard --dsn \"${DSN}\" --blob-dir ./blackboard_blobs --include-refuted --top 15 \
    2>&1 | tee \"${OUT_DIR}/dashboard_final_full.txt\""

run_step "SQL summary of TODAY post-threshold runs" run_today_sql_summary

run_step "Export & 4-Gate Verify Lean 4" bash -c \
  ".venv/bin/intertwiner export-lean --dsn \"${DSN}\" --out-dir ./lean4_exported_proofs --limit 2500 --timeout 300 --verify \
    2>&1 | tee \"${OUT_DIR}/export_lean_verify.txt\""

run_step "Checkpoint Summary" run_checkpoint_summary

echo "=== Workday 8h run complete: ${OUT_DIR} ===" | tee -a "${OUT_DIR}/driver.log"
