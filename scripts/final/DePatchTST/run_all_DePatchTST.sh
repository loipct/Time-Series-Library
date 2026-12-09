#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
REVIN_MODE_POLICY="${REVIN_MODE_POLICY:-all}"
REVIN_MODES="${REVIN_MODES:-preRevIN onlyRevINTrend}"
CONFIGS="${CONFIGS:-Full Full-cal Full-cross Full-cross-global}"

case "$REVIN_MODE_POLICY" in
  all)
    read -r -a revin_modes <<< "$REVIN_MODES"
    ;;
  full_both_others_original)
    revin_modes=(preRevIN onlyRevINTrend)
    ;;
  *)
    echo "Error: unsupported REVIN_MODE_POLICY '$REVIN_MODE_POLICY'." >&2
    exit 2
    ;;
esac

if ((${#revin_modes[@]} == 0)); then
  echo "Error: REVIN_MODES must contain preRevIN and/or onlyRevINTrend." >&2
  exit 2
fi
for revin_mode in "${revin_modes[@]}"; do
  if [[ "$revin_mode" != "preRevIN" && "$revin_mode" != "onlyRevINTrend" ]]; then
    echo "Error: unsupported revin_mode '$revin_mode'." >&2
    exit 2
  fi
done

model_name=DePatchTST
datasets=(
  ETTh1
  ETTh2
  ETTm1
  ETTm2
  # Traffic
  Weather
)
read -r -a configs <<< "$CONFIGS"
if ((${#configs[@]} == 0)); then
  echo "Error: CONFIGS must contain at least one experiment config." >&2
  exit 2
fi
for config in "${configs[@]}"; do
  case "$config" in
    Full|Full-cal|Full-cross|Full-cross-global|Full-cross+cal|Full-cross-global+cal) ;;
    *)
      echo "Error: unsupported config '$config'." >&2
      exit 2
      ;;
  esac
done
pred_lens=(96 192 336 720)

LOG_ROOT="${LOG_ROOT:-$REPO_ROOT/logs/DePatchTST}"
FINAL_LOG="$LOG_ROOT/run_all_DePatchTST.final"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$LOG_ROOT"

log_progress() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$FINAL_LOG"
}

total_runs=$((${#datasets[@]} * ${#configs[@]} * ${#pred_lens[@]} * ${#revin_modes[@]}))
if [[ "$REVIN_MODE_POLICY" == "full_both_others_original" ]]; then
  runs_per_dataset=0
  for config in "${configs[@]}"; do
    if [[ "$config" == "Full" ]]; then
      runs_per_dataset=$((runs_per_dataset + 2))
    else
      runs_per_dataset=$((runs_per_dataset + 1))
    fi
  done
  total_runs=$((${#datasets[@]} * ${#pred_lens[@]} * runs_per_dataset))
fi
run_index=0
failed_runs=0
log_progress "RUN_START id=$RUN_ID total=$total_runs"

for config in "${configs[@]}"; do
  case "$config" in
    Full)
      USE_GLOBAL_TOKEN=true; USE_CROSS_ATTN=true; USE_TREND_TIME=true; MASTER_TIME=true
      ;;
    Full-cal)
      USE_GLOBAL_TOKEN=true; USE_CROSS_ATTN=true; USE_TREND_TIME=false; MASTER_TIME=false
      ;;
    Full-cross)
      USE_GLOBAL_TOKEN=true; USE_CROSS_ATTN=false; USE_TREND_TIME=false; MASTER_TIME=false
      ;;
    Full-cross-global)
      USE_GLOBAL_TOKEN=false; USE_CROSS_ATTN=false; USE_TREND_TIME=false; MASTER_TIME=false
      ;;
    Full-cross+cal)
      USE_GLOBAL_TOKEN=true; USE_CROSS_ATTN=false; USE_TREND_TIME=True; MASTER_TIME=True
      ;;
    Full-cross-global+cal)
      USE_GLOBAL_TOKEN=false; USE_CROSS_ATTN=false; USE_TREND_TIME=True; MASTER_TIME=True
      ;;
  esac

  for dataset in "${datasets[@]}"; do
    if [[ "$REVIN_MODE_POLICY" == "full_both_others_original" ]]; then
      if [[ "$config" == "Full" ]]; then
        active_revin_modes=(preRevIN onlyRevINTrend)
      else
        case "$dataset" in
          ETTh1|ETTh2|ETTm1)
            active_revin_modes=(onlyRevINTrend)
            ;;
          ETTm2|Traffic|Weather)
            active_revin_modes=(preRevIN)
            ;;
        esac
      fi
    else
      active_revin_modes=("${revin_modes[@]}")
    fi

  case "$dataset" in
    ETTh1|ETTh2|ETTm1|ETTm2)
      root_path=./dataset/ETT-small/
      data_path="${dataset}.csv"
      data="$dataset"
      channels=7
      features=M
      ;;
    Traffic)
      root_path=./dataset/traffic/
      data_path=traffic.csv
      data=custom
      channels=862
      features=M
      ;;
    Weather)
      root_path=./dataset/weather/
      data_path=weather.csv
      data=custom
      channels=21
      features=M
      ;;
  esac

  for pred_len in "${pred_lens[@]}"; do
    e_layers=1
    d_layers=1
    factor=3

    case "$dataset:$pred_len" in
      ETTh1:96)
        d_model=256; d_ff=512; n_heads=16; batch_size=32; dropout=0.1; learning_rate=0.0005
        patch_len=24; trend_time_idx=(1 2)
        ;;
      ETTh1:192)
        d_model=128; d_ff=512; n_heads=8; batch_size=32; dropout=0.1; learning_rate=0.0005
        patch_len=24; trend_time_idx=(2)
        ;;
      ETTh1:336)
        d_model=512; d_ff=1024; n_heads=8; batch_size=32; dropout=0.1; learning_rate=0.0001
        patch_len=24; trend_time_idx=(1 2)
        ;;
      ETTh1:720)
        d_model=512; d_ff=1024; n_heads=16; batch_size=32; dropout=0.1; learning_rate=0.0001
        patch_len=24; trend_time_idx=(1 2)
        ;;
      ETTh2:96)
        d_model=256; d_ff=1024; n_heads=8; batch_size=32; dropout=0.1; learning_rate=0.0005
        patch_len=16; trend_time_idx=(0 1 2)
        ;;
      ETTh2:192)
        d_model=256; d_ff=1024; n_heads=32; batch_size=32; dropout=0.1; learning_rate=0.0005
        patch_len=16; trend_time_idx=(2)
        ;;
      ETTh2:336)
        d_model=256; d_ff=512; n_heads=16; batch_size=32; dropout=0.001; learning_rate=0.0001
        patch_len=16; trend_time_idx=(2)
        ;;
      ETTh2:720)
        d_model=512; d_ff=2048; n_heads=16; batch_size=32; dropout=0.05; learning_rate=0.0001
        patch_len=16; trend_time_idx=(2)
        ;;
      ETTm1:96)
        d_model=256; d_ff=512; n_heads=16; batch_size=32; dropout=0.2; learning_rate=0.001
        patch_len=96; trend_time_idx=(2)
        ;;
      ETTm1:192)
        d_model=512; d_ff=1024; n_heads=8; batch_size=64; dropout=0.3; learning_rate=0.001
        patch_len=96; trend_time_idx=(2)
        ;;
      ETTm1:336)
        d_model=512; d_ff=1024; n_heads=16; batch_size=128; dropout=0.2; learning_rate=0.001
        patch_len=96; trend_time_idx=(2)
        ;;
      ETTm1:720)
        d_model=512; d_ff=1024; n_heads=16; batch_size=128; dropout=0.2; learning_rate=0.001
        patch_len=96; trend_time_idx=(2)
        ;;
      ETTm2:96)
        d_model=256; d_ff=1024; n_heads=8; batch_size=32; dropout=0.2; learning_rate=0.001
        patch_len=24; trend_time_idx=(0 1 2)
        ;;
      ETTm2:192)
        d_model=256; d_ff=512; n_heads=16; batch_size=32; dropout=0.3; learning_rate=0.001
        patch_len=24; trend_time_idx=(0 1 2)
        ;;
      ETTm2:336)
        d_model=256; d_ff=2048; n_heads=32; batch_size=128; dropout=0.2; learning_rate=0.001
        patch_len=24; trend_time_idx=(0 1 2)
        ;;
      ETTm2:720)
        d_model=256; d_ff=1024; n_heads=8; batch_size=32; dropout=0.2; learning_rate=0.001
        patch_len=24; trend_time_idx=(0 1 2)
        ;;
      Traffic:96)
        d_model=512; d_ff=512; n_heads=8; batch_size=32; dropout=0.1; learning_rate=0.0005
        e_layers=3; patch_len=24; trend_time_idx=(1 2)
        ;;
      Traffic:192)
        d_model=512; d_ff=512; n_heads=8; batch_size=16; dropout=0.1; learning_rate=0.0005
        e_layers=3; patch_len=24; trend_time_idx=(1 2)
        ;;
      Traffic:336|Traffic:720)
        d_model=512; d_ff=512; n_heads=8; batch_size=16; dropout=0.1; learning_rate=0.001
        e_layers=2; patch_len=24; trend_time_idx=(1 2)
        ;;
      Weather:96)
        d_model=256; d_ff=512; n_heads=8; batch_size=32; dropout=0.1; learning_rate=0.001
        patch_len=96; trend_time_idx=(0 1 2)
        ;;
      Weather:192)
        d_model=256; d_ff=512; n_heads=32; batch_size=32; dropout=0.05; learning_rate=0.0005
        patch_len=96; trend_time_idx=(0 1 2)
        ;;
      Weather:336)
        d_model=256; d_ff=512; n_heads=16; batch_size=32; dropout=0.1; learning_rate=0.0005
        patch_len=96; trend_time_idx=(0 1 2)
        ;;
      Weather:720)
        d_model=256; d_ff=512; n_heads=8; batch_size=32; dropout=0.1; learning_rate=0.0005
        patch_len=96; trend_time_idx=(0 1 2)
        ;;
    esac

    for revin_mode in "${active_revin_modes[@]}"; do
      run_index=$((run_index + 1))
      dataset_log_dir="$LOG_ROOT/$dataset"
      mkdir -p "$dataset_log_dir"
      experiment_log="$dataset_log_dir/${dataset}_${config}_${revin_mode}.log"
      log_progress "START $run_index/$total_runs dataset=$dataset config=$config pred_len=$pred_len revin_mode=$revin_mode log=$experiment_log"
      printf '\n===== RUN id=%s config=%s dataset=%s pred_len=%s revin_mode=%s =====\n' \
        "$RUN_ID" "$config" "$dataset" "$pred_len" "$revin_mode" >> "$experiment_log"

      if python -u run.py \
        --task_name long_term_forecast \
        --is_training 1 \
        --root_path "$root_path" \
        --data_path "$data_path" \
        --model_id "${dataset}_96_${pred_len}" \
        --model "$model_name" \
        --data "$data" \
        --features "$features" \
        --seq_len 96 \
        --label_len 48 \
        --pred_len "$pred_len" \
        --d_model "$d_model" \
        --d_ff "$d_ff" \
        --e_layers "$e_layers" \
        --d_layers "$d_layers" \
        --factor "$factor" \
        --enc_in "$channels" \
        --dec_in "$channels" \
        --c_out "$channels" \
        --des "all_${config}_${revin_mode}" \
        --n_heads "$n_heads" \
        --batch_size "$batch_size" \
        --dropout "$dropout" \
        --learning_rate "$learning_rate" \
        --trend_time_idx "${trend_time_idx[@]}" \
        --patch_len "$patch_len" \
        --stride "$patch_len" \
        --revin_mode "$revin_mode" \
        --use_global_token "$USE_GLOBAL_TOKEN" \
        --use_cross_attn "$USE_CROSS_ATTN" \
        --use_trend_time "$USE_TREND_TIME" \
        --master_time "$MASTER_TIME" \
        --itr 1 >> "$experiment_log" 2>&1; then
        log_progress "DONE $run_index/$total_runs dataset=$dataset config=$config pred_len=$pred_len revin_mode=$revin_mode log=$experiment_log"
      else
        status=$?
        printf '===== FAILED exit=%s =====\n' "$status" >> "$experiment_log"
        log_progress "FAILED $run_index/$total_runs dataset=$dataset config=$config pred_len=$pred_len revin_mode=$revin_mode exit=$status log=$experiment_log"
        failed_runs=$((failed_runs + 1))
      fi
    done
  done
  done
done

log_progress "RUN_COMPLETE id=$RUN_ID completed=$run_index/$total_runs failed=$failed_runs"
if ((failed_runs > 0)); then
  exit 1
fi
