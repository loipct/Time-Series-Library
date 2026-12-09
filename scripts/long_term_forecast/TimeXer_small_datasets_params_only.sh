#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

run_one() {
  local data="$1"
  local model_id="$2"
  local root_path="$3"
  local data_path="$4"
  local enc_in="$5"
  local d_model="$6"
  local d_ff="$7"
  local e_layers="$8"
  local batch_size="$9"

  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --count_params_only \
    --no_use_gpu \
    --root_path "$root_path" \
    --data_path "$data_path" \
    --model_id "$model_id" \
    --model TimeXer \
    --data "$data" \
    --features M \
    --seq_len 96 \
    --label_len 48 \
    --pred_len 720 \
    --e_layers "$e_layers" \
    --factor 3 \
    --enc_in "$enc_in" \
    --dec_in "$enc_in" \
    --c_out "$enc_in" \
    --d_model "$d_model" \
    --d_ff "$d_ff" \
    --batch_size "$batch_size" \
    --des Exp \
    --itr 1
}

run_one ETTh1 ETTh1_96_720 ./dataset/ETT-small/ ETTh1.csv 7 256 1024 1 16
run_one ETTh2 ETTh2_96_720 ./dataset/ETT-small/ ETTh2.csv 7 256 1024 2 16
run_one ETTm1 ETTm1_96_720 ./dataset/ETT-small/ ETTm1.csv 7 256 512 1 4
run_one ETTm2 ETTm2_96_720 ./dataset/ETT-small/ ETTm2.csv 7 512 2048 1 32
run_one custom weather_96_720 ./dataset/weather/ weather.csv 21 128 2048 1 4
