export CUDA_VISIBLE_DEVICES=0

model_name=DePatchTST

# [2] 

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_96 \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --d_model 256 \
  --d_ff 512 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --n_heads 16 \
  --batch_size 32 \
  --dropout 0.2 \
  --learning_rate 0.001 \
  --trend_time_idx 2\
  --patch_len 96\
  --stride 96\
  --revin_mode "onlyRevINTrend"\
  --itr 1



# [2] 

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_192 \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --d_model 512 \
  --d_ff 1024 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --n_heads 8 \
  --batch_size 64 \
  --dropout 0.3 \
  --learning_rate 0.001 \
  --trend_time_idx 2\
  --patch_len 96\
  --stride 96\
  --revin_mode "onlyRevINTrend"\
  --itr 1


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_336 \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --d_model 512 \
  --d_ff 1024 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --n_heads 16 \
  --dropout 0.2 \
  --batch_size 128 \
  --learning_rate 0.001 \
  --trend_time_idx 2\
  --patch_len 96\
  --stride 96\
  --revin_mode "onlyRevINTrend"\
  --itr 1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_720 \
  --model $model_name \
  --data ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --d_model 512 \
  --d_ff 1024 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --n_heads 16 \
  --batch_size 128 \
  --learning_rate 0.001 \
  --dropout 0.2 \
  --trend_time_idx 2\
  --patch_len 96\
  --stride 96\
  --revin_mode "onlyRevINTrend"\
  --itr 1