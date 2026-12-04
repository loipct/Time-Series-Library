export CUDA_VISIBLE_DEVICES=0

model_name=DeTimeXer
option=$1

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --d_model 256 \
  --d_ff 512 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --batch_size 32 \
  --learning_rate 0.001 \
  --dropout 0.1 \
  --trend_time_idx 0 1 2 \
  --itr 1 \
  --patch_len 96\
  --stride 96\
  --n_heads 8 \
  --revin_mode "preRevIN"\

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --d_model 256 \
  --d_ff 512 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --itr 1 \
  --n_heads 32 \
  --batch_size 32 \
  --learning_rate 0.0005 \
  --trend_time_idx 0 1 2\
  --patch_len 96\
  --stride 96\
  --dropout 0.05 \
  --revin_mode "preRevIN"\


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --d_model 256 \
  --d_ff 512 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --itr 1 \
  --n_heads 16 \
  --batch_size 32 \
  --learning_rate 0.0005 \
  --dropout 0.1 \
  --patch_len 96\
  --stride 96\
  --trend_time_idx 0 1 2\
  --revin_mode "preRevIN"\


python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 1 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --itr 1 \
  --d_model 256 \
  --d_ff 512 \
  --n_heads 8 \
  --batch_size 32 \
  --trend_time_idx 0 1 2\
  --learning_rate 0.0005 \
  --patch_len 96\
  --stride 96\
  --dropout 0.1 \
  --revin_mode "preRevIN"\