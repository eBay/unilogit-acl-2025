#!/bin/bash

method_name="unilogit_rt_const_lr8_75e-6"
model_name="llama-2-7b"

dir_prefix="/mnt/drive/unlearning_experiments/"
mkdir -p ${dir_prefix}
mkdir -p ${dir_prefix}/logs/muse/${method_name}/${model_name}/
mkdir -p ${dir_prefix}/saves/muse/${method_name}/${model_name}/
mkdir -p ${dir_prefix}/results/muse/${method_name}/${model_name}/

WANDB_DISABLED=true python src/train_bash.py --stage unilogit --finetuning_type full --do_train --save_model \
  --model_name_or_path /mnt/drive/models/llama2-7b-muse-target/ --rt_loss kl --dataset_rt muse_rt \
  --dataset muse_forget --dataset_dir /mnt/drive/muse --eval_on muse \
  --output_dir ${dir_prefix}/saves/muse/${method_name}/${model_name}/ --overwrite_cache \
  --overwrite_output_dir --cutoff_len 2048 --preprocessing_num_workers 16 --forget_coef 1.0 \
  --per_device_train_batch_size 4 --per_device_eval_batch_size 8 --gradient_accumulation_steps 8 \
  --lr_scheduler_type constant --logging_steps 10 --warmup_steps 10 --save_steps 30000 \
  --eval_steps 30000 --evaluation_strategy steps --load_best_model_at_end --template llama3 \
  --learning_rate 8.75e-6 --num_train_epochs 10.0 --val_size 0.0000001 --plot_loss \
  --output_result_dir ${dir_prefix}/results/muse/${method_name}/${model_name}/ \
  --bf16 --eval_dataset_dir /mnt/drive/RWKU-dataset/RWKU/Target/ --seed 42 \
  --target results 2>&1 | tee ${dir_prefix}/logs/muse/${method_name}/${model_name}/log_$(date +"%Y%m%d_%H%M%S").log
