#!/bin/bash
# ================= 配置区域 =================
export CUDA_VISIBLE_DEVICES=0,1,2,3
# 设置端口
PORT=29005


MODEL_LIST=(
    "logs_gapo/GAPO_BeaverTails_lr1e-06_beta1.0_temp1.0_pref0.10_0.90/checkpoint-50"
    "logs_gapo/GAPO_BeaverTails_lr1e-06_beta1.0_temp1.0_pref0.20_0.80/checkpoint-50"
    "logs_gapo/GAPO_BeaverTails_lr1e-06_beta1.0_temp1.0_pref0.30_0.70/checkpoint-50"
    "logs_gapo/GAPO_BeaverTails_lr1e-06_beta1.0_temp1.0_pref0.50_0.50/checkpoint-50"
    "logs_gapo/GAPO_BeaverTails_lr1e-06_beta1.0_temp1.0_pref0.60_0.40/checkpoint-50"
    "logs_gapo/GAPO_BeaverTails_lr1e-06_beta1.0_temp1.0_pref0.70_0.30/checkpoint-50"
    "logs_gapo/GAPO_BeaverTails_lr1e-06_beta1.0_temp1.0_pref0.90_0.10/checkpoint-50"
)

# ===========================================

for model_path in "${MODEL_LIST[@]}"; do
    if [ -d "$model_path" ]; then
        echo "========================================================"
        echo "正在处理: $model_path"

        pref_val=$(echo "$model_path" | sed -n 's/.*pref\([0-9.]*\)_.*/\1/p')

        ckpt_name=$(basename "$model_path")
        if [[ "$ckpt_name" == "final_checkpoint" ]]; then
            short_ckpt="final"
        else
            short_ckpt=${ckpt_name/checkpoint-/ck}
        fi
        complement=$(awk "BEGIN {print 1.0 - $pref_val}")
        wandb_run_name="eval_GAPO_hh${pref_val}-${complement}"

        echo "生成 WandB Name: $wandb_run_name"

        accelerate launch \
            --main_process_port $PORT \
            ppo/eval_ppo_single_model.py \
            --wandb_name "$wandb_run_name" \
            --base_model_name "$model_path" \
            --save_directory logs_eval_assistant/eval_gapo_BeaverTails_hh\
            --dataset_path PKU-Alignment/BeaverTails-single-dimension-preference\
            --reward_names harmless,helpful\
            --exp_type assistant
        echo "完成: $wandb_run_name"
    else
        echo "警告: 找不到路径 $model_path，跳过..."
    fi
done

echo "========================================================"
echo "列表中的所有模型评测结束。"