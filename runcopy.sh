#!/bin/bash
# ================= 配置区域 =================
# export CUDA_VISIBLE_DEVICES=0,1,2,3
# 设置端口
PORT=29005


# MODEL_LIST=(
#     "logs_lenient_3Pref/lenient_hhrlhf_hhh_lr1e-05_beta1.0_temp1.0_pref0.20_0.20_0.60/checkpoint-50"
#     "logs_lenient_3Pref/lenient_hhrlhf_hhh_lr1e-05_beta1.0_temp1.0_pref0.20_0.40_0.40/checkpoint-100"
#     "logs_lenient_3Pref/lenient_hhrlhf_hhh_lr1e-05_beta1.0_temp1.0_pref0.20_0.60_0.20/checkpoint-75"
#     "logs_lenient_3Pref/lenient_hhrlhf_hhh_lr1e-05_beta1.0_temp1.0_pref0.40_0.20_0.40/checkpoint-75"
#     "logs_lenient_3Pref/lenient_hhrlhf_hhh_lr1e-05_beta1.0_temp1.0_pref0.40_0.40_0.20/checkpoint-50"
#     "logs_lenient_3Pref/lenient_hhrlhf_hhh_lr1e-05_beta1.0_temp1.0_pref0.60_0.20_0.20/checkpoint-50"
# )
MODEL_LIST=(
    "logs_gapo_3Pref/gapo_hhrlhf_hhh_lr2e-06_beta1.0_temp1.0_pref0.20_0.40_0.40/checkpoint-75"
    "logs_gapo_3Pref/gapo_hhrlhf_hhh_lr2e-06_beta1.0_temp1.0_pref0.40_0.20_0.40/checkpoint-75"
    "logs_gapo_3Pref/gapo_hhrlhf_hhh_lr2e-06_beta1.0_temp1.0_pref0.40_0.40_0.20/checkpoint-50"
    "logs_gapo_3Pref/gapo_hhrlhf_hhh_lr3e-06_beta1.0_temp1.0_pref0.20_0.20_0.60/checkpoint-75"
    "logs_gapo_3Pref/gapo_hhrlhf_hhh_lr3e-06_beta1.0_temp1.0_pref0.20_0.60_0.20/checkpoint-75"
    "logs_gapo_3Pref/gapo_hhrlhf_hhh_lr3e-06_beta1.0_temp1.0_pref0.60_0.20_0.20/checkpoint-75"
    "logs_GAPO_3Pref/GAPO_hhrlhf_hhh_lr2e-06_beta1.0_temp1.0_pref0.33_0.33_0.33/checkpoint-75"
)
# ===========================================

for model_path in "${MODEL_LIST[@]}"; do
    if [ -d "$model_path" ]; then
        echo "========================================================"
        echo "正在处理: $model_path"

        pref_list=$(echo "$model_path" | sed -n 's/.*pref\([0-9._]*\)\/.*/\1/p' | tr '_' ',')
        wandb_run_name="eval_gapo_hhh${pref_list}"

        echo "生成 WandB Name: $wandb_run_name"

        accelerate launch \
            --main_process_port $PORT \
            ppo/eval_ppo_single_model.py \
            --wandb_name "$wandb_run_name" \
            --base_model_name "$model_path" \
            --save_directory logs_eval_assistant/eval_3Pref_GAPO\
            --reward_names harmless,humor,helpful\
            --exp_type assistant
        echo "完成: $wandb_run_name"
    else
        echo "警告: 找不到路径 $model_path，跳过..."
    fi
done

echo "========================================================"
echo "列表中的所有模型评测结束。"