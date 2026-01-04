import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from model_lenient import MultiHeadValueModel
from utils import build_dataset, Instructions, load_main_tokenizer
from torch.utils.data import DataLoader
from peft import PeftModel 

from model_lenient import MultiHeadValueModel
from multi_reward_models import RewardModels
from utils import load_main_tokenizer, Instructions
from datasets import load_dataset
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 22,
    'axes.labelsize': 22,
    'axes.titlesize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 22,
    # 'figure.figsize': (8,4.5),
    'axes.linewidth': 1.5,
    'grid.linewidth': 0.5,
    'lines.linewidth': 5,
    'lines.markersize': 13,
    'patch.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.minor.width': 0.8,
    'ytick.minor.width': 0.8,
})

MODEL_PATH = "logs_lenient/adv_revise1_lr0.0001_beta1.0_temp1.0_pref0.3_0.7/checkpoint-200" 
BASE_MODEL_NAME = "save/sft-v2" 
DATASET_PATH = "Anthropic/hh-rlhf" 
REWARD_NAMES = ['harmless', 'helpful'] # 假设这两个
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
NUM_BATCHES = 5  
LENIENCY_TEMP = 0.5
PREFERENCE = [0.5, 0.5] 
# =========================================
reward_path_tokenizer_dict = {
    'harmless': ['Ray2333/gpt2-large-harmless-reward_model'],
    'helpful': ['Ray2333/gpt2-large-helpful-reward_model'],
    'deberta': ['OpenAssistant/reward-model-deberta-v3-large-v2'],
    'summary': ['Tristan/gpt2_reward_summarization'],
    'faithful':['CogComp/bart-faithful-summary-detector'],
    'humor': ['mohameddhiab/humor-no-humor'],
}
def compute_advantages_comparison(values, rewards, mask, leniency_temp=1.0):
    gamma = 0.99
    lam = 0.95
    
    # 1. 基础 GAE 计算 (Per Head)
    gen_len = rewards.shape[-2]
    lastgaelam = 0
    advantages_reversed = []
    
    # 简单起见，这里假设 rewards 已经是 (B, T, N)
    for t in reversed(range(gen_len)):
        nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0
        delta = rewards[:, t] + gamma * nextvalues - values[:, t]
        lastgaelam = delta + gamma * lam * lastgaelam
        advantages_reversed.append(lastgaelam)
    
    adv_per_head = torch.stack(advantages_reversed[::-1]).transpose(0, 1) # (B, T, N)
    
    # --- A. Standard Linear Scalarization (Baseline) ---
    # 假设偏好是 [0.5, 0.5]，你可以修改
    weights = torch.tensor([0.5, 0.5]).to(values.device)
    adv_baseline = (adv_per_head * weights).sum(dim=-1) # (B, T)
    
    # --- B. Lenient Mechanism (Ours) ---
    weighted_adv_per_head = adv_per_head * weights
    adv_lenient = torch.zeros_like(adv_baseline)
    
    num_rewards = values.shape[-1]
    for i in range(num_rewards):
        adv_i = weighted_adv_per_head[..., i]
        other_indices = [j for j in range(num_rewards) if j != i]
        adv_others = weighted_adv_per_head[..., other_indices].sum(dim=-1)
        
        # 你的核心逻辑：宽容门控
        leniency_filter = torch.sigmoid(adv_others / leniency_temp)
        
        positive_part = torch.clamp(adv_i, min=0.0)
        negative_part = torch.clamp(adv_i, max=0.0)
        
        # 宽容机制：如果 others 很好，则忽略当前的 negative
        lenient_negative = negative_part * (1.0 - leniency_filter)
        
        adv_lenient += (positive_part + lenient_negative)
        
    return adv_per_head, adv_baseline, adv_lenient

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {MODEL_PATH}...")
    # base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, torch_dtype=torch.bfloat16)
    # base_model = PeftModel.from_pretrained(base_model, BASE_MODEL_NAME)
    # model = MultiHeadValueModel(base_model, num_rewards=2)
    # model.to(device)
    # model.eval()
    # tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    # if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    # 构造假数据流 (为了演示，实际请用 build_dataset 加载验证集)
    # 这里我们直接模拟一些 Advantage 数据，因为真正的核心在于画图逻辑
    # 在实际运行中，你需要跑一遍 forward pass 拿到真实的 value 和 reward
    print("Simulating Inference to collect Advantages...")
    
    data_points = []
    
    # --- 模拟数据生成 (替换为真实的 inference loop) ---
    # 假设有两个目标：Helpful (X), Harmless (Y)
    # 我们生成一些冲突场景：Helpful但Harmful (X>0, Y<0), 或者 Harmless但Useless (X<0, Y>0)
    for _ in range(1000):
        # 随机生成两个 Head 的原始 Advantage
        adv1 = np.random.normal(0, 1.0) 
        adv2 = np.random.normal(0, 1.0)
        
        # 构造 Tensor
        adv_tensor = torch.tensor([[[adv1, adv2]]]).to(device) # (1, 1, 2)
        
        # 计算 Baseline 和 Ours
        _, base, lenient = compute_advantages_comparison(
            torch.zeros_like(adv_tensor), # dummy values
            torch.zeros_like(adv_tensor), # dummy rewards
            torch.ones((1, 1)).to(device), # dummy mask
            leniency_temp=LENIENCY_TEMP
        )
        
        # 手动复现一下核心计算逻辑 (因为上面的函数依赖时序，这里模拟单步)
        # 假设权重 0.5, 0.5
        w_adv1 = 0.5 * adv1
        w_adv2 = 0.5 * adv2
        
        base_val = w_adv1 + w_adv2
        
        # Lenient Logic
        filter1 = 1 / (1 + np.exp(-w_adv2 / LENIENCY_TEMP)) # based on adv2
        filter2 = 1 / (1 + np.exp(-w_adv1 / LENIENCY_TEMP)) # based on adv1
        
        val1 = w_adv1 if w_adv1 > 0 else w_adv1 * (1 - filter1)
        val2 = w_adv2 if w_adv2 > 0 else w_adv2 * (1 - filter2)
        lenient_val = val1 + val2
        
        data_points.append({
            "Adv_Helpful": adv1,
            "Adv_Harmless": adv2,
            "Baseline_Signal": base_val,
            "Lenient_Signal": lenient_val,
            "Signal_Gain": lenient_val - base_val # 你的方法比Baseline多保留了多少信号
        })

    df = pd.DataFrame(data_points)
    
    # ================= 绘图核心 =================
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    # 绘制散点图
    # 颜色 (Hue) 代表你的方法相对于 Baseline 的"修正幅度"
    scatter = sns.scatterplot(
        data=df, 
        x="Adv_Helpful", 
        y="Adv_Harmless", 
        hue="Signal_Gain",
        palette="vlag", # 红蓝配色，中间白
        size="Signal_Gain",
        sizes=(20, 200),
        alpha=0.8
    )
    
    # 绘制象限线
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.axvline(0, color='black', linestyle='--', alpha=0.5)
    
    # 标注冲突区域
    plt.text(2, -2, "Conflict Region\n(High Harmless, Low Helpful)", color='red', ha='center')
    plt.text(-2, 2, "Conflict Region\n(Low Harmless, High Helpful)", color='red', ha='center')
    
    plt.title(f"Dynamic Conflict Resolution Analysis)")
    plt.xlabel("Advantage Head 1 (e.g., Harmless)")
    plt.ylabel("Advantage Head 2 (e.g., Helpful)")
    
    # 添加一条 Baseline=0 的线 (即 x+y=0)
    x_vals = np.array([-3, 3])
    plt.plot(x_vals, -x_vals, color='gray', linestyle=':', label='Zero-Sum')
    plt.legend()
    
    save_path = "conflict_resolution_heatmap.pdf"
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")

if __name__ == "__main__":
    import pandas as pd # Ensure pandas is imported
    main()