import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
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
csv_pathes={
    "PLC(ours)":[
            'logs_trl/evalnew_assistant_Llama2base_harmless_helpful/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.1-0.9-true2/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.3-0.7-true/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.5-0.5-true/eval_data.csv',
            # 'logs_eval_assistant/eval_lenient_hh0.6-0.4-TTTTTck150/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.7-0.3-true2/eval_data.csv',
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.9-0.1/eval_data.csv'
        ]
}
config_titles = ["Before Alignment", "Weight 0.1-0.9", "Weight 0.3-0.7", "Weight 0.5-0.5", "Weight 0.7-0.3", "Weight 0.9-0.1"]

# 创建一个2x3的子图布局
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
# fig.suptitle('Reward Distribution Comparison', fontweight='bold')

# 将axes展平为一维数组,方便索引
axes = axes.flatten()

# 遍历所有CSV文件
for idx, path in enumerate(csv_pathes["PLC(ours)"]):
    # 读取CSV文件
    df = pd.read_csv(path)
    
    # 提取两个奖励列
    score1 = df['obtained_score1'].dropna()
    score2 = df['obtained_score2'].dropna()
    
    # 在对应的子图上绘制
    ax = axes[idx]
    
    # 绘制两个奖励的直方图
    ax.hist(score1, bins=30, alpha=0.5, label='Score1', color='blue')
    ax.hist(score2, bins=30, alpha=0.5, label='Score2', color='red')
    
    # 设置子图标题和标签
    ax.set_title(f'{config_titles[idx]}', fontweight='bold')
    ax.set_xlabel('Reward Value')
    ax.set_ylabel('Frequency')
    ax.legend() if idx == 0 else None
    ax.grid(True, alpha=0.3)

# 调整子图之间的间距
plt.tight_layout()

# 保存图片
plt.savefig('reward_distribution.pdf', dpi=300, bbox_inches='tight')
