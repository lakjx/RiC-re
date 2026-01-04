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
# --- 1. 数据准备 (根据你图片中的数值) ---
penalty_levels = ['0.5', '1.0', '1.5', '2.0']

# LinearS 的数据
linear_s_means = [0.247, 0.205, 0.208, 0.138]
# PLC (Ours) 的数据
plc_means = [0.285, 0.213, 0.237, 0.151]


# 设置画布大小
fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

# 定义柱状图的位置和宽度
x = np.arange(len(penalty_levels))  # 标签位置
width = 0.3  # 柱子宽度

color_linear = '#4E79A7'  # Tableau Blue 风格
color_plc = '#BF2424'     # Tableau Orange 风格

rects1 = ax.bar(x - width/2, plc_means, width, label='PLC', color=color_linear, alpha=0.9, zorder=3)
rects2 = ax.bar(x + width/2, linear_s_means, width, label='LS', color=color_plc, alpha=0.9, zorder=3)

# 设置轴标签
ax.set_ylabel('Average Reward', fontweight='bold', labelpad=10)
ax.set_xlabel('Noise Level', fontweight='bold', labelpad=10) # 假设Penalty Level可以用sigma表示，看着更数学

# 设置X轴刻度
ax.set_xticks(x)
ax.set_xticklabels(penalty_levels)

ax.set_ylim(0.1, 0.32)

# 添加图例 (无边框，位置自适应)
ax.legend(frameon=False, loc='upper right')

# 添加网格线 (仅Y轴，虚线，灰色，置于底层)
ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=0.25, zorder=0)

# 去除顶部和右侧的边框 (Spines)，更符合现代学术审美
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()

plt.savefig('noise.pdf', format='pdf', bbox_inches='tight')
# plt.show()