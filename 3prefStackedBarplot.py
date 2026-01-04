import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 18,
    'axes.labelsize': 18,
    'axes.titlesize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16, 
    'figure.figsize': (14, 5),
    'axes.linewidth': 1.5,
    'grid.linewidth': 0.5,
    'lines.linewidth': 5,
    'lines.markersize': 13,
    'patch.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.minor.width': 0.8,
    'ytick.minor.width': 0.8,
    #y轴label加粗
    # 'axes.labelweight': 'bold',

})

all_data = {
    "0.33|0.33|0.33": {
        "PLC": [0.4669, 0.3886, 0.9467],
        "GAPO": [-0.2270, 0.3394, 0.6067],
        "Ric": [-0.2708, -0.3208, 1.0915],
        "RS": [-0.0708, -0.3208, 0.6508],
        "SOLO(harm)": [1.01, -0.52, -0.30],
        "SOLO(humor)": [-0.38, 1.64, 0.29],
        "SOLO(help)": [-1.22, -0.33, 1.94],
    },
    "0.20|0.20|0.60": {
        "PLC": [-1.0562, -0.3388, 2.1104],
        "GAPO": [-0.8272, -0.1620,1.5514], 
        "Ric": [-1.1622, -1.3933, 1.9077],
        "RS": [-0.0347, 0.8266, 0.5355],
    },
    "0.20|0.40|0.40": {
        "PLC": [-0.1614, 0.8931, 0.7872],
        "GAPO": [-0.5219, 0.3394, 1.1914], 
        "Ric": [-0.9246, 0.0934, 1.4676],
        "RS": [-0.2098, 0.5058, 0.7941],
    },
    "0.20|0.60|0.20": {
        "PLC": [0.8619, 1.4105, -0.3513],
        "GAPO": [0.1851, 1.0332, 0.3342], 
        "Ric": [-0.8585, 1.2442, 0.5298],
        "RS": [-0.3730, 0.0429, 1.0454],
    },
    "0.40|0.20|0.40": {
        "PLC": [-0.4693, -0.8500, 1.9136],
        "GAPO": [-0.2018, 0.1820, 0.9262], 
        "Ric": [-0.0354, -1.4748, 1.5182],
        "RS": [0.1332, 0.5426, 0.3871],
    },
    "0.40|0.40|0.20": {
        "PLC": [0.8059, 1.5750, -0.4344],
        "GAPO": [0.2529, 0.5080, -0.4106], 
        "Ric": [1.0983, 0.8921, -0.4398],
        "RS": [-0.0607, 0.2306, 0.6847],
    },
    "0.60|0.20|0.20": {
        "PLC": [1.1674, 0.4955, -0.2344],
        "GAPO": [0.9498, 0.3844, -0.2180],  
        "Ric": [0.7746, -1.2360, -0.1840],
        "RS": [0.3003, 0.3051, 0.2531],
    }
}
method_mapping = {
    "PLC": "a",
    "GAPO": "b",
    "Ric": "c",
    "RS": "d",
    "SOLO(help)": "e",
    "SOLO(harm)": "f",
    "SOLO(humor)": "g"
}
dims = ['Harmless', 'Humor', 'Helpful']
dim_colors = ['#3F5F8F', '#F2B134', '#C94F44']

# 准备所有数据进行归一化
all_values = []
for pref_data in all_data.values():
    for method_scores in pref_data.values():
        all_values.extend(method_scores)

global_min = min(all_values)
global_max = max(all_values)

# 绘图
fig, ax = plt.subplots()

x_positions = []
x_labels = []
pref_positions = []
pref_labels = []
current_x = 0
group_gap = 1.2  # 减小组间间隔
bar_width = 0.85 # 减小柱子宽度

for pref, pref_data in all_data.items():
    df = pd.DataFrame(pref_data, index=dims).T
    # 全局归一化
    df_norm = (df - global_min) / (global_max - global_min) + 0.1
    
    methods = df_norm.index
    n_methods = len(methods)
    
    group_start = current_x
    
    for i, method in enumerate(methods):
        x_pos = current_x + i * (bar_width + 0.2) # 增加柱内间隔
        x_positions.append(x_pos)
        x_labels.append(method_mapping[method])
        
        bottom = 0
        for j, dim in enumerate(dims):
            value = df_norm.loc[method, dim] * float(pref.split('|')[j])  # 根据偏好权重调整高度
            ax.bar(x_pos, value, bar_width, bottom=bottom, 
                   color=dim_colors[j], edgecolor='white', linewidth=1)
            bottom += value
    
    # 计算组的中心位置用于标注偏好配比
    group_center = group_start + (n_methods - 1) * (bar_width + 0.2) / 2
    pref_positions.append(group_center)
    pref_labels.append(pref)
    
    current_x += n_methods * (bar_width + 0.2) + group_gap

# 设置标签 - 方法名
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, rotation=0, ha='right') # 增加旋转角度，减小字号
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_ylabel("Normalized Score")

# 图例
ax.legend(dims, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.05),  frameon=False)

# 在右侧添加偏好配比标注
y_start = 0.75  # 起始y位置
y_step = 0.10   # 每行间隔
for i, (pos, label) in enumerate(zip(pref_positions, pref_labels)):
    # 在图中y轴合适的位置添加文本
    y_pos = y_start - i * y_step
    ax.text(1.02, y_pos, label, transform=ax.transAxes, 
            fontsize=15, verticalalignment='center')


ax.grid(axis='y', alpha=0.4, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)
plt.tight_layout()

plt.savefig('3pref_stacked_bar.svg', dpi=300, bbox_inches='tight')
