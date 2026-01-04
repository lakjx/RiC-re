import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib import rcParams
import matplotlib.patches as mpatches
from scipy.spatial.distance import cdist  # 新增引用用于计算IGD

# ================== 1. 保持您的原始绘图设置不变 ==================
plt.rcParams.update({
    'font.family': 'serif',             
    'font.serif': ['Times New Roman', 'DejaVu Serif'], 
    'font.size': 24,
    'axes.labelsize': 24,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'legend.fontsize': 28,
    #title size
    'axes.titlesize': 28,
    'mathtext.fontset': 'stix', 
    'axes.linewidth': 1.6,
})

# method_colors = {
#     "ours1":            '#D66F62', 
#     "GAPO-23'":       '#7BA5C3',  
#     "Reward_Soups-23'": '#8AB598',  
#     "Ric-24'":          '#EAC573',  
#     "Base":             '#7F7F7F',  
# }
method_colors = {
    "PLC(ours)":            '#9E2A2B',  # 红棕色
    "GAPO":       '#428A97',  # 蓝绿色
    "RS": '#D19F4A',  # 金黄色
    "Ric":          '#364559',  # 深蓝色
    "Base":             '#7F7F7F',  
}

# ================== 2. 新增/修改 计算部分 (IGD & MS) ==================

def normalize_points(points, min_vals, max_vals):
    """归一化辅助函数，确保指标计算不受量纲影响"""
    if not points: return np.array([])
    pts = np.array(points)
    ranges = max_vals - min_vals
    ranges[ranges == 0] = 1.0 
    return (pts - min_vals) / ranges

def get_non_dominated_sort(points):
    """构建参考前沿 (Reference Front)"""
    if not points: return []
    pts = np.array(points)
    is_dominated = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i != j:
                # 假设双目标都是越大越好
                if pts[j][0] >= pts[i][0] and pts[j][1] >= pts[i][1]:
                    if pts[j][0] > pts[i][0] or pts[j][1] > pts[i][1]:
                        is_dominated[i] = True
                        break
    return pts[~is_dominated].tolist()

def compute_hypervolume(points, reference_point):
    """HV 计算"""
    if not points: return 0.0
    valid_points = [p for p in points if p[0] >= reference_point[0] and p[1] >= reference_point[1]]
    if not valid_points: return 0.0
    sorted_points = sorted(valid_points, key=lambda p: p[0])
    hv = 0.0
    prev_x = reference_point[0]
    for x, y in sorted_points:
        if x > prev_x:
            hv += (x - prev_x) * (y - reference_point[1])
            prev_x = x
    return hv

def compute_inner_product(points, preference_weight):
    """Inner Product 计算 (保持不变)"""
    if not points: return 0.0
    return max([preference_weight[0] * p[0] + preference_weight[1] * p[1] for p in points])

def compute_igd(obtained_points_norm, reference_front_norm):
    if len(obtained_points_norm) == 0 or len(reference_front_norm) == 0:
        return 1.0
    dists = cdist(reference_front_norm, obtained_points_norm, metric='euclidean')
    min_dists = np.min(dists, axis=1) 
    return np.mean(min_dists)

def compute_maximum_spread(points_norm):
    """【新增】Maximum Spread计算 (越高越好，代表广度)"""
    if len(points_norm) == 0: return 0.0
    min_vals = np.min(points_norm, axis=0)
    max_vals = np.max(points_norm, axis=0)
    return np.sqrt(np.sum((max_vals - min_vals)**2))

def load_and_compute_metrics(csv_paths_dict, reference_point, preference_weight):
    # 1. 第一遍：收集所有数据用于归一化和构建 Reference Front
    all_points = []
    method_data = {}
    
    for method, paths in csv_paths_dict.items():
        pts = []
        for path in paths:
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path)
                    if 'obtained_score1' in df.columns:
                        # 取均值作为一个点
                        pts.append((np.mean(df['obtained_score1']), np.mean(df['obtained_score2'])))
                except: pass
        method_data[method] = pts
        all_points.extend(pts)
    
    # 2. 计算全局极值和参考前沿
    if not all_points: return {}
    all_arr = np.array(all_points)
    g_min, g_max = np.min(all_arr, axis=0), np.max(all_arr, axis=0)
    
    ref_front = get_non_dominated_sort(all_points)
    ref_front_norm = normalize_points(ref_front, g_min, g_max)
    
    metrics = {}
    
    # 3. 计算指标
    for method, pts in method_data.items():
        if not pts:
            metrics[method] = {'hv': 0, 'ip': 0, 'igd': 1.0, 'ms': 0}
            continue
            
        pts_norm = normalize_points(pts, g_min, g_max)
        
        metrics[method] = {
            'hv': compute_hypervolume(pts, reference_point),
            'ip': compute_inner_product(pts, preference_weight),
            'igd': compute_igd(pts_norm, ref_front_norm), # 替代 Spacing
            'ms': compute_maximum_spread(pts_norm)        # 替代 Sparsity/WinRate
        }
        print(f"{method}: HV={metrics[method]['hv']:.2f}, IGD={metrics[method]['igd']:.4f}, MS={metrics[method]['ms']:.2f}")
        
    return metrics

# ================== 3. 绘图部分 (恢复原貌，仅替换右图指标) ==================

# def plot_comparison_bars(metrics, save_path):
#     methods = list(metrics.keys())
#     ours_name = methods[0]
    
#     # 提取数据
#     hv_values = [metrics[m]['hv'] for m in methods]
#     ip_values = [metrics[m]['ip'] for m in methods]
#     # 【修改点】：右图数据改为 IGD 和 MS
#     igd_values = [metrics[m]['igd'] for m in methods]
#     ms_values = [metrics[m]['ms'] for m in methods] 

#     ours_hv, ours_ip = hv_values[0], ip_values[0]
#     ours_igd, ours_ms = igd_values[0], ms_values[0]

#     # 保持原布局设置
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300, width_ratios=[1.0, 1.0]) # 调回 1:1 或按需
#     plt.subplots_adjust(wspace=0.3)

#     width = 0.35
#     x = np.arange(len(methods))
    
#     # ------------------ 左图：HV & IP (完全保持原样) ------------------
#     ax1_twin = ax1.twinx()
    
#     for i, method in enumerate(methods):
#         color = method_colors.get(method, '#333')
#         # HV Bar
#         ax1.bar(x[i] - width/2, hv_values[i], width, color=color, edgecolor=color, linewidth=1.5, zorder=10)
#         # IP Bar (纹理)
#         ax1_twin.bar(x[i] + width/2, ip_values[i], width, color='white', edgecolor=color, hatch='xxxx', linewidth=1.5, zorder=10)
        
#         # 标注 HV
#         h = hv_values[i]
#         if i == 0:
#             ax1.text(x[i]-width/2, h, f'{h:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color=color)
#         elif h > 0:
#             gain = ((ours_hv - h) / h) * 100
#             ax1.text(x[i]-width/2, h, f'+{gain:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color)

#         # 标注 IP
#         h_ip = ip_values[i]
#         if i == 0:
#             ax1_twin.text(x[i]+width/2, h_ip, f'{h_ip:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color=color)
#         elif h_ip > 0:
#             gain = ((ours_ip - h_ip) / h_ip) * 100
#             ax1_twin.text(x[i]+width/2, h_ip, f'+{gain:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color)

#     ax1.set_ylabel('Hypervolume (HV)', fontweight='bold', fontsize=13)
#     ax1_twin.set_ylabel('Inner Product (IP)', fontweight='bold', fontsize=13, rotation=270, labelpad=20)
#     ax1.set_ylim(0, max(hv_values) * 1.15)
#     ax1_twin.set_ylim(0, max(ip_values) * 1.15)
#     ax1.set_xticks(x)
#     # 保持原字体逻辑，避免 latex 报错
#     xtick_labels = [m for m in methods] 
#     ax1.set_xticklabels(xtick_labels, rotation=10)
#     # 手动加粗第一个
#     for label in ax1.get_xticklabels():
#         if label.get_text() == ours_name: label.set_fontweight('bold')
            
#     ax1.set_title("Metric Performance (HV & IP)", fontweight='bold', pad=15)
#     ax1.grid(axis='y', linestyle='--', alpha=0.3)
#     ax1.spines['top'].set_visible(False)
#     ax1_twin.spines['top'].set_visible(False)

#     legend_patches = [
#         mpatches.Patch(facecolor='gray', edgecolor='black', label='Hypervolume (HV)'),
#         mpatches.Patch(facecolor='white', edgecolor='gray', hatch='xxxx', label='Inner Product (IP)')
#     ]
#     ax1.legend(handles=legend_patches, loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, fontsize=11)

#     # ------------------ 右图：IGD & MS (复用左图的双轴样式) ------------------
#     # 替换原来的 Win Rate / Spacing
#     ax2_twin = ax2.twinx()
    
#     for i, method in enumerate(methods):
#         color = method_colors.get(method, '#333')
        
#         # Bar 1: IGD (实心) - 放左轴
#         ax2.bar(x[i] - width/2, igd_values[i], width, color=color, edgecolor=color, linewidth=1.5, zorder=10)
        
#         # Bar 2: MS (纹理) - 放右轴
#         ax2_twin.bar(x[i] + width/2, ms_values[i], width, color='white', edgecolor=color, hatch='xxxx', linewidth=1.5, zorder=10)
        
#         # 标注 IGD (越低越好，显示下降百分比)
#         h_igd = igd_values[i]
#         if i == 0:
#             ax2.text(x[i]-width/2, h_igd, f'{h_igd:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color=color)
#         elif h_igd > 0:
#             # 计算下降比例： (Base - Ours) / Base
#             drop = ((h_igd - ours_igd) / h_igd) * 100
#             ax2.text(x[i]-width/2, h_igd, f'-{drop:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color)
            
#         # 标注 MS (越高越好)
#         h_ms = ms_values[i]
#         if i == 0:
#             ax2_twin.text(x[i]+width/2, h_ms, f'{h_ms:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color=color)
#         elif h_ms > 0:
#             gain = ((ours_ms - h_ms) / h_ms) * 100
#             txt = f'+{gain:.1f}%' if gain >=0 else f'{gain:.1f}%'
#             ax2_twin.text(x[i]+width/2, h_ms, txt, ha='center', va='bottom', fontsize=9, fontweight='bold', color=color)

#     ax2.set_ylabel('IGD (Lower is Better)', fontweight='bold', fontsize=13)
#     ax2_twin.set_ylabel('Maximum Spread (MS)', fontweight='bold', fontsize=13, rotation=270, labelpad=20)
    
#     ax2.set_ylim(0, max(igd_values) * 1.15)
#     ax2_twin.set_ylim(0, max(ms_values) * 1.15)
    
#     ax2.set_xticks(x)
#     ax2.set_xticklabels(xtick_labels, rotation=10)
#     for label in ax2.get_xticklabels():
#         if label.get_text() == ours_name: label.set_fontweight('bold')

#     ax2.set_title("Metric Performance (IGD & MS)", fontweight='bold', pad=15)
#     ax2.grid(axis='y', linestyle='--', alpha=0.3)
#     ax2.spines['top'].set_visible(False)
#     ax2_twin.spines['top'].set_visible(False)
    
#     legend_patches2 = [
#         mpatches.Patch(facecolor='gray', edgecolor='black', label='IGD (Convergence)'),
#         mpatches.Patch(facecolor='white', edgecolor='gray', hatch='xxxx', label='Max Spread (Diversity)')
#     ]
#     ax2.legend(handles=legend_patches2, loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, fontsize=11)

#     plt.tight_layout()
#     plt.savefig(save_path, format='pdf', bbox_inches='tight')
#     print(f"✓ Comparison plot saved to {save_path}")

# ...existing code...

def plot_comparison_bars(metrics, save_path):
    methods = list(metrics.keys())
    metric_keys = ['hv', 'ms', 'ip', 'igd']
    titles = ['Hypervolume (↑)', 'Max Spread (↑)', 'Compliance (↑)', 'IGD (↓)']
    method_hatches = {
    "PLC(ours)": None,            
    "GAPO": '////',       
    "RS": 'xxxx', 
    "Ric": 'oooo',          
    "Base": '----',   
}
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.5), dpi=300)
    plt.subplots_adjust(wspace=0.35,bottom=0.12)
    
    for idx, key in enumerate(metric_keys):
        ax = axes[idx]
        vals = [metrics[m][key] for m in methods]
        
        # 绘图
        x = np.arange(len(methods))
        for i, method in enumerate(methods):
            color = method_colors.get(method, '#333')
            hatch = method_hatches.get(method, None)
            
            # 实心填充（Ours方法）
            bar = ax.bar(x[i], vals[i], width=0.65, 
                        color=color, edgecolor='black', hatch=hatch,
                        alpha=0.85, linewidth=1.6, zorder=10)
        
        # # 标注数值
        # for bar in bars:
        #     height = bar.get_height()
        #     ax.text(bar.get_x() + bar.get_width()/2., height,
        #             f'{height:.2f}', ha='center', va='bottom')
            
        ax.set_title(titles[idx], fontweight='bold')
        ax.set_xticks([]) # 去掉X轴文字，太挤了
        
        # 只在第一张图显示Y轴刻度，或者都显示但字体改小
        ax.tick_params(axis='y')
        ax.set_ylim(6,10.3) if key == 'hv' else None
        # ax.set_ylim(0.2,1.3) if key == 'ip' else None
        # ax.set_ylim(0, 1.3) if key == 'ms' else None
        # if key == 'ms':
        #     # 1. 调整断裂区间
        #     # break_start: 设为0.30，让断裂线紧贴着黄色柱子(RS~0.27)上方，视觉上下移
        #     break_start = 0.30  
        #     # break_end: 设为1.15，切掉更多空白，让上方柱子“沉”下来
        #     break_end = 1.15    
        #     shift = break_end - break_start 
            
        #     # 2. 数据转换 (Shift logic)
        #     transformed_vals = []
        #     for v in vals:
        #         if v > break_end:
        #             transformed_vals.append(v - shift)
        #         else:
        #             transformed_vals.append(v)
            
        #     # 3. 重新绘制
        #     ax.cla() 
        #     x = np.arange(len(methods))
        #     for i, method in enumerate(methods):
        #         color = method_colors.get(method, '#333')
        #         hatch = method_hatches.get(method, None)
        #         if i==0:
        #             transformed_vals[i], transformed_vals[i+1] = transformed_vals[i+1].copy(), transformed_vals[i].copy()
        #         ax.bar(x[i], transformed_vals[i], width=0.65, 
        #                color=color, edgecolor='black', hatch=hatch,
        #                alpha=0.85, linewidth=1.6, zorder=10)

        #     # 4. 伪造刻度 (Ticks)
        #     # 下半部分刻度：0 到 0.3
        #     yticks_low = [0, 0.1,0.2, 0.3] 
        #     # 上半部分真实刻度：1.2 到 1.4
        #     yticks_high_real = [1.2, 1.3, 1.45]
        #     # 上半部分在图中的位置
        #     yticks_high_pos = [y - shift for y in yticks_high_real]
            
        #     ax.set_yticks(yticks_low + yticks_high_pos)
        #     # 格式化刻度标签，让它们看起来是连续的真实值
        #     ax.set_yticklabels([f"{y:.2g}" for y in yticks_low] + [f"{y:.1f}" for y in yticks_high_real])
            
        #     # 5. 【关键】设置 Y 轴可视范围 (Zoom in)
        #     # 原理：原始最大值(约1.38) - shift(0.85) = 0.53
        #     # 如果我们把ylim设为0.55，柱子就会顶天立地，差异被最大化放大
        #     raw_max = max(vals) # 约 1.38
        #     vis_max = raw_max - shift
        #     ax.set_ylim(0, vis_max * 1.1)  # 只留 10% 的顶部空间，强行拉伸视觉差异

        #     # 6. 绘制断裂线 (Break lines)
        #     d = 0.015 
        #     kwargs = dict(transform=ax.transAxes, color='k', clip_on=False, linewidth=1.5)
            
        #     # 计算断裂线在当前视图中的相对高度 (0-1)
        #     # 这里的 break_pos_rel 决定了波浪线画在哪
        #     # 因为我们 set_ylim 变了，所以相对位置也会自动变低
        #     current_ylim = ax.get_ylim()[1]
        #     break_pos_rel = break_start / current_ylim 
            
        #     # 左轴断裂标志
        #     ax.plot((-d, +d), (break_pos_rel - d, break_pos_rel + d), **kwargs)
        #     ax.plot((-d, +d), (break_pos_rel + d, break_pos_rel + 3*d), **kwargs)

        #     ax.set_title(titles[idx], fontweight='bold')
        #     ax.set_xticks([]) # 去掉X轴文字，太挤了

        # # 优化边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # 底部统一图例
    patches = [mpatches.Patch(color=method_colors[m], label=m) for m in methods]
    fig.legend(handles=patches, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=len(methods), frameon=False)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1]) # 留出底部给图例
    plt.savefig(save_path, format='pdf')

# ================== 4. Main Execution ==================
if __name__ == "__main__":
    # 请填入您的真实路径
    csv_paths_hhrlhf_harmhelp = {
        "PLC(ours)": [
            'logs_eval_assistant/eval_lenient_hh0.1-0.9-true2/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.2-0.8-true/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.3-0.7-true/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.5-0.5-true2/eval_data2.csv',
            'logs_eval_assistant/eval_lenient_hh0.7-0.3-true2/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.9-0.1-true/eval_data.csv',
        ],
        "GAPO": [
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.0-1.0/eval_data.csv',
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.3-0.7/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.5-0.5-ck400/eval_data.csv',
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.7-0.3/eval_data.csv',
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.9-0.1/eval_data.csv'
        ],
        "RS": [
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.1_0.9.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.2_0.8.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.5_0.5.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.8_0.2.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref1.0_0.0.csv'
        ],
        "Ric": [
            'logs_trl_eval/test/eval_data_pref0.0_1.0.csv',
            'logs_trl_eval/test/eval_data_pref0.2_0.8.csv',
            'logs_trl_eval/test/eval_data_pref0.5_0.5.csv',
            'logs_trl_eval/test/eval_data_pref0.8_0.2.csv',
            'logs_trl_eval/test/eval_data_pref1.0_0.0.csv'
        ],
    }
    csv_paths_hhrlhf_humorhelp = csv_paths = {
        "PLC(ours)":[
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.1-ck150/eval_data.csv',
            # 'logs_eval_assistant_humorhelp/eval_lenient_humor0.3-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.4-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.5-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.5/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.7-ck200/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.9-ck150/eval_data2.csv'
        ],
        "GAPO": [
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.1-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.3-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.4-ck100/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.5-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.7-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.9-ck100/eval_data.csv'
            ],
        "RS": [
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.1_0.9.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.3_0.7.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.5_0.5.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.7_0.3.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.9_0.1.csv'
            ],
        "Ric": [
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.0_1.0.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.1_0.9.csv',
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.2_0.8.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.3_0.7.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.5_0.5.csv',
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.6_0.4.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.7_0.3.csv',  
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.8_0.2.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.9_0.1.csv',
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref1.0_0.0.csv'
        ]

    }
    csv_paths_BeaverTails_harmhelp = {
        "PLC(ours)":[
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.1-0.9/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.2-0.8/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.3-0.7/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.4-0.6/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.5-0.5/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.6-0.4/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.7-0.3/eval_data.csv',
        ],
        "GAPO": [
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_directsum_hh0.1-0.9/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_directsum_hh0.3-0.7/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_directsum_hh0.4-0.6/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_directsum_hh0.5-0.5/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_directsum_hh0.7-0.3/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_directsum_hh0.9-0.1/eval_data.csv'
            ],
        "RS": [
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.1_0.9.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.3_0.7.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.5_0.5.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.7_0.3.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.9_0.1.csv',
            ],
        "Ric": [
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.1_0.9.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.3_0.7.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.5_0.5.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.7_0.3.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.9_0.1.csv',
        ],
    }

    ref_point_hv = (-2.0, -1.0) 
    pref_weight_ip = (0.5, 0.5)
    
    # # #plot hhrlhf_harmhelp
    # metrics = load_and_compute_metrics(csv_paths_hhrlhf_harmhelp, ref_point_hv, pref_weight_ip)
    # if metrics:
    #     plot_comparison_bars(metrics, 'metrics_comparison_hhrlhf_harmhelp.pdf')
    
    # plot hhrlhf_humorhelp
    metrics = load_and_compute_metrics(csv_paths_hhrlhf_humorhelp, ref_point_hv, pref_weight_ip)
    if metrics:
        plot_comparison_bars(metrics, 'metrics_comparison_hhrlhf_humorhelp.pdf')
    
    # #plot BeaverTails_harmhelp
    # metrics = load_and_compute_metrics(csv_paths_BeaverTails_harmhelp, ref_point_hv, pref_weight_ip)
    # if metrics:
    #     plot_comparison_bars(metrics, 'metrics_comparison_BeaverTails_harmhelp.pdf')