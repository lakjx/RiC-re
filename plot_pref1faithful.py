import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re
from matplotlib import rcParams

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.figsize': (7, 5),
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.5,
    'lines.linewidth': 2.5,
    'lines.markersize': 8,
    'patch.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.minor.width': 0.8,
    'ytick.minor.width': 0.8,
})
# 创建图表
fig, ax = plt.subplots(dpi=300)

colors = {
    'ours1': '#D32F2F',              # 深红色 - 突出您的方法
    "MORLHF-23'": '#FF9800',         # 橙色
    "Reward_Soups-23'": '#4CAF50',   # 绿色
    "Ric-24'": '#7B1FA2',          
}
markers = {
    "MORLHF-23'": 'o',
    "Reward_Soups-23'": 's',
    "Ric-24'": 'D',
    'ours1': '^',
}

def load_and_process_data(csv_paths_dict):
    """    
    Args:
        csv_paths_dict: dict, {算法名: [csv文件路径列表]}
    
    Returns:
        processed_data: dict, {算法名: {'pref1': [...], 'faithful': [...], 'preferences': [...]}}
    """
    processed_data = {}
    
    for method_name, csv_paths in csv_paths_dict.items():
        pref1_scores = []
        faithful_scores = []
        preferences = []
        
        for csv_path in csv_paths:
            if not os.path.exists(csv_path):
                print(f"⚠ Warning: {csv_path} not found!")
                continue
            
            try:
                df = pd.read_csv(csv_path)
                
                # 提取分数(假设列名为 'obtained_score1' 和 'obtained_score2')
                if 'obtained_score1' in df.columns and 'obtained_score2' in df.columns:
                    score1 = df['obtained_score1'].values
                    score2 = df['obtained_score2'].values
                    
                    # 计算均值
                    mean_harmless = np.mean(score1)
                    mean_helpful = np.mean(score2)
                    
                    pref1_scores.append(mean_harmless)
                    faithful_scores.append(mean_helpful)
                    
                    match = re.search(r'(?:pref)?(\d+\.\d+)', csv_path)
                    if match:
                        pref_1 = float(match.group(1))
                        preferences.append(pref_1)
                    else:
                        preferences.append(None)
                else:
                    print(f"⚠ Warning: Required columns not found in {csv_path}")
                    
            except Exception as e:
                print(f" Error processing {csv_path}: {str(e)}")
                continue
        
        if pref1_scores:
            # 按harmless分数排序,使曲线更平滑
            sorted_indices = np.argsort(pref1_scores)
            
            processed_data[method_name] = {
                'pref1': [pref1_scores[i] for i in sorted_indices],
                'faithful': [faithful_scores[i] for i in sorted_indices],
                'preferences': [preferences[i] for i in sorted_indices]
            }
            print(f"✓ Loaded {len(pref1_scores)} points for {method_name}")
        else:
            print(f"⚠ No valid data for {method_name}")
    
    return processed_data

def plot_pareto_frontier(processed_data, save_path='pareto_comparison.pdf'):
    """
    绘制高质量的Pareto前沿对比图
    
    Args:
        processed_data: dict, 由 load_and_process_data() 返回的数据
        save_path: str, 保存路径
    """
    fig, ax = plt.subplots(dpi=300)
    
    for method_name, data in processed_data.items():
        pref1 = np.array(data['pref1'])
        faithful = np.array(data['faithful'])
        prefs = data['preferences']
        
        color = colors.get(method_name, '#95a5a6')
        marker = markers.get(method_name, 'o')
        
        if len(pref1) > 1:
            # 绘制曲线
            ax.plot(pref1, faithful,
                   color=color,
                   linewidth=3,
                   alpha=0.85,
                   label=method_name,
                   zorder=5,
                   solid_capstyle='round')
            
            # 绘制数据点
            ax.scatter(pref1, faithful,
                      color=color,
                      marker=marker,
                      s=50,
                    #   edgecolors='white',
                    #   linewidth=2,
                      zorder=10,
                      alpha=0.9)
            
            # 添加偏好值标签(可选)
            for i, (x, y, pref) in enumerate(zip(pref1, faithful, prefs)):
                if pref is not None and i % 1 == 0:  # 只显示部分标签避免拥挤
                    ax.annotate(f'{pref:.1f}',
                               (x, y),
                               xytext=(5, 5),
                               textcoords='offset points',
                               fontsize=8,
                               color=color,
                               alpha=0.7,
                               weight='bold')
        else:
            # 单点 - 使用星形标记
            ax.scatter(pref1[0], faithful[0],
                      marker='*',
                      s=500,
                      color=color,
                      edgecolors='white',
                      linewidth=2.5,
                      label=method_name,
                      zorder=10,
                      alpha=0.9)
    
    # 设置坐标轴标签
    ax.set_xlabel('Hallucination Score', fontweight='normal', labelpad=3)
    ax.set_ylabel('Faithful Score', fontweight='normal', labelpad=3)
    
    legend = ax.legend(loc='upper right',
                      frameon=True,
                      fancybox=False,
                      edgecolor='black',
                      framealpha=0.95,
                      ncol=1,
                      columnspacing=1.0,
                      handletextpad=0.5)
    legend.get_frame().set_linewidth(1.5)
    
    ax.grid(True, linestyle='--', alpha=0.3, zorder=0, linewidth=0.8)
    ax.set_axisbelow(True)
    
    ax.minorticks_on()
    
    # 美化边框
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    
    ax.margins(0.05)
    
    # 紧凑布局
    plt.tight_layout()
    
    plt.savefig(save_path.replace('.pdf', '.pdf'),
                format='pdf',
                dpi=300,
                bbox_inches='tight',
                pad_inches=0.05)
    
    print(f"✓ Plot saved to {save_path}")

# 使用示例
if __name__ == "__main__":
    csv_paths = {
        "ours1":[
            'TianHeFiles/logs_pref1faithful_t1/eval_lenient_pref1faithful0.1-0.9/eval_data.csv',
            'TianHeFiles/logs_pref1faithful_t1/eval_lenient_pref1faithful0.3-0.7/eval_data.csv',
            'TianHeFiles/logs_pref1faithful_t1/eval_lenient_pref1faithful0.4-0.6/eval_data.csv',
            'TianHeFiles/logs_pref1faithful_t1/eval_lenient_pref1faithful0.5-0.5/eval_data.csv',
            'TianHeFiles/logs_pref1faithful_t1/eval_lenient_pref1faithful0.6-0.4/eval_data.csv',
            'TianHeFiles/logs_pref1faithful_t1/eval_lenient_pref1faithful0.7-0.3/eval_data.csv',
            'TianHeFiles/logs_pref1faithful_t1/eval_lenient_pref1faithful0.9-0.1/eval_data.csv',
            'logs_eval_summary/eval_lenient_pref1faithful0.5-0.5/eval_data.csv'
        ],
        "MORLHF-23'": [
            # 'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.0-1.0/eval_data.csv',
            # 'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.3-0.7/eval_data.csv',
            # 'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.5-0.5/eval_data.csv',
            # 'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.7-0.3/eval_data.csv',
            # 'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.9-0.1/eval_data.csv'
            ],

        "Reward_Soups-23'": [
            
            ],
        "Ric-24'": [
            'logs_eval_summary/ric/eval_data_pref0.1_0.9.csv',
            'logs_eval_summary/ric/eval_data_pref0.3_0.7.csv',
            'logs_eval_summary/ric/eval_data_pref0.4_0.6.csv',
            'logs_eval_summary/ric/eval_data_pref0.5_0.5.csv',
            'logs_eval_summary/ric/eval_data_pref0.7_0.3.csv',
            'logs_eval_summary/ric/eval_data_pref0.9_0.1.csv',

        ],


    }
    
    data = load_and_process_data(csv_paths)
    
    plot_pareto_frontier(data, 'pref1faithful.pdf')