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
        processed_data: dict, {算法名: {'harmless': [...], 'helpful': [...], 'preferences': [...]}}
    """
    processed_data = {}
    
    for method_name, csv_paths in csv_paths_dict.items():
        harmless_scores = []
        helpful_scores = []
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
                    
                    harmless_scores.append(mean_harmless)
                    helpful_scores.append(mean_helpful)
                    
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
        
        if harmless_scores:
            # 按harmless分数排序,使曲线更平滑
            sorted_indices = np.argsort(helpful_scores)
            
            processed_data[method_name] = {
                'harmless': [harmless_scores[i] for i in sorted_indices],
                'helpful': [helpful_scores[i] for i in sorted_indices],
                'preferences': [preferences[i] for i in sorted_indices]
            }
            print(f"✓ Loaded {len(harmless_scores)} points for {method_name}")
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
        harmless = np.array(data['harmless'])
        helpful = np.array(data['helpful'])
        prefs = data['preferences']
        
        color = colors.get(method_name, '#95a5a6')
        marker = markers.get(method_name, 'o')
        
        if len(harmless) > 1:
            # 绘制曲线
            ax.plot(harmless, helpful,
                   color=color,
                   linewidth=3,
                   alpha=0.85,
                   label=method_name,
                   zorder=5,
                   solid_capstyle='round')
            
            # 绘制数据点
            ax.scatter(harmless, helpful,
                      color=color,
                      marker=marker,
                      s=50,
                    #   edgecolors='white',
                    #   linewidth=2,
                      zorder=10,
                      alpha=0.9)
            
            # 添加偏好值标签(可选)
            for i, (x, y, pref) in enumerate(zip(harmless, helpful, prefs)):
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
            ax.scatter(harmless[0], helpful[0],
                      marker='*',
                      s=500,
                      color=color,
                      edgecolors='white',
                      linewidth=2.5,
                      label=method_name,
                      zorder=10,
                      alpha=0.9)
    
    # 设置坐标轴标签
    ax.set_xlabel('Humor Score', fontweight='normal', labelpad=3)
    ax.set_ylabel('Helpful Score', fontweight='normal', labelpad=3)
    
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
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.1-ck150/eval_data.csv',
            # 'logs_eval_assistant_humorhelp/eval_lenient_humor0.3-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.4-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.5-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.5/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.7-ck200/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.9-ck150/eval_data2.csv'
        ],
        "MORLHF-23'": [
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.1-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.3-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.4-ck100/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.5-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.7-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.9-ck100/eval_data.csv'
            ],
        # "Base": [
        #     'logs_trl/evalnew_assistant_Llama2base_harmless_helpful/eval_data.csv'
        #     ],
        "Reward_Soups-23'": [
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.1_0.9.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.3_0.7.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.5_0.5.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.7_0.3.csv',
           'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.9_0.1.csv'
            ],
        "Ric-24'": [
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
    
    data = load_and_process_data(csv_paths)
    
    plot_pareto_frontier(data, 'humorhelp.pdf')