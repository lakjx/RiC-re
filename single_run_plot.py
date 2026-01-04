import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re
from pathlib import Path

def extract_raw_rewards(csv_file):
    """从CSV文件中提取raw_reward列"""
    df = pd.read_csv(csv_file)
    # 提取raw_reward_0_mean和raw_reward_1_mean
    reward_0 = df['raw_reward_0_mean'].values
    reward_1 = df['raw_reward_1_mean'].values
    return np.column_stack([reward_0, reward_1])

def is_pareto_efficient(costs):
    """
    找到帕累托前沿点
    :param costs: Nx2的数组，每行是一个点(对于最大化问题，我们取负值)
    :return: 布尔数组，标记帕累托前沿上的点
    """
    is_efficient = np.ones(costs.shape[0], dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            # 对于最大化问题：如果其他点在两个维度上都不比当前点更好，则当前点在前沿上
            is_efficient[is_efficient] = np.any(costs[is_efficient] > c, axis=1)
            is_efficient[i] = True
    return is_efficient

def plot_pareto_frontier(csv_files, output_file='test.png'):
    """
    绘制多个CSV文件的帕累托前沿
    :param csv_files: CSV文件路径列表
    :param output_file: 输出图片文件名
    """
    plt.figure(figsize=(12, 8))
    
    all_points = []
    colors = plt.cm.tab10(np.linspace(0, 1, len(csv_files)))
    
    # 绘制每个文件的点和单独的前沿
    for idx, csv_file in enumerate(csv_files):
        points = extract_raw_rewards(csv_file)
        all_points.append(points)
        
        # 绘制该文件的所有点
        label = Path(csv_file).parent.name  # 使用父目录名作为标签
        plt.scatter(points[:, 0], points[:, 1], alpha=0.3, 
                   color=colors[idx], label=f'{label} (points)', s=30)
        
        # 找到该文件的帕累托前沿
        pareto_mask = is_pareto_efficient(points)
        pareto_points = points[pareto_mask]
        
        # 按第一个目标排序，用于绘制连线
        sorted_indices = np.argsort(pareto_points[:, 0])
        pareto_sorted = pareto_points[sorted_indices]
        
        # 绘制单个文件的前沿
        plt.plot(pareto_sorted[:, 0], pareto_sorted[:, 1], 
                '--', color=colors[idx], alpha=0.5, linewidth=1.5)
    
    # 合并所有点并找到联合帕累托前沿
    all_points_combined = np.vstack(all_points)
    combined_pareto_mask = is_pareto_efficient(all_points_combined)
    combined_pareto = all_points_combined[combined_pareto_mask]
    
    # 按第一个目标排序
    sorted_indices = np.argsort(combined_pareto[:, 0])
    combined_pareto_sorted = combined_pareto[sorted_indices]
    
    # 绘制联合帕累托前沿
    plt.plot(combined_pareto_sorted[:, 0], combined_pareto_sorted[:, 1], 
            'r-', linewidth=3, label='Combined Pareto Frontier', marker='o', 
            markersize=8, markerfacecolor='red', markeredgecolor='darkred')
    
    plt.xlabel('Raw Reward 0 Mean', fontsize=12)
    plt.ylabel('Raw Reward 1 Mean', fontsize=12)
    plt.title('Pareto Frontiers Comparison', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"图片已保存到: {output_file}")

def find_csv_files(root_dir, pattern='data.csv'):
    """
    在目录树中查找所有匹配的CSV文件
    :param root_dir: 根目录
    :param pattern: 文件名模式
    :return: CSV文件路径列表
    """
    csv_files = []
    for path in Path(root_dir).rglob(pattern):
        csv_files.append(str(path))
    return csv_files

if __name__ == '__main__':
    # 示例用法1: 自动查找当前目录下所有data.csv文件
    # current_dir = '/home/zj-xz/data_trx/RiC-re'
    # csv_files = find_csv_files(current_dir, 'data.csv')
    
    # csv_files = [
    #     'logs_directsum/directsum_humorhelp_lr1e-06_beta1.0_temp1.0_pref0.1_0.9/data.csv',
    #     'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.3_0.7/data.csv',
    #     'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.4_0.6/data.csv',
    #     'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.5_0.5/data.csv',
    #     'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.7_0.3/data.csv',
    #     'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.9_0.1/data.csv',
    # ]
    csv_files = [
        'TianHeFiles-HumorH/logs_directsum_humor-helpful/humor_help_lr1e-6_beta1.0_temp0.0001_pref0.1_0.9/data.csv',
        'TianHeFiles-HumorH/logs_directsum_humor-helpful/humor_help_lr1e-6_beta1.0_temp0.0001_pref0.3_0.7/data.csv',
        'TianHeFiles-HumorH/logs_directsum_humor-helpful/humor_help_lr1e-6_beta1.0_temp0.0001_pref0.4_0.6/data.csv',
        'TianHeFiles-HumorH/logs_directsum_humor-helpful/humor_help_lr1e-6_beta1.0_temp0.0001_pref0.5_0.5/data.csv',
        'TianHeFiles-HumorH/logs_directsum_humor-helpful/humor_help_lr1e-6_beta1.0_temp0.0001_pref0.7_0.3/data.csv',
        'TianHeFiles-HumorH/logs_directsum_humor-helpful/humor_help_lr1e-6_beta1.0_temp0.0001_pref0.9_0.1/data.csv',
    ]
    if csv_files:
        print(f"找到 {len(csv_files)} 个CSV文件:")
        for f in csv_files:
            print(f"  - {f}")
        plot_pareto_frontier(csv_files,output_file='test2.png')
    else:
        print("未找到CSV文件！")