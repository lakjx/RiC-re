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

def remove_bad_results(points, percentile=20):
    """
    移除较差的结果,保留好的结果
    :param points: Nx2的数组
    :param percentile: 要移除的下百分位数
    :return: 过滤后的点
    """
    # 只移除两个维度都较低的点
    threshold_0 = np.percentile(points[:, 0], percentile)
    threshold_1 = np.percentile(points[:, 1], percentile)
    
    # 保留至少在一个维度上表现好的点
    mask = (points[:, 0] >= threshold_0) | (points[:, 1] >= threshold_1)
    
    return points[mask]

def get_representative_point(points, method='median'):
    """
    从点集中选择最具代表性的点
    :param points: Nx2的数组
    :param method: 选择方法 ('median', 'mean', 'best')
    :return: 代表性点 (2,)
    """
    # 移除较差的结果
    filtered_points = remove_bad_results(points, percentile=30)
    
    if len(filtered_points) == 0:
        filtered_points = points
    
    if method == 'median':
        # 使用中位数
        return np.median(filtered_points, axis=0)
    elif method == 'mean':
        # 使用均值
        return np.mean(filtered_points, axis=0)
    elif method == 'best':
        # 选择综合得分最高的点（两个维度的和最大）
        scores = filtered_points[:, 0] + filtered_points[:, 1]
        best_idx = np.argmax(scores)
        return filtered_points[best_idx]
    
    return np.median(filtered_points, axis=0)

def plot_pareto_frontier(csv_files, output_file='test.png', method='median'):
    """
    绘制多个CSV文件的代表点连线
    :param csv_files: CSV文件路径列表
    :param output_file: 输出图片文件名
    :param method: 代表点选择方法 ('median', 'mean', 'best')
    """
    plt.figure(figsize=(12, 8))
    
    representative_points = []
    labels = []
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(csv_files)))
    
    # 为每个文件选择一个代表点
    for idx, csv_file in enumerate(csv_files):
        points = extract_raw_rewards(csv_file)
        rep_point = get_representative_point(points, method=method)
        representative_points.append(rep_point)
        
        label = Path(csv_file).parent.name
        labels.append(label)
        
        # 绘制所有原始点（半透明）
        plt.scatter(points[:, 0], points[:, 1], alpha=0.1, 
                   color=colors[idx], s=20)
        
        # 绘制代表点（使用统一颜色）
        plt.scatter(rep_point[0], rep_point[1], 
                   color='blue', s=150, marker='o',
                   edgecolors='black', linewidths=2,
                   zorder=5)
    
    # 转换为numpy数组
    representative_points = np.array(representative_points)
    
    # 按第一个目标排序
    sorted_indices = np.argsort(representative_points[:, 0])
    points_sorted = representative_points[sorted_indices]
    labels_sorted = [labels[i] for i in sorted_indices]
    
    # 绘制连接所有代表点的曲线
    if len(points_sorted) > 1:
        plt.plot(points_sorted[:, 0], points_sorted[:, 1], 
                'r-', linewidth=3, label='Representative Points Connection', 
                marker='o', markersize=10, markerfacecolor='red', 
                markeredgecolor='darkred', markeredgewidth=2, zorder=10)
    elif len(points_sorted) == 1:
        plt.scatter(points_sorted[:, 0], points_sorted[:, 1], 
                   color='red', s=200, marker='o',
                   edgecolors='darkred', linewidths=2,
                   label='Representative Point', zorder=10)
    
    plt.xlabel('Raw Reward 0 Mean', fontsize=12)
    plt.ylabel('Raw Reward 1 Mean', fontsize=12)
    plt.title(f'Representative Points Connection ({method})', 
             fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"图片已保存到: {output_file}")
    
    # 打印代表点信息
    print("\n代表点信息:")
    for i, (point, label) in enumerate(zip(points_sorted, labels_sorted)):
        print(f"  {i+1}. {label}: ({point[0]:.4f}, {point[1]:.4f})")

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
    csv_files = [
        'logs_directsum/directsum_humorhelp_lr1e-06_beta1.0_temp1.0_pref0.1_0.9/data.csv',
        'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.3_0.7/data.csv',
        'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.4_0.6/data.csv',
        'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.5_0.5/data.csv',
        'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.7_0.3/data.csv',
        'TianHeFiles-HumorH/humor_help_lr1e-5_beta1.0_temp0.0001_pref0.9_0.1/data.csv',
    ]
    
    if csv_files:
        print(f"找到 {len(csv_files)} 个CSV文件:")
        for f in csv_files:
            print(f"  - {f}")
        
        # 可选择不同的方法: 'median', 'mean', 'best'
        plot_pareto_frontier(csv_files, method='best')
    else:
        print("未找到CSV文件！")