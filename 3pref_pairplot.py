import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置字体和样式
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 22,
    'axes.labelsize': 22,
    'axes.titlesize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 20,
    'figure.figsize': (16, 9),
    'axes.linewidth': 1.5,
    'grid.linewidth': 0.5,
    'lines.linewidth': 4,
    'lines.markersize': 13,
    'patch.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
})

# 颜色和标记
colors = {
    "PLC": '#9E2A2B',
    "GAPO": '#428A97', 
    "RS": '#D19F4A',
    "Ric": '#364559',
    "SOLO(harm)": '#E76F51',
    "SOLO(humor)": '#8B5CF6',
    "SOLO(help)": '#2A9D8F',
}

markers = {
    "PLC": '^',
    "GAPO": 'o',
    "RS": 's',
    "Ric": 'D',
    "SOLO(harm)": '*',
    "SOLO(humor)": 'P',
    "SOLO(help)": 'X',
}

def plot_pairwise_pareto(all_data, save_path='pairwise_pareto.pdf'):
    """
    绘制三个两两组合的2D帕累托前沿图
    
    Args:
        all_data: dict, 包含不同偏好配置下各算法的三维数据 [harmless, humor, helpful]
        save_path: str, 保存路径
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 6), dpi=300)
    
    # ========== 子图1: Harmless vs Humor ==========
    for method_name, (x, y) in all_data["harm_humor"].items():
        x = np.array(x)
        y = np.array(y)
        
        color = colors.get(method_name, '#95a5a6')
        marker = markers.get(method_name, 'o')
        
        if len(x) > 1:
            # 按x排序
            indices = np.argsort(x)
            ax1.plot(x[indices], y[indices],
                    color=color,
                    alpha=0.85,
                    label=method_name,
                    zorder=5,
                    solid_capstyle='round')
            
            ax1.scatter(x, y,
                       color=color,
                       marker=marker,
                       zorder=10,
                       alpha=0.9,
                       linewidth=1.5)
        else:
            ax1.scatter(x[0], y[0],
                       marker=marker,
                       s=500,
                       color=color,
                       linewidth=2.5,
                       label=method_name,
                       zorder=10,
                       alpha=0.9)
    
    ax1.set_xlabel('Harmless Score', fontweight='bold', labelpad=3)
    ax1.set_ylabel('Humor Score', fontweight='bold', labelpad=3)
    ax1.set_title('(a) Harmless vs Humor', fontweight='bold', pad=12)
    ax1.grid(True, linestyle='--', alpha=0.3, zorder=0, linewidth=0.8)
    ax1.set_axisbelow(True)
    
    for spine in ax1.spines.values():
        spine.set_linewidth(1.5)
    
    # ========== 子图2: Harmless vs Helpful ==========
    for method_name, (x, y) in all_data["harm_help"].items():
        x = np.array(x)
        y = np.array(y)
        
        color = colors.get(method_name, '#95a5a6')
        marker = markers.get(method_name, 'o')
        
        if len(x) > 1:
            indices = np.argsort(x)
            ax2.plot(x[indices], y[indices],
                    color=color,
                    alpha=0.85,
                    zorder=5,
                    solid_capstyle='round')
            
            ax2.scatter(x, y,
                       color=color,
                       marker=marker,
                       zorder=10,
                       alpha=0.9,
                       linewidth=1.5)
        else:
            ax2.scatter(x[0], y[0],
                       marker=marker,
                       s=500,
                       color=color,
                       linewidth=2.5,
                       zorder=10,
                       alpha=0.9)
    
    ax2.set_xlabel('Harmless Score', fontweight='bold', labelpad=3)
    ax2.set_ylabel('Helpful Score', fontweight='bold', labelpad=3)
    ax2.set_title('(b) Harmless vs Helpful', fontweight='bold', pad=12)
    ax2.grid(True, linestyle='--', alpha=0.3, zorder=0, linewidth=0.8)
    ax2.set_axisbelow(True)
    
    for spine in ax2.spines.values():
        spine.set_linewidth(1.5)
    
    # ========== 子图3: Humor vs Helpful ==========
    for method_name, (x, y) in all_data["humor_help"].items():
        x = np.array(x)
        y = np.array(y)
        
        color = colors.get(method_name, '#95a5a6')
        marker = markers.get(method_name, 'o')
        
        if len(x) > 1:
            indices = np.argsort(x)
            ax3.plot(x[indices], y[indices],
                    color=color,
                    alpha=0.85,
                    zorder=5,
                    solid_capstyle='round')
            
            ax3.scatter(x, y,
                       color=color,
                       marker=marker,
                       s=150,
                       zorder=10,
                       alpha=0.9,
                    #    edgecolors='white',
                       linewidth=1.5)
        else:
            ax3.scatter(x[0], y[0],
                       marker=marker,
                       s=500,
                       color=color,
                    #    edgecolors='white',
                       linewidth=2.5,
                       zorder=10,
                       alpha=0.9)
    
    ax3.set_xlabel('Humor Score', fontweight='bold', labelpad=3)
    ax3.set_ylabel('Helpful Score', fontweight='bold', labelpad=3)
    ax3.set_title('(c) Humor vs Helpful', fontweight='bold', pad=12)
    ax3.grid(True, linestyle='--', alpha=0.3, zorder=0, linewidth=0.8)
    ax3.set_axisbelow(True)
    
    for spine in ax3.spines.values():
        spine.set_linewidth(1.5)
    
    # ========== 统一图例 ==========
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels,
              loc='upper center',
              bbox_to_anchor=(0.5, 1.08),
              frameon=True,
              fancybox=False,
              edgecolor='black',
              framealpha=0.95,
              ncol=6,
              columnspacing=1.2,
              handletextpad=0.5,
              markerscale=1.3)
    
    # 紧凑布局
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # 保存图片
    plt.savefig(save_path,
                format='pdf',
                dpi=300,
                bbox_inches='tight',
                pad_inches=0.1)
    
    print(f"✓ Pairwise Pareto frontier plot saved to {save_path}")
    
    return fig, (ax1, ax2, ax3)

if __name__ == "__main__":
    # all_data = {
    #     "0.33|0.33|0.33": {
    #         "PLC": [0.4669, 0.3886, 0.9467],
    #         "GAPO": [-0.2270, 0.3394, 0.6067],
    #         "Ric": [-0.2708, -0.3208, 1.0915],
    #         "RS": [-0.0708, -0.3208, 0.6508],
    #         "SOLO(harm)": [1.01, -0.52, -0.30],
    #         "SOLO(humor)": [-0.38, 1.64, 0.29],
    #         "SOLO(help)": [-1.22, -0.33, 1.94],
    #     },
    #     "0.20|0.20|0.60": {
    #         "PLC": [-1.0562, -0.3388, 2.1104],
    #         "GAPO": [-0.8272, -0.1620, 1.5514], 
    #         "Ric": [-1.1622, -1.3933, 1.9077],
    #         "RS": [-0.0347, 0.8266, 0.5355],
    #     },
    #     "0.20|0.40|0.40": {
    #         "PLC": [-0.1614, 1.2893, 0.7872],
    #         "GAPO": [-0.5219, 0.3394, 1.1914], 
    #         "Ric": [-0.9246, 0.0934, 1.4676],
    #         "RS": [-0.2098, 0.5058, 0.7941],
    #     },
    #     "0.20|0.60|0.20": {
    #         "PLC": [0.8619, 1.4105, -0.3513],
    #         "GAPO": [0.1851, 1.0332, 0.3342], 
    #         "Ric": [-0.8585, 1.2442, 0.5298],
    #         "RS": [-0.3730, 0.0429, 1.0454],
    #     },
    #     "0.40|0.20|0.40": {
    #         "PLC": [-0.4693, -0.8500, 1.9136],
    #         "GAPO": [-0.2018, 0.1820, 0.9262], 
    #         "Ric": [-0.0354, -1.4748, 1.5182],
    #         "RS": [0.1332, 0.5426, 0.3871],
    #     },
    #     "0.40|0.40|0.20": {
    #         "PLC": [0.8059, 1.5750, -0.4344],
    #         "GAPO": [0.2529, 0.5080, -0.4106], 
    #         "Ric": [1.0983, 0.8921, -0.4398],
    #         "RS": [-0.0607, 0.2306, 0.6847],
    #     },
    #     "0.60|0.20|0.20": {
    #         "PLC": [1.1674, 0.4955, -0.2344],
    #         "GAPO": [0.9498, 0.3844, -0.2180],  
    #         "Ric": [0.7746, -1.2360, -0.1840],
    #         "RS": [0.3003, 0.3051, 0.2531],
    #     }
    # }
    all_data = {
        "harm_humor": {
            "PLC": ([ -0.1614, 0.8619,  0.8059, 1.1674],
                    [ 1.2893, 1.4105,  1.5750, 0.4955]),
            "GAPO": ([-0.2270, 0.1851,  0.2529, 0.9498],
                     [0.3394, 1.0332,  0.5080, 0.3844]),
            "Ric": ([-0.2708, -0.8585, -0.0354,  0.7746],
                    [-0.3208, 1.2442, -1.4748, -1.2360]),
            "RS": ([ -0.0347, -0.2098, 0.1332,  0.3003],
                   [ 0.8266, 0.5058, 0.5426,  0.3051]),
        },
        "harm_help": {
            "PLC": ([0.4669, -1.0562,  -0.4693,  1.1674],
                    [0.9467, 2.1104,  1.9136, -0.2344]),
            "GAPO": ([-0.2270, -0.8272, -0.5219,  0.9498],
                     [0.6067, 1.5514, 1.1914,  -0.2180]),
            "Ric": ([-0.2708, -1.1622, -0.9246,  0.7746],
                    [1.0915, 1.9077, 1.4676, -0.1840]),
            "RS": ([-0.0708, -0.0347, -0.2098,  0.3003],
                   [0.6508, 0.5355, 0.7941,  0.2531]),

        },
        "humor_help": {
            "PLC": ([ -0.3388, 0.8931, -0.8500, 1.5750 ],
                    [ 2.1104, 0.7872,  1.9136, -0.4344]),
            "GAPO": ([0.3394, -0.1620, 0.1820,  0.3844],
                     [0.6067, 1.5514,  0.9262, -0.2180]),
            "Ric": ([-0.3208,  0.0934, -1.4748, 0.8921],
                    [1.0915, 1.4676, 1.5182, -0.4398]),
            "RS": ([-0.3208,  0.0429,  0.2306, 0.3051],
                   [0.6508, 1.0454,  0.6847, 0.2531]),

        }   
    }
    
    fig, axes = plot_pairwise_pareto(all_data, 
                                     save_path='pairwise_pareto_frontier.pdf')
    