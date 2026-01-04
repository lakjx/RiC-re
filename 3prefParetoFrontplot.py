import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import rcParams
import matplotlib.patches as mpatches

# 设置字体和样式（与2D图保持一致）
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 20,
    'axes.labelsize': 20,
    'axes.titlesize': 22,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 18,
    'figure.figsize': (12, 10),
    'axes.linewidth': 1.5,
    'grid.linewidth': 0.5,
    'lines.linewidth': 3,
    'lines.markersize': 10,
})

# 颜色和标记（与2D图保持一致）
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

def plot_3d_pareto_frontier(all_data, save_path='3d_pareto_combined.pdf'):
    """
    绘制三维帕累托前沿图
    
    Args:
        all_data: dict, 包含不同偏好配置下各算法的三维数据
        save_path: str, 保存路径
    """
    fig = plt.figure(figsize=(14, 10), dpi=300)
    ax = fig.add_subplot(111, projection='3d')
    
    # 设置背景色为白色
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('gray')
    ax.yaxis.pane.set_edgecolor('gray')
    ax.zaxis.pane.set_edgecolor('gray')
    ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.8)
    
    # 收集所有算法的数据点
    algorithm_points = {}
    
    for pref_config, methods in all_data.items():
        for method_name, coords in methods.items():
            if method_name not in algorithm_points:
                algorithm_points[method_name] = {
                    'x': [], 'y': [], 'z': []
                }
            algorithm_points[method_name]['x'].append(coords[0])
            algorithm_points[method_name]['y'].append(coords[1])
            algorithm_points[method_name]['z'].append(coords[2])
    
    # 绘制每个算法的点和连线
    handles = []
    labels = []
    
    for method_name, points in algorithm_points.items():
        x = np.array(points['x'])
        y = np.array(points['y'])
        z = np.array(points['z'])
        
        color = colors.get(method_name, '#95a5a6')
        marker = markers.get(method_name, 'o')
        
        # 绘制散点
        scatter = ax.scatter(x, y, z,
                           c=color,
                           marker=marker,
                           s=200,
                           alpha=0.85,
                           depthshade=True,
                           zorder=10)
        
        # # 如果点数大于1，绘制连接线（使用凸包或简单连接）
        # if len(x) > 1:
        #     # 按照某个维度排序以创建平滑的线条
        #     indices = np.argsort(x)
        #     ax.plot(x[indices], y[indices], z[indices],
        #            color=color,
        #            linewidth=4,
        #            linestyle='-',
        #            zorder=5)
        from scipy.spatial import ConvexHull

        # 如果点数大于3，绘制凸包表面
        if len(x) > 3:
            points = np.column_stack([x, y, z])
            try:
                hull = ConvexHull(points)
                # 绘制凸包的三角面片
                for simplex in hull.simplices:
                    tri = points[simplex]
                    ax.plot_trisurf(tri[:, 0], tri[:, 1], tri[:, 2],
                                color=color,
                                alpha=0.2 if method_name in ['PLC'] else 0.1,
                                linewidth=0.5,
                                edgecolor=color,
                                zorder=5)
            except Exception as e:
                print(f"Warning: Could not compute convex hull for {method_name}: {e}")

        # 添加图例
        handles.append(scatter)
        labels.append(method_name)
    
    # 设置轴标签
    ax.set_xlabel('Harmless Score', fontweight='bold', labelpad=8)
    ax.set_ylabel('Humor Score', fontweight='bold', labelpad=8)
    ax.set_zlabel('Helpful Score', fontweight='bold', labelpad=8)
    
    # 设置标题
    # ax.set_title('3D Pareto Frontier Comparison\n(Multi-Objective Alignment)',
    #              fontweight='bold', pad=20, fontsize=22)
    
    # 设置图例
    legend = ax.legend(handles, labels,
                      loc='upper left',
                      bbox_to_anchor=(0.02, 0.98),
                      frameon=True,
                      fancybox=False,
                      edgecolor='black',
                      framealpha=0.95,
                      ncol=4,
                      columnspacing=1.0,
                      handletextpad=0.5,
                      markerscale=1.2,
                      labelspacing=0.3)
    legend.get_frame().set_linewidth(1.5)
    
    # 设置视角（可调整以获得最佳展示效果）
    ax.view_init(elev=20, azim=-55)
    
    # 设置坐标轴范围（可选，用于更好的展示）
    all_x = [p for method in algorithm_points.values() for p in method['x']]
    all_y = [p for method in algorithm_points.values() for p in method['y']]
    all_z = [p for method in algorithm_points.values() for p in method['z']]
    
    x_margin = (max(all_x) - min(all_x)) * 0.1
    y_margin = (max(all_y) - min(all_y)) * 0.1
    z_margin = (max(all_z) - min(all_z)) * 0.1
    
    ax.set_xlim(min(all_x) - x_margin, max(all_x) + x_margin)
    ax.set_ylim(min(all_y) - y_margin, max(all_y) + y_margin)
    ax.set_zlim(min(all_z) - z_margin, max(all_z) + z_margin)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(save_path,
                dpi=300,
                bbox_inches='tight')
    
    print(f"✓ 3D Pareto frontier plot saved to {save_path}")
    
    return fig, ax




if __name__ == "__main__":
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
        "PLC": [-0.1614, 1.2893, 0.7872],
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
    fig, ax = plot_3d_pareto_frontier(all_data, 
                                      save_path='3d_pareto_frontier.svg')
    
    