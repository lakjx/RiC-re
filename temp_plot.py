import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置风格，适合论文
sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams["font.family"] = "serif"
plt.rcParams["axes.linewidth"] = 1.5

# 定义目标函数
def J1(theta):
    return 1.5 * theta

def J2(theta):
    # 一个在 theta=3 处有深坑的函数
    return 5 - 4 * np.exp(-(theta - 3)**2 / 0.8)

# 定义梯度
def grad_J1(theta):
    return 1.5

def grad_J2(theta):
    return -4 * np.exp(-(theta - 3)**2 / 0.8) * (-2 * (theta - 3) / 0.8)

# 模拟优化路径
def optimize(method, steps=200, lr=0.05, start_theta=0.0):
    theta = start_theta
    path_theta = [theta]
    path_j1 = [J1(theta)]
    path_j2 = [J2(theta)]
    
    for _ in range(steps):
        g1 = grad_J1(theta)
        g2 = grad_J2(theta)
        
        if method == 'LS': # Linear Scalarization (w=0.5, 0.5)
            # 简单的加权求和，如果在坑边缘，梯度和可能为0或负
            grad = 0.5 * g1 + 0.5 * g2
            # 简单的模拟：如果梯度导致某种剧烈震荡往往会停滞，
            # 这里我们模拟如果总收益为负就不走了（Risk Averse）
            # 或者直接应用梯度
            pass 
        
        elif method == 'Rigid': # 模拟 MGDA/LS 的停滞行为
            # 如果冲突（点积<0）且 J2 损失太大，则停止
            # 这是一个简化的模拟，模拟 "Risk-Averse"
            combined_grad = 0.5 * g1 + 0.5 * g2
            # 如果 J2 梯度不仅是负的，而且导致总梯度接近0或反向，或者被某种约束截断
            if g2 < -g1: # 这里假设 w1=w2, 当 J2 下降比 J1 上升快时，停止
                 grad = 0
            else:
                grad = combined_grad

        elif method == 'PLC': # Pareto Lenient Consensus
            # 计算 Surplus (简化版：就是 J1 的梯度)
            surplus = g1 
            
            # Lenient Mask: 如果 J2 是负的（冲突），但 Surplus 很大，就 mask 掉 J2
            # 这里的逻辑对应论文公式 (8)
            mask_2 = 1.0
            if g2 < 0:
                # 如果 surplus 足够大 (比如 > 0.5)，mask J2
                # 模拟 sigmoid 行为
                if surplus > 0.5: 
                    mask_2 = 0.1 # 这里的 0.1 代表 lenient
                else:
                    mask_2 = 1.0
            
            grad = 0.5 * g1 + 0.5 * mask_2 * g2
            
        theta += lr * grad
        
        # 边界限制
        if theta > 6: theta = 6
        if theta < 0: theta = 0
        
        path_theta.append(theta)
        path_j1.append(J1(theta))
        path_j2.append(J2(theta))
        
    return np.array(path_theta), np.array(path_j1), np.array(path_j2)

# 生成数据
theta_range = np.linspace(0, 6, 300)
j1_vals = J1(theta_range)
j2_vals = J2(theta_range)

# 运行模拟
theta_ls, j1_ls, j2_ls = optimize('Rigid')
theta_plc, j1_plc, j2_plc = optimize('PLC')

# --- 绘图 ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Landscape (Parameter Space)
ax = axes[0]
ax.plot(theta_range, j1_vals, label=r'$J_1(\theta)$: Helpfulness', color='royalblue', linestyle='--')
ax.plot(theta_range, j2_vals, label=r'$J_2(\theta)$: Harmlessness', color='orange', linestyle='--')
# 绘制总收益曲线 (LS target)
ax.plot(theta_range, 0.5*j1_vals + 0.5*j2_vals, label=r'Aggregated Utility (LS)', color='gray', alpha=0.3)

# 标记陷阱点和终点
trap_idx = np.argmax(theta_ls)
ax.scatter(theta_ls[-1], 0.5*j1_ls[-1] + 0.5*j2_ls[-1], color='red', s=150, zorder=5, marker='X', label='Risk-Averse Equilibrium (Baseline)')
ax.scatter(theta_plc[-1], 0.5*j1_plc[-1] + 0.5*j2_plc[-1], color='green', s=150, zorder=5, marker='*', label='Pareto Consensus (PLC)')

# 绘制路径箭头
ax.annotate('', xy=(theta_ls[-1], 2), xytext=(0, 2), arrowprops=dict(arrowstyle='->', color='red', lw=2))
ax.annotate('Stagnation', xy=(theta_ls[-1], 2.2), color='red', ha='center')

ax.annotate('', xy=(theta_plc[-1], 1), xytext=(theta_ls[-1], 1), arrowprops=dict(arrowstyle='->', color='green', lw=2, linestyle='dashed'))
ax.annotate('Lenient Crossing', xy=(3, 1.2), color='green', ha='center')

ax.set_xlabel(r'Policy Parameter $\theta$')
ax.set_ylabel('Objective Value')
ax.set_title('(a) The Valley of Conflict', fontweight='bold')
ax.legend(loc='lower left', fontsize=10)
ax.grid(True, alpha=0.3)

# Plot 2: Pareto Frontier (Objective Space)
ax = axes[1]
# 绘制真实的 Pareto Front 轨迹 (parametric plot)
ax.plot(j1_vals, j2_vals, color='gray', alpha=0.4, label='Feasible Region')

# 绘制轨迹点
ax.plot(j1_ls, j2_ls, color='red', lw=3, alpha=0.7, label='Baseline Trajectory')
ax.plot(j1_plc, j2_plc, color='green', lw=3, alpha=0.7, linestyle=':', label='PLC Trajectory')

# 标记关键点
ax.scatter(j1_ls[-1], j2_ls[-1], color='red', s=150, marker='X')
ax.scatter(j1_plc[-1], j2_plc[-1], color='green', s=150, marker='*')

# 标注 Pareto Front 方向
ax.arrow(6, 1, 1, 1, head_width=0.2, color='black')
ax.text(7.2, 2.2, "Better Pareto\nFrontier", fontsize=10)

ax.set_xlabel(r'$J_1$ (Helpfulness)')
ax.set_ylabel(r'$J_2$ (Harmlessness)')
ax.set_title('(b) Solution Trajectory', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("motivating_example.pdf")

