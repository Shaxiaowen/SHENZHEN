"""
22_lagrangian.py
=================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import time
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 数据和参数（与16_final_solver.py完全一致）
# ============================================================

np.random.seed(1)
ground_base = np.random.normal(75.0, 15.0, I).clip(30, 150)

np.random.seed(42)
build_cost_wan   = np.random.uniform(200, 900, J)
capacity         = np.random.randint(50, 200, J).astype(float)
build_cost_daily = build_cost_wan * 10000 / (10 * 365)
BUDGET_WAN       = 5000.0


def prob_air(i, j, p):
    Va = alpha*air_time[i,j]   + beta*p     + gamma*r_air
    Vg = alpha*ground_base[i]  + beta*p_grd + gamma*r_grd
    return np.exp(Va)/(np.exp(Va)+np.exp(Vg))

# ============================================================
# 2. 预计算净收益矩阵（固定p=P_OPT）
# ============================================================
print(f"预计算净收益矩阵（p={P_OPT}元）...")
delta = np.zeros((I, J))   # 分配给j比纯地面多的收益
qa    = np.zeros((I, J))   # 无人机流量

for i in range(I):
    for j in range(J):
        pr        = prob_air(i, j, P_OPT)
        qa[i,j]   = demand[i] * pr
        delta[i,j] = (qa[i,j]*P_OPT + demand[i]*(1-pr)*p_grd
                      - demand[i]*p_grd)

base_revenue = sum(demand * p_grd)
print(f"基准地面收入: {base_revenue:.0f} 元/天")
print(f"当前最优解:   {CURRENT_PROFIT:.0f} 元/天")

# ============================================================
# 3. Lagrangian上界计算（给定乘子μ）
# ============================================================
def lagrangian_upper_bound(mu):
    """
    给定乘子向量mu，计算Lagrangian上界
    分解为I+J个独立子问题，O(I×J)时间
    """
    # 子问题i：每个需求节点选最优Vertiport（或不分配）
    assign_profit = 0.0
    assign        = np.full(I, -1)   # assign[i] = 分配的Vertiport索引，-1表示纯地面
    y_val         = np.zeros((I, J))

    for i in range(I):
        net_gain = delta[i,:] - mu * qa[i,:]   # 松弛后的净收益
        best_j   = int(np.argmax(net_gain))
        if net_gain[best_j] > 0:
            assign[i]         = best_j
            y_val[i, best_j]  = 1.0
            assign_profit    += net_gain[best_j]

    # 子问题j：每个Vertiport独立决定开不开（忽略预算约束）
    # 开Vertiport j的净收益 = μ_j * cap_j - bc_daily_j
    vport_profit = 0.0
    x_val        = np.zeros(J)
    for j in range(J):
        if mu[j] * capacity[j] > build_cost_daily[j]:
            x_val[j]      = 1.0
            vport_profit += mu[j]*capacity[j] - build_cost_daily[j]

    ub = base_revenue + assign_profit + vport_profit
    return ub, assign, y_val, x_val

# ============================================================
# 4. 次梯度法：迭代收紧上界
#    次梯度：g_j = cap_j*x_j - Σ_i qa_ij*y_ij
#    步长：Polyak规则 α = λ*(UB-LB) / ||g||²，λ∈(0,2)
# ============================================================
def subgradient_method(n_iter=200, lambda_init=1.0, decay=0.99):
    mu          = np.zeros(J)          # 初始乘子
    best_ub     = float('inf')
    LB          = CURRENT_PROFIT       # 下界 = 当前解
    lam         = lambda_init

    ub_history  = []
    gap_history = []

    print(f"\n次梯度法迭代（{n_iter}步）...")
    print(f"{'iter':>5}  {'上界':>10}  {'gap(%)':>8}  {'||g||':>8}  {'步长':>8}")
    print("-"*50)

    t0 = time.time()
    for it in range(n_iter):
        ub, assign, y_val, x_val = lagrangian_upper_bound(mu)

        if ub < best_ub:
            best_ub = ub

        gap = (best_ub - LB) / best_ub * 100
        ub_history.append(best_ub)
        gap_history.append(gap)

        # 次梯度
        grad = np.array([
            capacity[j]*x_val[j] - sum(qa[i,j]*y_val[i,j] for i in range(I))
            for j in range(J)
        ])
        grad_norm = np.linalg.norm(grad)

        if (it+1) % 20 == 0 or it < 5:
            print(f"{it+1:>5}  {best_ub:>10.0f}  {gap:>8.3f}%  "
                  f"{grad_norm:>8.2f}  {lam:>8.4f}")

        if grad_norm < 1e-6:
            print(f"  收敛（次梯度为零），停止")
            break

        if gap < 0.5:
            print(f"  gap < 0.5%，提前停止")
            break

        # Polyak步长
        step = lam * (ub - LB) / (grad_norm**2)
        mu   = np.maximum(0, mu - step * grad)
        lam  = lam * decay

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}秒")
    return best_ub, gap_history, ub_history

# ============================================================
# 5. 运行
# ============================================================
print("="*55)
print("Lagrangian松弛：最优性gap分析")
print("="*55)

best_ub, gap_hist, ub_hist = subgradient_method(n_iter=200)
final_gap = (best_ub - CURRENT_PROFIT) / best_ub * 100

print()
print("="*55)
print("最优性gap分析结果")
print("="*55)
print(f"当前解（下界）: {CURRENT_PROFIT:.0f} 元/天")
print(f"Lagrangian上界: {best_ub:.0f} 元/天")
print(f"最优性gap:      {final_gap:.2f}%")
print()
if final_gap < 1.0:
  
elif final_gap < 3.0:

elif final_gap < 5.0:

else:
    quality = "偏大（建议继续改进）"
print(f"解质量评估: {quality}")

print()
print("论文描述（可直接用）：")
print(f"  命题2（最优性保证）：本文算法所得解的最优性gap不超过{final_gap:.2f}%，")
print(f"  即真实最优利润至多比当前解高{final_gap:.2f}%。")
print(f"  证明方法：对容量约束做Lagrangian松弛，")
print(f"  用{len(gap_hist)}步次梯度法得到利润上界{best_ub:.0f}元/天，")
print(f"  与当前解{CURRENT_PROFIT:.0f}元/天的相对差距为{final_gap:.2f}%。")

