"""
02_lagrangian.py
=================
Algorithm 3：Lagrangian松弛次梯度法
对容量约束施加松弛，得到内层MILP利润上界
用于认证内层选址方案的最优性gap（式52）
"""

import numpy as np

def lagrangian_upper_bound(mu, demand, air_time, ground_base,
                            delta_rev, qa, build_cost_daily, capacity,
                            I, J, K, topk, p_grd):
    """
    给定乘子向量mu，计算Lagrangian上界（式42）
    分解为I+J个独立子问题，复杂度O(I*K + J)

    子问题i：选使(ΔR_ik - μ_j * q_ik)最大的Vertiport（式5e）
    子问题j：若μ_j*Cap_j > bc_daily_j则开放（式5f）
    """
    base_rev_total = np.sum(demand) * p_grd

    # 子问题i：需求节点独立分配
    assign_profit = 0.0
    y_val = np.zeros((I, K))
    for i in range(I):
        net_gain = delta_rev[i, :] - mu[topk[i]] * qa[i, :]
        best_k   = int(np.argmax(net_gain))
        if net_gain[best_k] > 0:
            y_val[i, best_k]  = 1.0
            assign_profit    += net_gain[best_k]

    # 子问题j：Vertiport独立开关
    vport_profit = 0.0
    x_val = np.zeros(J)
    for j in range(J):
        if mu[j] * capacity[j] > build_cost_daily[j]:
            x_val[j]      = 1.0
            vport_profit += mu[j]*capacity[j] - build_cost_daily[j]

    ub = base_rev_total + assign_profit + vport_profit
    return ub, x_val, y_val

def subgradient_method(demand, air_time, ground_base,
                        delta_rev, qa, build_cost_daily, capacity,
                        topk, I, J, K, p_grd,
                        pi_lb, n_iter=200, lambda0=1.0, decay=0.99):
    """
    Polyak步长次梯度法求解对偶问题（式5c）

    次梯度：g_j = Cap_j*x_j - Σ_i q_ik*y_ik（式5g）
    步长：α = λ*(UB-LB)/||g||²（Polyak规则，式5h）
    乘子更新：μ_j ← max(0, μ_j - α*g_j)

    参数：
        pi_lb   : 下界（Algorithm 1所得利润）
        n_iter  : 最大迭代次数
        lambda0 : 初始步长参数
        decay   : 步长指数衰减率
    """
    mu       = np.zeros(J)
    best_ub  = float('inf')
    lam      = lambda0
    ub_hist  = []
    gap_hist = []

    for t in range(n_iter):
        ub, x_val, y_val = lagrangian_upper_bound(
            mu, demand, air_time, ground_base,
            delta_rev, qa, build_cost_daily, capacity,
            I, J, K, topk, p_grd
        )

        if ub < best_ub:
            best_ub = ub

        gap = (best_ub - pi_lb) / best_ub * 100
        ub_hist.append(best_ub)
        gap_hist.append(gap)

        # 提前终止条件
        if gap < 0.5:
            break

        # 次梯度（容量约束的松弛量，式5g）
        grad = np.zeros(J)
        for j in range(J):
            flow_j = sum(qa[i][k] * y_val[i][k]
                         for i in range(I) for k in range(K)
                         if topk[i][k] == j)
            grad[j] = capacity[j]*x_val[j] - flow_j

        grad_norm = np.linalg.norm(grad)
        if grad_norm < 1e-6:
            break

        # Polyak步长更新（式5h）
        step = lam * (ub - pi_lb) / (grad_norm**2)
        mu   = np.maximum(0, mu - step * grad)
        lam  = lam * decay

    return best_ub, gap_hist, ub_hist
