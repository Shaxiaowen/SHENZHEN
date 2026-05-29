"""
01_main_solver.py
==================
主求解器：参数化双层分解算法（Algorithm 1）
外层：黄金分割搜索
内层：混合整数线性规划（MILP）
"""

import numpy as np
from pulp import *

# ============================================================
# 黄金分割比例
PHI      = (np.sqrt(5) - 1) / 2
n_theory = int(np.ceil(np.log(TOL/(P_MAX-P_MIN))/np.log(1-PHI))) + 2

# ============================================================
# Logit选择概率（式17）
# ============================================================
def prob_air(i, j, p, air_time, ground_base):
    """
    需求节点i选择经Vertiport j的无人机配送概率
    Va = α*t_air[i,j] + β*p + γ*r_air
    Vg = α*t_grd[i]   + β*p_grd + γ*r_grd
    P_ia = exp(Va) / (exp(Va) + exp(Vg))
    """
    Va = alpha * air_time[i, j]   + beta * p     + gamma * r_air
    Vg = alpha * ground_base[i]   + beta * p_grd + gamma * r_grd
    return np.exp(Va) / (np.exp(Va) + np.exp(Vg))

# ============================================================
# 内层MILP（Algorithm 2）
# 固定定价p，求最优选址-分配方案
# ============================================================
def solve_inner(p_fixed, demand, air_time, ground_base,
                build_cost_wan, build_cost_daily, capacity,
                topk, I, J, K, BUDGET_WAN, timelimit=60):
    """
    内层MILP：固定p，求解选址-分配问题
    目标：max Σ基准地面收入 + Σ无人机增量收入 - Σ日摊销成本
    约束：预算、单分配、逻辑耦合、容量
    """
    # 预计算流量和边际收益（p固定后线性化）
    base_rev  = demand * p_grd
    delta_rev = np.zeros((I, K))   # ΔR_ik(p) = q_ik*(p-p_grd)
    qa        = np.zeros((I, K))   # q_ik = d_i * P_ia(κ_i^k, p)

    for i in range(I):
        for k, j in enumerate(topk[i]):
            pr             = prob_air(i, j, p_fixed, air_time, ground_base)
            qa[i, k]       = demand[i] * pr
            delta_rev[i,k] = qa[i,k] * (p_fixed - p_grd)

    # 构建MILP
    mdl = LpProblem("inner_milp", LpMaximize)
    x = [LpVariable(f"x{j}", cat="Binary") for j in range(J)]
    y = [[LpVariable(f"y{i}_{k}", cat="Binary") for k in range(K)]
         for i in range(I)]

    # 目标函数（式11 → 参数化后的式34）
    mdl += (sum(base_rev)
          + lpSum(delta_rev[i][k]*y[i][k] for i in range(I) for k in range(K))
          - lpSum(build_cost_daily[j]*x[j] for j in range(J)))

    # 预算约束（式13/35）
    mdl += lpSum(build_cost_wan[j]*x[j] for j in range(J)) <= BUDGET_WAN

    # 单分配约束（式14/36）+ 逻辑耦合约束（式15/37）
    for i in range(I):
        mdl += lpSum(y[i][k] for k in range(K)) <= 1
        for k in range(K):
            mdl += y[i][k] <= x[int(topk[i][k])]

    # 容量约束（式16/38，p固定后线性化）
    for j in range(J):
        flow_j = lpSum(qa[i][k]*y[i][k]
                       for i in range(I) for k in range(K)
                       if topk[i][k] == j)
        mdl += flow_j <= capacity[j] * x[j]

    # 求解
    mdl.solve(PULP_CBC_CMD(msg=0, timeLimit=timelimit))

    if LpStatus[mdl.status] != "Optimal":
        return None

    open_v = [j for j in range(J) if value(x[j]) > 0.5]
    assign = {}
    for i in range(I):
        for k in range(K):
            if value(y[i][k]) is not None and value(y[i][k]) > 0.5:
                assign[i] = int(topk[i][k])
                break

    return {
        "p":      p_fixed,
        "profit": value(mdl.objective),
        "open":   open_v,
        "assign": assign,
    }

# ============================================================
# 外层黄金分割搜索（Algorithm 1）
# 理论依据：命题1'保证Π*(p)严格单峰
# 收敛条件：(C1)单峰性 (C2)探测点利润不相等 (C3)Oracle精度
# ============================================================
def golden_section_search(demand, air_time, ground_base,
                           build_cost_wan, build_cost_daily, capacity,
                           topk, I, J, K, BUDGET_WAN,
                           p_min=P_MIN, p_max=P_MAX, tol=TOL,
                           timelimit=60):
    """
    外层黄金分割搜索
    每次迭代区间缩减比例：1-φ ≈ 0.382
    理论迭代上界：n* = ceil(log(ε/L0)/log(1-φ)) + 2
    """
    lo, hi   = p_min, p_max
    history  = []

     r1 = solve_inner(m1, demand, air_time, ground_base,
                     build_cost_wan, build_cost_daily, capacity,
                     topk, I, J, K, BUDGET_WAN, timelimit)
    r2 = solve_inner(m2, demand, air_time, ground_base,
                     build_cost_wan, build_cost_daily, capacity,
                     topk, I, J, K, BUDGET_WAN, timelimit)

    if r1: history.append(r1)
    if r2: history.append(r2)

    # 黄金分割迭代
    for _ in range(30):
        if hi - lo < tol:
            break

        if r1 and r2:
            if r1["profit"] < r2["profit"]:
                # 最优点在右半区间 [m1, hi]
                lo = m1; m1, r1 = m2, r2
                m2 = round(lo + PHI*(hi-lo), 1)
                r2 = solve_inner(m2, demand, air_time, ground_base,
                                 build_cost_wan, build_cost_daily, capacity,
                                 topk, I, J, K, BUDGET_WAN, timelimit)
                if r2: history.append(r2)
            else:
                # 最优点在左半区间 [lo, m2]
                hi = m2; m2, r2 = m1, r1
                m1 = round(hi - PHI*(hi-lo), 1)
                r1 = solve_inner(m1, demand, air_time, ground_base,
                                 build_cost_wan, build_cost_daily, capacity,
                                 topk, I, J, K, BUDGET_WAN, timelimit)
                if r1: history.append(r1)
        elif r1:
            hi = m2; m2, r2 = m1, r1
            m1 = round(hi - PHI*(hi-lo), 1)
            r1 = solve_inner(m1, demand, air_time, ground_base,
                             build_cost_wan, build_cost_daily, capacity,
                             topk, I, J, K, BUDGET_WAN, timelimit)
            if r1: history.append(r1)
        else:
            break

    best = max(history, key=lambda r: r["profit"])
    return best, history
