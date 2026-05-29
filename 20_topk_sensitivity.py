"""
20_topk_sensitivity.py
=======================
TopK敏感性分析：K=3/5/8/10/ALL
目的：量化TopK近似误差，为论文提供"近似有据可查"的依据

结果用于：
  1. 论文Section 5说明K=5的选择依据
  2. Table 3：不同K值下的解质量和求解时间对比
"""

import numpy as np
import pandas as pd
from pulp import *
import time

# ============================================================
# 数据加载和参数（与16_final_solver.py完全一致）
# ============================================================
demand_df = pd.read_csv("data/demand_nodes.csv")
vport_df  = pd.read_csv("data/vertiport_selected.csv")
air_time  = np.load("data/air_time_correct.npy")

I = len(demand_df)
J = len(vport_df)
demand = demand_df["demand"].values.astype(float)


np.random.seed(42)

def prob_air(i, j, p):
    Va = alpha * air_time[i, j]  + beta * p     + gamma * r_air
    Vg = alpha * ground_base[i]  + beta * p_grd + gamma * r_grd
    return np.exp(Va) / (np.exp(Va) + np.exp(Vg))

# ============================================================
# 内层MILP（K可变版）
# ============================================================
def solve_milp_topk(p_fixed, K):
    topk_k = np.argsort(air_time, axis=1)[:, :K]

    base_rev  = demand * p_grd
    delta_rev = np.zeros((I, K))
    qa        = np.zeros((I, K))

    for i in range(I):
        for k, j in enumerate(topk_k[i]):
            pr             = prob_air(i, j, p_fixed)
            qa[i, k]       = demand[i] * pr
            delta_rev[i,k] = qa[i,k]*p_fixed + demand[i]*(1-pr)*p_grd - base_rev[i]

    mdl = LpProblem(f"milp_k{K}", LpMaximize)
    x = [LpVariable(f"x{j}", cat="Binary") for j in range(J)]
    y = [[LpVariable(f"y{i}_{k}", cat="Binary") for k in range(K)]
         for i in range(I)]

    mdl += (sum(base_rev)
          + lpSum(delta_rev[i][k]*y[i][k] for i in range(I) for k in range(K))
          - lpSum(build_cost_daily[j]*x[j] for j in range(J)))

    mdl += lpSum(build_cost_wan[j]*x[j] for j in range(J)) <= BUDGET_WAN

    for i in range(I):
        mdl += lpSum(y[i][k] for k in range(K)) <= 1
        for k in range(K):
            mdl += y[i][k] <= x[int(topk_k[i][k])]

    for j in range(J):
        flow_j = lpSum(qa[i][k]*y[i][k]
                       for i in range(I) for k in range(K)
                       if topk_k[i][k] == j)
        mdl += flow_j <= capacity[j]*x[j]

    mdl.solve(PULP_CBC_CMD(msg=0, timeLimit=120))

    if LpStatus[mdl.status] != "Optimal":
        return None

    profit = value(mdl.objective)
    open_v = [j for j in range(J) if value(x[j]) > 0.5]
    n_vars = I * K + J   # 决策变量数

    return {
        "K":        K,
        "profit":   profit,
        "n_open":   len(open_v),
        "open":     open_v,
        "n_vars":   n_vars,
    }

# ============================================================
# 运行不同K值
# ============================================================
K_list = [3, 5, 8, 10, J]   # J=50即全量，作为精确基准
results = []

print("="*60)
print(f"TopK敏感性分析  固定p={P_FIXED}元")
print("="*60)

for K in K_list:
    label = f"K={K}" if K < J else f"K=ALL({J})"
    print(f"\n{label} 运行中...")
    t0 = time.time()
    res = solve_milp_topk(P_FIXED, K)
    elapsed = time.time() - t0

    if res:
        res["time_sec"] = elapsed
        res["label"]    = label
        results.append(res)
        print(f"  利润={res['profit']:.0f}  开{res['n_open']}个Vertiport  "
              f"变量数={res['n_vars']}  耗时={elapsed:.0f}秒")
    else:
        print(f"  求解失败")

# ============================================================
# 输出对比表
# ============================================================
print()
print("="*68)
print("Table 3：TopK敏感性分析（固定p=45.7元）")
print("="*68)
