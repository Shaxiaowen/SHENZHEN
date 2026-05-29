"""
19_algorithm_comparison.py
===========================
算法性能对比：黄金分割 vs 均匀扫描
论文 Table 2 的数据来源
"""

import numpy as np
import pandas as pd
from pulp import *
import time

# ============================================================
# 1. 加载数据（与16_final_solver.py完全一致）
# 2. 参数（与16_final_solver.py完全一致）
# topk = np.argsort(air_time, axis=1)[:, :K]

def prob_air(i, j, p):
    Va = alpha * air_time[i, j]  + beta * p     + gamma * r_air
    Vg = alpha * ground_base[i]  + beta * p_grd + gamma * r_grd
    return np.exp(Va) / (np.exp(Va) + np.exp(Vg))

# ============================================================
# 3. 内层MILP（与16_final_solver.py完全一致）
# ============================================================
def solve_inner(p_fixed):
    base_rev  = demand * p_grd
    delta_rev = np.zeros((I, K))
    qa        = np.zeros((I, K))

    for i in range(I):
        for k, j in enumerate(topk[i]):
            pr             = prob_air(i, j, p_fixed)
            qa[i, k]       = demand[i] * pr
            delta_rev[i,k] = qa[i,k]*p_fixed + demand[i]*(1-pr)*p_grd - base_rev[i]

    mdl = LpProblem("inner", LpMaximize)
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
            mdl += y[i][k] <= x[int(topk[i][k])]

    for j in range(J):
        flow_j = lpSum(qa[i][k]*y[i][k]
                       for i in range(I) for k in range(K) if topk[i][k]==j)
        mdl += flow_j <= capacity[j]*x[j]

    mdl.solve(PULP_CBC_CMD(msg=0, timeLimit=60))
    if LpStatus[mdl.status] != "Optimal":
        return None

    open_v = [j for j in range(J) if value(x[j]) > 0.5]
    assign = {}
    for i in range(I):
        for k in range(K):
            if value(y[i][k]) is not None and value(y[i][k]) > 0.5:
                assign[i] = int(topk[i][k])
                break

    return {"p": p_fixed, "profit": value(mdl.objective),
            "open": open_v, "assign": assign}

# ============================================================
# 4. 方法1：黄金分割搜索
# ============================================================
def run_golden_search():
    lo, hi = P_MIN, P_MAX
    history = []
    m1 = round(hi - PHI*(hi-lo), 1)
    m2 = round(lo + PHI*(hi-lo), 1)
    r1 = solve_inner(m1);  r2 = solve_inner(m2)
    if r1: history.append(r1)
    if r2: history.append(r2)

    for _ in range(25):
        if hi - lo < TOL:
            break
        if r1 and r2:
            if r1["profit"] < r2["profit"]:
                lo=m1; m1,r1=m2,r2
                m2=round(lo+PHI*(hi-lo),1); r2=solve_inner(m2)
                if r2: history.append(r2)
            else:
                hi=m2; m2,r2=m1,r1
                m1=round(hi-PHI*(hi-lo),1); r1=solve_inner(m1)
                if r1: history.append(r1)
        elif r1:
            hi=m2; m2,r2=m1,r1
            m1=round(hi-PHI*(hi-lo),1); r1=solve_inner(m1)
            if r1: history.append(r1)
        else:
            break

    best = max(history, key=lambda r: r["profit"])
    return best, len(history)

# ============================================================
# 5. 方法2/3：均匀扫描
# ============================================================
def run_uniform_scan(step):
    p_grid = np.arange(P_MIN, P_MAX + step/2, step)
    results = []
    for p in p_grid:
        r = solve_inner(round(p, 1))
        if r:
            results.append(r)
            print(f"    p={p:.1f}  利润={r['profit']:.0f}  开{len(r['open'])}个Vertiport")
    best = max(results, key=lambda r: r["profit"])
    return best, len(p_grid)

# ============================================================
# 6. 运行三种方法
# ============================================================
all_results = []

print("="*60)
print("方法1：黄金分割搜索")
print("="*60)
t0 = time.time()
best_gs, n_gs = run_golden_search()
t_gs = time.time() - t0
all_results.append({
    "method": "黄金分割（本文）",
    "n_calls": n_gs,
    "time_sec": t_gs,
    "profit": best_gs["profit"],
    "p_opt": best_gs["p"],
    "n_vport": len(best_gs["open"]),
})
print(f"完成：p*={best_gs['p']:.1f}元，利润={best_gs['profit']:.0f}，{n_gs}次MILP，{t_gs:.0f}秒")

print()
print("="*60)
print("方法2：均匀扫描（步长5元）")
print("="*60)
t0 = time.time()
best_u5, n_u5 = run_uniform_scan(step=5.0)
t_u5 = time.time() - t0
all_results.append({
    "method": "均匀扫描（步长5元）",
    "n_calls": n_u5,
    "time_sec": t_u5,
    "profit": best_u5["profit"],
    "p_opt": best_u5["p"],
    "n_vport": len(best_u5["open"]),
})
print(f"完成：p*={best_u5['p']:.1f}元，利润={best_u5['profit']:.0f}，{n_u5}次MILP，{t_u5:.0f}秒")

print()
print("="*60)
print("方法3：均匀扫描（步长2元）")
print("="*60)
t0 = time.time()
best_u2, n_u2 = run_uniform_scan(step=2.0)
t_u2 = time.time() - t0
all_results.append({
    "method": "均匀扫描（步长2元）",
    "n_calls": n_u2,
    "time_sec": t_u2,
    "profit": best_u2["profit"],
    "p_opt": best_u2["p"],
    "n_vport": len(best_u2["open"]),
})
print(f"完成：p*={best_u2['p']:.1f}元，利润={best_u2['profit']:.0f}，{n_u2}次MILP，{t_u2:.0f}秒")

