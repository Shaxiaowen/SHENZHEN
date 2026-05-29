"""
21_scalability.py
==================


import numpy as np
import pandas as pd
from pulp import *
import time

# ============================================================
# 1. 加载完整数据

# ============================================================
# 2. 修正后的算例规模配置 (严格对齐 300×50)
# ============================================================
SCALES = [
    {"name": "Small",  "I": 100, "J": 20, "BUDGET": 2000.0},
    {"name": "Medium", "I": 200, "J": 50, "BUDGET": 5000.0},
    {"name": "Large",  "I": 300, "J": 50, "BUDGET": 5000.0}, 
]

def build_instance(n_demand, n_vport, budget_wan, seed=0):
    """从基础数据中扩展采样，对超出部分进行空间扰动，模拟真实的分布式拓扑"""
    np.random.seed(seed)

    if n_demand <= 200:
        idx_i = np.random.choice(200, n_demand, replace=False)
    else:
                idx_i = np.concatenate([np.arange(200), np.random.choice(200, n_demand - 200, replace=True)])

    idx_j = np.random.choice(50, n_vport, replace=False)

    demand_sub = demand_df["demand"].values[idx_i % 200].astype(float)
    air_sub    = air_time_full[np.ix_(idx_i % 200, idx_j)]
    
        if n_demand > 200:
        noise = np.random.uniform(-2.0, 2.0, size=air_sub.shape)
        air_sub = np.maximum(5.0, air_sub + noise)

    bc_wan_sub   = build_cost_wan_full[idx_j]
    cap_sub      = capacity_full[idx_j]
    bc_daily_sub = bc_wan_sub * 10000 / (10 * 365)

    np.random.seed(seed + 1)
    ground_sub = np.random.normal(75.0, 15.0, n_demand).clip(30, 150)

    return {
        "demand":      demand_sub,
        "air_time":    air_sub,
        "ground_base": ground_sub,
        "bc_wan":      bc_wan_sub,
        "bc_daily":    bc_daily_sub,
        "capacity":    cap_sub,
        "budget":      budget_wan,
        "I":           n_demand,
        "J":           n_vport,
    }

def prob_air_inst(inst, i, j, p):
    Va = alpha*inst["air_time"][i,j]   + beta*p     + gamma*r_air
    Vg = alpha*inst["ground_base"][i]  + beta*p_grd + gamma*r_grd
    return np.exp(Va)/(np.exp(Va)+np.exp(Vg))

# ============================================================
# 3. 修正内层 MILP：直接在优化内部统计精准流量
# ============================================================
def solve_inner_inst(inst, p_fixed):
    I_s, J_s = inst["I"], inst["J"]
    topk_s   = np.argsort(inst["air_time"], axis=1)[:, :K]
    K_s      = min(K, J_s)

    base_rev  = inst["demand"] * p_grd
    delta_rev = np.zeros((I_s, K_s))
    qa        = np.zeros((I_s, K_s))

    for i in range(I_s):
        for k, j in enumerate(topk_s[i, :K_s]):
            pr             = prob_air_inst(inst, i, j, p_fixed)
            qa[i,k]        = inst["demand"][i] * pr
            delta_rev[i,k] = qa[i,k]*p_fixed + inst["demand"][i]*(1-pr)*p_grd - base_rev[i]

    mdl = LpProblem("scale", LpMaximize)
    x = [LpVariable(f"x{j}", cat="Binary") for j in range(J_s)]
    y = [[LpVariable(f"y{i}_{k}", cat="Binary") for k in range(K_s)]
         for i in range(I_s)]

    mdl += (sum(base_rev)
          + lpSum(delta_rev[i][k]*y[i][k] for i in range(I_s) for k in range(K_s))
          - lpSum(inst["bc_daily"][j]*x[j] for j in range(J_s)))

    mdl += lpSum(inst["bc_wan"][j]*x[j] for j in range(J_s)) <= inst["budget"]

    for i in range(I_s):
        mdl += lpSum(y[i][k] for k in range(K_s)) <= 1
        for k in range(K_s):
            mdl += y[i][k] <= x[int(topk_s[i,k])]

    for j in range(J_s):
        flow_j = lpSum(qa[i][k]*y[i][k]
                       for i in range(I_s) for k in range(K_s) if topk_s[i,k] == j)
        mdl += flow_j <= inst["capacity"][j]*x[j]

    # 大规模算例给足 300 秒，保证精确 Oracle 的有效性
    time_limit = 300 if I_s >= 300 else 120
    mdl.solve(PULP_CBC_CMD(msg=0, timeLimit=time_limit))
    
    if LpStatus[mdl.status] not in ["Optimal", "Not Solved"]:
        return None

        true_air_total = sum(qa[i, k] for i in range(I_s) for k in range(K_s) if value(y[i][k]) is not None and value(y[i][k]) > 0.5)

    return {
        "profit":    value(mdl.objective),
        "open":      [j for j in range(J_s) if value(x[j]) > 0.5],
        "air_total": true_air_total
    }

def golden_search_inst(inst):
    lo, hi = 8.0, 60.0
    history = []

    m1 = round(hi - PHI*(hi-lo), 1)
    m2 = round(lo + PHI*(hi-lo), 1)
    r1 = solve_inner_inst(inst, m1)
    r2 = solve_inner_inst(inst, m2)
    if r1: history.append({**r1, "p": m1})
    if r2: history.append({**r2, "p": m2})

    for _ in range(30):
        if hi - lo < TOL:
            break
        if r1 and r2:
            if r1["profit"] < r2["profit"]:
                lo=m1; m1,r1=m2,r2
                m2=round(lo+PHI*(hi-lo),1); r2=solve_inner_inst(inst, m2)
                if r2: history.append({**r2, "p": m2})
            else:
                hi=m2; m2,r2=m1,r1
                m1=round(hi-PHI*(hi-lo),1); r1=solve_inner_inst(inst, m1)
                if r1: history.append({**r1, "p": m1})
        elif r1:
            hi=m2; m2,r2=m1,r1
            m1=round(hi-PHI*(hi-lo),1); r1=solve_inner_inst(inst, m1)
            if r1: history.append({**r1, "p": m1})
        else:
            break

    best = max(history, key=lambda r: r["profit"])
    return best, len(history)

# ============================================================
# 4. 执行与对比
# ============================================================
scale_results = []
print("="*60)
print("多规模算例测试系统 (精确修正版)")
print("="*60)

for scale in SCALES:
    print(f"\n正在计算: {scale['name']} ({scale['I']}节点 × {scale['J']}候选体)...")
    inst = build_instance(scale["I"], scale["J"], scale["BUDGET"], seed=42)

    t0 = time.time()
    best, n_iter = golden_search_inst(inst)
    elapsed = time.time() - t0

    result = {
        "name":       scale["name"],
        "I":          scale["I"],
        "J":          scale["J"],
        "p_opt":      best["p"],
        "profit":     best["profit"],
        "n_vport":    len(best["open"]),
        "n_iter":     n_iter,
        "time_sec":   elapsed,
        "air_pct":    best["air_total"] / inst["demand"].sum() * 100,
    }
    scale_results.append(result)

print()
print("="*78)
print("Table 4：多规模算例求解结果 (Table 4: Computational Performance across Scales)")
print("="*78)
print(f"  {'Scale':<10} {'Nodes(I)':>8} {'Vports(J)':>10} {'Price(p*)':>9} {'Profit':>12} {'Open':>6} {'UAV %':>8} {'Iter':>5} {'Time(s)':>8}")
print("  "+"-"*82)

for r in scale_results:
    print(f"  {r['name']:<10} {r['I']:>8d} {r['J']:>10d} {r['p_opt']:>8.1f}元 {r['profit']:>12.0f} {r['n_vport']:>6d} {r['air_pct']:>7.1f}% {r['n_iter']:>5d} {r['time_sec']:>8.1f}")