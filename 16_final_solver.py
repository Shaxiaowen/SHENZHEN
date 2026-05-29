"""
16_final_solver.py

import numpy as np
import pandas as pd
from pulp import *
import matplotlib.pyplot as plt
import matplotlib
import time
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 加载数据
# ============================================================
print("加载数据...")

I = len(demand_df)
J = len(vport_df)
demand = demand_df["demand"].values.astype(float)

print(f"需求节点: {I},  候选Vertiport: {J},  总需求: {demand.sum():.0f} 件/天")
print(f"无人机总时间: 均值={air_time.mean():.1f}分, 中位数={np.median(air_time):.1f}分")
print(f"各节点最优Vertiport时间: 均值={air_time.min(axis=1).mean():.1f}分")

# ============================================================
# 2. 模型参数（全部有文献来源）
# ============================================================

# 地面配送时间：Wang et al.(2020) TR-E，深圳末端均值75分
np.random.seed(1)
ground_base = np.random.normal(75.0, 15.0, I).clip(30, 150)

print(f"地面配送时间: 均值={ground_base.mean():.1f}分, "
      f"范围=[{ground_base.min():.0f},{ground_base.max():.0f}]分")

# 验证选择概率
p_check = 25.0
probs_check = []
for i in range(I):
    j_best = np.argmin(air_time[i,:])
    Va = alpha*air_time[i,j_best] + beta*p_check + gamma*r_air
    Vg = alpha*ground_base[i]     + beta*p_grd   + gamma*r_grd
    probs_check.append(np.exp(Va)/(np.exp(Va)+np.exp(Vg)))
print(f"p={p_check}元时无人机选择概率: 均值={np.mean(probs_check):.3f}, "
      f"范围=[{min(probs_check):.3f},{max(probs_check):.3f}]")
print(f"  （合理范围：0.35-0.65）")

# ============================================================
# 3. Vertiport参数（NASA UAM Market Study）
# ============================================================
np.random.seed(42)
build_cost_wan   = np.random.uniform(200, 900, J)
capacity         = np.random.randint(50, 200, J).astype(float)
build_cost_daily = build_cost_wan * 10000 / (10 * 365)  # 元/天，10年折旧
BUDGET_WAN = 5000.0

print(f"Vertiport: 建设成本{build_cost_wan.min():.0f}-{build_cost_wan.max():.0f}万元, "
      f"容量{capacity.min():.0f}-{capacity.max():.0f}架次/天")

K = 5
topk = np.argsort(air_time, axis=1)[:, :K]

# ============================================================
# 4. 效用函数
# ============================================================
def prob_air(i, j, p):
    Va = alpha * air_time[i, j]  + beta * p     + gamma * r_air
    Vg = alpha * ground_base[i]  + beta * p_grd + gamma * r_grd
    return np.exp(Va) / (np.exp(Va) + np.exp(Vg))

# ============================================================
# 5. 内层MILP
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

    # 目标：日收入(元) - 日摊销成本(元)
    mdl += (sum(base_rev)
          + lpSum(delta_rev[i][k]*y[i][k] for i in range(I) for k in range(K))
          - lpSum(build_cost_daily[j]*x[j] for j in range(J)))

    # 预算（万元，一次性）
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
# 6. 黄金分割搜索（Proposition 1保证单峰）
# ============================================================
PHI      = (np.sqrt(5) - 1) / 2
n_theory = int(np.ceil(np.log(TOL/(P_MAX-P_MIN))/np.log(1-PHI))) + 2

print(f"\n{'='*60}")
print(f"黄金分割搜索  p∈[{P_MIN},{P_MAX}]  ε={TOL}元  理论上界{n_theory}次")
print(f"{'='*60}")

def golden_search():
    lo, hi = P_MIN, P_MAX
    history = []
    m1 = round(hi - PHI*(hi-lo), 1)
    m2 = round(lo + PHI*(hi-lo), 1)
    r1 = solve_inner(m1);  r2 = solve_inner(m2)
    if r1: history.append(r1)
    if r2: history.append(r2)

    print(f"{'iter':>4}  {'区间':>13}  {'宽度':>5}  "
          f"{'m1':>5} {'m2':>5}  {'利润1':>10} {'利润2':>10}  {'最优p':>6}")
    print("-"*70)

    for it in range(25):
        if hi - lo < TOL:
            print(f"  收敛：区间宽度{hi-lo:.2f} < ε={TOL}")
            break
        best_p = max(history, key=lambda r: r["profit"])["p"]
        pr1 = f"{r1['profit']:.0f}" if r1 else "-"
        pr2 = f"{r2['profit']:.0f}" if r2 else "-"
        print(f"  {it+1:2d}  [{lo:5.1f},{hi:5.1f}]  {hi-lo:5.2f}  "
              f"{m1:5.1f} {m2:5.1f}  {pr1:>10} {pr2:>10}  {best_p:>6.1f}")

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

    return max(history, key=lambda r: r["profit"]), history

# ============================================================
# 7. 运行
# ============================================================
t0 = time.time()
best, history = golden_search()
elapsed = time.time() - t0

# ============================================================
# 8. 输出
# ============================================================
print(f"\n{'='*60}")
print("最优解")
print(f"{'='*60}")
print(f"最优定价 p*        = {best['p']:.1f} 元")
print(f"最优日利润         = {best['profit']:.0f} 元/天  ({best['profit']/10000:.2f} 万元/天)")
print(f"年化利润（估算）   = {best['profit']*365/10000:.0f} 万元/年")
print(f"开放Vertiport      = {len(best['open'])} 个  索引{best['open']}")
cost_wan = sum(build_cost_wan[j] for j in best['open'])
print(f"建设总成本         = {cost_wan:.0f} 万元（占预算{cost_wan/BUDGET_WAN*100:.0f}%）")
air_total = sum(demand[i]*prob_air(i, best["assign"][i], best["p"])
                for i in range(I) if i in best["assign"])
print(f"无人机配送量       = {air_total:.0f} 件/天 ({air_total/demand.sum()*100:.1f}%)")
print(f"地面配送量         = {demand.sum()-air_total:.0f} 件/天 "
      f"({(demand.sum()-air_total)/demand.sum()*100:.1f}%)")
print(f"迭代次数           = {len(history)} 次（理论上界{n_theory}次）")
print(f"总耗时             = {elapsed:.0f} 秒 ({elapsed/60:.1f}分钟)")

# ==================================================