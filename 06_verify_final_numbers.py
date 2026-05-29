"""
06_verify_final_numbers.py
===========================
 

import numpy as np
import json
from pulp import *

def verify_and_save(demand, air_time, ground_base,
                    build_cost_wan, build_cost_daily, capacity,
                    topk, I, J, K, BUDGET_WAN,
                    p_opt, alpha, beta, gamma,
                    p_grd, r_air, r_grd,
                    save_path="data/final_assign.json",
                    timelimit=300):
       # 重用主求解器的solve_inner函数
    from pulp import LpProblem, LpMaximize, LpVariable, lpSum, value, LpStatus, PULP_CBC_CMD

    base_rev  = demand * p_grd
    delta_rev = np.zeros((I, K))
    qa        = np.zeros((I, K))

    for i in range(I):
        for k, j in enumerate(topk[i]):
            Va = alpha*air_time[i,j] + beta*p_opt + gamma*r_air
            Vg = alpha*ground_base[i] + beta*p_grd + gamma*r_grd
            pr = np.exp(Va)/(np.exp(Va)+np.exp(Vg))
            qa[i,k]        = demand[i] * pr
            delta_rev[i,k] = qa[i,k] * (p_opt - p_grd)

    mdl = LpProblem("verify", LpMaximize)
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

    # 用精确Logit公式重算流量（关键：不用MILP的qa变量）
    air_total = 0.0
    grd_total = 0.0
    for i in range(I):
        if i in assign:
            j  = assign[i]
            Va = alpha*air_time[i,j] + beta*p_opt + gamma*r_air
            Vg = alpha*ground_base[i] + beta*p_grd + gamma*r_grd
            pr = np.exp(Va)/(np.exp(Va)+np.exp(Vg))
            air_total += demand[i] * pr
            grd_total += demand[i] * (1 - pr)
        else:
            grd_total += demand[i]

    total = demand.sum()
    assert abs(air_total + grd_total - total) < 1e-3, \
        f"流量不守恒：{air_total:.0f}+{grd_total:.0f}≠{total:.0f}"

    # 保存分配结果（供地图代码使用）
    json.dump({str(k): v for k, v in assign.items()},
              open(save_path, "w"))

    return {
        "profit":      value(mdl.objective),
        "open":        open_v,
        "assign":      assign,
        "air_total":   air_total,
        "grd_total":   grd_total,
        "total":       total,
        "air_pct":     air_total/total*100,
        "cost_wan":    sum(build_cost_wan[j] for j in open_v),
        "cost_daily":  sum(build_cost_daily[j] for j in open_v),
    }
