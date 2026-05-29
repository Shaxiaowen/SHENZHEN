"""
03_algorithm_comparison.py
===========================
算法性能对比：黄金分割 vs 均匀扫描
论文Table 3数据来源

对比指标：MILP调用次数、最优定价、日利润、相对差距
"""

import numpy as np
import time

def run_uniform_scan(step, demand, air_time, ground_base,
                     build_cost_wan, build_cost_daily, capacity,
                     topk, I, J, K, BUDGET_WAN,
                     p_min=8.0, p_max=60.0, timelimit=60,
                     solve_inner_fn=None):
    """
    均匀扫描基准算法
    在[p_min, p_max]以step为步长遍历所有候选定价
    无任何结构利用，纯暴力搜索

    参数：
        step          : 扫描步长（元）
        solve_inner_fn: 内层MILP求解函数（与Algorithm 1共用）
    """
    p_grid  = np.arange(p_min, p_max + step/2, step)
    results = []

    for p in p_grid:
        r = solve_inner_fn(round(p, 1), demand, air_time, ground_base,
                           build_cost_wan, build_cost_daily, capacity,
                           topk, I, J, K, BUDGET_WAN, timelimit)
        if r:
            results.append(r)

    best = max(results, key=lambda r: r["profit"])
    return best, len(p_grid)
