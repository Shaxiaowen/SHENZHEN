"""
07_oracle_verification.py
==========================

import numpy as np
import time

def verify_oracle_accuracy(test_prices, demand, air_time, ground_base,
                            build_cost_wan, build_cost_daily, capacity,
                            topk, I, J, K, BUDGET_WAN,
                            solve_inner_fn,
                            timelimit_short=60,
                            timelimit_long=300):
    """
    对指定定价点分别用短/长时间限制求解，对比结果差异

       results = {}
    print(f"{'p':>6}  {'短时利润':>12}  {'长时利润':>12}  {'差值':>8}  {'差值%':>7}  "
          f"{'短时耗时':>8}  {'长时耗时':>8}")
    print("-" * 70)

    for p in test_prices:
        # 短时间限制
        t0   = time.time()
        r_s  = solve_inner_fn(p, demand, air_time, ground_base,
                               build_cost_wan, build_cost_daily, capacity,
                               topk, I, J, K, BUDGET_WAN, timelimit_short)
        t_s  = time.time() - t0

        # 长时间限制
        t0   = time.time()
        r_l  = solve_inner_fn(p, demand, air_time, ground_base,
                               build_cost_wan, build_cost_daily, capacity,
                               topk, I, J, K, BUDGET_WAN, timelimit_long)
        t_l  = time.time() - t0

        if r_s and r_l:
            diff     = r_l["profit"] - r_s["profit"]
            diff_pct = diff / r_l["profit"] * 100
            results[p] = {"short": r_s, "long": r_l,
                          "diff": diff, "diff_pct": diff_pct}
            print(f"{p:>6.1f}  {r_s['profit']:>12.0f}  {r_l['profit']:>12.0f}  "
                  f"{diff:>8.0f}  {diff_pct:>6.3f}%  {t_s:>7.0f}s  {t_l:>7.0f}s")

    # 汇总
    max_diff = max(abs(v["diff"]) for v in results.values())
    print(f"\n最大绝对差值: {max_diff:.0f} 元/天")
    if max_diff > 500:
        print("→ 存在显著Oracle近似误差，是实际迭代超过理论上界的原因（注记3）")
    else:
        print("→ Oracle近似误差可忽略")

    return results


