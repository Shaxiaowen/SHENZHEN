"""
04_scalability.py
==================
多规模算例：小(100×20) / 中(200×50) / 大(300×50)
论文Table 5数据来源

验证：外层迭代次数与问题规模无关（命题1推论）
"""

import numpy as np

def build_instance(air_time_full, demand_full, build_cost_wan_full,
                   capacity_full, n_demand, n_vport, budget_wan, seed=42):
    """
    从完整数据中采样构建指定规模的算例

    参数：
        n_demand  : 需求节点数
        n_vport   : 候选Vertiport数
        budget_wan: 预算上限（万元）
        seed      : 随机种子（保证可重复）

    返回：包含该规模所有参数的字典
    """
    np.random.seed(seed)

    # 采样需求节点（超过原始规模时允许重复采样）
    idx_i = np.random.choice(len(demand_full), n_demand, replace=(n_demand > len(demand_full)))
    idx_j = np.random.choice(len(build_cost_wan_full), n_vport, replace=False)

    demand_sub   = demand_full[idx_i % len(demand_full)].astype(float)
    air_sub      = air_time_full[np.ix_(idx_i % len(demand_full), idx_j)]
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

# 三个规模配置
SCALES = [
    {"name": "Small",  "I": 100, "J": 20, "BUDGET": 2000.0},
    {"name": "Medium", "I": 200, "J": 50, "BUDGET": 5000.0},
    {"name": "Large",  "I": 300, "J": 50, "BUDGET": 5000.0},
]
