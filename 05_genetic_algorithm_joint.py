"""
05_genetic_algorithm_joint.py
==============================
联合优化遗传算法（GA）：同时优化定价p和选址x
论文Table 6数据来源

染色体设计：
  前J位  : Vertiport开关（连续[0,1]，>0.5则开放）
  第J+1位: 定价编码（连续[0,1]，映射到P_CANDIDATES）

修正审稿人意见：GA应在完整联合空间(x,y,p)中优化，
不能固定p后再寻优选址（否则是不公平对比）
"""

import numpy as np

# 定价候选集（步长2元，与均匀扫描基准一致）
P_CANDIDATES = np.arange(8.0, 61.0, 2.0)
N_PRICE      = len(P_CANDIDATES)   # 27个候选定价

def decode(chromosome, J):
    """
    解码染色体 → (open_set, p_val)
    前J位 > 0.5 则对应Vertiport开放
    第J+1位映射到P_CANDIDATES的索引
    """
    x_bits   = chromosome[:J]
    p_cont   = chromosome[J]
    p_idx    = int(round(p_cont * (N_PRICE - 1)))
    p_idx    = np.clip(p_idx, 0, N_PRICE - 1)
    p_val    = P_CANDIDATES[p_idx]
    open_set = [j for j in range(J) if x_bits[j] > 0.5]
    return open_set, p_val

def fitness_joint(chromosome, demand, air_time, ground_base,
                   build_cost_wan, build_cost_daily, capacity,
                   J, BUDGET_WAN,
                   alpha, beta, gamma, p_grd, r_air, r_grd):
    """
    联合适应度函数：同时评估选址和定价
    含容量软约束惩罚（防止超容量方案被选中）
    """
    open_set, p_val = decode(chromosome, J)

    if not open_set:
        return float(np.sum(demand) * p_grd)

    if sum(build_cost_wan[j] for j in open_set) > BUDGET_WAN:
        return -np.inf

    revenue    = float(np.sum(demand) * p_grd)
    cost_daily = sum(build_cost_daily[j] for j in open_set)
    flow_by_vport = {j: 0.0 for j in open_set}

    I = len(demand)
    for i in range(I):
        # 分配到最近已开放Vertiport
        j_best = min(open_set, key=lambda j: air_time[i, j])
        Va = alpha*air_time[i,j_best] + beta*p_val + gamma*r_air
        Vg = alpha*ground_base[i]     + beta*p_grd + gamma*r_grd
        pr = np.exp(Va) / (np.exp(Va) + np.exp(Vg))
        qa = demand[i] * pr
        revenue += qa * (p_val - p_grd)
        flow_by_vport[j_best] += qa

    # 容量软约束惩罚
    penalty = sum(
        max(0, flow_by_vport[j] - capacity[j]) * p_val * 2.0
        for j in open_set
    )

    return revenue - cost_daily - penalty

def genetic_algorithm_joint(demand, air_time, ground_base,
                              build_cost_wan, build_cost_daily, capacity,
                              J, BUDGET_WAN,
                              alpha, beta, gamma, p_grd, r_air, r_grd,
                              pop_size=60, n_gen=150,
                              crossover=0.8,
                              mutation_x=0.02,   # 选址位变异率
                              mutation_p=0.15,   # 定价位变异率（较高）
                              elite_rate=0.1,
                              seed=42):
    """
    联合优化遗传算法主函数

    关键设计：
    1. 染色体J+1维，定价和选址同时进化
    2. 定价位独立变异率（mutation_p > mutation_x）
       因为定价搜索空间较小，需要更高探索率
    3. 预算修复：若子代超预算，随机关闭Vertiport直到满足约束
    """
    np.random.seed(seed)
    n_elite   = max(1, int(pop_size * elite_rate))
    chrom_len = J + 1

    # ── 初始化种群 ──────────────────────────────────────────
    pop = []
    attempts = 0
    while len(pop) < pop_size and attempts < pop_size * 200:
        x_bits = (np.random.rand(J) > 0.7).astype(float)
        p_bit  = np.random.rand()
        chrom  = np.append(x_bits, p_bit)
        open_set, _ = decode(chrom, J)
        if not open_set or sum(build_cost_wan[j] for j in open_set) <= BUDGET_WAN:
            pop.append(chrom)
        attempts += 1

    # 补充种群（贪心初始化保证多样性）
    while len(pop) < pop_size:
        x_bits = np.zeros(J)
        cost   = 0.0
        for idx in np.random.permutation(J):
            if cost + build_cost_wan[idx] <= BUDGET_WAN:
                x_bits[idx] = 1.0
                cost += build_cost_wan[idx]
            if cost > BUDGET_WAN * 0.8:
                break
        pop.append(np.append(x_bits, np.random.rand()))

    pop = np.array(pop[:pop_size])

    best_chrom = None
    best_fit   = -np.inf
    best_hist  = []
    price_hist = []

    for gen in range(n_gen):
        # 评估适应度
        fits = np.array([
            fitness_joint(pop[k], demand, air_time, ground_base,
                          build_cost_wan, build_cost_daily, capacity,
                          J, BUDGET_WAN,
                          alpha, beta, gamma, p_grd, r_air, r_grd)
            for k in range(pop_size)
        ])

        # 更新全局最优
        valid = fits > -np.inf
        if valid.any():
            idx = np.argmax(fits)
            if fits[idx] > best_fit:
                best_fit   = fits[idx]
                best_chrom = pop[idx].copy()

        _, best_p = decode(best_chrom, J) if best_chrom is not None else ([], 0)
        best_hist.append(best_fit)
        price_hist.append(best_p)

        # 精英保留
        elite_idx = np.argsort(fits)[-n_elite:]
        new_pop   = [pop[i].copy() for i in elite_idx]

        # 锦标赛选择 + 交叉 + 变异
        while len(new_pop) < pop_size:
            t1 = np.random.choice(pop_size, 3, replace=False)
            t2 = np.random.choice(pop_size, 3, replace=False)
            p1 = pop[t1[np.argmax(fits[t1])]].copy()
            p2 = pop[t2[np.argmax(fits[t2])]].copy()

            # 选址位单点交叉
            if np.random.rand() < crossover:
                pt      = np.random.randint(1, J)
                child_x = np.concatenate([p1[:pt], p2[pt:J]])
            else:
                child_x = p1[:J].copy()

            # 定价位算术平均交叉
            child_p = (p1[J]+p2[J])/2 if np.random.rand() < crossover else p1[J]
            child   = np.append(child_x, child_p)

            # 选址位变异
            for bit in range(J):
                if np.random.rand() < mutation_x:
                    child[bit] = 1.0 - child[bit]

            # 定价位变异（随机跳到新定价）
            if np.random.rand() < mutation_p:
                child[J] = np.random.rand()

            # 预算修复
            open_c, _ = decode(child, J)
            while open_c and sum(build_cost_wan[j] for j in open_c) > BUDGET_WAN:
                on = [j for j in range(J) if child[j] > 0.5]
                if not on:
                    break
                child[np.random.choice(on)] = 0.0
                open_c, _ = decode(child, J)

            new_pop.append(child)

        pop = np.array(new_pop[:pop_size])

    return best_chrom, best_fit, best_hist, price_hist
