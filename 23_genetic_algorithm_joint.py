"""
23_genetic_algorithm_joint.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import time
matplotlib.rcParams['font.family']    = 'Times New Roman'
matplotlib.rcParams['font.size']      = 12
matplotlib.rcParams['axes.titlesize'] = 13

# ============================================================
# 1. 数据和参数（与16_final_solver.py完全一致）
# 定价候选集（离散化，步长2元，与均匀扫描一致）
P_CANDIDATES = np.arange(8.0, 61.0, 2.0)
N_PRICE      = len(P_CANDIDATES)   # 27个候选定价

print(f"问题规模: {I}需求节点 × {J}候选Vertiport")
print(f"定价候选集: {N_PRICE}个点 [{P_CANDIDATES[0]:.0f}, {P_CANDIDATES[-1]:.0f}]元，步长2元")
print(f"染色体长度: {J}位选址 + 1位定价 = {J+1}维")

def prob_air(i, j, p):
    Va = alpha*air_time[i,j]   + beta*p     + gamma*r_air
    Vg = alpha*ground_base[i]  + beta*p_grd + gamma*r_grd
    return np.exp(Va)/(np.exp(Va)+np.exp(Vg))

# ============================================================
# 2. 染色体编解码
#    前J位：Vertiport开关（连续[0,1]，>0.5则开放）
#    第J+1位：定价索引（连续[0,1]，映射到P_CANDIDATES）
# ============================================================
def decode(chromosome):
    """解码染色体 → (open_set, p_val)"""
    x_bits   = chromosome[:J]
    p_cont   = chromosome[J]
    p_idx    = int(round(p_cont * (N_PRICE - 1)))
    p_idx    = np.clip(p_idx, 0, N_PRICE - 1)
    p_val    = P_CANDIDATES[p_idx]
    open_set = [j for j in range(J) if x_bits[j] > 0.5]
    return open_set, p_val

def encode_price(p_val):
    """将定价值编码为[0,1]连续值"""
    idx = np.argmin(np.abs(P_CANDIDATES - p_val))
    return idx / (N_PRICE - 1)

# ============================================================
# 3. 联合适应度函数
#    同时评估选址和定价，不固定p
# ============================================================
def fitness_joint(chromosome):
    """
    联合优化适应度：同时评估Vertiport选址和无人机定价
    不依赖任何预知的最优定价信息
    """
    open_set, p_val = decode(chromosome)

    # 无Vertiport：纯地面收入
    if len(open_set) == 0:
        return float(np.sum(demand) * p_grd)

    # 预算约束
    cost_wan = sum(build_cost_wan[j] for j in open_set)
    if cost_wan > BUDGET_WAN:
        return -np.inf

    # 计算收入和流量
    revenue    = np.sum(demand) * p_grd   # 基准地面收入
    cost_daily = sum(build_cost_daily[j] for j in open_set)

    # 容量软约束惩罚
    flow_by_vport = {j: 0.0 for j in open_set}

    for i in range(I):
        # 找最近已开放Vertiport
        t_best = np.inf
        j_best = -1
        for j in open_set:
            if air_time[i, j] < t_best:
                t_best = air_time[i, j]
                j_best = j

        pr = prob_air(i, j_best, p_val)
        qa = demand[i] * pr
        revenue += qa * (p_val - p_grd)   # 无人机增量收入
        flow_by_vport[j_best] += qa

    # 容量惩罚（软约束）
    penalty = 0.0
    for j in open_set:
        excess = flow_by_vport[j] - capacity[j]
        if excess > 0:
            penalty += excess * p_val * 2.0

    return revenue - cost_daily - penalty

# ============================================================
# 4. 联合优化遗传算法
# ============================================================
def genetic_algorithm_joint(
    pop_size   = 60,
    n_gen      = 150,
    crossover  = 0.8,
    mutation_x = 0.02,    # 选址位变异概率
    mutation_p = 0.15,    # 定价位变异概率（更高，因为定价搜索空间较小）
    elite_rate = 0.1,
    seed       = 42
):
    np.random.seed(seed)
    n_elite  = max(1, int(pop_size * elite_rate))
    chrom_len = J + 1   # J位选址 + 1位定价

    # ── 初始化种群 ──────────────────────────────────────────
    pop = []
    attempts = 0
    while len(pop) < pop_size and attempts < pop_size * 200:
        # 随机生成选址位
        x_bits = (np.random.rand(J) > 0.7).astype(float)
        # 随机生成定价位
        p_bit  = np.random.rand()
        chrom  = np.append(x_bits, p_bit)

        open_set, _ = decode(chrom)
        if len(open_set) == 0 or sum(build_cost_wan[j] for j in open_set) <= BUDGET_WAN:
            pop.append(chrom)
        attempts += 1

    # 补充种群（贪心初始化）
    while len(pop) < pop_size:
        n_open = np.random.randint(3, 15)
        x_bits = np.zeros(J)
        cost   = 0.0
        idxs   = np.random.permutation(J)
        for idx in idxs[:n_open]:
            if cost + build_cost_wan[idx] <= BUDGET_WAN:
                x_bits[idx] = 1.0
                cost += build_cost_wan[idx]
        p_bit = np.random.rand()
        pop.append(np.append(x_bits, p_bit))

    pop = np.array(pop[:pop_size])

    best_chrom  = None
    best_fit    = -np.inf
    best_hist   = []   # 每代最优利润
    price_hist  = []   # 每代最优定价

    print(f"\n{'代数':>5}  {'最优利润':>12}  {'最优定价':>8}  {'Vertiport数':>12}  {'均值利润':>12}")
    print("-" * 60)

    for gen in range(n_gen):
        # ── 评估适应度 ──────────────────────────────────────
        fits = np.array([fitness_joint(pop[k]) for k in range(pop_size)])

        # 更新全局最优
        valid_mask = fits > -np.inf
        if valid_mask.any():
            gen_best_idx = np.argmax(fits)
            if fits[gen_best_idx] > best_fit:
                best_fit   = fits[gen_best_idx]
                best_chrom = pop[gen_best_idx].copy()

        best_open, best_p = decode(best_chrom) if best_chrom is not None else ([], 0)
        best_hist.append(best_fit)
        price_hist.append(best_p)

        if (gen + 1) % 25 == 0 or gen == 0:
            valid_fits = fits[valid_mask]
            print(f"  {gen+1:3d}  {best_fit:>12.0f}  {best_p:>8.1f}元  "
                  f"{len(best_open):>12}个  "
                  f"{valid_fits.mean():>12.0f}")

        # ── 精英保留 ────────────────────────────────────────
        elite_idx = np.argsort(fits)[-n_elite:]
        new_pop   = [pop[i].copy() for i in elite_idx]

        # ── 选择+交叉+变异 ──────────────────────────────────
        while len(new_pop) < pop_size:
            # 锦标赛选择
            t1 = np.random.choice(pop_size, 3, replace=False)
            t2 = np.random.choice(pop_size, 3, replace=False)
            p1 = pop[t1[np.argmax(fits[t1])]].copy()
            p2 = pop[t2[np.argmax(fits[t2])]].copy()

            # 交叉（只对选址位做单点交叉，定价位独立处理）
            if np.random.rand() < crossover:
                pt    = np.random.randint(1, J)
                child_x = np.concatenate([p1[:pt], p2[pt:J]])
            else:
                child_x = p1[:J].copy()

            # 定价位交叉（算术平均）
            child_p = (p1[J] + p2[J]) / 2 if np.random.rand() < crossover else p1[J]

            child = np.append(child_x, child_p)

            # 选址位变异
            for bit in range(J):
                if np.random.rand() < mutation_x:
                    child[bit] = 1.0 - child[bit]

            # 定价位变异（随机跳到新定价）
            if np.random.rand() < mutation_p:
                child[J] = np.random.rand()

            # 预算修复
            open_set_c, _ = decode(child)
            while open_set_c and sum(build_cost_wan[j] for j in open_set_c) > BUDGET_WAN:
                on_bits = [j for j in range(J) if child[j] > 0.5]
                if not on_bits:
                    break
                child[np.random.choice(on_bits)] = 0.0
                open_set_c, _ = decode(child)

            new_pop.append(child)

        pop = np.array(new_pop[:pop_size])

    return best_chrom, best_fit, best_hist, price_hist

# ============================================================
# 5. 运行
# ============================================================
print("\n" + "="*60)
print("联合优化GA（定价+选址同时优化）")
print("="*60)

t0 = time.time()
best_chrom, best_fit_ga, hist, p_hist = genetic_algorithm_joint(
    pop_size   = 60,
    n_gen      = 150,
    seed       = 42
)
ga_time = time.time() - t0

best_open_ga, best_p_ga = decode(best_chrom)
ga_n_vport = len(best_open_ga)

# ============================================================
# 6. 对比输出
# ============================================================
print()
print("=" * 60)
print("Table 6：联合优化对比（公平对比）")
print("=" * 60)
print(f"  {'方法':<22} {'最优p(元)':>9} {'利润(元/天)':>12} "
      f"{'Vertiport数':>12} {'耗时(秒)':>9}")
print("  " + "-" * 68)
print(f"  {'本文算法（双层分解）':<22} {OUR_P_OPT:>9.1f} {OUR_PROFIT:>12.0f} "
      f"{OUR_N_VPORT:>12} {OUR_TIME_SEC:>9.0f}")
print(f"  {'GA（联合优化）':<22} {best_p_ga:>9.1f} {best_fit_ga:>12.0f} "
      f"{ga_n_vport:>12} {ga_time:>9.0f}")

gap = (OUR_PROFIT - best_fit_ga) / OUR_PROFIT * 100
print()

# ============================================================
