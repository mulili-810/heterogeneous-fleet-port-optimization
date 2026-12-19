# -*- coding: utf-8 -*-
"""精英局部搜索（VND）：货源改派、港口优先级交换、船舶优先级交换。

三种邻域分别对应模型的三个决策层：
    N1 货源改派        → 货源分配 / 港口启用
    N2 港口优先级交换  → 港船分组与组内挂靠顺序
    N3 船舶优先级交换  → 哪艘船被启用、承担哪一组港口
每次候选评价都通过调用方传入的 evaluate 计入 FEs，保证预算口径一致。
"""
from __future__ import annotations

import numpy as np

TOL = 1e-9


def vnd(inst, x, current_cost, evaluate, budget, rng):
    """精英变邻域下降（VND），在货源改派 / 港口优先级交换 / 船舶优先级交换三邻域上做首次改进。
    
    Args:
        inst (Instance): 问题实例。
        x (numpy.ndarray): 起始染色体。
        current_cost (float): 起始目标值。
        evaluate (Callable): 评价函数，每次调用计入 FEs。
        budget (int): 评价预算。
        rng (numpy.random.Generator): 随机数发生器。
    
    Returns:
        tuple[numpy.ndarray, float, int]: (最好染色体, 最好目标值, 实际消耗评价次数)。
    """
    n, m = inst.n_sources, inst.n_ports
    best = np.array(x, dtype=float, copy=True)
    best_cost = float(current_cost)
    used = 0
    improved = True

    while improved and used < budget:
        improved = False

        # N1：货源改派（抽样若干货源，逐个尝试其余服务港）
        sample = rng.permutation(n)[:min(n, 8)]
        for i in sample:
            if used >= budget:
                break
            i = int(i)
            sid = inst.source_ids[i]
            cur = int(np.clip(round(best[i]), 0, m - 1))
            svc = [inst.port_ids.index(p) for p in inst.service_ports_of(sid)]
            rng.shuffle(svc)
            for j in svc:
                if j == cur or used >= budget:
                    continue
                cand = best.copy()
                cand[i] = j
                c = evaluate(cand)
                used += 1
                if c < best_cost - TOL:
                    best, best_cost = cand, c
                    improved = True
                    break
            if improved:
                break

        if improved or used >= budget:
            continue

        # N2：交换两个港口的优先级（改变装船次序与组内顺序）
        if m >= 2:
            i, j = rng.choice(m, size=2, replace=False)
            cand = best.copy()
            cand[n + i], cand[n + j] = cand[n + j], cand[n + i]
            c = evaluate(cand)
            used += 1
            if c < best_cost - TOL:
                best, best_cost = cand, c
                improved = True
                continue

        # N3：交换两艘船的优先级（改变启用哪艘船）
        K = inst.n_vessels
        if K >= 2:
            i, j = rng.choice(K, size=2, replace=False)
            cand = best.copy()
            cand[n + m + i], cand[n + m + j] = cand[n + m + j], cand[n + m + i]
            c = evaluate(cand)
            used += 1
            if c < best_cost - TOL:
                best, best_cost = cand, c
                improved = True

    return best, best_cost, used
