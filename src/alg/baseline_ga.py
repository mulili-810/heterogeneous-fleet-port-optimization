# -*- coding: utf-8 -*-
"""对照算法：Pymoo 标准遗传算法（单一种群、均匀交叉、三段式变异）。"""
from __future__ import annotations

import time

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize

from .decoder import decode
from .operators import JointMutation, JointUniformCrossover
from .problem import AssignmentRepair, DraftPortProblem, JointSampling


def run_ga(inst, fes, seed, pop_size=40, crossover_prob=0.9, mutation_prob=0.18):
    """运行 Pymoo 标准遗传算法作为对照基线，返回单次运行完整结果。
    
    Args:
        inst (Instance): 问题实例。
        fes (int): 评价次数预算。
        seed (int): 随机种子。
        pop_size (int): 种群规模。
        crossover_prob (float): 均匀交叉概率。
        mutation_prob (float): 三段式变异概率。
    
    Returns:
        dict: 含实例名、算法名、种子、最优成本、可行性、成本分解、
            开港/航线/装船信息、实际评价次数与耗时的结果字典。
    """
    problem = DraftPortProblem(inst)
    algorithm = GA(
        pop_size=int(pop_size),
        sampling=JointSampling(inst),
        crossover=JointUniformCrossover(crossover_prob),
        mutation=JointMutation(inst, prob=mutation_prob),
        repair=AssignmentRepair(inst),
        eliminate_duplicates=False,
    )
    history = []

    class Recorder:
        def __call__(self, algo):
            """Pymoo 回调：记录每一代的当前最优目标值。
            
            Args:
                algo: Pymoo 算法对象（含 opt 属性）。
            """
            f = algo.opt.get("F") if algo.opt is not None else None
            if f is not None and len(f):
                history.append(float(np.min(f)))

    start = time.perf_counter()
    res = minimize(problem, algorithm, ("n_eval", int(fes)), seed=int(seed),
                   verbose=False, callback=Recorder())
    elapsed = time.perf_counter() - start

    x = np.asarray(res.X, dtype=float).reshape(-1)
    sol = decode(inst, x)
    return {
        "instance": inst.name, "algorithm": "Pymoo-GA", "seed": int(seed),
        "best_cost": float(sol.total_cost), "feasible": bool(sol.feasible),
        "violation": float(sol.violation),
        "cost_breakdown": sol.cost_breakdown,
        "open_ports": [inst.port_ids[j] for j in sol.used_ports],
        "ship_groups": {k: [inst.port_ids[j] for j in v] for k, v in sol.ship_routes.items()},
        "ship_load": sol.ship_load,
        "assignment": {inst.source_ids[i]: inst.port_ids[sol.assignment[i]]
                       for i in range(inst.n_sources)},
        "n_eval": int(res.algorithm.evaluator.n_eval),
        "runtime_sec": round(elapsed, 4),
        "history": history,
    }
