# -*- coding: utf-8 -*-
"""GA 与 GA-ALNS-LS 共用的交叉、变异算子（Pymoo 接口）。"""
from __future__ import annotations

import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation


class JointUniformCrossover(Crossover):
    """联合决策染色体的均匀交叉：分配段逐基因取父代之一，优先级段同样均匀继承。"""

    def __init__(self, prob=0.9):
        """初始化联合决策染色体的均匀交叉算子。
        
        Args:
            prob (float): 交叉概率。
        """
        super().__init__(n_parents=2, n_offsprings=2)
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        """Pymoo 交叉接口：按基因独立继承父代。
        
        Args:
            problem: Pymoo 问题对象（未使用）。
            X (numpy.ndarray): 父代矩阵（2 × n_var）。
        
        Returns:
            numpy.ndarray: 两个子代（2 × n_var）。
        """
        rng = kwargs.get("random_state", np.random.default_rng())
        p1, p2 = X[0], X[1]
        if rng.random() > self.prob:
            return np.stack([p1.copy(), p2.copy()])
        mask = rng.random(p1.shape) < 0.5
        c1 = np.where(mask, p1, p2)
        c2 = np.where(mask, p2, p1)
        return np.stack([c1, c2])


class JointMutation(Mutation):
    """三段式变异：货源改派、港口优先级扰动、船舶优先级扰动。"""

    def __init__(self, inst, prob=0.18, priority_prob=0.35):
        """初始化三段式变异算子。
        
        Args:
            inst (Instance): 问题实例。
            prob (float): 货源改派变异概率。
            priority_prob (float): 优先级段扰动概率。
        """
        super().__init__()
        self.inst = inst
        self.prob = prob
        self.priority_prob = priority_prob

    def _do(self, problem, X, **kwargs):
        """Pymoo 变异接口：货源改派 + 港口优先级交换 + 船舶优先级交换。
        
        Args:
            problem: Pymoo 问题对象（未使用）。
            X (numpy.ndarray): 待变异个体。
        
        Returns:
            numpy.ndarray: 变异后的个体。
        """
        rng = kwargs.get("random_state", np.random.default_rng())
        out = np.array(X, dtype=float, copy=True)
        n, m = self.inst.n_sources, self.inst.n_ports
        for r in range(len(out)):
            for i, sid in enumerate(self.inst.source_ids):
                if rng.random() >= self.prob:
                    continue
                svc = self.inst.service_ports_of(sid)
                if len(svc) < 2:
                    continue
                current = self.inst.port_ids[int(np.clip(round(out[r, i]), 0, m - 1))]
                alts = [p for p in svc if p != current]
                if alts:
                    out[r, i] = self.inst.port_ids.index(alts[int(rng.integers(0, len(alts)))])
            if rng.random() < self.priority_prob:
                seg = out[r, n:n + m]
                idx = rng.integers(0, m, size=2)
                seg[idx[0]], seg[idx[1]] = seg[idx[1]], seg[idx[0]]
            if rng.random() < self.priority_prob:
                seg = out[r, n + m:]
                idx = rng.integers(0, len(seg), size=2)
                seg[idx[0]], seg[idx[1]] = seg[idx[1]], seg[idx[0]]
        return out
