# -*- coding: utf-8 -*-
"""把联合决策染色体封装为 Pymoo 单目标约束优化问题。

染色体 X = [a_1..a_n | π_1..π_m | σ_1..σ_K]：
    a  货源分配给哪个港口（整数语义）
    π  港口优先级（决定组内挂靠顺序，并影响装船次序的并列打破）
    σ  船舶优先级（决定新开哪艘船）
可行性与目标值统一由 decoder.decode 给出口径，两个算法完全共用。
"""
import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling

from .decoder import (PENALTY, construct_greedy, decode, make_chromosome,
                      random_chromosome, repair_assignment)


class DraftPortProblem(ElementwiseProblem):
    def __init__(self, inst):
        """初始化 Pymoo 单目标约束优化问题（联合决策编码）。
        
        Args:
            inst (Instance): 问题实例。
        """
        self.inst = inst
        n_var = inst.n_sources + inst.n_ports + inst.n_vessels
        xl = np.zeros(n_var)
        xu = np.concatenate([np.full(inst.n_sources, inst.n_ports - 1.0),
                             np.ones(inst.n_ports + inst.n_vessels)])
        super().__init__(n_var=n_var, n_obj=1, n_ieq_constr=1, xl=xl, xu=xu, vtype=float)

    def _evaluate(self, x, out, *args, **kwargs):
        """Pymoo 评价接口：解码并给出目标值与约束违规量。
        
        Args:
            x (numpy.ndarray): 染色体。
            out (dict): Pymoo 输出字典，写入 F 与 G。
        """
        sol = decode(self.inst, x)
        out["F"] = float(sol.total_cost if sol.feasible else PENALTY * (1.0 + sol.violation))
        out["G"] = np.array([float(sol.violation)])


class AssignmentRepair(Repair):
    """统一分配修复：服务半径 + 港口吞吐能力；优先级基因保持不变。"""

    def __init__(self, inst):
        """初始化统一分配修复器（服务半径 + 港口吞吐）。
        
        Args:
            inst (Instance): 问题实例。
        """
        super().__init__()
        self.inst = inst

    def _do(self, problem, X, **kwargs):
        """Pymoo 修复接口：修复分配段并裁剪优先级段。
        
        Args:
            problem: Pymoo 问题对象。
            X (numpy.ndarray): 待修复个体矩阵。
        
        Returns:
            numpy.ndarray: 修复后的个体矩阵。
        """
        rows = []
        for row in np.atleast_2d(X):
            a, _ = repair_assignment(self.inst, row[:self.inst.n_sources])
            row = np.array(row, dtype=float).copy()
            row[:self.inst.n_sources] = a
            row[self.inst.n_sources:] = np.clip(row[self.inst.n_sources:], 0.0, 1.0)
            rows.append(row)
        return np.asarray(rows, dtype=float)


class JointSampling(Sampling):
    def __init__(self, inst, noise=0.25):
        """初始化联合采样器（贪心解 + 扰动解）。
        
        Args:
            inst (Instance): 问题实例。
            noise (float): 扰动概率。
        """
        super().__init__()
        self.inst = inst
        self.noise = noise

    def _do(self, problem, n_samples, **kwargs):
        """Pymoo 采样接口：生成 n_samples 个初始个体。
        
        Args:
            problem: Pymoo 问题对象。
            n_samples (int): 采样数量。
        
        Returns:
            numpy.ndarray: 初始个体矩阵。
        """
        rng = kwargs.get("random_state", np.random.default_rng())
        rows = [make_chromosome(self.inst, construct_greedy(self.inst), rng)]
        for _ in range(max(0, n_samples - 1)):
            rows.append(random_chromosome(self.inst, rng, self.noise))
        return np.asarray(rows, dtype=float)
