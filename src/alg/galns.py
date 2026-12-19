# -*- coding: utf-8 -*-
"""改进算法：GA + 路线感知 ALNS + 精英局部搜索（GA-ALNS-LS）。

外层仍是 Pymoo 遗传算法（种群、锦标赛选择、均匀交叉、三段式变异），
在子代生成后插入两个问题定制机制：
    ① 路线感知 ALNS：对子代执行一次破坏—修复，破坏算子考虑港口可服务船型
       数与港口货量，修复算子考虑新开港成本与船舶剩余运力；
    ② 精英 VND：每隔若干代对最好的若干个体做三邻域下降。
所有目标函数评价（含 ALNS 候选与 VND 候选）都经同一个 Evaluator，
因此与对照算法的 FEs 口径完全一致。
"""
from __future__ import annotations

import time

import math

import numpy as np
from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.optimize import minimize

from .alns import RouteAwareALNS
from .decoder import decode
from .local_search import vnd
from .operators import JointMutation, JointUniformCrossover
from .problem import DraftPortProblem, JointSampling


class GALNS(Algorithm):
    def __init__(self, inst, fes, pop_size=40, crossover_prob=0.9, mutation_prob=0.18,
                 alns_probability=0.85, remove_fraction=0.22, reaction=0.20,
                 segment_length=40, cooling=0.995, initial_temperature_ratio=0.012,
                 ls_every=6, ls_individuals=2, ls_budget=220,
                 alns_every=3, alns_elites=2, alns_rounds=4, **kwargs):
        """初始化 GA-ALNS-LS 算法（Pymoo Algorithm 子类）。
        
        Args:
            inst (Instance): 问题实例。
            fes (int): 评价次数预算。
            pop_size (int): 种群规模。
            crossover_prob (float): 均匀交叉概率。
            mutation_prob (float): 三段式变异概率。
            alns_probability (float): ALNS 触发概率（保留兼容）。
            remove_fraction (float): ALNS 破坏移除比例。
            reaction (float): ALNS 权重反应系数。
            segment_length (int): ALNS 权重更新周期。
            cooling (float): 模拟退火降温系数。
            initial_temperature_ratio (float): 初始温度比例。
            ls_every (int): VND 触发代数间隔。
            ls_individuals (int): VND 作用的精英个体数。
            ls_budget (int): 单次 VND 评价预算。
            alns_every (int): ALNS 触发代数间隔。
            alns_elites (int): ALNS 作用的精英个体数。
            alns_rounds (int): 每精英破坏—修复轮数。
        """
        super().__init__(**kwargs)
        self.inst = inst
        self.fes = int(fes)
        self.pop_size = int(pop_size)
        self.alns_probability = float(alns_probability)
        self.cooling = float(cooling)
        self.initial_temperature_ratio = float(initial_temperature_ratio)
        self.ls_every = int(ls_every)
        self.ls_individuals = int(ls_individuals)
        self.ls_budget = int(ls_budget)
        self.alns_every = int(alns_every)
        self.alns_elites = int(alns_elites)
        self.alns_rounds = int(alns_rounds)
        self.crossover = JointUniformCrossover(crossover_prob)
        self.mutation = JointMutation(inst, prob=mutation_prob)
        self.sampler = JointSampling(inst)
        self.alns = RouteAwareALNS(inst, remove_fraction=remove_fraction,
                                   reaction=reaction, segment_length=segment_length)
        self.gen = 0
        self.best_x = None
        self.best_f = float("inf")
        self.history = []
        self.n_alns = 0
        self.n_ls = 0
        self.traj = []

    # ------------------------------------------------------------ 初始化
    def _setup(self, problem, **kwargs):
        """Pymoo 钩子：初始化随机状态。
        
        Args:
            problem: Pymoo 问题对象（未使用）。
        """
        self.rng = self.random_state

    def _initialize_infill(self):
        """Pymoo 钩子：采样初始化种群。
        
        Returns:
            Population: 初始种群。
        """
        X = self.sampler._do(None, self.pop_size, random_state=self.rng)
        return Population.new("X", X)

    def _initialize_advance(self, infills=None, **kwargs):
        """Pymoo 钩子：初始化后记录当前最优。
        
        Args:
            infills: 初始种群。
        """
        self.pop = infills
        self._record(infills)
        self.history.append(self.best_f)

    # ------------------------------------------------------------ 记录最优
    def _record(self, pop):
        """从种群中记录历史最优个体与目标值。
        
        Args:
            pop (Population): 种群。
        """
        F = np.asarray(pop.get("F"), dtype=float).ravel()
        G = np.asarray(pop.get("G"), dtype=float).reshape(len(pop), -1)
        cv = np.maximum(G, 0.0).sum(axis=1)
        feasible = np.where(cv <= 1e-9)[0]
        if len(feasible):
            idx = int(feasible[np.argmin(F[feasible])])
            if float(F[idx]) < self.best_f - 1e-9:
                self.best_f = float(F[idx])
                self.best_x = np.asarray(pop[idx].get("X"), dtype=float).ravel().copy()

    # ------------------------------------------------------------ 选择
    def _tournament(self, k=3):
        """二元锦标赛选择，返回父代下标与染色体。
        
        Args:
            k (int): 锦标赛规模。
        
        Returns:
            tuple[int, numpy.ndarray]: (选中个体下标, 其染色体)。
        """
        F = np.asarray(self.pop.get("F"), dtype=float).ravel()
        idx = self.rng.integers(0, len(self.pop), size=min(k, len(self.pop)))
        best = int(idx[int(np.argmin(F[idx]))])
        return best, np.asarray(self.pop[best].get("X"), dtype=float).ravel().copy()

    # ------------------------------------------------------------ 生成子代
    def _infill(self):
        """生成子代：锦标赛选择 + 均匀交叉 + 三段式变异，并做预算截断。
        
        Returns:
            Population: 子代种群。
        """
        rows = []
        F = np.asarray(self.pop.get("F"), dtype=float).ravel()
        # 预算截断：剩余评价预算不足一个种群时，只生成剩余数量，
        # 保证单次运行的实际评价次数不超过设定预算。
        target = max(1, min(self.pop_size, self._budget_left()))
        while len(rows) < target:
            i1, p1 = self._tournament()
            i2, p2 = self._tournament()
            f_parent = min(float(F[i1]), float(F[i2]))
            parents = np.stack([p1, p2])
            kids = self.crossover._do(None, parents, random_state=self.rng)
            kids = self.mutation._do(None, kids, random_state=self.rng)
            for child in kids:
                child = np.asarray(child, dtype=float).ravel()
                rows.append(child)
                if len(rows) >= target:
                    break
        return Population.new("X", np.asarray(rows, dtype=float))

    def _budget_left(self):
        """返回剩余评价预算。
        
        Returns:
            int: 预算减去已用评价次数。
        """
        return self.fes - int(self.evaluator.n_eval)

    def _cost(self, x):
        """解码并返回单条染色体的目标值（不可行时给大罚值）。
        
        Args:
            x (numpy.ndarray): 染色体。
        
        Returns:
            float: 目标值。
        """
        sol = decode(self.inst, x)
        return sol.total_cost if sol.feasible else 1e10 * (1.0 + sol.violation)

    # ------------------------------------------------------------ 环境选择 + 局部搜索
    def _advance(self, infills=None, **kwargs):
        """Pymoo 钩子：环境选择 + 精英 ALNS 强化 + 精英 VND。
        
        Args:
            infills: 本代子代种群。
        """
        self.gen += 1
        self._record(infills)

        allpop = Population.merge(self.pop, infills)
        X = np.asarray(allpop.get("X"), dtype=float)
        F = np.asarray(allpop.get("F"), dtype=float).ravel()
        order = np.argsort(F)
        keep, seen = [], set()
        for idx in order:
            key = tuple(np.round(X[idx], 4).tolist())
            if key in seen:
                continue
            seen.add(key)
            keep.append(int(idx))
            if len(keep) >= self.pop_size:
                break
        self.pop = Population.new("X", X[keep])
        self.pop.set("F", F[keep].reshape(-1, 1))

        # 精英 ALNS 强化：只作用于最好的若干个体，避免破坏种群多样性
        if self.alns_every > 0 and self.gen % self.alns_every == 0:
            for r in range(min(self.alns_elites, len(self.pop))):
                if self._budget_left() < 8:
                    break
                x0 = np.asarray(self.pop[r].get("X"), dtype=float).ravel()
                f0 = float(np.asarray(self.pop[r].get("F")).ravel()[0])
                x1, f1 = self._alns_intensify(x0, f0)
                if f1 < f0 - 1e-9:
                    self.pop[r].set("X", x1)
                    self.pop[r].set("F", np.array([f1]))
                    if f1 < self.best_f - 1e-9:
                        self.best_f = float(f1)
                        self.best_x = x1.copy()

        # 精英局部搜索（按固定代数间隔触发，预算从同一 Evaluator 扣减）
        if self.ls_every > 0 and self.gen % self.ls_every == 0:
            n_ls = min(self.ls_individuals, len(keep))
            for r in range(n_ls):
                if self._budget_left() < 8:
                    break
                x0 = np.asarray(self.pop[r].get("X"), dtype=float).ravel()
                f0 = float(np.asarray(self.pop[r].get("F")).ravel()[0])
                budget = min(self.ls_budget, max(0, self._budget_left() - 1))
                if budget <= 0:
                    break
                x1, f1, used = vnd(self.inst, x0, f0, self._evaluate_one,
                                   budget, self.rng)
                self.n_ls += 1
                if f1 < f0 - 1e-9:
                    self.pop[r].set("X", x1)
                    self.pop[r].set("F", np.array([f1]))
                    if f1 < self.best_f - 1e-9:
                        self.best_f = float(f1)
                        self.best_x = x1.copy()

        self.history.append(self.best_f)
        self.traj.append((int(self.evaluator.n_eval), float(self.best_f)))

    def _alns_intensify(self, x0, f0):
        """对单个精英执行若干轮破坏—修复，采用模拟退火接受准则。
        
        Args:
            x0 (numpy.ndarray): 精英染色体。
            f0 (float): 精英目标值。
        
        Returns:
            tuple[numpy.ndarray, float]: (强化后染色体, 强化后目标值)。
        """
        best_x, best_f = x0.copy(), float(f0)
        cur_x, cur_f = x0.copy(), float(f0)
        temp = max(1e-6, abs(cur_f) * self.initial_temperature_ratio)
        for _ in range(self.alns_rounds):
            if self._budget_left() < 2:
                break
            cand, d_idx, r_idx = self.alns.step(cur_x, self.rng)
            cand = np.asarray(cand, dtype=float).ravel()
            f_new = self._evaluate_one(cand)
            improved = f_new < cur_f - 1e-9
            score = 0.0
            if f_new < best_f - 1e-9:
                best_x, best_f = cand.copy(), f_new
                cur_x, cur_f = cand, f_new
                score = 5.0
            elif improved:
                cur_x, cur_f = cand, f_new
                score = 3.0
            elif self.rng.random() < math.exp(-(f_new - cur_f) / max(temp, 1e-9)):
                cur_x, cur_f = cand, f_new
                score = 1.0
            self.alns.credit(d_idx, r_idx, score)
            self.n_alns += 1
            temp *= self.cooling
        return best_x, best_f

    def _evaluate_one(self, x):
        """评价单条染色体并经同一个 Evaluator 计数。
        
        Args:
            x (numpy.ndarray): 染色体。
        
        Returns:
            float: 目标值。
        """
        pop = Population.new("X", np.asarray(x, dtype=float).reshape(1, -1))
        self.evaluator.eval(self.problem, pop)
        F = np.asarray(pop.get("F"), dtype=float).ravel()
        return float(F[0])

    # ------------------------------------------------------------ 输出
    def _set_optimum(self, **kwargs):
        """Pymoo 钩子：把历史最优写入算法 opt 属性。"""
        if self.best_x is None:
            self.opt = Population.empty()
        else:
            pop = Population.new("X", self.best_x.reshape(1, -1))
            pop.set("F", np.array([[self.best_f]]))
            self.opt = pop


def run_galns(inst, fes, seed, cfg=None):
    """运行改进算法 GA-ALNS-LS，返回单次运行完整结果。
    
    Args:
        inst (Instance): 问题实例。
        fes (int): 评价次数预算。
        seed (int): 随机种子。
        cfg (dict | None): 算法参数覆盖，默认取 config/algorithm.json。
    
    Returns:
        dict: 含最优成本、可行性、成本分解、开港/航线/装船、
            评价次数、耗时、收敛历史、ALNS/VND 执行次数与算子权重。
    """
    cfg = dict(cfg or {})
    problem = DraftPortProblem(inst)
    algorithm = GALNS(inst, fes=fes,
                      pop_size=cfg.get("pop_size", 40),
                      crossover_prob=cfg.get("crossover_probability", 0.9),
                      mutation_prob=cfg.get("mutation_probability", 0.18),
                      alns_probability=cfg.get("alns_probability", 0.85),
                      remove_fraction=cfg.get("remove_fraction", 0.22),
                      reaction=cfg.get("reaction", 0.20),
                      segment_length=cfg.get("segment_length", 40),
                      cooling=cfg.get("cooling", 0.995),
                      initial_temperature_ratio=cfg.get("initial_temperature_ratio", 0.012),
                      ls_every=cfg.get("ls_every", 10),
                      ls_individuals=cfg.get("ls_individuals", 1),
                      ls_budget=cfg.get("ls_budget", 120),
                      alns_every=cfg.get("alns_every", 3),
                      alns_elites=cfg.get("alns_elites", 2),
                      alns_rounds=cfg.get("alns_rounds", 4))
    start = time.perf_counter()
    res = minimize(problem, algorithm, ("n_eval", int(fes)), seed=int(seed), verbose=False)
    elapsed = time.perf_counter() - start

    alg = res.algorithm
    x = np.asarray(res.X, dtype=float).ravel()
    sol = decode(inst, x)
    return {
        "instance": inst.name, "algorithm": "GA-ALNS-LS", "seed": int(seed),
        "best_cost": float(sol.total_cost), "feasible": bool(sol.feasible),
        "violation": float(sol.violation),
        "cost_breakdown": sol.cost_breakdown,
        "open_ports": [inst.port_ids[j] for j in sol.used_ports],
        "ship_groups": {k: [inst.port_ids[j] for j in v] for k, v in sol.ship_routes.items()},
        "ship_load": sol.ship_load,
        "assignment": {inst.source_ids[i]: inst.port_ids[sol.assignment[i]]
                       for i in range(inst.n_sources)},
        "n_eval": int(alg.evaluator.n_eval),
        "runtime_sec": round(elapsed, 4),
        "history": alg.history,
        "trajectory": alg.traj,
        "n_alns": int(alg.n_alns),
        "n_ls": int(alg.n_ls),
        "destroy_weights": dict(zip(("random", "worst_collection", "related",
                                     "scarce_port", "low_load_port"),
                                    alg.alns.destroy_w.tolist())),
        "repair_weights": dict(zip(("greedy", "regret2", "route_aware"),
                                   alg.alns.repair_w.tolist())),
    }
