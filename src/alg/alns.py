# -*- coding: utf-8 -*-
"""路线感知的自适应大邻域搜索（ALNS）算子。

破坏与修复只在“货源—港口”层操作，但破坏算子显式考虑
① 港口可服务船型数（吃水受限港优先释放）、② 港口货量（为关港创造条件）、
③ 空间相关性；修复算子显式考虑新开港成本与船舶剩余运力，
因此它是“面向港船结构”的大邻域搜索，而不是纯分配扰动。
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from ..model.instance import Instance
from .decoder import TOL, repair_assignment

DESTROY = ("random", "worst_collection", "related", "scarce_port", "low_load_port")
REPAIR = ("greedy", "regret2", "route_aware")


class RouteAwareALNS:
    def __init__(self, inst: Instance, remove_fraction: float = 0.22,
                 reaction: float = 0.20, segment_length: int = 40):
        """初始化路线感知 ALNS 算子，维护破坏/修复算子的自适应权重。
        
        Args:
            inst (Instance): 问题实例。
            remove_fraction (float): 破坏算子的移除比例（占货源数）。
            reaction (float): 权重更新的反应系数。
            segment_length (int): 权重更新的统计周期（轮）。
        """
        self.inst = inst
        self.remove_fraction = remove_fraction
        self.reaction = reaction
        self.segment_length = segment_length
        self.destroy_w = np.ones(len(DESTROY))
        self.repair_w = np.ones(len(REPAIR))
        self.destroy_score = np.zeros(len(DESTROY))
        self.destroy_use = np.zeros(len(DESTROY))
        self.repair_score = np.zeros(len(REPAIR))
        self.repair_use = np.zeros(len(REPAIR))
        self.iteration = 0

    # ------------------------------------------------------------ 权重更新
    def choose(self, rng, kind="destroy"):
        """按权重轮盘选择破坏或修复算子下标。
        
        Args:
            rng (numpy.random.Generator): 随机数发生器。
            kind (str): "destroy" 或 "repair"。
        
        Returns:
            int: 选中的算子下标。
        """
        w = self.destroy_w if kind == "destroy" else self.repair_w
        total = w.sum()
        if total <= 0:
            return int(rng.integers(0, len(w)))
        r = rng.random() * total
        c = np.cumsum(w)
        idx = int(np.searchsorted(c, r))
        return min(idx, len(w) - 1)

    def credit(self, d_idx, r_idx, score):
        """累计算子得分并周期性更新权重（指数平滑）。
        
        Args:
            d_idx (int): 破坏算子下标。
            r_idx (int): 修复算子下标。
            score (float): 本次得分（新全局最优 5 / 改进 3 / 接受 1）。
        """
        self.destroy_score[d_idx] += score
        self.destroy_use[d_idx] += 1
        self.repair_score[r_idx] += score
        self.repair_use[r_idx] += 1
        self.iteration += 1
        if self.iteration % self.segment_length == 0:
            for i in range(len(DESTROY)):
                if self.destroy_use[i] > 0:
                    avg = self.destroy_score[i] / self.destroy_use[i]
                    self.destroy_w[i] = (1 - self.reaction) * self.destroy_w[i] + self.reaction * max(avg, 0.05)
            for i in range(len(REPAIR)):
                if self.repair_use[i] > 0:
                    avg = self.repair_score[i] / self.repair_use[i]
                    self.repair_w[i] = (1 - self.reaction) * self.repair_w[i] + self.reaction * max(avg, 0.05)
            self.destroy_score[:] = 0
            self.destroy_use[:] = 0
            self.repair_score[:] = 0
            self.repair_use[:] = 0

    # ------------------------------------------------------------ 破坏
    def _loads(self, assignment):
        """按当前货源分配计算各港口汇总货量。
        
        Args:
            assignment (Sequence[int]): 货源到港口的分配。
        
        Returns:
            list[float]: 各港口货量。
        """
        loads = [0.0] * self.inst.n_ports
        for i, j in enumerate(assignment):
            loads[j] += self.inst.source_demand[self.inst.source_ids[i]]
        return loads

    def destroy(self, x, op: int, rng) -> Tuple[np.ndarray, List[int]]:
        """对货源分配段执行指定破坏算子，返回打标后的染色体与被移除货源。
        
        Args:
            x (numpy.ndarray): 完整染色体。
            op (int): 破坏算子下标。
            rng (numpy.random.Generator): 随机数发生器。
        
        Returns:
            tuple[numpy.ndarray, list[int]]: (被移除货源置 -1 的染色体, 移除货源下标列表)。
        """
        inst = self.inst
        n, m = inst.n_sources, inst.n_ports
        a = np.rint(np.asarray(x[:n], dtype=float)).astype(int)
        a = np.clip(a, 0, m - 1)
        k = max(2, int(round(self.remove_fraction * n)))
        name = DESTROY[op]
        removed: List[int] = []

        if name == "random":
            removed = rng.choice(n, size=min(k, n), replace=False).tolist()
        elif name == "worst_collection":
            score = []
            for i in range(n):
                score.append(inst.demand_vec[i] * inst.cost_mat[i][a[i]])
            order = np.argsort(score)[::-1]
            removed = order[:k].tolist()
        elif name == "related":
            seed_i = int(rng.integers(0, n))
            s0 = inst.source_ids[seed_i]
            rel = []
            for i, sid in enumerate(inst.source_ids):
                spatial = math.hypot(inst.source_x[sid] - inst.source_x[s0],
                                     inst.source_y[sid] - inst.source_y[s0])
                rel.append(spatial + 0.2 * abs(inst.source_demand[sid] - inst.source_demand[s0]))
            removed = np.argsort(rel)[:k].tolist()
        elif name == "scarce_port":
            loads = self._loads(a)
            opened = [j for j in range(m) if loads[j] > TOL]
            if not opened:
                removed = rng.choice(n, size=min(k, n), replace=False).tolist()
            else:
                j = min(opened, key=lambda q: (len(inst.eligible_vessels[inst.port_ids[q]]), -loads[q]))
                removed = [i for i in range(n) if a[i] == j]
        else:  # low_load_port
            loads = self._loads(a)
            opened = [j for j in range(m) if loads[j] > TOL]
            if not opened:
                removed = rng.choice(n, size=min(k, n), replace=False).tolist()
            else:
                j = min(opened, key=lambda q: loads[q])
                removed = [i for i in range(n) if a[i] == j]

        removed = list(dict.fromkeys(int(i) for i in removed))
        if not removed:
            removed = [int(rng.integers(0, n))]
        base = np.array(x, dtype=float, copy=True)
        for i in removed:
            base[i] = -1.0
        return base, removed

    # ------------------------------------------------------------ 修复
    def repair(self, x, removed: List[int], op: int, rng) -> np.ndarray:
        """对移除后的货源按指定修复算子重新插入，返回修复后的完整染色体。
        
        Args:
            x (numpy.ndarray): 破坏后的染色体。
            removed (list[int]): 待重新分配的货源下标。
            op (int): 修复算子下标。
            rng (numpy.random.Generator): 随机数发生器。
        
        Returns:
            numpy.ndarray: 修复后的完整染色体。
        """
        inst = self.inst
        n, m = inst.n_sources, inst.n_ports
        a = np.rint(np.asarray(x[:n], dtype=float)).astype(int)
        loads = [0.0] * m
        for i, j in enumerate(a):
            if j >= 0:
                loads[j] += inst.source_demand[inst.source_ids[i]]
        pending = set(removed)
        name = REPAIR[op]

        def options(i, mode):
            """枚举货源 i 的所有可插入港口及增量成本，返回按成本升序的候选列表。
            
            Args:
                i (int): 货源下标。
                mode (str): 修复模式（greedy / route_aware）。
            
            Returns:
                list[tuple[float, int]]: (增量成本, 港口下标) 升序列表。
            """
            sid = inst.source_ids[i]
            q = inst.source_demand[sid]
            out = []
            for pos, j in enumerate(inst.service_idx[i]):
                if loads[j] + q > inst.cap_vec[j] + 1e-8:
                    continue
                cost = q * inst.cost_mat[i][j]
                if loads[j] <= TOL:
                    cost += inst.open_vec[j] * 0.35
                if mode == "route_aware":
                    # 已装货的港口优先：合舱可减少航次数与挂靠绕行
                    k_elig = len(inst.eligible_vessels[inst.port_ids[j]])
                    cost -= 0.6 * q * inst.cost_mat[i][j] * (1.0 if loads[j] > TOL else 0.0)
                    cost += 25.0 / max(1, k_elig)
                out.append((cost, j))
            return sorted(out)

        order = sorted(pending, key=lambda i: len(inst.service_ports_of(inst.source_ids[i])))
        if name == "greedy":
            for i in order:
                opts = options(i, "greedy")
                if not opts:
                    continue
                _, j = opts[0]
                a[i] = j
                loads[j] += inst.source_demand[inst.source_ids[i]]
                pending.discard(i)
        elif name == "regret2":
            while pending:
                pick, pick_opts, best_regret = None, None, -1e18
                for i in pending:
                    opts = options(i, "greedy")
                    if not opts:
                        continue
                    regret = (opts[1][0] - opts[0][0]) if len(opts) >= 2 else 1e9
                    if regret > best_regret:
                        pick, pick_opts, best_regret = i, opts, regret
                if pick is None:
                    break
                _, j = pick_opts[0]
                a[pick] = j
                loads[j] += inst.source_demand[inst.source_ids[pick]]
                pending.discard(pick)
        else:
            for i in order:
                opts = options(i, "route_aware")
                if not opts:
                    continue
                _, j = opts[0]
                a[i] = j
                loads[j] += inst.source_demand[inst.source_ids[i]]
                pending.discard(i)

        # 仍未插入的货源退回最小增量成本港，交由统一修复兜底
        for i in sorted(pending):
            sid = inst.source_ids[i]
            best, best_cost = -1, 1e18
            for pos, j in enumerate(inst.service_idx[i]):
                c = inst.cost_mat[i][j] + (inst.open_vec[j] if loads[j] <= TOL else 0.0)
                if c < best_cost:
                    best, best_cost = j, c
            if best < 0:
                best = inst.service_idx[i][0]
            a[i] = best
            loads[a[i]] += inst.source_demand[sid]

        fixed, _ = repair_assignment(inst, a)
        out = np.array(x, dtype=float, copy=True)
        out[:n] = fixed
        return out

    # ------------------------------------------------------------ 组合一步
    def step(self, x, rng):
        """执行一次破坏 + 修复，返回候选染色体及所用算子下标。
        
        Args:
            x (numpy.ndarray): 当前染色体。
            rng (numpy.random.Generator): 随机数发生器。
        
        Returns:
            tuple[numpy.ndarray, int, int]: (候选染色体, 破坏算子下标, 修复算子下标)。
        """
        d = self.choose(rng, "destroy")
        r = self.choose(rng, "repair")
        base, removed = self.destroy(x, d, rng)
        cand = self.repair(base, removed, r, rng)
        return cand, d, r
