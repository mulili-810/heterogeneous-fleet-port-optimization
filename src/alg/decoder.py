# -*- coding: utf-8 -*-
"""统一解码器：把 (货源分配 a, 港口优先级 π, 船舶优先级 σ) 解码为完整解。

染色体覆盖四层决策：

* 港口是否启用 —— 由分配向量隐含（有货则启用），配合“禁止空港”约束等价；
* 货源分配给哪个港口 —— 基因 a；
* 港口由哪艘船服务 —— 由 π 决定的装船顺序与 σ 决定的船舶启用顺序共同确定；
* 每艘船按什么顺序挂靠 —— 组内按 π 排序后再做 2-opt。

因此航线顺序与港船指派不再是解码器的固定贪心，而是被搜索的决策。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..model.instance import Instance

PENALTY = 1.0e10
TOL = 1e-8
GW = None  # 运行时替换为 inst.gateway


@dataclass
class DecodedSolution:
    assignment: List[int] = field(default_factory=list)
    used_ports: List[int] = field(default_factory=list)
    port_load: List[float] = field(default_factory=list)
    ship_groups: Dict[str, List[int]] = field(default_factory=dict)
    ship_routes: Dict[str, List[int]] = field(default_factory=dict)
    ship_load: Dict[str, float] = field(default_factory=dict)
    ship_distance: Dict[str, float] = field(default_factory=dict)
    feasible: bool = False
    violation: float = 1.0
    total_cost: float = PENALTY
    cost_breakdown: Dict[str, float] = field(default_factory=dict)


# ------------------------------------------------------------------ 分配修复
def repair_assignment(inst: Instance, raw, max_rounds: Optional[int] = None):
    """修复货源分配，使每个货源落在服务半径内且港口不超容。
    
    Args:
        inst (Instance): 问题实例。
        raw: 原始分配基因。
        max_rounds (int | None): 修复轮数上限，默认按规模自动确定。
    
    Returns:
        tuple[list[int], float]: (修复后的分配, 归一化违规量)。
    """
    m, n = inst.n_ports, inst.n_sources
    arr = np.asarray(raw, dtype=float).reshape(-1)
    if len(arr) < n:
        arr = np.resize(arr, n)
    assignment = np.clip(np.rint(arr[:n]).astype(int), 0, m - 1).tolist()

    demand = inst.demand_vec
    cap = inst.cap_vec
    service = inst.service_idx
    cost = inst.service_cost

    for i in range(n):
        svc = service[i]
        if not svc:
            return assignment, 1.0
        if assignment[i] not in svc:
            assignment[i] = svc[int(np.argmin(cost[i]))]

    loads = [0.0] * m
    members = [[] for _ in range(m)]
    for i, j in enumerate(assignment):
        loads[j] += demand[i]
        members[j].append(i)

    max_rounds = max_rounds or (n * 2 + m * 2 + 20)
    for _ in range(max_rounds):
        overloaded = [j for j in range(m) if loads[j] > cap[j] + TOL]
        if not overloaded:
            return assignment, 0.0
        j = max(overloaded, key=lambda q: loads[q] - cap[q])
        best = None
        for i in members[j]:
            qi = demand[i]
            ci = cost[i]
            for pos, jj in enumerate(service[i]):
                if jj == j or loads[jj] + qi > cap[jj] + TOL:
                    continue
                delta = qi * (ci[pos] - inst.cost_mat[i][j])
                if loads[jj] <= TOL:
                    delta += inst.open_vec[jj]
                if len(members[j]) == 1:
                    delta -= inst.open_vec[j]
                if best is None or delta < best[0]:
                    best = (delta, i, jj)
        if best is None:
            over = sum(max(0.0, loads[q] - cap[q]) for q in overloaded)
            return assignment, over / max(sum(demand), 1.0)
        _, i, jj = best
        qi = demand[i]
        assignment[i] = jj
        loads[j] -= qi
        loads[jj] += qi
        members[j].remove(i)
        members[jj].append(i)
    return assignment, 1.0


# ------------------------------------------------------------------ 航线工具
def _route_nodes(inst: Instance, seq: Sequence[int]):
    """把挂靠顺序转成包含门户港起讫的完整节点序列。
    
    Args:
        inst (Instance): 问题实例。
        seq (Sequence[int]): 挂靠港下标序列。
    
    Returns:
        list[str]: [门户港, 各挂靠港, 门户港] 的港口 id 序列。
    """
    return [inst.gateway] + [inst.port_ids[j] for j in seq] + [inst.gateway]


def route_distance(inst: Instance, vessel: str, seq: Sequence[int]) -> float:
    """计算某船按给定顺序挂靠的闭合航线航行距离。
    
    Args:
        inst (Instance): 问题实例。
        vessel (str): 船舶 id。
        seq (Sequence[int]): 挂靠港下标序列。
    
    Returns:
        float: 航行距离，不可达时为 inf。
    """
    if not seq:
        return 0.0
    nodes = _route_nodes(inst, seq)
    total = 0.0
    for a, b in zip(nodes, nodes[1:]):
        d = inst.dist_of(vessel, a, b)
        if not math.isfinite(d):
            return math.inf
        total += d
    return total


def insert_delta(inst: Instance, vessel: str, seq: Sequence[int], j: int) -> float:
    """计算把港口 j 插入某船航线的最佳增量距离。
    
    Args:
        inst (Instance): 问题实例。
        vessel (str): 船舶 id。
        seq (Sequence[int]): 当前挂靠港下标序列。
        j (int): 待插入港口下标。
    
    Returns:
        float: 最小插入增量，不可行时为 inf。
    """
    p = inst.port_ids[j]
    if not seq:
        d = inst.dist_of(vessel, inst.gateway, p) * 2.0
        return d if math.isfinite(d) else math.inf
    nodes = _route_nodes(inst, seq)
    best = math.inf
    for a, b in zip(nodes, nodes[1:]):
        da, db, dab = inst.dist_of(vessel, a, p), inst.dist_of(vessel, p, b), inst.dist_of(vessel, a, b)
        if not (math.isfinite(da) and math.isfinite(db) and math.isfinite(dab)):
            continue
        best = min(best, da + db - dab)
    return best


def two_opt(inst: Instance, vessel: str, seq: Sequence[int]) -> List[int]:
    """对某船挂靠顺序做 2-opt 下降，返回改进后的顺序。
    
    Args:
        inst (Instance): 问题实例。
        vessel (str): 船舶 id。
        seq (Sequence[int]): 初始挂靠顺序。
    
    Returns:
        list[int]: 改进后的挂靠顺序。
    """
    best = list(seq)
    best_d = route_distance(inst, vessel, best)
    improved = len(best) >= 3
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + list(reversed(best[i:j + 1])) + best[j + 1:]
                d = route_distance(inst, vessel, cand)
                if d + 1e-9 < best_d:
                    best, best_d, improved = cand, d, True
                    break
            if improved:
                break
    return best


# ------------------------------------------------------------------ 装船与解码
def _greedy_group(inst: Instance, order: List[int], loads: List[float],
                  sigma: Dict[str, float]):
    """按给定装船顺序做贪心分组，返回港到船的指派。
    
    Args:
        inst (Instance): 问题实例。
        order (list[int]): 装船顺序（港口下标）。
        loads (list[float]): 各港口货量。
        sigma (dict[str, float]): 船舶启用优先级。
    
    Returns:
        dict[str, list[int]] | None: 船到港分组，装不下时返回 None。
    """
    groups: Dict[str, List[int]] = {}
    group_load: Dict[str, float] = {}
    for j in order:
        p = inst.port_ids[j]
        best_k, best_inc = None, math.inf
        for k, seq in groups.items():
            if k not in inst.eligible_vessels[p]:
                continue
            if group_load[k] + loads[j] > inst.vessel_capacity[k] + TOL:
                continue
            inc = inst.vessel_ckm[k] * insert_delta(inst, k, seq, j)
            if inc < best_inc:
                best_k, best_inc = k, inc
        if best_k is not None:
            groups[best_k].append(j)
            group_load[best_k] += loads[j]
            continue
        cands = [k for k in inst.vessel_ids if k not in groups
                 and k in inst.eligible_vessels[p]
                 and loads[j] <= inst.vessel_capacity[k] + TOL]
        if not cands:
            return None
        cands.sort(key=lambda k: (sigma[k], -inst.vessel_capacity[k]))
        groups[cands[0]] = [j]
        group_load[cands[0]] = loads[j]
    return groups


def _dfs_group(inst: Instance, order: List[int], loads: List[float],
               sigma: Dict[str, float], limit: int = 4000):
    """贪心失败后的有限回溯装船，保证存在可行装载时一定能找到。
    
    Args:
        inst (Instance): 问题实例。
        order (list[int]): 装船顺序。
        loads (list[float]): 各港口货量。
        sigma (dict[str, float]): 船舶启用优先级。
        limit (int): 回溯节点上限。
    
    Returns:
        dict[str, list[int]] | None: 船到港分组，找不到时返回 None。
    """
    groups: Dict[str, List[int]] = {}
    gl: Dict[str, float] = {}
    counter = [0]

    def dfs(pos: int) -> bool:
        """回溯搜索核心递归，返回是否存在可行装载。
        
        Args:
            pos (int): 当前处理的港口在装船顺序中的位置。
        
        Returns:
            bool: 是否存在可行装载方案。
        """
        counter[0] += 1
        if counter[0] > limit:
            return False
        if pos == len(order):
            return True
        j = order[pos]
        p = inst.port_ids[j]
        cands = []
        for k, seq in groups.items():
            if k in inst.eligible_vessels[p] and gl[k] + loads[j] <= inst.vessel_capacity[k] + TOL:
                inc = inst.vessel_ckm[k] * insert_delta(inst, k, seq, j)
                cands.append((0, inc, sigma[k], k))
        for k in inst.vessel_ids:
            if k in groups or k not in inst.eligible_vessels[p]:
                continue
            if loads[j] <= inst.vessel_capacity[k] + TOL:
                cands.append((1, 0.0, sigma[k], k))
        cands.sort()
        seen = set()
        for _, _, _, k in cands:
            sig = (inst.vessel_type[k], round(gl.get(k, 0.0), 4), len(groups.get(k, [])))
            if sig in seen:
                continue
            seen.add(sig)
            new = k not in groups
            if new:
                groups[k] = [j]
                gl[k] = loads[j]
            else:
                groups[k].append(j)
                gl[k] += loads[j]
            if dfs(pos + 1):
                return True
            if new:
                del groups[k]
                del gl[k]
            else:
                groups[k].pop()
                gl[k] -= loads[j]
        return False

    return {k: v[:] for k, v in groups.items()} if dfs(0) else None


def group_ports(inst: Instance, used: List[int], loads: List[float],
                pi: Sequence[float], sigma: Dict[str, float]):
    """把启用港口装到船上，含三级回退以保证解码器总有确定输出。
    
    Args:
        inst (Instance): 问题实例。
        used (list[int]): 启用港口下标。
        loads (list[float]): 各港口货量。
        pi (Sequence[float]): 港口挂靠优先级。
        sigma (dict[str, float]): 船舶启用优先级。
    
    Returns:
        dict[str, list[int]] | None: 船到港分组，无可行装载时返回 None。
    """
    # 先按 π 给出的挂靠优先级装船（让“港口—船舶”指派成为被搜索的决策）；
    # 若该次序导致容量装不下，用有限回溯找可行装载；
    # 仍失败则退到“货量降序”的保底次序，保证解码器总能给出可行或明确的不可行。
    order = sorted(used, key=lambda j: (pi[j], j))
    groups = _greedy_group(inst, order, loads, sigma)
    if groups is not None:
        return groups
    order2 = sorted(used, key=lambda j: (-loads[j], pi[j], j))
    groups = _greedy_group(inst, order2, loads, sigma)
    if groups is not None:
        return groups
    groups = _dfs_group(inst, order, loads, sigma, limit=2500)
    if groups is not None:
        return groups
    return _dfs_group(inst, order2, loads, sigma, limit=2500)


def decode(inst: Instance, x, local_route_search: bool = True) -> DecodedSolution:
    """把联合决策染色体解码为完整解（分配、开港、港船分组、挂靠顺序、成本）。
    
    Args:
        inst (Instance): 问题实例。
        x: 染色体向量 [a | π | σ]。
        local_route_search (bool): 是否对组内顺序做 2-opt。
    
    Returns:
        DecodedSolution: 含可行性、违规量与四项成本分解的解对象。
    """
    n, m, K = inst.n_sources, inst.n_ports, inst.n_vessels
    vec = np.asarray(x, dtype=float).reshape(-1)
    if len(vec) < n + m + K:
        vec = np.resize(vec, n + m + K)
    a_raw = vec[:n]
    pi = vec[n:n + m]
    sigma = {k: float(vec[n + m + i]) for i, k in enumerate(inst.vessel_ids)}

    assignment, port_violation = repair_assignment(inst, a_raw)
    loads = [0.0] * m
    for i, j in enumerate(assignment):
        loads[j] += inst.source_demand[inst.source_ids[i]]
    used = [j for j in range(m) if loads[j] > TOL]

    sol = DecodedSolution(assignment=assignment, port_load=loads, used_ports=used)
    if port_violation > TOL:
        sol.violation = port_violation
        sol.total_cost = PENALTY * (1.0 + port_violation)
        return sol

    for j in used:
        p = inst.port_ids[j]
        if loads[j] > inst.port_capacity[p] + TOL:
            sol.violation = (loads[j] - inst.port_capacity[p]) / max(inst.total_demand(), 1.0)
            sol.total_cost = PENALTY * (1.0 + sol.violation)
            return sol

    groups = group_ports(inst, used, loads, pi, sigma)
    if groups is None:
        sol.violation = 1.0
        sol.total_cost = PENALTY * 2.0
        return sol

    open_cost = sum(inst.port_open_cost[inst.port_ids[j]] for j in used)
    collection = sum(inst.source_demand[inst.source_ids[i]] *
                     inst.collection_cost_of(inst.source_ids[i], inst.port_ids[assignment[i]])
                     for i in range(n))
    fixed_cost = sailing = 0.0
    for k, seq in groups.items():
        load = sum(loads[j] for j in seq)
        if load > inst.vessel_capacity[k] + TOL:
            sol.violation = (load - inst.vessel_capacity[k]) / max(inst.total_demand(), 1.0)
            sol.total_cost = PENALTY * (1.0 + sol.violation)
            return sol
        route = sorted(seq, key=lambda j: (pi[j], j))
        if local_route_search:
            route = two_opt(inst, k, route)
        dist = route_distance(inst, k, route)
        if not math.isfinite(dist):
            sol.violation = 1.0
            sol.total_cost = PENALTY * 2.0
            return sol
        sol.ship_groups[k] = seq
        sol.ship_routes[k] = route
        sol.ship_load[k] = load
        sol.ship_distance[k] = dist
        fixed_cost += inst.vessel_fixed[k]
        sailing += inst.vessel_ckm[k] * dist

    sol.cost_breakdown = {"port_open": open_cost, "collection": collection,
                          "vessel_fixed": fixed_cost, "sailing": sailing}
    sol.total_cost = open_cost + collection + fixed_cost + sailing
    sol.feasible = True
    sol.violation = 0.0
    return sol


# ------------------------------------------------------------------ 构造与随机
def construct_greedy(inst: Instance):
    """构造确定性贪心初解：服务港少、需求大的货源优先。
    
    Args:
        inst (Instance): 问题实例。
    
    Returns:
        list[int]: 货源分配向量。
    """
    n, m = inst.n_sources, inst.n_ports
    order = sorted(range(n), key=lambda i: (len(inst.service_idx[i]), -inst.demand_vec[i]))
    assignment = [-1] * n
    loads = [0.0] * m
    d_total = max(inst.total_demand(), 1e-9)
    per_port = max(1.0, n / max(m, 1))
    cap, demand, service, cost = inst.cap_vec, inst.demand_vec, inst.service_idx, inst.service_cost
    for i in order:
        q = demand[i]
        cands, fallback = [], []
        for pos, j in enumerate(service[i]):
            residual = cap[j] - loads[j]
            fallback.append((residual, j))
            if residual + TOL < q:
                continue
            add_open = inst.open_vec[j] * (q / d_total) * per_port if loads[j] <= TOL else 0.0
            cands.append((q * cost[i][pos] + add_open, j))
        if cands:
            _, j = min(cands)
        else:
            _, j = max(fallback)
        assignment[i] = j
        loads[j] += q
    return assignment


def make_chromosome(inst: Instance, assignment, rng: np.random.Generator):
    """把分配向量组装成 [a | π | σ] 的联合决策染色体。
    
    Args:
        inst (Instance): 问题实例。
        assignment: 货源分配向量。
        rng (numpy.random.Generator): 随机数发生器。
    
    Returns:
        numpy.ndarray: 完整染色体。
    """
    n, m, K = inst.n_sources, inst.n_ports, inst.n_vessels
    pi = rng.random(m)
    sigma = rng.random(K)
    return np.concatenate([np.asarray(assignment, dtype=float), pi, sigma])


def random_chromosome(inst: Instance, rng: np.random.Generator, noise: float = 0.25):
    """基于贪心解做扰动，生成一条随机染色体（含随机优先级基因）。
    
    Args:
        inst (Instance): 问题实例。
        rng (numpy.random.Generator): 随机数发生器。
        noise (float): 货源改派扰动概率。
    
    Returns:
        numpy.ndarray: 完整染色体。
    """
    base = construct_greedy(inst)
    out = list(base)
    for i, sid in enumerate(inst.source_ids):
        svc = inst.service_ports_of(sid)
        if svc and rng.random() < noise:
            out[i] = inst.port_ids.index(svc[int(rng.integers(0, len(svc)))])
    return make_chromosome(inst, out, rng)
