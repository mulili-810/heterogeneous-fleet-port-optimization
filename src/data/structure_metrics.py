# -*- coding: utf-8 -*-
"""实例与解的航线结构指标：多港挂靠率、最长挂靠数、三港可行组合数、排序收益。"""
from __future__ import annotations

import math

from itertools import combinations, permutations
from typing import Dict, List

from ..model.instance import Instance
from ..alg.decoder import DecodedSolution, route_distance


def structure_of(inst: Instance, sol: DecodedSolution) -> Dict[str, float]:
    """计算实例与解的航线结构指标（多港挂靠率、三港组合、顺序效应等）。
    
    Args:
        inst (Instance): 实例对象。
        sol (DecodedSolution): 解码解。
    
    Returns:
        dict[str, float]: 结构指标字典。
    """
    routes = [r for r in sol.ship_routes.values() if r]
    loads = sol.port_load
    n_routes = len(routes)
    multi = sum(1 for r in routes if len(r) >= 2)
    triple = sum(1 for r in routes if len(r) >= 3)

    # 可行的三港组合数：存在某艘船同时适配三港且容量足够。
    used = sol.used_ports
    n_triples = 0
    for j1, j2, j3 in combinations(used, 3):
        ps = [inst.port_ids[j] for j in (j1, j2, j3)]
        need = loads[j1] + loads[j2] + loads[j3]
        for k in inst.vessel_ids:
            if all(k in inst.eligible_vessels[p] for p in ps) and need <= inst.vessel_capacity[k] + 1e-9:
                n_triples += 1
                break

    # 排序效应：对 3–6 个港口的航线穷举访问顺序，看最好与最差差多少
    gain, base = 0.0, 0.0
    for k, route in sol.ship_routes.items():
        if not (3 <= len(route) <= 6):
            continue
        ds = [route_distance(inst, k, list(pm)) for pm in permutations(route)]
        ds = [d for d in ds if math.isfinite(d)]
        if len(ds) < 2:
            continue
        best, worst = min(ds), max(ds)
        if best > 0:
            base += best
            gain += (worst - best)

    return {
        "n_routes": n_routes,
        "open_ports": len(sol.used_ports),
        "multi_port_rate": (multi / n_routes) if n_routes else 0.0,
        "triple_port_rate": (triple / n_routes) if n_routes else 0.0,
        "avg_ports_per_route": (sum(len(r) for r in routes) / n_routes) if n_routes else 0.0,
        "max_ports_per_route": max((len(r) for r in routes), default=0),
        "n_feasible_triples": n_triples,
        "order_gain_share": (gain / base) if base > 0 else 0.0,
        "vessels_used": len(routes),
    }


def distinct_structures(inst: Instance, solutions: List[DecodedSolution]) -> int:
    """统计结构互不相同的可行解个数（按开港集合 + 港船分组判定）。
    
    Args:
        inst (Instance): 实例对象。
        solutions (list[DecodedSolution]): 解列表。
    
    Returns:
        int: 不同结构数。
    """
    seen = set()
    for s in solutions:
        if not s.feasible:
            continue
        groups = tuple(sorted(
            (k, tuple(sorted(s.ship_routes[k]))) for k in s.ship_routes))
        seen.add(groups)
    return len(seen)
