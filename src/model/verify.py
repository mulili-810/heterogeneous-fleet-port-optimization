# -*- coding: utf-8 -*-
"""COPT 解的独立复核：只读输入数据重算，不复用求解器表达式。"""
from __future__ import annotations

import math
from typing import Any, Dict

from .instance import Instance


def verify_copt_result(inst: Instance, result: Dict[str, Any], tol: float = 1e-6) -> dict:
    """独立复核 COPT 解：只读输入数据重算，不复用求解器表达式。
    
    Args:
        inst (Instance): 问题实例。
        result (dict): COPT 求解结果字典。
        tol (float): 数值容差。
    
    Returns:
        dict: 含逐项检查、是否全部通过、重算目标值与误差的字典。
    """
    checks = []

    def add(name, ok, detail):
        """追加一条复核检查记录。
        
        Args:
            name (str): 检查项名称。
            ok (bool): 是否通过。
            detail (str): 检查明细。
        """
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})

    if result.get("objective") is None:
        add("has_incumbent", False, "COPT 未返回可行解")
        return {"instance": inst.name, "passed": False, "checks": checks,
                "recomputed_objective": None, "objective_abs_error": None}

    assignment = result.get("source_assignment", {})
    port_vessel = result.get("port_vessel_assignment", {})
    routes = result.get("routes", {})
    open_ports = set(result.get("open_ports", []))

    add("all_sources_assigned", set(assignment) == set(inst.source_ids),
        f"assigned={len(assignment)}/{inst.n_sources}")

    port_load = {p: 0.0 for p in inst.port_ids}
    service_ok, collection = True, 0.0
    for sid, p in assignment.items():
        if p not in inst.service_ports_of(sid):
            service_ok = False
        port_load[p] += inst.source_demand[sid]
        collection += inst.source_demand[sid] * inst.collection_cost_of(sid, p)
    add("service_radius", service_ok, "每个货源分配到其服务半径内的港口")

    add("port_throughput",
        all(port_load[p] <= inst.port_capacity[p] + tol for p in inst.port_ids),
        f"max_load={max(port_load.values(), default=0.0):.6f}")

    nonempty = {p for p, q in port_load.items() if q > tol}
    add("open_port_link", nonempty == open_ports,
        f"open={len(open_ports)}, nonempty={len(nonempty)}")

    add("one_vessel_per_open_port", set(port_vessel) == open_ports,
        f"assigned_ports={len(port_vessel)}, open_ports={len(open_ports)}")

    compatibility = all(k in inst.eligible_vessels.get(p, []) for p, k in port_vessel.items())
    add("draft_compatibility", compatibility,
        "所有港—船指派满足港口允许吃水与船舶可行网络")

    # 路线完整性：每个被指派的船舶都必须出现在 routes 中，且恰好访问其被指派的港口
    used_vessels = {k for k in port_vessel.values()}
    route_ok, detail = True, []
    if set(routes) != used_vessels:
        route_ok = False
        detail.append(f"routes={sorted(routes)} vs used={sorted(used_vessels)}")
    for k in used_vessels:
        seq = routes.get(k, [])
        expected = {p for p, kk in port_vessel.items() if kk == k}
        if len(seq) != len(set(seq)):
            route_ok = False
            detail.append(f"{k} 重复挂靠")
        if set(seq) != expected:
            route_ok = False
            detail.append(f"{k} 挂靠集合不一致")
    add("route_completeness", route_ok, "; ".join(detail) or "每艘船恰访问其全部被指派港口一次")

    vessel_load = {k: 0.0 for k in inst.vessel_ids}
    for p in open_ports:
        k = port_vessel.get(p)
        if k:
            vessel_load[k] += port_load[p]
    add("vessel_capacity",
        all(vessel_load[k] <= inst.vessel_capacity[k] + tol for k in inst.vessel_ids),
        f"max_ratio={max((vessel_load[k] / inst.vessel_capacity[k] for k in inst.vessel_ids), default=0):.6f}")

    sailing, fixed, depth_ok = 0.0, 0.0, True
    for k, seq in routes.items():
        if not seq:
            continue
        fixed += inst.vessel_fixed[k]
        nodes = [inst.gateway] + list(seq) + [inst.gateway]
        for a, b in zip(nodes, nodes[1:]):
            d = inst.dist_of(k, a, b)
            if not math.isfinite(d):
                depth_ok = False
                continue
            sailing += inst.vessel_ckm[k] * d
            path = inst.path_of(k, a, b).split(">")
            need = inst.required_depth(k)
            for uu, vv in zip(path, path[1:]):
                e = inst.edge_data.get((uu, vv)) or inst.edge_data.get((vv, uu))
                if e is None or not e["navigable"] or e["min_water_depth"] + tol < need:
                    depth_ok = False
    add("static_depth_feasible", depth_ok, "航线每一段的水深均不低于 d_k + Δ")

    open_cost = sum(inst.port_open_cost[p] for p in open_ports)
    recomputed = open_cost + collection + fixed + sailing
    err = abs(recomputed - float(result["objective"]))
    add("objective_recalculation", err <= tol * max(1.0, abs(recomputed)),
        f"solver={float(result['objective']):.9f}; recomputed={recomputed:.9f}; abs_error={err:.3e}")

    return {"instance": inst.name, "passed": all(c["passed"] for c in checks),
            "checks": checks, "recomputed_objective": recomputed,
            "objective_abs_error": err,
            "cost_breakdown": {"port_open": open_cost, "collection": collection,
                               "vessel_fixed": fixed, "sailing": sailing}}
