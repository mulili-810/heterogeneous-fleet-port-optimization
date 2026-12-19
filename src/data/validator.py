# -*- coding: utf-8 -*-
"""实例校验：G03-B 原协议 13 项 + 问题深化专属 6 项，共 19 项，逐项实际执行。"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from ..model.instance import Instance, INF
from ..alg.decoder import construct_greedy, decode, make_chromosome
from .structure_metrics import structure_of

PROTOCOL_PRESSURE = {"tiny": 0.65, "small": 0.70, "medium": 0.75, "large": 0.80,
                     "xlarge": 0.82}
PROTOCOL_SCALE = {"tiny": (6, 4, 2, 15), "small": (12, 6, 4, 30),
                  "medium": (28, 10, 6, 60), "large": (50, 13, 10, 100),
                  "xlarge": (72, 16, 12, 150)}


def _dijkstra(edge_data, source):
    """Dijkstra 单源最短路（基于航段表）。
    
    Args:
        edge_data (dict): 航段数据。
        source (str): 源节点。
    
    Returns:
        dict: 距离字典。
    """
    graph = {}
    for (u, v), e in edge_data.items():
        if not e["navigable"]:
            continue
        graph.setdefault(u, []).append((v, e["distance"]))
        graph.setdefault(v, []).append((u, e["distance"]))
    dist = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        du, u = heapq.heappop(heap)
        if du > dist.get(u, INF) + 1e-12:
            continue
        for v, w in graph.get(u, []):
            nd = du + w
            if nd < dist.get(v, INF) - 1e-12:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def _fingerprint(inst: Instance) -> str:
    """计算实例关键字段的 MD5 指纹（用于同种子可复现校验）。
    
    Args:
        inst (Instance): 实例对象。
    
    Returns:
        str: 十六进制指纹。
    """
    parts = [inst.name, str(inst.n_sources), str(inst.n_ports)]
    parts += [f"{i}:{inst.source_demand[i]:.6f}" for i in inst.source_ids]
    parts += [f"{p}:{inst.port_capacity[p]:.6f}" for p in inst.port_ids]
    parts += [f"{k}:{inst.vessel_capacity[k]:.6f}" for k in inst.vessel_ids]
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()


def validate(inst: Instance, check_reproducible: bool = True) -> dict:
    """执行 19 项合法性校验（原协议 13 项 + 深化专属 6 项）。
    
    Args:
        inst (Instance): 实例对象。
        check_reproducible (bool): 是否执行同种子可复现校验。
    
    Returns:
        dict: 含逐项检查、是否通过、通过数与结构指标的字典。
    """
    checks = []

    def add(name, ok, detail):
        """追加一条校验记录。
        
        Args:
            name (str): 校验项名称。
            ok (bool): 是否通过。
            detail (str): 明细。
        """
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})

    # ---------------- 原协议 13 项 ----------------
    add("P01_gateway_unique", inst.gateway == "PG" and inst.gateway_node in inst.node_xy,
        f"gateway={inst.gateway}, node={inst.gateway_node}")

    nodes = [inst.port_node[p] for p in inst.port_ids]
    add("P02_port_node_binding", len(set(nodes)) == len(nodes) and inst.gateway_node not in nodes,
        f"ports={inst.n_ports}, duplicated={len(nodes) - len(set(nodes))}")

    miss = [i for i in inst.source_ids if not inst.service_ports_of(i)]
    add("P03_source_service_nonempty", not miss, f"uncovered={len(miss)}")

    unreachable = []
    for p in inst.port_ids:
        dist = _dijkstra(inst.edge_data, inst.gateway_node)
        if not math.isfinite(dist.get(inst.port_node[p], INF)):
            unreachable.append(p)
    add("P04_port_reachable", not unreachable, f"unreachable={unreachable}")

    qmax = max(inst.vessel_capacity.values())
    over = [i for i in inst.source_ids if inst.source_demand[i] > qmax + 1e-9]
    add("P05_source_within_vessel", not over,
        f"max_source={max(inst.source_demand.values()):.3f}, max_vessel={qmax:.3f}")

    add("P06_fleet_capacity", inst.total_demand() <= inst.total_vessel_capacity() + 1e-6,
        f"demand={inst.total_demand():.3f}, fleet={inst.total_vessel_capacity():.3f}")

    add("P07_port_capacity", inst.total_demand() <= inst.total_port_capacity() + 1e-6,
        f"demand={inst.total_demand():.3f}, ports={inst.total_port_capacity():.3f}")

    # 距离矩阵与独立 Dijkstra 重算一致
    terminals = [inst.gateway] + inst.port_ids
    max_err, bad_pair = 0.0, None
    for a in terminals:
        dist = _dijkstra(inst.edge_data, inst.node_of_port(a))
        for b in terminals:
            stored = inst.port_dist_all.get((a, b), INF)
            rec = dist.get(inst.node_of_port(b), INF)
            if math.isfinite(stored) and math.isfinite(rec):
                err = abs(stored - rec)
                if err > max_err:
                    max_err, bad_pair = err, (a, b)
    add("P08_distance_matrix_consistent", max_err <= 1e-6,
        f"max_abs_error={max_err:.3e} at {bad_pair}")

    target = PROTOCOL_PRESSURE[inst.scale]
    actual = inst.total_demand() / inst.total_vessel_capacity()
    add("P09_pressure_target", abs(actual - target) <= 0.02,
        f"target={target:.2f}, actual={actual:.4f}")

    # 参考解集合：贪心解 + 4 个随机扰动解，用于判定实例的航线结构是否非平凡
    ref_sols = []
    base = construct_greedy(inst)
    ref_sols.append(decode(inst, make_chromosome(inst, base,
                                                 np.random.default_rng(inst.seed))))
    for t in range(4):
        rng_t = np.random.default_rng(inst.seed + 17 * (t + 1))
        alt = make_chromosome(inst, base, rng_t)
        for i, sid in enumerate(inst.source_ids):
            svc = inst.service_ports_of(sid)
            if len(svc) > 1 and rng_t.random() < 0.5:
                alt[i] = inst.port_ids.index(svc[int(rng_t.integers(0, len(svc)))])
        ref_sols.append(decode(inst, alt))
    feasible_refs = [x for x in ref_sols if x.feasible] or ref_sols
    sol = min(feasible_refs, key=lambda x: x.total_cost if x.feasible else 1e30)
    met = structure_of(inst, sol)
    # 结构指标取参考解集合上的最好值，避免因单个构造解较差而误判实例退化
    for other in feasible_refs:
        m2 = structure_of(inst, other)
        for key in ("max_ports_per_route", "multi_port_rate", "triple_port_rate",
                    "n_feasible_triples", "avg_ports_per_route", "order_gain_share"):
            met[key] = max(met.get(key, 0.0), m2[key])
    add("P10_no_single_port_degeneracy", met["max_ports_per_route"] >= 2,
        f"max_ports_per_route={met['max_ports_per_route']}, multi_port_rate={met['multi_port_rate']:.3f}")

    if check_reproducible:
        from .generator import generate
        with tempfile.TemporaryDirectory() as td:
            again = generate(inst.scale, inst.seed, td,
                             variant=int(inst.params.get("variant", 0)))
            same = _fingerprint(again) == _fingerprint(inst)
        add("P11_seed_reproducible", same, "regenerated fingerprint identical")
    else:
        add("P11_seed_reproducible", True, "skipped")

    add("P12_constructible_feasible", sol.feasible,
        f"feasible={sol.feasible}, cost={sol.total_cost:.3f}, violation={sol.violation:.3g}")

    ns, m, K, nodes_n = PROTOCOL_SCALE[inst.scale]
    tiny_ok = (inst.scale != "tiny") or (inst.n_sources <= 8 and inst.n_ports <= 6)
    add("P13_tiny_manual_check",
        inst.n_sources == ns and inst.n_ports == m and inst.n_vessels == K
        and len(inst.node_xy) == nodes_n and tiny_ok,
        f"sources={inst.n_sources}/{ns}, ports={inst.n_ports}/{m}, "
        f"vessels={inst.n_vessels}/{K}, nodes={len(inst.node_xy)}/{nodes_n}")

    # ---------------- 深化专属 6 项 ----------------
    no_vessel = [p for p in inst.port_ids if not inst.eligible_vessels[p]]
    add("D14_port_draft_eligible", not no_vessel,
        f"ports_without_vessel={no_vessel}")

    depth_ok, worst = True, None
    for k in inst.vessel_ids:
        need = inst.required_depth(k)
        for (a, b), path in inst.vessel_path[k].items():
            if not path:
                continue
            seq = path.split(">")
            for u, v in zip(seq, seq[1:]):
                e = inst.edge_data.get((u, v)) or inst.edge_data.get((v, u))
                if e is None or e["min_water_depth"] + 1e-9 < need:
                    depth_ok, worst = False, (k, u, v)
                    break
            if not depth_ok:
                break
        if not depth_ok:
            break
    add("D15_depth_filter_consistent", depth_ok, f"violation={worst}")

    roundtrip_bad = []
    for k in inst.vessel_ids:
        reach = [p for p in inst.port_ids if k in inst.eligible_vessels[p]]
        if reach and not any(math.isfinite(inst.dist_of(k, inst.gateway, p)) for p in reach):
            roundtrip_bad.append(k)
    add("D16_vessel_roundtrip", not roundtrip_bad, f"vessels={roundtrip_bad}")

    caps = {round(inst.vessel_capacity[k], 6) for k in inst.vessel_ids}
    drafts = {round(inst.vessel_draft[k], 6) for k in inst.vessel_ids}
    ckms = {round(inst.vessel_ckm[k], 6) for k in inst.vessel_ids}
    add("D17_heterogeneity_effective",
        len(inst.vessel_ids) == 1 or (len(caps) >= 2 and len(drafts) >= 2 and len(ckms) >= 2),
        f"capacity_levels={len(caps)}, draft_levels={len(drafts)}, cost_levels={len(ckms)}")

    if inst.scale in ("medium", "large"):
        ok18 = (met["max_ports_per_route"] >= 3) and (met["n_feasible_triples"] >= 2)
        add("D18_triple_port_structure", ok18,
            f"feasible_triples={met['n_feasible_triples']}, max_ports={met['max_ports_per_route']}")
    else:
        add("D18_triple_port_structure", True, "not required for tiny/small")

    # 至少能构造出两种结构不同的可行方案（开港集合 + 港船分组不同）
    rng = np.random.default_rng(inst.seed + 1)
    keyset = set()
    for s0 in feasible_refs:
        if s0.feasible:
            keyset.add(tuple(sorted((k, tuple(sorted(v))) for k, v in s0.ship_routes.items())))
    for _ in range(30):
        alt = make_chromosome(inst, base, rng)
        for i, sid in enumerate(inst.source_ids):
            svc = inst.service_ports_of(sid)
            if len(svc) > 1 and rng.random() < 0.35:
                alt[i] = inst.port_ids.index(svc[int(rng.integers(0, len(svc)))])
        alt[inst.n_sources:inst.n_sources + inst.n_ports] = rng.permutation(
            alt[inst.n_sources:inst.n_sources + inst.n_ports])
        alt2 = decode(inst, alt)
        if alt2.feasible:
            keyset.add(tuple(sorted((k, tuple(sorted(v))) for k, v in alt2.ship_routes.items())))
        if len(keyset) >= 2:
            break
    add("D19_multi_solution_structure", len(keyset) >= 2,
        f"distinct_feasible_structures={len(keyset)}")

    return {
        "instance": inst.name,
        "scale": inst.scale,
        "passed": all(c["passed"] for c in checks),
        "n_checks": len(checks),
        "n_passed": sum(c["passed"] for c in checks),
        "checks": checks,
        "structure": met,
        "summary": {
            "total_demand": inst.total_demand(),
            "total_fleet_capacity": inst.total_vessel_capacity(),
            "total_port_capacity": inst.total_port_capacity(),
            "pressure": actual,
            "n_waterway_nodes": len(inst.node_xy),
            "n_waterway_edges": len(inst.edge_data),
        },
    }


def validate_suite(root):
    """校验整套实例并把逐实例报告写入 data/instances/<名>/validation_report.json。
    
    Args:
        root (str | Path): 工程根目录。
    
    Returns:
        dict: 汇总校验结果。
    """
    root = Path(root)
    reports = []
    for folder in sorted((root / "data" / "instances").glob("*")):
        if not folder.is_dir():
            continue
        inst = Instance.load_from_csv(folder)
        rep = validate(inst)
        (folder / "validation_report.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        reports.append(rep)
        print(f"[validate] {rep['instance']:14s} {rep['n_passed']}/{rep['n_checks']} "
              f"max_ports={rep['structure']['max_ports_per_route']} "
              f"multi={rep['structure']['multi_port_rate']:.2f} "
              f"triples={rep['structure']['n_feasible_triples']}")
        for c in rep["checks"]:
            if not c["passed"]:
                print(f"    FAIL {c['check']}: {c['detail']}")
    summary = {"passed": all(r["passed"] for r in reports), "n_instances": len(reports),
               "instances": reports}
    (root / "data" / "validation_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
