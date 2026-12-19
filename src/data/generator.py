# -*- coding: utf-8 -*-
"""问题深化版实例生成器。

设计原则（对应审阅意见的三条硬要求）：

1. 规模严格对齐 G03-B 数据协议：tiny 6/4/2、small 12/6/4、medium 28/10/6、
   large 50/13/10；航道节点 15/30/60/100；基础船容 60/80/100/120；
   目标运力压力 0.65/0.70/0.75/0.80。
2. 不预设港口角色。候选港在航道网络上按里程等距布设，吞吐能力、启用成本、
   最大允许吃水全部由独立分布抽样；货源用独立空间簇过程生成，不与港口绑定。
   某港是否启用完全由模型决定。
3. 空间单位为公里，服务半径取值 60–110 km；航道水深呈主干深、支汊浅的分层
   结构，使异质船队的吃水适配真正起作用。
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List

from ..model.instance import Instance

SCALES = {
    "tiny":   dict(n_sources=6,  m=4,  K=2,  Q=60,  pressure=0.65, nodes=15),
    "small":  dict(n_sources=12, m=6,  K=4,  Q=80,  pressure=0.70, nodes=30),
    "medium": dict(n_sources=28, m=10, K=6,  Q=100, pressure=0.75, nodes=60),
    "large":  dict(n_sources=50, m=13, K=10, Q=120, pressure=0.80, nodes=100),
    # 超出协议四档的压力测试规模（不进正式统计，仅验证算法可扩展性）
    "xlarge": dict(n_sources=72, m=16, K=12, Q=140, pressure=0.82, nodes=150),
}

WATERWAY = {
    "tiny":   dict(n_main=11, main_len=190.0,  n_trib=2, trib_nodes=2, trib_len=(60.0, 85.0)),
    "small":  dict(n_main=21, main_len=320.0,  n_trib=3, trib_nodes=3, trib_len=(70.0, 110.0)),
    "medium": dict(n_main=40, main_len=520.0,  n_trib=4, trib_nodes=5, trib_len=(85.0, 135.0)),
    "large":  dict(n_main=65, main_len=760.0,  n_trib=5, trib_nodes=7, trib_len=(95.0, 150.0)),
    "xlarge": dict(n_main=90, main_len=1050.0, n_trib=6, trib_nodes=10, trib_len=(100.0, 160.0)),
}

VESSEL_TYPES = {
    "light":  dict(cap=0.72, draft=4.4, fixed=6.0, ckm=2.55),
    "medium": dict(cap=1.00, draft=5.8, fixed=7.5, ckm=3.00),
    "heavy":  dict(cap=1.28, draft=7.2, fixed=9.0, ckm=3.45),
}

COLLECTION_FACTOR = 0.80
SAFETY_MARGIN = 0.50
RADIUS_RANGE = (66.0, 108.0)
MAIN_DEPTH_RANGE = (9.4, 11.2)
MAIN_DEPTH_GATEWAY = 11.0
TRIB_DEPTH_END = 5.4
PORT_DRAFT_GAP = 0.25


def _dist(a, b):
    """两点间欧氏距离。
    
    Args:
        a (tuple[float, float]): 点 A 坐标。
        b (tuple[float, float]): 点 B 坐标。
    
    Returns:
        float: 欧氏距离。
    """
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _add_edge(inst: Instance, u: str, v: str, distance: float, depth: float):
    """向实例添加一条双向可航航段。
    
    Args:
        inst (Instance): 实例对象。
        u (str): 起节点。
        v (str): 止节点。
        distance (float): 距离。
        depth (float): 最小水深。
    """
    inst.edge_data[(u, v)] = {
        "distance": round(distance, 3),
        "min_water_depth": round(depth, 3),
        "navigable": True,
        "direction": "bidirectional",
    }


def _fleet_composition(K: int) -> List[str]:
    """生成轻/中/重三型船队构成，容量系数加权均值恒为 1.0。
    
    Args:
        K (int): 船舶总数。
    
    Returns:
        list[str]: 船型序列。
    """
    n_side = int(round(K / 3.0))
    n_side = max(1, min(n_side, K // 2))
    types = ["light"] * n_side + ["heavy"] * n_side
    types += ["medium"] * (K - len(types))
    return types


def _build_network(inst: Instance, scale: str, rng: random.Random):
    """构建主干 + 支汊 + 联络航道的航道网络。
    
    Args:
        inst (Instance): 实例对象。
        scale (str): 规模档位。
        rng (random.Random): 随机数发生器。
    
    Returns:
        tuple[list, list]: (支汊链列表, 全部支汊节点列表)。
    """
    ww = WATERWAY[scale]
    n_main, main_len = ww["n_main"], ww["main_len"]
    dx = main_len / (n_main - 1)

    depth = MAIN_DEPTH_GATEWAY
    for i in range(n_main):
        nid = f"N{i}"
        yy = 24.0 * math.sin(i * 0.5) + 7.0 * math.sin(i * 1.6)
        inst.node_xy[nid] = (round(i * dx, 3), round(yy + 200.0, 3))
        inst.node_type[nid] = "gateway" if i == 0 else ("junction" if i % 4 == 0 else "main")
        depth = max(MAIN_DEPTH_RANGE[0], min(MAIN_DEPTH_RANGE[1], depth + rng.uniform(-0.15, 0.15)))
        inst.node_depth[nid] = round(depth, 3)

    for i in range(n_main - 1):
        u, v = f"N{i}", f"N{i+1}"
        _add_edge(inst, u, v, _dist(inst.node_xy[u], inst.node_xy[v]),
                  min(inst.node_depth[u], inst.node_depth[v]))

    trib_nodes_all, trib_chains = [], []
    n_trib = ww["n_trib"]
    for b in range(n_trib):
        anchor_idx = int((b + 1) * (n_main - 1) / (n_trib + 1))
        anchor = f"N{anchor_idx}"
        sign = 1.0 if b % 2 == 0 else -1.0
        px, py = inst.node_xy[anchor]
        count = ww["trib_nodes"]
        total = rng.uniform(*ww["trib_len"])
        d0 = inst.node_depth[anchor] - 0.35
        prev, prev_depth = anchor, d0
        chain = []
        for t in range(count):
            nid = f"T{b}_{t}"
            step = total / count
            x = px + step * (0.25 + 0.85 * t) * 0.55
            y = py + sign * (step * (t + 1) * 0.95)
            inst.node_xy[nid] = (round(x, 3), round(y, 3))
            inst.node_type[nid] = "tributary"
            frac = (t + 1) / count
            dep = d0 + (TRIB_DEPTH_END - d0) * frac + rng.uniform(-0.08, 0.08)
            dep = max(TRIB_DEPTH_END, min(d0, dep))
            inst.node_depth[nid] = round(dep, 3)
            _add_edge(inst, prev, nid, _dist(inst.node_xy[prev], inst.node_xy[nid]),
                      min(prev_depth, inst.node_depth[nid]))
            prev, prev_depth = nid, inst.node_depth[nid]
            chain.append(nid)
        trib_chains.append(chain)
        trib_nodes_all.extend(chain)

    # 联络航道：把每条支汊的末端接回下游主干，形成环路。
    # 这是内河航道网中常见的“分汊—汇流”结构，也是航线访问顺序真正影响
    # 航行成本的必要条件（纯树状网络上闭合航线的长度与访问顺序无关）。
    for b, chain in enumerate(trib_chains):
        if not chain:
            continue
        anchor_idx = int((b + 1) * (n_main - 1) / (n_trib + 1))
        gap = max(3, n_main // (n_trib + 2))
        target_idx = min(n_main - 1, anchor_idx + gap)
        if target_idx <= anchor_idx:
            continue
        u, v = chain[-1], f"N{target_idx}"
        dep = min(inst.node_depth[u], inst.node_depth[v]) - 0.7
        _add_edge(inst, u, v, _dist(inst.node_xy[u], inst.node_xy[v]) * 1.12,
                  max(TRIB_DEPTH_END - 0.4, dep))
    return trib_chains, trib_nodes_all


def _main_chain(inst: Instance) -> List[str]:
    """返回主干链的节点 id 序列。
    
    Args:
        inst (Instance): 实例对象。
    
    Returns:
        list[str]: 主干节点序列。
    """
    n = max(int(x[1:]) for x in inst.node_xy if x.startswith("N")) + 1
    return [f"N{i}" for i in range(n)]


def _pick_main_ports(inst: Instance, k: int, rng: random.Random) -> List[str]:
    """沿主干里程等距分段，每段随机取一个节点作为候选港位置。
    
    Args:
        inst (Instance): 实例对象。
        k (int): 需选取的主干港数量。
        rng (random.Random): 随机数发生器。
    
    Returns:
        list[str]: 选中的主干节点列表。
    """
    chain = _main_chain(inst)
    cum = [0.0]
    for a, b in zip(chain, chain[1:]):
        cum.append(cum[-1] + inst.edge_data[(a, b)]["distance"])
    total = cum[-1]
    chosen: List[str] = []
    for t in range(k):
        lo, hi = total * t / k, total * (t + 1) / k
        cands = [chain[i] for i in range(1, len(chain) - 1) if lo - 1e-9 <= cum[i] <= hi + 1e-9]
        if not cands:
            cands = [chain[max(1, min(len(chain) - 2, int((t + 0.5) / k * (len(chain) - 1))))]]
        rng.shuffle(cands)
        pick = next((c for c in cands if c not in chosen), cands[0])
        chosen.append(pick)
    return chosen


def _select_port_nodes(inst: Instance, m: int, trib_chains, rng: random.Random):
    """分配候选港到主干与支汊，返回全部港口节点。
    
    Args:
        inst (Instance): 实例对象。
        m (int): 港口总数。
        trib_chains (list): 支汊链列表。
        rng (random.Random): 随机数发生器。
    
    Returns:
        list[str]: 港口节点列表。
    """
    main_len = sum(inst.edge_data[(f"N{i}", f"N{i+1}")]["distance"]
                   for i in range(len(_main_chain(inst)) - 1))
    trib_len = sum(e["distance"] for (u, v), e in inst.edge_data.items()
                   if inst.node_type.get(v) == "tributary")
    frac = trib_len / max(main_len + trib_len, 1.0)
    n_light = sum(1 for k in inst.vessel_ids if inst.vessel_type[k] == "light")
    n_trib_port = max(1, min(int(round(m * frac)), max(1, math.ceil(m / 3)), max(1, n_light)))
    n_main_port = m - n_trib_port

    nodes = _pick_main_ports(inst, n_main_port, rng)
    used = set(nodes)
    for b in range(len(trib_chains)):
        if len(nodes) >= m:
            break
        chain = trib_chains[b]
        if not chain:
            continue
        idx = max(0, min(len(chain) - 1, int(0.45 * len(chain))))
        pick = next((c for c in chain[idx:] if c not in used), None)
        if pick:
            nodes.append(pick)
            used.add(pick)
    rest = [n for n in inst.node_xy if n not in used and n != "N0"]
    rng.shuffle(rest)
    while len(nodes) < m and rest:
        nodes.append(rest.pop())
    return nodes[:m]


def _build_ports(inst: Instance, nodes, total_demand: float, rng: random.Random):
    """抽样生成港口属性（开港成本、吞吐能力、服务半径、允许吃水）。
    
    Args:
        inst (Instance): 实例对象。
        nodes (list[str]): 港口节点列表。
        total_demand (float): 总需求。
        rng (random.Random): 随机数发生器。
    """
    m = len(nodes)
    for idx, node in enumerate(nodes, 1):
        pid = f"P{idx}"
        inst.port_ids.append(pid)
        inst.port_node[pid] = node
        incident = [e["min_water_depth"] for (u, v), e in inst.edge_data.items()
                    if u == node or v == node]
        draft = min(incident) - PORT_DRAFT_GAP if incident else 5.0
        # 港口至少要让最浅的船能进；否则该港永远不可用，等于无效候选港。
        draft = max(draft, min(inst.vessel_draft.values()) + SAFETY_MARGIN + 0.1)
        inst.port_max_draft[pid] = round(draft, 3)
        inst.port_radius[pid] = round(rng.uniform(*RADIUS_RANGE), 2)
        eligible = [inst.vessel_capacity[k] for k in inst.vessel_ids
                    if draft + 1e-9 >= inst.vessel_draft[k] + SAFETY_MARGIN]
        cap_max = 0.92 * max(eligible) if eligible else 0.5 * total_demand / m
        inst.port_capacity[pid] = round(min(rng.uniform(1.05, 1.70) * total_demand / m, cap_max), 3)
        base = 320.0 + 6.0 * inst.port_capacity[pid]
        inst.port_open_cost[pid] = round(base * rng.uniform(0.86, 1.24), 3)
        inst.port_handling[pid] = round(rng.uniform(3.0, 8.0), 3)
    # 保证港口总吞吐能力不低于总需求（协议第 7 项）
    short = total_demand - sum(inst.port_capacity.values())
    if short > 0:
        bump = short / m * 1.15
        for pid in inst.port_ids:
            inst.port_capacity[pid] = round(inst.port_capacity[pid] + bump, 3)


def _cluster_centers(inst: Instance, n_clusters: int, rng: random.Random):
    """沿航道里程分层布设货源簇心，返回簇心坐标。
    
    Args:
        inst (Instance): 实例对象。
        n_clusters (int): 簇数。
        rng (random.Random): 随机数发生器。
    
    Returns:
        list[tuple[float, float]]: 簇心坐标列表。
    """
    chain = _main_chain(inst)
    cum = [0.0]
    for a, b in zip(chain, chain[1:]):
        cum.append(cum[-1] + inst.edge_data[(a, b)]["distance"])
    total = cum[-1]
    trib_chains = []
    seen = set()
    for n in inst.node_xy:
        if not inst.node_type.get(n) == "tributary":
            continue
        b = n.split("_")[0]
        if b not in seen:
            seen.add(b)
            trib_chains.append([x for x in inst.node_xy
                                if x.startswith(b + "_")])

    n_trib_c = min(len(trib_chains), max(1, int(round(n_clusters * 0.3)))) if trib_chains else 0
    n_main_c = max(1, n_clusters - n_trib_c)
    centers = []
    for t in range(n_main_c):
        target = total * (t + 0.5) / n_main_c
        idx = min(range(1, len(chain) - 1), key=lambda i: abs(cum[i] - target))
        x, y = inst.node_xy[chain[idx]]
        centers.append((x + rng.gauss(0, 10.0), y + rng.gauss(0, 13.0)))
    for t in range(n_trib_c):
        chain_t = sorted(trib_chains[t % len(trib_chains)])
        node = chain_t[max(0, int(0.45 * len(chain_t)))]
        x, y = inst.node_xy[node]
        centers.append((x + rng.gauss(0, 10.0), y + rng.gauss(0, 13.0)))
    return centers


def _build_sources(inst: Instance, n_sources: int, total_demand: float, rng: random.Random):
    """生成货源坐标、需求量、集货距离与成本、服务关系。
    
    Args:
        inst (Instance): 实例对象。
        n_sources (int): 货源数。
        total_demand (float): 总需求。
        rng (random.Random): 随机数发生器。
    """
    n_clusters = max(3, int(round(n_sources / 4.0)))
    centers = _cluster_centers(inst, n_clusters, rng)
    weights = [rng.uniform(0.8, 1.4) for _ in centers]
    assign = [rng.choices(range(len(centers)), weights=weights, k=1)[0]
              for _ in range(n_sources)]

    port_xy = {p: inst.node_xy[inst.port_node[p]] for p in inst.port_ids}
    for idx in range(1, n_sources + 1):
        sid = f"S{idx}"
        cx, cy = centers[assign[idx - 1]]
        x = y = 0.0
        for _ in range(400):
            x = cx + rng.gauss(0, rng.uniform(8.0, 16.0))
            y = cy + rng.gauss(0, rng.uniform(8.0, 16.0))
            n_cover = sum(1 for p in inst.port_ids
                          if _dist((x, y), port_xy[p]) <= inst.port_radius[p])
            if n_cover >= 2:
                break
        else:
            p = min(inst.port_ids, key=lambda q: _dist((x, y), port_xy[q]))
            d = _dist((x, y), port_xy[p]) or 1.0
            r = inst.port_radius[p] * 0.90
            x = port_xy[p][0] + (x - port_xy[p][0]) / d * r
            y = port_xy[p][1] + (y - port_xy[p][1]) / d * r
        inst.source_ids.append(sid)
        inst.source_x[sid] = round(x, 3)
        inst.source_y[sid] = round(y, 3)
        inst.source_cluster[sid] = f"K{assign[idx - 1] + 1}"

    raw = [rng.lognormvariate(0.0, 0.52) for _ in inst.source_ids]
    scale = total_demand / sum(raw)
    for sid, w in zip(inst.source_ids, raw):
        inst.source_demand[sid] = round(w * scale, 4)
    err = total_demand - sum(inst.source_demand.values())
    inst.source_demand[inst.source_ids[-1]] = round(
        inst.source_demand[inst.source_ids[-1]] + err, 4)

    for sid in inst.source_ids:
        sxy = (inst.source_x[sid], inst.source_y[sid])
        svc = []
        for p in inst.port_ids:
            d = _dist(sxy, port_xy[p])
            inst.collection_dist[(sid, p)] = round(d, 3)
            inst.collection_cost[(sid, p)] = round(d * COLLECTION_FACTOR, 4)
            if d <= inst.port_radius[p] + 1e-9:
                svc.append(p)
        inst.service[sid] = svc


def _ensure_fleet_feasible(inst: Instance, max_step: int = 8):
    """贪心解不可行时逐步放宽最深限制港的允许吃水（有上限）。
    
    Args:
        inst (Instance): 实例对象。
        max_step (int): 最大放宽步数。
    """
    import numpy as np
    from ..alg.decoder import construct_greedy, decode, make_chromosome
    trib_ports = [p for p in inst.port_ids
                  if inst.node_type.get(inst.port_node[p]) == "tributary"]
    for _ in range(max_step):
        sol = decode(inst, make_chromosome(inst, construct_greedy(inst),
                                           np.random.default_rng(inst.seed)))
        if sol.feasible:
            return
        if not trib_ports:
            return
        p = min(trib_ports, key=lambda q: inst.port_max_draft[q])
        inst.port_max_draft[p] = round(inst.port_max_draft[p] + 0.35, 3)
        inst.rebuild_vessel_networks()


def _calibrate_capacity(inst: Instance, rng: random.Random, rounds: int = 25):
    """把港口吞吐能力抬到存在可行分配的下界之上（只上调超载港）。
    
    Args:
        inst (Instance): 实例对象。
        rng (random.Random): 随机数发生器。
        rounds (int): 校准轮数。
    """
    from ..alg.decoder import construct_greedy
    for _ in range(rounds):
        a = construct_greedy(inst)
        loads = [0.0] * inst.n_ports
        for i, j in enumerate(a):
            loads[j] += inst.source_demand[inst.source_ids[i]]
        over = [(j, loads[j]) for j in range(inst.n_ports)
                if loads[j] > inst.port_capacity[inst.port_ids[j]] + 1e-8]
        if not over:
            return
        for j, load in over:
            p = inst.port_ids[j]
            inst.port_capacity[p] = round(max(inst.port_capacity[p], load * 1.04), 3)


def generate(scale: str, seed: int, out_dir: str, version: str = "deepen-v2",
             variant: int = 0) -> Instance:
    """生成单个实例并落盘。
    
    Args:
        scale (str): 规模档位。
        seed (int): 实例种子。
        out_dir (str): 输出目录。
        version (str): 数据版本号。
        variant (int): 同种子下的生成变体（用于结构校准）。
    
    Returns:
        Instance: 生成的实例。
    
    Raises:
        ValueError: 规模档位未知。
    """
    if scale not in SCALES:
        raise ValueError(f"未知规模：{scale}")
    sc = SCALES[scale]
    rng = random.Random(seed * 10007 + variant * 7919)

    inst = Instance()
    inst.name = f"{scale}_s{seed}"
    inst.scale, inst.seed, inst.version = scale, seed, version
    inst.params = dict(sc)
    inst.params["variant"] = variant
    inst.safety_margin = SAFETY_MARGIN
    inst.gateway, inst.gateway_node, inst.gateway_max_draft = "PG", "N0", MAIN_DEPTH_GATEWAY

    trib_chains, trib_all = _build_network(inst, scale, rng)

    for k_idx, typ in enumerate(_fleet_composition(sc["K"]), 1):
        kid = f"V{k_idx}"
        spec = VESSEL_TYPES[typ]
        inst.vessel_ids.append(kid)
        inst.vessel_type[kid] = typ
        inst.vessel_capacity[kid] = round(sc["Q"] * spec["cap"], 3)
        inst.vessel_draft[kid] = spec["draft"]
        inst.vessel_fixed[kid] = round(sc["Q"] * spec["fixed"], 3)
        inst.vessel_ckm[kid] = round(spec["ckm"] * rng.uniform(0.95, 1.05), 4)

    total_demand = sc["pressure"] * inst.total_vessel_capacity()

    nodes = _select_port_nodes(inst, sc["m"], trib_chains, rng)
    _build_ports(inst, nodes, total_demand, rng)
    _build_sources(inst, sc["n_sources"], total_demand, rng)
    inst.finalize()
    inst.rebuild_vessel_networks()
    _calibrate_capacity(inst, rng)
    inst.finalize()
    inst.rebuild_vessel_networks()
    _ensure_fleet_feasible(inst)
    inst.finalize()
    inst.rebuild_vessel_networks()
    inst.dump_to_csv(out_dir)
    return inst


def generate_with_structure(scale: str, seed: int, out_dir: str):
    """生成并按航线结构指标做有限次校准，取结构最优的一次。
    
    Args:
        scale (str): 规模档位。
        seed (int): 实例种子。
        out_dir (str): 输出目录。
    
    Returns:
        Instance: 结构校准后的实例。
    """
    from ..alg.decoder import construct_greedy, decode, make_chromosome
    from .structure_metrics import structure_of
    import numpy as np

    targets = {"tiny": (0.15, 2, 0), "small": (0.15, 2, 0),
               "medium": (0.25, 3, 3), "large": (0.25, 3, 3),
               "xlarge": (0.25, 3, 3)}
    need_rate, need_maxp, need_triples = targets[scale]

    best = None
    import shutil
    for attempt in range(18):
        trial = Path(out_dir) if attempt == 0 else Path(str(out_dir) + f"__try{attempt}")
        inst = generate(scale, seed, trial, variant=attempt)
        # 与 validator.D18 同口径：贪心解 + 4 个随机扰动解，结构指标取参考解集合上的最好值
        base = construct_greedy(inst)
        ref_sols = [decode(inst, make_chromosome(inst, base,
                                                 np.random.default_rng(inst.seed)))]
        for t in range(4):
            rng_t = np.random.default_rng(inst.seed + 17 * (t + 1))
            alt = make_chromosome(inst, base, rng_t)
            for i, sid in enumerate(inst.source_ids):
                svc = inst.service_ports_of(sid)
                if len(svc) > 1 and rng_t.random() < 0.5:
                    alt[i] = inst.port_ids.index(svc[int(rng_t.integers(0, len(svc)))])
            ref_sols.append(decode(inst, alt))
        feasible_refs = [x for x in ref_sols if x.feasible] or ref_sols
        met = structure_of(inst, feasible_refs[0])
        for other in feasible_refs[1:]:
            m2 = structure_of(inst, other)
            for key in ("max_ports_per_route", "multi_port_rate", "triple_port_rate",
                        "n_feasible_triples", "avg_ports_per_route", "order_gain_share"):
                met[key] = max(met.get(key, 0.0), m2[key])
        score = (int(met["max_ports_per_route"] >= need_maxp),
                 int(met["multi_port_rate"] >= need_rate),
                 int(met["n_feasible_triples"] >= need_triples),
                 met["multi_port_rate"], met["max_ports_per_route"])
        if best is None or score > best[0]:
            best = (score, attempt, met)
        if attempt > 0:
            shutil.rmtree(trial, ignore_errors=True)
        if score[:3] == (1, 1, 1):
            break

    _, attempt, met = best
    if scale in ("medium", "large") and met["max_ports_per_route"] < need_maxp:
        print(f"[gen] {scale}_s{seed} 经 {18} 个 variant 校准后 "
              f"max_ports={met['max_ports_per_route']} < {need_maxp}，仍未达三港结构目标")
    final = generate(scale, seed, out_dir, variant=attempt)
    final.structure = met
    return final


def generate_suite(root: str, seeds=None):
    """按配置生成整套实例（tiny + small/medium/large + xlarge）。
    
    Args:
        root (str): 工程根目录。
        seeds (dict | None): 各规模种子映射，缺省取内置默认。
    
    Returns:
        list[tuple[str, Instance]]: (实例名, 实例对象) 列表。
    """
    seeds = seeds or {"tiny": [1001],
                      "small": [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008],
                      "medium": [3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008],
                      "large": [4001, 4002, 4003, 4004, 4005, 4006, 4007, 4008],
                      "xlarge": [5001]}
    root = Path(root)
    made = []
    for scale, seed_list in seeds.items():
        for seed in seed_list:
            name = f"{scale}_s{seed}"
            inst = generate_with_structure(scale, int(seed), root / "data" / "instances" / name)
            made.append((name, inst))
    return made
