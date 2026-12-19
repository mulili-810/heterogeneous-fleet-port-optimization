# -*- coding: utf-8 -*-
"""静态、确定性港口—船舶—航道实例（问题深化版）。

相对 G03-B 小组模型的扩展仅在数据与参数层：

1. 船舶异质：不同船舶有各自的容量 Q_k、设计吃水 d_k、航次固定成本 F_k 与单位里程成本 c_k；
2. 港口最大允许吃水 D_j：船舶 k 能否挂靠港口 j 由 D_j >= d_k + Δ 决定；
3. 航段最小水深 H_e：船舶 k 能否通过航段 e 由 H_e >= d_k + Δ 决定。

船舶吃水取固定设计吃水，不随本航次装载量变化，这是本课设明确采用的静态假设。
"""
from __future__ import annotations

import csv
import heapq
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

INF = float("inf")
DIST_DECIMALS = 3


class Instance:
    def __init__(self):
        """初始化实例对象，声明全部数据字段、索引与默认值。"""
        self.name = ""
        self.scale = ""
        self.seed = 0
        self.version = "deepen-v2"
        self.params: dict = {}
        self.safety_margin = 0.5

        self.gateway = "PG"
        self.gateway_node = "N0"
        self.gateway_max_draft = 11.0
        self.port_ids: List[str] = []
        self.source_ids: List[str] = []
        self.vessel_ids: List[str] = []
        self.node_xy: Dict[str, Tuple[float, float]] = {}
        self.node_type: Dict[str, str] = {}
        self.node_depth: Dict[str, float] = {}
        self.port_node: Dict[str, str] = {}

        self.port_open_cost: Dict[str, float] = {}
        self.port_capacity: Dict[str, float] = {}
        self.port_handling: Dict[str, float] = {}
        self.port_radius: Dict[str, float] = {}
        self.port_max_draft: Dict[str, float] = {}

        self.source_x: Dict[str, float] = {}
        self.source_y: Dict[str, float] = {}
        self.source_demand: Dict[str, float] = {}
        self.source_cluster: Dict[str, str] = {}
        self.collection_dist: Dict[Tuple[str, str], float] = {}
        self.collection_cost: Dict[Tuple[str, str], float] = {}
        self.service: Dict[str, List[str]] = {}

        self.vessel_type: Dict[str, str] = {}
        self.vessel_capacity: Dict[str, float] = {}
        self.vessel_draft: Dict[str, float] = {}
        self.vessel_fixed: Dict[str, float] = {}
        self.vessel_ckm: Dict[str, float] = {}

        # edge: (u, v) -> {distance, min_water_depth, navigable, direction}
        self.edge_data: Dict[Tuple[str, str], dict] = {}
        self.adj: Dict[str, Dict[str, float]] = {}
        # 船舶专属最短路：k -> (from_port, to_port) -> distance / path
        self.vessel_dist: Dict[str, Dict[Tuple[str, str], float]] = {}
        self.vessel_path: Dict[str, Dict[Tuple[str, str], str]] = {}
        self.eligible_vessels: Dict[str, List[str]] = {}
        # 不考虑吃水的最短路（供协议复核与原矩阵对照）
        self.port_dist_all: Dict[Tuple[str, str], float] = {}
        # 由 finalize() 建立的索引与向量
        self.port_index: Dict[str, int] = {}
        self.source_index: Dict[str, int] = {}
        self.demand_vec: List[float] = []
        self.cap_vec: List[float] = []
        self.open_vec: List[float] = []
        self.service_idx: List[List[int]] = []
        self.service_cost: List[List[float]] = []
        self.cost_mat: List[List[float]] = []

    # ------------------------------------------------------------------ 基本属性
    @property
    def n_sources(self):
        """货源数量。
        
        Returns:
            int: 货源点个数。
        """
        return len(self.source_ids)

    @property
    def n_ports(self):
        """候选港口数量。
        
        Returns:
            int: 候选港口个数（不含门户港）。
        """
        return len(self.port_ids)

    @property
    def n_vessels(self):
        """船舶数量。
        
        Returns:
            int: 船舶个数。
        """
        return len(self.vessel_ids)

    def total_demand(self):
        """全部货源总需求。
        
        Returns:
            float: 总需求。
        """
        return sum(self.source_demand[i] for i in self.source_ids)

    def total_vessel_capacity(self):
        """船队总运力。
        
        Returns:
            float: 全部船舶容量之和。
        """
        return sum(self.vessel_capacity[k] for k in self.vessel_ids)

    def total_port_capacity(self):
        """港口总吞吐能力。
        
        Returns:
            float: 全部候选港容量之和。
        """
        return sum(self.port_capacity[p] for p in self.port_ids)

    def service_ports_of(self, source_id: str) -> List[str]:
        """返回某货源服务半径内的港口 id 列表。
        
        Args:
            source_id (str): 货源 id。
        
        Returns:
            list[str]: 可服务港口 id 列表。
        """
        return self.service.get(source_id, [])

    def collection_cost_of(self, source_id: str, port_id: str) -> float:
        """返回货源经某港集货的单位成本。
        
        Args:
            source_id (str): 货源 id。
            port_id (str): 港口 id。
        
        Returns:
            float: 集货单位成本，不可达为 inf。
        """
        return self.collection_cost.get((source_id, port_id), INF)

    def node_of_port(self, port_id: str) -> str:
        """返回港口对应的航道节点 id。
        
        Args:
            port_id (str): 港口 id。
        
        Returns:
            str: 节点 id。
        """
        return self.gateway_node if port_id == self.gateway else self.port_node[port_id]

    def dist_of(self, vessel_id: str, a: str, b: str) -> float:
        """返回船舶专属可行网络中两港间的最短距离。
        
        Args:
            vessel_id (str): 船舶 id。
            a (str): 起港口 id。
            b (str): 止港口 id。
        
        Returns:
            float: 最短距离，不可达为 inf。
        """
        if a == b:
            return 0.0
        return self.vessel_dist.get(vessel_id, {}).get((a, b), INF)

    def path_of(self, vessel_id: str, a: str, b: str) -> str:
        """返回船舶专属最短路径节点序列字符串。
        
        Args:
            vessel_id (str): 船舶 id。
            a (str): 起港口 id。
            b (str): 止港口 id。
        
        Returns:
            str: 形如 "N0>N3>N7" 的节点序列。
        """
        if a == b:
            return a
        return self.vessel_path.get(vessel_id, {}).get((a, b), "")

    def required_depth(self, vessel_id: str) -> float:
        """船舶 k 所需的最小水深（设计吃水 + 安全富余）。
        
        Args:
            vessel_id (str): 船舶 id。
        
        Returns:
            float: 所需水深。
        """
        return self.vessel_draft[vessel_id] + self.safety_margin

    def finalize(self):
        """建立常用索引与向量，避免热点循环里反复做线性查找。"""
        self.port_index = {p: i for i, p in enumerate(self.port_ids)}
        self.source_index = {s: i for i, s in enumerate(self.source_ids)}
        self.demand_vec = [self.source_demand[s] for s in self.source_ids]
        self.cap_vec = [self.port_capacity[p] for p in self.port_ids]
        self.open_vec = [self.port_open_cost[p] for p in self.port_ids]
        self.service_idx = [[self.port_index[p] for p in self.service_ports_of(s)]
                            for s in self.source_ids]
        self.service_cost = [[self.collection_cost[(s, p)] for p in self.service_ports_of(s)]
                             for s in self.source_ids]
        self.cost_mat = [[self.collection_cost.get((s, p), 1e12) for p in self.port_ids]
                         for s in self.source_ids]

    # ------------------------------------------------------------------ 网络构建
    def rebuild_vessel_networks(self):
        """按船舶设计吃水与安全富余水深构建船舶专属可行航道网络。"""
        self.vessel_dist = {}
        self.vessel_path = {}
        self.eligible_vessels = {p: [] for p in self.port_ids}

        port_nodes = [self.gateway] + self.port_ids
        node_of = {p: self.node_of_port(p) for p in port_nodes}
        terminals = [self.gateway] + self.port_ids

        # 全网络（不作吃水过滤）的距离矩阵，供原协议第 8 项校验使用。
        full_graph = {n: [] for n in self.node_xy}
        for (u, v), e in self.edge_data.items():
            if not e["navigable"]:
                continue
            full_graph[u].append((v, e["distance"]))
            full_graph[v].append((u, e["distance"]))
        self.port_dist_all = {}
        for a in terminals:
            dist, _ = self._dijkstra(full_graph, node_of[a])
            for b in terminals:
                d = dist.get(node_of[b], INF)
                if math.isfinite(d):
                    self.port_dist_all[(a, b)] = round(float(d), DIST_DECIMALS)

        for k in self.vessel_ids:
            need = self.required_depth(k)
            graph = {n: [] for n in self.node_xy}
            for (u, v), e in self.edge_data.items():
                if not e["navigable"] or e["min_water_depth"] + 1e-9 < need:
                    continue
                direction = e.get("direction", "bidirectional")
                d = e["distance"]
                if direction in ("bidirectional", "both", "双向"):
                    graph[u].append((v, d))
                    graph[v].append((u, d))
                elif direction in ("forward", "正向"):
                    graph[u].append((v, d))
                elif direction in ("reverse", "反向"):
                    graph[v].append((u, d))

            gateway_ok = self.gateway_max_draft + 1e-9 >= need
            distances, prevs = {}, {}
            for p in terminals:
                distances[p], prevs[p] = self._dijkstra(graph, node_of[p])

            for p in self.port_ids:
                port_ok = self.port_max_draft[p] + 1e-9 >= need
                if gateway_ok and port_ok and math.isfinite(distances[p].get(node_of[p], INF)):
                    # 门户港与 p 之间双向可达（无向网络，距离有限即双向可行）。
                    self.eligible_vessels[p].append(k)

            eligible_ports = [p for p in self.port_ids if k in self.eligible_vessels[p]]
            terms = [self.gateway] + eligible_ports
            dmap: Dict[Tuple[str, str], float] = {}
            pmap: Dict[Tuple[str, str], str] = {}
            for a in terms:
                for b in terms:
                    if a == b:
                        dmap[(a, b)] = 0.0
                        pmap[(a, b)] = a
                        continue
                    val = distances[a].get(node_of[b], INF)
                    if math.isfinite(val):
                        dmap[(a, b)] = round(float(val), DIST_DECIMALS)
                        pmap[(a, b)] = self._reconstruct_path(node_of[a], node_of[b], prevs[a])
            self.vessel_dist[k] = dmap
            self.vessel_path[k] = pmap

    @staticmethod
    def _dijkstra(graph, source):
        """Dijkstra 单源最短路。
        
        Args:
            graph (dict): 邻接表 {节点: [(邻接节点, 距离)]}。
            source (str): 源节点。
        
        Returns:
            tuple[dict, dict]: (距离字典, 前驱字典)。
        """
        dist = {n: INF for n in graph}
        prev = {source: None}
        dist[source] = 0.0
        heap = [(0.0, source)]
        while heap:
            du, u = heapq.heappop(heap)
            if du > dist[u] + 1e-12:
                continue
            for v, w in graph.get(u, []):
                nd = du + w
                if nd < dist[v] - 1e-12:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        return dist, prev

    @staticmethod
    def _reconstruct_path(src, dst, prev):
        """根据前驱表重建源到目标的最短路径节点序列。
        
        Args:
            src (str): 源节点。
            dst (str): 目标节点。
            prev (dict): 前驱表。
        
        Returns:
            str: 用 ">" 连接的节点序列，不可达为空串。
        """
        if src == dst:
            return src
        if dst not in prev:
            return ""
        seq, cur = [], dst
        while cur is not None:
            seq.append(cur)
            cur = prev.get(cur)
        if not seq or seq[-1] != src:
            return ""
        return ">".join(reversed(seq))

    # ------------------------------------------------------------------ 读写
    def dump_to_csv(self, out_dir):
        """把实例写出一整套 CSV 与 instance_config.json。
        
        Args:
            out_dir (str | Path): 输出目录。
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        with (out / "waterway_nodes.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "node_type", "x", "y", "connected_port"])
            port_of = {v: k for k, v in self.port_node.items()}
            port_of[self.gateway_node] = self.gateway
            for nid, (x, y) in self.node_xy.items():
                w.writerow([nid, self.node_type.get(nid, "junction"), x, y, port_of.get(nid, "")])

        with (out / "waterway_edges.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["edge_id", "from_node", "to_node", "distance", "navigable",
                        "direction", "min_water_depth"])
            for idx, ((u, v), e) in enumerate(self.edge_data.items(), 1):
                w.writerow([f"E{idx}", u, v, e["distance"], e["navigable"],
                            e["direction"], e["min_water_depth"]])

        with (out / "ports.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["port_id", "port_name", "waterway_node", "is_gateway", "open_cost",
                        "capacity", "handling_cost_per_unit", "service_radius", "max_draft"])
            w.writerow([self.gateway, "门户港", self.gateway_node, True, 0, "inf", 0,
                        9999, self.gateway_max_draft])
            for i, p in enumerate(self.port_ids, 1):
                w.writerow([p, f"候选港{i}", self.port_node[p], False,
                            self.port_open_cost[p], self.port_capacity[p],
                            self.port_handling[p], self.port_radius[p], self.port_max_draft[p]])

        with (out / "vessels.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["vessel_id", "vessel_type", "capacity", "design_draft",
                        "fixed_voyage_cost", "cost_per_km"])
            for k in self.vessel_ids:
                w.writerow([k, self.vessel_type[k], self.vessel_capacity[k],
                            self.vessel_draft[k], self.vessel_fixed[k], self.vessel_ckm[k]])

        with (out / "sources.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["source_id", "x", "y", "demand", "cluster"])
            for i in self.source_ids:
                w.writerow([i, self.source_x[i], self.source_y[i],
                            self.source_demand[i], self.source_cluster[i]])

        with (out / "source_port_collection.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["source_id", "port_id", "collection_distance",
                        "collection_cost_per_unit", "within_service_radius"])
            for i in self.source_ids:
                for p in self.port_ids:
                    if (i, p) in self.collection_dist:
                        w.writerow([i, p, self.collection_dist[(i, p)],
                                    self.collection_cost[(i, p)], p in self.service.get(i, [])])

        with (out / "port_distance_matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["from_port", "to_port", "water_distance"])
            terminals = [self.gateway] + self.port_ids
            for a in terminals:
                for b in terminals:
                    d = self.port_dist_all.get((a, b), INF)
                    if math.isfinite(d):
                        w.writerow([a, b, d])

        with (out / "vessel_port_distance_matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["vessel_id", "from_port", "to_port", "water_distance", "shortest_path_nodes"])
            for k in self.vessel_ids:
                terms = [self.gateway] + [p for p in self.port_ids if k in self.eligible_vessels[p]]
                for a in terms:
                    for b in terms:
                        d = self.dist_of(k, a, b)
                        if math.isfinite(d):
                            w.writerow([k, a, b, d, self.path_of(k, a, b)])

        cfg = {
            "instance_name": self.name, "scale": self.scale, "seed": self.seed,
            "version": self.version, "safety_margin": self.safety_margin,
            "params": self.params,
            "validation": {
                "total_demand": round(self.total_demand(), 4),
                "total_fleet_capacity": round(self.total_vessel_capacity(), 4),
                "total_port_capacity": round(self.total_port_capacity(), 4),
                "capacity_pressure": round(self.total_demand() / max(self.total_vessel_capacity(), 1e-9), 5),
                "n_ports": self.n_ports, "n_sources": self.n_sources, "n_vessels": self.n_vessels,
                "n_waterway_nodes": len(self.node_xy), "n_waterway_edges": len(self.edge_data),
                "eligible_vessel_counts": {p: len(self.eligible_vessels[p]) for p in self.port_ids},
            },
        }
        (out / "instance_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_from_csv(cls, in_dir):
        """从 CSV 目录加载实例并重建索引与船舶网络。
        
        Args:
            in_dir (str | Path): 实例目录。
        
        Returns:
            Instance: 已 finalize 并重建网络的实例对象。
        """
        inst = cls()
        base = Path(in_dir)
        cfg = json.loads((base / "instance_config.json").read_text(encoding="utf-8"))
        inst.name = cfg.get("instance_name", base.name)
        inst.scale = cfg.get("scale", "")
        inst.seed = int(cfg.get("seed", 0))
        inst.version = cfg.get("version", "deepen-v2")
        inst.params = cfg.get("params", {})
        inst.safety_margin = float(cfg.get("safety_margin", 0.5))

        def read(name):
            """读取 CSV 为 DictReader 行列表（忽略 BOM）。
            
            Args:
                name (str): 文件名。
            
            Returns:
                list[dict]: 行字典列表。
            """
            with (base / name).open(newline="", encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))

        for r in read("waterway_nodes.csv"):
            n = r["node_id"]
            inst.node_xy[n] = (float(r["x"]), float(r["y"]))
            inst.node_type[n] = r["node_type"]
        for r in read("waterway_edges.csv"):
            u, v = r["from_node"], r["to_node"]
            inst.edge_data[(u, v)] = {
                "distance": float(r["distance"]),
                "min_water_depth": float(r.get("min_water_depth", 99.0)),
                "navigable": str(r.get("navigable", "True")).lower() == "true",
                "direction": r.get("direction", "bidirectional"),
            }
        for r in read("ports.csv"):
            if str(r.get("is_gateway", "")).lower() == "true":
                inst.gateway, inst.gateway_node = r["port_id"], r["waterway_node"]
                inst.gateway_max_draft = float(r.get("max_draft", 99.0))
            else:
                p = r["port_id"]
                inst.port_ids.append(p)
                inst.port_node[p] = r["waterway_node"]
                inst.port_open_cost[p] = float(r["open_cost"])
                inst.port_capacity[p] = float(r["capacity"])
                inst.port_handling[p] = float(r.get("handling_cost_per_unit", 0) or 0)
                inst.port_radius[p] = float(r.get("service_radius", 0) or 0)
                inst.port_max_draft[p] = float(r.get("max_draft", 99.0))
        for r in read("vessels.csv"):
            k = r["vessel_id"]
            inst.vessel_ids.append(k)
            inst.vessel_type[k] = r["vessel_type"]
            inst.vessel_capacity[k] = float(r["capacity"])
            inst.vessel_draft[k] = float(r["design_draft"])
            inst.vessel_fixed[k] = float(r["fixed_voyage_cost"])
            inst.vessel_ckm[k] = float(r["cost_per_km"])
        for r in read("sources.csv"):
            i = r["source_id"]
            inst.source_ids.append(i)
            inst.source_x[i], inst.source_y[i] = float(r["x"]), float(r["y"])
            inst.source_demand[i] = float(r["demand"])
            inst.source_cluster[i] = r.get("cluster", "")
        for r in read("source_port_collection.csv"):
            i, p = r["source_id"], r["port_id"]
            inst.collection_dist[(i, p)] = float(r["collection_distance"])
            inst.collection_cost[(i, p)] = float(r["collection_cost_per_unit"])
            if str(r.get("within_service_radius", "False")).lower() == "true":
                inst.service.setdefault(i, []).append(p)
        inst.finalize()
        inst.rebuild_vessel_networks()
        return inst
