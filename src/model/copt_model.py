# -*- coding: utf-8 -*-
"""深化模型的 COPT 混合整数线性规划实现。

在 G03-B 原模型（港口启用、货源分配、港船指派、航线弧、MTZ）之上，
新增两类由参数预先筛除的可行性：

* 港口—船舶吃水适配：仅当 D_j >= d_k + Δ 时才生成 z_jk、g_jk；
* 航段水深限制：仅当最短路径每段水深 >= d_k + Δ 时才生成弧 w_abk。

目标仍为四项成本：开港固定、陆侧集货、航次固定、航行距离，只是后两项的
系数随船型不同（F_k、c_k）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .instance import Instance

try:
    import coptpy as cp
    HAS_COPT = True
except Exception:
    cp = None
    HAS_COPT = False

STATUS = {1: "optimal", 2: "infeasible", 3: "unbounded", 4: "infeasible_or_unbounded",
          5: "node_limit", 6: "time_limit", 7: "stopped", 8: "numerical"}


def solve(inst: Instance, time_limit=600, out_path=None, logging=False):
    """用 coptpy 实现深化后的 MILP，求解并返回精确结果。
    
    Args:
        inst (Instance): 问题实例。
        time_limit (float): 求解时间上限（秒）。
        out_path (str | Path | None): 结果 JSON 输出路径，缺省不落盘。
        logging (bool): 是否开启 COPT 日志。
    
    Returns:
        dict: 含求解状态、目标值、最佳界、Gap、耗时及解结构
            （开港、货源分配、船舶指派、航线）的字典。
    """
    if not HAS_COPT:
        raise RuntimeError("当前环境未检测到 coptpy/COPT，请在已安装并配置许可的环境运行。")

    m, n = inst.n_ports, inst.n_sources
    K = inst.vessel_ids
    env = cp.Envr()
    model = env.createModel(f"Deepen_{inst.name}")
    model.setParam("Logging", 1 if logging else 0)
    model.setParam("TimeLimit", float(time_limit))
    B, C = cp.COPT.BINARY, cp.COPT.CONTINUOUS

    y = {j: model.addVar(vtype=B, name=f"y_{j}") for j in range(m)}
    v = {k: model.addVar(vtype=B, name=f"v_{k}") for k in K}

    x = {}
    for i, sid in enumerate(inst.source_ids):
        for j in inst.service_idx[i]:
            x[i, j] = model.addVar(vtype=B, name=f"x_{i}_{j}")

    z, g, u = {}, {}, {}
    for j, p in enumerate(inst.port_ids):
        for k in inst.eligible_vessels[p]:
            z[j, k] = model.addVar(vtype=B, name=f"z_{j}_{k}")
            g[j, k] = model.addVar(lb=0, ub=inst.port_capacity[p], vtype=C, name=f"g_{j}_{k}")
            u[j, k] = model.addVar(lb=0, ub=m, vtype=C, name=f"u_{j}_{k}")

    w, arcs_by_ship = {}, {}
    for k in K:
        ports_k = [p for p in inst.port_ids if k in inst.eligible_vessels[p]]
        terminals = [inst.gateway] + ports_k
        arcs = []
        for a in terminals:
            for b in terminals:
                if a == b:
                    continue
                d = inst.dist_of(k, a, b)
                if d < float("inf"):
                    w[a, b, k] = model.addVar(vtype=B, name=f"w_{a}_{b}_{k}")
                    arcs.append((a, b))
        arcs_by_ship[k] = arcs

    def L(j):
        """计算港口 j 的汇总货量（线性表达式）。
        
        Args:
            j (int): 港口下标。
        
        Returns:
            COPT 线性表达式: 分配给港口 j 的货量之和。
        """
        return cp.quicksum(inst.demand_vec[i] * x[i, j] for i in range(n) if (i, j) in x)

    obj = cp.quicksum(inst.open_vec[j] * y[j] for j in range(m))
    obj += cp.quicksum(inst.cost_mat[i][j] * inst.demand_vec[i] * var for (i, j), var in x.items())
    obj += cp.quicksum(inst.vessel_fixed[k] * v[k] for k in K)
    obj += cp.quicksum(inst.vessel_ckm[k] * inst.dist_of(k, a, b) * var
                       for (a, b, k), var in w.items())
    model.setObjective(obj, cp.COPT.MINIMIZE)

    # (1) 每个货源恰好分配到一个服务港
    for i in range(n):
        model.addConstr(cp.quicksum(var for (ii, _), var in x.items() if ii == i) == 1,
                        name=f"assign_{i}")
    # (2) 分配港必须启用
    for (i, j), var in x.items():
        model.addConstr(var <= y[j], name=f"open_{i}_{j}")
    # (3) 港口吞吐能力 + 禁止空港
    for j, p in enumerate(inst.port_ids):
        model.addConstr(L(j) <= inst.port_capacity[p] * y[j], name=f"cap_{j}")
        model.addConstr(y[j] <= cp.quicksum(var for (i, jj), var in x.items() if jj == j),
                        name=f"nonempty_{j}")
    # (4) 每个启用港口恰好由一艘适配船舶服务
    for j, p in enumerate(inst.port_ids):
        model.addConstr(cp.quicksum(z[j, k] for k in inst.eligible_vessels[p]) == y[j],
                        name=f"port_vessel_{j}")
        for k in inst.eligible_vessels[p]:
            model.addConstr(z[j, k] <= v[k], name=f"use_{j}_{k}")
    # (5) 载货量线性化 + 异质船容
    for j, p in enumerate(inst.port_ids):
        Lj, Uj = L(j), inst.port_capacity[p]
        for k in inst.eligible_vessels[p]:
            model.addConstr(g[j, k] <= Lj, name=f"lin1_{j}_{k}")
            model.addConstr(g[j, k] <= Uj * z[j, k], name=f"lin2_{j}_{k}")
            model.addConstr(g[j, k] >= Lj - Uj * (1 - z[j, k]), name=f"lin3_{j}_{k}")
    for k in K:
        model.addConstr(cp.quicksum(g[j, k] for j in range(m) if (j, k) in g)
                        <= inst.vessel_capacity[k] * v[k], name=f"vcap_{k}")
    # (6) 访问港口的入度/出度 = 是否指派给该船；门户港进出各一次
    for k in K:
        for j, p in enumerate(inst.port_ids):
            if (j, k) not in z:
                continue
            out_arcs = [w[a, b, k] for (a, b) in arcs_by_ship[k] if a == p]
            in_arcs = [w[a, b, k] for (a, b) in arcs_by_ship[k] if b == p]
            model.addConstr(cp.quicksum(out_arcs) == z[j, k], name=f"out_{j}_{k}")
            model.addConstr(cp.quicksum(in_arcs) == z[j, k], name=f"in_{j}_{k}")
        model.addConstr(cp.quicksum(w[a, b, k] for (a, b) in arcs_by_ship[k]
                                    if a == inst.gateway) == v[k], name=f"dep_{k}")
        model.addConstr(cp.quicksum(w[a, b, k] for (a, b) in arcs_by_ship[k]
                                    if b == inst.gateway) == v[k], name=f"ret_{k}")
        model.addConstr(v[k] <= cp.quicksum(z[j, k] for j in range(m) if (j, k) in z),
                        name=f"novoyage_{k}")
    # (7) MTZ 消除不经过门户港的子回路
    for k in K:
        eligible = [j for j, p in enumerate(inst.port_ids) if (j, k) in z]
        for j in eligible:
            model.addConstr(u[j, k] >= z[j, k], name=f"mtz_lo_{j}_{k}")
            model.addConstr(u[j, k] <= m * z[j, k], name=f"mtz_hi_{j}_{k}")
        for j in eligible:
            pj = inst.port_ids[j]
            for ell in eligible:
                if j == ell:
                    continue
                pl = inst.port_ids[ell]
                if (pj, pl, k) in w:
                    model.addConstr(u[j, k] - u[ell, k] + m * w[pj, pl, k] <= m - 1,
                                    name=f"mtz_{j}_{ell}_{k}")

    start = time.time()
    model.solve()
    elapsed = time.time() - start
    code = int(model.status)
    result = {"instance": inst.name, "status_code": code,
              "status": STATUS.get(code, f"code_{code}"),
              "runtime_sec": round(elapsed, 3), "time_limit_sec": time_limit,
              "objective": None, "best_bound": None, "gap": None}

    # 目标值：optimal / time_limit 等状态下都可能有当前可行解。
    try:
        result["objective"] = float(model.objval)
    except Exception:
        result["objective"] = None

    # 最佳界：属性名在不同 coptpy 版本间有差异，做多候选回退；
    # optimal 状态下最佳界与最优值相等，读不到时按该数学事实回填，
    # 保证结果文件与报告口径一致，而不是静默丢成 None。
    result["best_bound"] = None
    for attr in ("BestBnd", "bestbound", "BestBound"):
        try:
            val = float(getattr(model, attr))
        except Exception:
            continue
        if val is not None:
            result["best_bound"] = val
            break
    if result["best_bound"] is None and result["objective"] is not None and code == 1:
        result["best_bound"] = result["objective"]

    if (result["objective"] is not None and result["best_bound"] is not None
            and abs(result["objective"]) > 1e-12):
        result["gap"] = abs(result["objective"] - result["best_bound"]) / abs(result["objective"])

    if result["objective"] is not None:
        result["open_ports"] = [inst.port_ids[j] for j in range(m) if y[j].X > 0.5]
        result["source_assignment"] = {
            inst.source_ids[i]: inst.port_ids[j] for i in range(n) for j in range(m)
            if (i, j) in x and x[i, j].X > 0.5}
        routes = {}
        for k in K:
            if v[k].X < 0.5:
                continue
            seq, cur = [], inst.gateway
            for _ in range(m + 1):
                nxt = next((b for (a, b) in arcs_by_ship[k]
                            if a == cur and w[a, b, k].X > 0.5), None)
                if nxt is None or nxt == inst.gateway:
                    break
                seq.append(nxt)
                cur = nxt
            routes[k] = seq
        result["routes"] = routes
        result["vessel_load"] = {k: sum(g[j, k].X for j in range(m) if (j, k) in g) for k in K}
        result["port_vessel_assignment"] = {
            inst.port_ids[j]: k for j, p in enumerate(inst.port_ids)
            for k in inst.eligible_vessels[p] if z[j, k].X > 0.5}

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
