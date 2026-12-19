# -*- coding: utf-8 -*-
"""small_s2001 固定 A 层（货源分配）下的 B+R 联合穷举。

用途：固定 COPT 最优解的货源分配（A 层），穷举所有可行的
船舶指派（B 层）与挂靠顺序（R 层），得到该分配下的联合最优成本。
该值可作为判断 GA-ALNS-LS 是否把 B/R 层搜索空间用足的可靠基准：
- 若 GA-ALNS-LS 在固定 A 层下也能得到该值，说明 B/R 层已收敛；
- 否则说明 B/R 层仍存在可进一步挖掘的空间。

运行：python -m src.exp.br_exhaustive
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

from src.model.instance import Instance
from src.alg.decoder import route_distance

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """对 small_s2001 固定 A 层下穷举 B+R 层，输出联合最优并与 COPT 对照。
    
    Returns:
        None: 结果写入 results/summary/br_exhaustive.json。
    """
    inst = Instance.load_from_csv(ROOT / "data" / "instances" / "small_s2001")
    inst.finalize()

    copt = json.loads((ROOT / "results" / "copt" / "small_s2001.json").read_text(encoding="utf-8"))
    assign = copt["source_assignment"]            # source_id -> port_id

    # ---- A 层：货源分配（固定） ----
    a = [inst.port_index[assign[sid]] for sid in inst.source_ids]
    used = sorted(set(a))
    open_cost = sum(inst.port_open_cost[inst.port_ids[j]] for j in used)
    collection = sum(
        inst.source_demand[inst.source_ids[i]]
        * inst.collection_cost_of(inst.source_ids[i], inst.port_ids[a[i]])
        for i in range(inst.n_sources)
    )
    fixed_A = open_cost + collection

    # 各港货量（由 A 层唯一确定）
    loads = {j: 0.0 for j in used}
    for i, j in enumerate(a):
        loads[j] += inst.source_demand[inst.source_ids[i]]

    # ---- B 层：枚举港口 -> 船舶 指派 ----
    # 每个港的可选船（吃水兼容）
    port_options = {j: inst.eligible_vessels[inst.port_ids[j]] for j in used}

    best_cost = math.inf
    best_ship_ports = None
    n_b_combos = 0
    n_feasible = 0

    # 笛卡尔积：每个港选一艘船
    for combo in itertools.product(*(port_options[j] for j in used)):
        n_b_combos += 1
        ship_ports = {k: [] for k in inst.vessel_ids}
        ok = True
        for j, k in zip(used, combo):
            ship_ports[k].append(j)
        # 容量检查
        for k, ports in ship_ports.items():
            if ports and sum(loads[j] for j in ports) > inst.vessel_capacity[k] + 1e-9:
                ok = False
                break
        if not ok:
            continue
        n_feasible += 1

        # ---- R 层：对每艘船的挂靠顺序做全排列，取最短航行距离 ----
        fixed_cost = 0.0
        sailing = 0.0
        for k, ports in ship_ports.items():
            if not ports:
                continue
            fixed_cost += inst.vessel_fixed[k]
            # 挂靠顺序全排列（单船最多 5 港，5! = 120，规模可控）
            best_d = math.inf
            for perm in itertools.permutations(ports):
                d = route_distance(inst, k, list(perm))
                if d < best_d:
                    best_d = d
            sailing += inst.vessel_ckm[k] * best_d

        total = fixed_A + fixed_cost + sailing
        if total < best_cost - 1e-9:
            best_cost = total
            best_ship_ports = {k: [inst.port_ids[j] for j in v] for k, v in ship_ports.items() if v}

    # ---- 汇总输出 ----
    copt_obj = copt["objective"]
    summary = {
        "instance": "small_s2001",
        "fixed_A_cost": round(fixed_A, 4),
        "n_used_ports": len(used),
        "n_b_combos_total": n_b_combos,
        "n_b_combos_feasible": n_feasible,
        "br_opt_cost": round(best_cost, 4),
        "copt_opt_cost": round(copt_obj, 4),
        "gap_vs_copt": round((best_cost - copt_obj) / copt_obj * 100, 4),
        "best_ship_ports": best_ship_ports,
    }

    # 与 GA-ALNS-LS 主实验均值对比
    try:
        import csv
        with (ROOT / "results" / "summary" / "summary.csv").open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                if row["instance"] == "small_s2001" and row["algorithm"] == "GA-ALNS-LS":
                    summary["galns_mean"] = round(float(row["mean"]), 4)
                    summary["galns_best"] = round(float(row["best"]), 4)
                    break
    except Exception:
        pass

    out_path = ROOT / "results" / "summary" / "br_exhaustive.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print(f"实例 small_s2001 固定 A 层的 B+R 联合穷举")
    print(f"  固定 A 层成本（开港+集货）: {fixed_A:.4f}")
    print(f"  启用港口 {len(used)} 个，B 层候选组合 {n_b_combos} 个，容量可行 {n_feasible} 个")
    print(f"  B+R 联合最优成本          : {best_cost:.4f}")
    print(f"  COPT 全局最优值           : {copt_obj:.4f}")
    print(f"  相对 COPT 的 gap          : {(best_cost - copt_obj) / copt_obj * 100:.4f}%")
    if "galns_mean" in summary:
        print(f"  GA-ALNS-LS 主实验均值     : {summary['galns_mean']:.4f}")
        print(f"  GA-ALNS-LS 主实验最优     : {summary['galns_best']:.4f}")
    print("=" * 60)
    print("结果已写入", out_path)


if __name__ == "__main__":
    main()
