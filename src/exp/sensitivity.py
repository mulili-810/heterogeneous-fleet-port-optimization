# -*- coding: utf-8 -*-
"""安全富余水深 Δ 的敏感性实验：只改 Δ，几何、需求、成本与随机种子全部冻结。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import load_algorithm
from ..data.validator import validate
from ..model.instance import Instance


def run_sensitivity(root, margins=(0.3, 0.5, 0.8),
                    instances=("small_s2001", "medium_s3001"),
                    seeds=range(101, 121), algorithm="GA-ALNS-LS"):
    """安全富余水深 Δ 敏感性实验：只改 Δ，几何、需求、成本与种子全部冻结。
    
    Args:
        root (str | Path): 工程根目录。
        margins (tuple[float]): Δ 取值。
        instances (tuple[str]): 实例名。
        seeds (iterable[int]): 种子。
        algorithm (str): 算法名。
    
    Returns:
        dict: 含汇总表与运行次数的字典。
    """
    root = Path(root)
    rows = []
    for margin in margins:
        for name in instances:
            inst = Instance.load_from_csv(root / "data" / "instances" / name)
            inst.safety_margin = float(margin)
            inst.rebuild_vessel_networks()
            inst.finalize()
            chk = validate(inst, check_reproducible=False)
            if not chk["passed"]:
                print(f"[sensitivity] Δ={margin} 使 {name} 未通过校验，跳过")
                continue
            fes = int(load_algorithm().get("common", {}).get("sensitivity_fes", 20000))
            for seed in seeds:
                if algorithm == "GA-ALNS-LS":
                    from ..alg.galns import run_galns
                    out = run_galns(inst, fes, int(seed), cfg=load_algorithm()["GA-ALNS-LS"])
                else:
                    from ..alg.baseline_ga import run_ga
                    out = run_ga(inst, fes, int(seed))
                out["safety_margin"] = float(margin)
                out["fes_budget"] = fes
                path = (root / "results" / "sensitivity" / f"delta_{margin:.1f}"
                        / algorithm / name / f"seed_{seed}.json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                rows.append(out)

    summary = []
    for margin in margins:
        for name in instances:
            vals = [r["best_cost"] for r in rows
                    if r["safety_margin"] == margin and r["instance"] == name and r["feasible"]]
            if not vals:
                continue
            summary.append({"margin": margin, "instance": name,
                            "mean": float(np.mean(vals)), "best": float(np.min(vals)),
                            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                            "n": len(vals),
                            "mean_open_ports": float(np.mean(
                                [len(r["open_ports"]) for r in rows
                                 if r["safety_margin"] == margin and r["instance"] == name])),
                            "mean_vessels": float(np.mean(
                                [len(r["ship_groups"]) for r in rows
                                 if r["safety_margin"] == margin and r["instance"] == name]))})
    out = root / "results" / "summary" / "sensitivity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": summary, "n_runs": len(rows)}
