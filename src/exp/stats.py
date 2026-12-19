# -*- coding: utf-8 -*-
"""汇总、配对 Wilcoxon + Holm 校正、Vargha–Delaney A12、Friedman 检验。"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

from ..config import formal_instances


def load_raw(root, tag=""):
    """读取 results/raw（或 raw_<tag>）下的逐次原始结果。
    
    Args:
        root (str | Path): 工程根目录。
        tag (str): 实验分支标签。
    
    Returns:
        list[dict]: 原始结果列表。
    """
    root = Path(root)
    base = root / "results" / ("raw" if not tag else f"raw_{tag}")
    rows = []
    for path in sorted(base.glob("*/*/seed_*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            d["_path"] = str(path)
            rows.append(d)
        except Exception:
            continue
    return rows


def a12(a, b) -> float:
    """计算 Vargha–Delaney A12 效果量（成本越低越好）。
    
    Args:
        a (array-like): 算法 A 的成本样本。
        b (array-like): 算法 B 的成本样本。
    
    Returns:
        float: A12 值。
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    less = sum(x < y for x in a for y in b)
    equal = sum(x == y for x in a for y in b)
    return float((less + 0.5 * equal) / (len(a) * len(b)))


def holm(pvals):
    """Holm–Bonferroni 校正。
    
    Args:
        pvals (list[float]): 原始 p 值。
    
    Returns:
        list[float]: 校正后 p 值。
    """
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def summarize(root, tag=""):
    """汇总统计 + 配对 Wilcoxon + Holm 校正 + A12，写 summary.csv 与 wilcoxon.csv。
    
    Args:
        root (str | Path): 工程根目录。
        tag (str): 实验分支标签。
    
    Returns:
        dict: 含 summary、tests 与实例列表的字典。
    """
    rows = load_raw(root, tag)
    formal = {f"{it['scale']}_s{it['seed']}" for it in formal_instances()}
    rows = [r for r in rows if r["instance"] in formal]
    if not rows:
        return {"summary": [], "tests": [], "instances": []}
    groups = {}
    for r in rows:
        groups.setdefault((r["algorithm"], r["instance"]), []).append(r)

    summary = []
    for (alg, inst), rr in sorted(groups.items()):
        costs = np.asarray([r["best_cost"] for r in rr if r.get("feasible")], float)
        if len(costs) == 0:
            continue
        summary.append({
            "algorithm": alg, "instance": inst, "n_runs": len(rr),
            "feasible_runs": int(len(costs)),
            "best": float(np.min(costs)), "mean": float(np.mean(costs)),
            "median": float(np.median(costs)),
            "std": float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0,
            "worst": float(np.max(costs)),
            "mean_runtime": float(np.mean([r["runtime_sec"] for r in rr])),
            "mean_n_eval": float(np.mean([r["n_eval"] for r in rr])),
        })

    insts = sorted({r["instance"] for r in rows})
    tests = []
    for inst in insts:
        by = {alg: {r["seed"]: r for r in rows if r["instance"] == inst and r["algorithm"] == alg}
              for alg in ("Pymoo-GA", "GA-ALNS-LS")}
        common = sorted(set(by["Pymoo-GA"]) & set(by["GA-ALNS-LS"]))
        if len(common) < 5:
            continue
        ga = np.array([by["Pymoo-GA"][s]["best_cost"] for s in common])
        al = np.array([by["GA-ALNS-LS"][s]["best_cost"] for s in common])
        try:
            stat, p = wilcoxon(al, ga, zero_method="wilcox")
        except ValueError:
            stat, p = 0.0, 1.0
        if not np.isfinite(p):
            # 全部配对差值为 0 时 scipy 返回 NaN（se=0 的退化情形），按"无差异"记为 p=1.0
            stat, p = 0.0, 1.0
        tests.append({"instance": inst, "n_pairs": len(common),
                      "ga_mean": float(ga.mean()), "alns_mean": float(al.mean()),
                      "wilcoxon_stat": float(stat), "p": float(p),
                      "A12": a12(al, ga),
                      "improve_pct": float((ga.mean() - al.mean()) / ga.mean() * 100.0)})
    if tests:
        adj = holm([t["p"] for t in tests])
        for t, a in zip(tests, adj):
            t["p_holm"] = float(a)

    out = Path(root) / "results" / ("summary" if not tag else f"summary_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    _dump_csv(out / "summary.csv", summary)
    _dump_csv(out / "wilcoxon.csv", tests)
    return {"summary": summary, "tests": tests, "instances": insts}


def _dump_csv(path, rows):
    """把行字典列表写入 CSV（带 BOM）。
    
    Args:
        path (Path): 输出路径。
        rows (list[dict]): 行数据。
    """
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ 消融
def ablation_stats(root):
    """消融统计：A0（GA）、A1（+ALNS）、A2（+VND）的均值与 Friedman 检验。
    
    Args:
        root (str | Path): 工程根目录。
    
    Returns:
        dict: 含 rows、ranks 与 friedman 的字典。
    """
    root = Path(root)
    formal = {f"{it['scale']}_s{it['seed']}" for it in formal_instances()}
    data = {}
    for tag, name in (("", "A0"), ("alns_only", "A1")):
        for r in load_raw(root, tag):
            if r["instance"] not in formal:
                continue
            data.setdefault((name, r["instance"]), []).append(r["best_cost"])
    for r in load_raw(root, ""):
        if r["algorithm"] == "GA-ALNS-LS" and r["instance"] in formal:
            data.setdefault(("A2", r["instance"]), []).append(r["best_cost"])

    insts = sorted({k[1] for k in data})
    rows, ranks = [], []
    for inst in insts:
        if not all((k, inst) in data for k in ("A0", "A1", "A2")):
            continue
        row = {"instance": inst}
        for k in ("A0", "A1", "A2"):
            row[k] = float(np.mean(data[(k, inst)]))
        rows.append(row)
    if len(rows) >= 3:
        mat = np.array([[r["A0"], r["A1"], r["A2"]] for r in rows])
        stat, p = friedmanchisquare(mat[:, 0], mat[:, 1], mat[:, 2])
        rk = mat.argsort(axis=1).argsort(axis=1) + 1
        ranks = [{"variant": k, "mean_rank": float(rk[:, i].mean()),
                  "mean_cost": float(mat[:, i].mean())} for i, k in enumerate(("A0", "A1", "A2"))]
        friedman = {"chi2": float(stat), "p": float(p), "n_instances": len(rows)}
    else:
        friedman = None
    out = root / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation.json").write_text(
        json.dumps({"rows": rows, "ranks": ranks, "friedman": friedman},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return {"rows": rows, "ranks": ranks, "friedman": friedman}
