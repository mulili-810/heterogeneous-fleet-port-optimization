# -*- coding: utf-8 -*-
"""批量实验：同实例、同种子、同 FEs 预算运行两个算法，逐次保存原始结果。"""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

from ..config import load_algorithm, load_budget, formal_instances, load_seeds
from ..model.instance import Instance

ALGORITHMS = ("Pymoo-GA", "GA-ALNS-LS")


def _fes_of(scale: str) -> int:
    """按规模返回 FEs 预算。
    
    Args:
        scale (str): 规模档位。
    
    Returns:
        int: FEs 预算。
    """
    return int(load_budget()["fes"][scale])


def run_one(root, instance_name: str, algorithm: str, seed: int, fes=None, tag=""):
    """运行单个（算法, 实例, 种子）并把原始结果写入 results/raw/。
    
    Args:
        root (str | Path): 工程根目录。
        instance_name (str): 实例名。
        algorithm (str): 算法名（Pymoo-GA / GA-ALNS-LS）。
        seed (int): 随机种子。
        fes (int | None): 评价预算，缺省按规模读取。
        tag (str): 实验分支标签（如 alns_only）。
    
    Returns:
        dict: 单次运行结果字典。
    """
    root = Path(root)
    inst = Instance.load_from_csv(root / "data" / "instances" / instance_name)
    budget = int(fes or _fes_of(inst.scale))
    if algorithm == "Pymoo-GA":
        from ..alg.baseline_ga import run_ga
        cfg = load_algorithm()["Pymoo-GA"]
        out = run_ga(inst, budget, seed, pop_size=cfg["pop_size"],
                     crossover_prob=cfg["crossover_probability"],
                     mutation_prob=cfg["mutation_probability"])
    elif algorithm == "GA-ALNS-LS":
        from ..alg.galns import run_galns
        cfg = dict(load_algorithm()["GA-ALNS-LS"])
        if tag == "alns_only":          # 消融 A1：保留 ALNS、关闭 VND
            cfg["ls_every"] = 0
        out = run_galns(inst, budget, seed, cfg=cfg)
    else:
        raise ValueError(f"未知算法：{algorithm}")
    out["fes_budget"] = budget
    if tag:
        out["tag"] = tag
    folder = root / "results" / ("raw" if not tag else f"raw_{tag}") / algorithm / instance_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"seed_{seed}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _job(args):
    """多进程任务单元：执行单个运行并做断点续跑判断。
    
    Args:
        args (tuple): (root, inst, alg, seed, fes, tag, force)。
    
    Returns:
        str: 运行状态消息。
    """
    root, inst, alg, seed, fes, tag, force = args
    out = (Path(root) / "results" / ("raw" if not tag else f"raw_{tag}") / alg / inst
           / f"seed_{seed}.json")
    if out.exists() and not force:
        return f"{tag or 'main'} {inst} {alg} {seed} SKIP"
    try:
        run_one(root, inst, alg, seed, fes, tag)
        return f"{tag or 'main'} {inst} {alg} {seed} OK"
    except Exception as exc:  # 单次失败不拖垮整批
        return f"{tag or 'main'} {inst} {alg} {seed} FAIL {type(exc).__name__}: {exc}"


def run_suite(root, instances=None, algorithms=None, seeds=None, n_procs=8, tag="", force=False):
    """批量运行算法 × 实例 × 种子，多进程并行并汇总结果。
    
    Args:
        root (str | Path): 工程根目录。
        instances (list[str] | None): 实例名列表，缺省取正式实例。
        algorithms (list[str] | None): 算法列表。
        seeds (list[int] | None): 种子列表。
        n_procs (int): 并行进程数。
        tag (str): 实验分支标签。
        force (bool): 是否强制重跑。
    
    Returns:
        dict: 含任务数、失败数与跳过数的统计。
    """
    root = Path(root)
    instances = instances or [f"{it['scale']}_s{it['seed']}" for it in formal_instances()]
    algorithms = algorithms or list(ALGORITHMS)
    seeds = seeds or load_seeds()
    jobs = [(str(root), inst, alg, int(seed), None, tag, force)
            for inst in instances for alg in algorithms for seed in seeds]
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(processes=min(n_procs, max(1, mp.cpu_count() - 1))) as pool:
        for i, msg in enumerate(pool.imap_unordered(_job, jobs), 1):
            results.append(msg)
            if i % 20 == 0 or i == len(jobs):
                print(f"[run] {i}/{len(jobs)} 完成", flush=True)
    fails = [m for m in results if "FAIL" in m]
    skipped = sum(1 for m in results if "SKIP" in m)
    print(f"[run] 跳过已完成 {skipped} 个")
    for m in fails[:10]:
        print("[run] " + m)
    return {"n_jobs": len(jobs), "n_fail": len(fails), "n_skip": skipped}
