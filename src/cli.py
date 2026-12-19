# -*- coding: utf-8 -*-
"""命令行入口：gen / validate / copt / run / ablation / sensitivity / stats / smoke。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_instances, load_seeds
from .model.instance import Instance

ROOT = Path(__file__).resolve().parents[1]


def cmd_gen(args):
    """命令：生成全部实例。
    
    Args:
        args: argparse 命名空间。
    """
    from .data.generator import generate_suite
    made = generate_suite(ROOT)
    print(f"[gen] 生成 {len(made)} 个实例")


def cmd_validate(args):
    """命令：运行 19 项合法性校验（失败时非零退出）。
    
    Args:
        args: argparse 命名空间。
    """
    from .data.validator import validate_suite
    rep = validate_suite(ROOT)
    print(json.dumps({"passed": rep["passed"], "n_instances": rep["n_instances"]}, ensure_ascii=False))
    if not rep["passed"]:
        raise SystemExit(2)


def cmd_copt(args):
    """命令：对 tiny 与 small 实例做 COPT 精确求解并复核。
    
    Args:
        args: argparse 命名空间（含 --time-limit / --instances）。
    """
    from .model.copt_model import solve, HAS_COPT
    from .model import verify
    if not HAS_COPT:
        raise RuntimeError("缺少 coptpy/COPT")
    names = args.instances.split(",") if args.instances else None
    if names is None:
        names = [f"{it['scale']}_s{it['seed']}" for it in load_instances()
                 if it["scale"] in ("tiny", "small")]
    for name in names:
        inst = Instance.load_from_csv(ROOT / "data" / "instances" / name)
        out = ROOT / "results" / "copt" / f"{name}.json"
        r = solve(inst, time_limit=args.time_limit, out_path=out)
        line = f"[copt] {name}: {r['status']} obj={r['objective']} gap={r['gap']} t={r['runtime_sec']}s"
        if r["objective"] is not None:
            v = verify.verify_copt_result(inst, r)
            line += f" verify={v['passed']} err={v['objective_abs_error']:.2e}"
        print(line)


def cmd_run(args):
    """命令：主对比批量实验（24 正式实例 × 2 算法 × 20 种子）。
    
    Args:
        args: argparse 命名空间（含 --runs / --instances / --algo / --n-procs 等）。
    """
    from .exp.runner import run_suite
    names = args.instances.split(",") if args.instances else None
    algs = args.algo.split(",") if args.algo else None
    seeds = list(range(args.seed_start, args.seed_start + args.runs))
    out = run_suite(ROOT, instances=names, algorithms=algs, seeds=seeds,
                    n_procs=args.n_procs, tag=args.tag, force=args.force)
    print(json.dumps(out, ensure_ascii=False))


def cmd_ablation(args):
    """命令：消融实验（关闭 VND 的 A1 变体）。
    
    Args:
        args: argparse 命名空间。
    """
    from .exp.runner import run_suite
    instances = args.instances.split(",") if args.instances else [
        "small_s2001", "small_s2003", "medium_s3001", "medium_s3003",
        "large_s4001", "large_s4003"]
    seeds = list(range(args.seed_start, args.seed_start + args.runs))
    out = run_suite(ROOT, instances=instances, algorithms=["GA-ALNS-LS"],
                    seeds=seeds, n_procs=args.n_procs, tag="alns_only",
                    force=args.force)
    print(json.dumps(out, ensure_ascii=False))


def cmd_sensitivity(args):
    """命令：安全富余水深 Δ 敏感性实验。
    
    Args:
        args: argparse 命名空间（含 --margins / --instances）。
    """
    from .exp.sensitivity import run_sensitivity
    margins = tuple(float(x) for x in args.margins.split(","))
    instances = tuple(args.instances.split(","))
    out = run_sensitivity(ROOT, margins=margins, instances=instances,
                          seeds=range(args.seed_start, args.seed_start + args.runs))
    print(json.dumps({"n_runs": out["n_runs"]}, ensure_ascii=False))


def cmd_stats(args):
    """命令：汇总统计与统计检验。
    
    Args:
        args: argparse 命名空间。
    """
    from .exp.stats import summarize, ablation_stats
    main = summarize(ROOT)
    abl = ablation_stats(ROOT)
    print(f"[stats] summary={len(main['summary'])} tests={len(main['tests'])} "
          f"ablation_rows={len(abl['rows'])}")


def cmd_report(args):
    """命令：生成报告 docx。
    
    Args:
        args: argparse 命名空间（含 --out）。
    """
    from .report_build import build_report
    out = build_report(args.out)
    print(f"[report] 已生成 {out}")


def cmd_smoke(args):
    """命令：极小实例自检（校验 / 两算法 / COPT）。
    
    Args:
        args: argparse 命名空间。
    """
    from .data.validator import validate
    from .model.copt_model import solve, HAS_COPT
    from .model import verify
    name = "tiny_s1001"
    inst = Instance.load_from_csv(ROOT / "data" / "instances" / name)
    rep = validate(inst)
    print("[smoke] validate", rep["passed"], rep["n_summary"] if "n_summary" in rep else rep["n_passed"])
    from .alg.baseline_ga import run_ga
    from .alg.galns import run_galns
    a = run_ga(inst, 2000, 101)
    b = run_galns(inst, 2000, 101)
    print("[smoke] GA", round(a["best_cost"], 3), a["feasible"], a["n_eval"])
    print("[smoke] GALNS", round(b["best_cost"], 3), b["feasible"], b["n_eval"])
    if HAS_COPT:
        r = solve(inst, time_limit=60)
        v = verify.verify_copt_result(inst, r)
        print("[smoke] COPT", r["status"], r["objective"], "verify", v["passed"])


def main():
    """命令行入口：解析子命令并分发。"""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("gen").set_defaults(func=cmd_gen)
    sub.add_parser("validate").set_defaults(func=cmd_validate)

    c = sub.add_parser("copt")
    c.add_argument("--time-limit", type=float, default=900)
    c.add_argument("--instances", type=str, default=None)
    c.set_defaults(func=cmd_copt)

    r = sub.add_parser("run")
    r.add_argument("--runs", type=int, default=20)
    r.add_argument("--seed-start", type=int, default=101)
    r.add_argument("--instances", type=str, default=None)
    r.add_argument("--algo", type=str, default=None,
                   help="只跑指定算法，逗号分隔，如 GA-ALNS-LS")
    r.add_argument("--n-procs", type=int, default=8)
    r.add_argument("--tag", type=str, default="")
    r.add_argument("--force", action="store_true")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("ablation")
    a.add_argument("--runs", type=int, default=20)
    a.add_argument("--seed-start", type=int, default=101)
    a.add_argument("--instances", type=str, default=None)
    a.add_argument("--n-procs", type=int, default=8)
    a.add_argument("--force", action="store_true")
    a.set_defaults(func=cmd_ablation)

    s = sub.add_parser("sensitivity")
    s.add_argument("--margins", type=str, default="0.3,0.5,0.8")
    s.add_argument("--instances", type=str, default="small_s2001,medium_s3001")
    s.add_argument("--runs", type=int, default=20)
    s.add_argument("--seed-start", type=int, default=101)
    s.set_defaults(func=cmd_sensitivity)

    sub.add_parser("stats").set_defaults(func=cmd_stats)
    rp = sub.add_parser("report")
    rp.add_argument("--out", type=str, default=None)
    rp.set_defaults(func=cmd_report)
    sub.add_parser("smoke").set_defaults(func=cmd_smoke)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
