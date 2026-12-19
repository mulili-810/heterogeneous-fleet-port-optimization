# -*- coding: utf-8 -*-
"""工程路径与配置读取。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def path(*parts) -> Path:
    """构造工程内相对路径并确保父目录存在。
    
    Args:
        *parts: 路径片段。
    
    Returns:
        Path: 完整路径。
    """
    p = ROOT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True) if p.suffix else p.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=None)
def load_json(name: str):
    """返回正式统计实例（small / medium / large，排除 tiny 与 xlarge）。
    
    Returns:
        list[dict]: 正式实例条目列表。
    """
    return json.loads((ROOT / "config" / name).read_text(encoding="utf-8"))


def load_instances():
    """返回实例清单（规模 + 实例种子）。
    
    Returns:
        list[dict]: 实例条目列表。
    """
    return load_json("instances.json")["instances"]


def formal_instances():
    """返回正式统计实例（small / medium / large，排除 tiny 与 xlarge）。
    
    Returns:
        list[dict]: 正式实例条目列表。
    """
    return [it for it in load_instances() if it["scale"] in ("small", "medium", "large")]


def stress_instances():
    """返回压力测试实例（xlarge，超协议，不进正式统计）。
    
    Returns:
        list[dict]: 压力测试实例条目列表。
    """
    return [it for it in load_instances() if it.get("stress")]


def load_seeds():
    """返回随机种子列表。
    
    Returns:
        list[int]: 每次独立运行的随机种子。
    """
    return load_json("seeds.json")["seeds"]


def load_budget():
    """返回各规模 FEs 预算与每组合运行次数。
    
    Returns:
        dict: 预算配置。
    """
    return load_json("budget.json")


def load_algorithm():
    """返回两个算法及公共参数配置。
    
    Returns:
        dict: 算法参数配置。
    """
    return load_json("algorithm.json")
