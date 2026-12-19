# 异质船队的港口布局与航线优化

**Port location and routing for heterogeneous fleets**

［python］ ［operations-research］ ［vehicle-routing］ ［genetic-algorithm］

不同船型能停靠哪些港口？在航道水深和运力限制下，联合选择港口、分配货源并规划航线。

This study compares a genetic algorithm with adaptive large neighborhood search under vessel capacity and water depth constraints.

## 本地运行 · Quick start

使用 Python 3.13，先校验数据，再进行小规模测试。Validate the instances before starting a full batch.

~~~sh
python -m pip install -r requirements.txt
python -m src.cli validate
python -m src.cli smoke
~~~

## 使用说明 · Notes

| 实例规模 / Scale | tiny | small | medium | large | xlarge |
|---|---:|---:|---:|---:|---:|
| 数量 / Count | 1 | 8 | 8 | 8 | 1 |

从 [实例目录](data/instances) 查看 26 组输入。运行 python -m src.cli run --n-procs 8 执行批量实验，可按机器配置调整进程数。

Use python -m src.cli copt for exact benchmarks with a configured COPT license. Experiment budgets and random seeds are in [config](config).
