# 怎样复核首页结果

[项目首页](../README.md) · [复算源码](../benchmarks/results.py) · [部署指南](deployment.md)

## 先用汇总表算一遍

在项目根目录运行。Python 3.12 的标准库即可，无需 GPU、SSH、模型和网络。

```bash
python3 -B -m benchmarks.results
python3 -B -m unittest tests.test_results tests.test_maintenance_results
```

第一个命令读取公开 CSV，第二个命令还会对缺轮、重复、图表变化、错误基线和跨卡页数不符等情况做反向测试。表格保留单轮 P95、计时窗口、计数与各组的统计结果。没有逐请求样本时，无法从头估计分位数、重新划定达标门槛或追查某条请求。

| 项目 | 怎样算 | 复测入口 |
| --- | --- | --- |
| 撤池容量 | 分别用 [Load-Aware 三档](platform/evidence/precheck-load-aware.csv)和 [Token-Aware 五档](platform/evidence/maintenance.csv)汇总重建每轮各入口的长短请求计数，核对达标、拒绝和收尾时间。先从低档逐一判断全池与目标池下线两个阶段，再求任意撤走一池仍能达标的连续档。 | [双入口配置](platform/pair.md) · [采集与复算](platform/sweep.md) · [在线核对](platform/precheck.md) |
| 请求调度 | 从[主实验](pressure/main/rounds.csv)按轮配对。每组均完成 160 条，请求吞吐用 160 除以含排空的时长。比较同轮 P95 和吞吐的相对变化，再跨六轮取中位数。核对[五种负载、十五组对照](pressure/comparisons.csv)。 | [Qwen3-8B 双机](pressure/reproduce.md) |
| 四卡规约 | [五轮计时](ops/summary/tp-holdout.csv)中，每轮每个尺寸分别取两套 FlashInfer 配置耗时中位数的较小值。对比 Push，再对五轮降幅取中位数。端到端结果来自[另六轮服务实验](ops/summary/long-service-rounds.csv)，以输出 token 数除以时长。 | [四卡脚本](ops/reproduce.md) |
| 跨机 KV | [服务表](ops/summary/pool-service-rounds.csv)按输入长度、到达率和轮次匹配。先比较 `stock` 与 `fused`，两者都整批读。分块影响另看 `tail` 对 `fused`。1K 延迟与 4K 达标吞吐分列。 | [双机步骤](ops/reproduce.md) |
| Agent KV | [12 轮对照](cluster-kv/natural/headroom/waves56-rounds.csv)每轮保留原生、仅保护、完整方案三组。分别求工具返回到首字和完整任务的均值，再计算变化。完整组 6 次在原卡恢复，6 次换卡。核对[不同压力下的结果](cluster-kv/natural/overview.csv)。 | [Dynamo 自主路由](cluster-kv/natural/reproduce.md) |

**怎样看相对变化**　同轮变化为 `100 × (实验值 ÷ 对照值 − 1)`。负值代表该指标下降。首页用“降低”时展示的是降幅。调度与通信的配对中位数不能从两列汇总均值直接相除得到。Agent KV 的整任务耗时包含首次推理、工具等待和控制调用。

## 在本机采集新结果

先按[部署指南](deployment.md)配置自己的主机和依赖。各实验的采集、复核和导出命令见上表。实机计时与性能分析分开进行。新数据写入各自的 `.run/` 子目录，使用同一组输入、版本和计时边界再做对照。控制机与 GPU 节点各自保留本地私有设置。

- **主实验**　调度程序会生成每个负载的明细与汇总。通信可以独立生成 `holdout`、`long`、`pool` 三组表。Agent 通过 `natural_report --from-run` 处理新回放。
- **补充实验**　[早期单机和双机](p0/README.md)、[六卡联合](p1/README.md)、[单卡工具调用](agent-kv/README.md)和[定向切换副本](cluster-kv/README.md)使用不同的配置。它们用于解释适用范围，不和首页结果合并。
- **完整回放**　报告模板与分析器保留在 [benchmarks](../benchmarks)。逐请求日志、事件轨迹、历史版本压缩包、预生成交互页和模型文件不随仓库分发。旧实验逐文件校验还需要对应版本的源文件、原始记录和清单。运行 `unittest discover` 时，13 个依赖历史明细的检查会明确跳过。使用新采集的数据时，请执行对应实验的分析命令。
