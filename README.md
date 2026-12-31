# ![distributed-infer · LiteLLM 给后端组分流，Dynamo 组内路由，vLLM 运行 TP4、DP2 或预填充与解码分离](docs/assets/architecture.svg)

<p align="center">
  <a href="docs/deployment.md">部署</a> ·
  <a href="docs/pressure/README.md">调度</a> ·
  <a href="docs/ops/README.md">通信</a> ·
  <a href="docs/cluster-kv/natural/README.md">Agent KV</a> ·
  <a href="LICENSE">MIT</a>
</p>

**distributed-infer** 通过 LiteLLM、NVIDIA Dynamo 和 vLLM 将多台 GPU 主机接入兼容 OpenAI 的推理接口。它按剩余工作量调度请求，优化多卡通信，并在 Agent 调用工具后跨副本复用 KV 缓存。

## 实测结果

以下四组实验均使用 RTX PRO 5000 72 GB。TTFT 指从发出请求到收到首个 token 的时间。各组数据独立统计。

| 实验与对照 | 实测结果 |
| --- | --- |
| **[Token-Aware 调度](docs/pressure/README.md)**<br>Qwen3-8B 双机三卡，KV 配额受限，长短请求混排。对比 LiteLLM 2∶1 加权路由。 | TTFT P95 降低 **8.49%**，请求吞吐提高 **3.66%**。 |
| **[CUDA Push AllReduce](docs/ops/push.md)**<br>单机四卡 PCIe，BF16、2–16 KiB。对比按消息大小调优的 FlashInfer。 | 规约耗时降低 **6.96%–11.47%**。Qwen3-0.6B 单并发生成 256 token，[端到端吞吐](docs/ops/tp-service.md)提高 **1.85%**。 |
| **[跨机 KV 传输](docs/ops/kv.md)**<br>Qwen3-0.6B 双机预填充与解码分离。整批读取 KV，对比 UCX 线程池阈值调整前后。 | 1K 输入下，TTFT P95 降低 **14.58%–29.69%**。4K 高负载下，达标吞吐下降 **15.77%**。 |
| **[Agent KV 恢复](docs/cluster-kv/natural/README.md)**<br>Qwen3-8B 单机双卡，直连 Dynamo 自主选卡。56 条长请求挤占缓存，对比原生 KVCR。 | 工具返回后的平均 TTFT 从 **865.1 ms 降至 124.5 ms**，完整任务平均耗时缩短 **2.7%**。 |

调度与通信结果取同轮配对变化的中位数，区间对应不同消息大小或负载。Agent KV 取 12 对合成任务的均值，包含原卡和跨卡恢复，节省的是工具返回后的重算时间。

### 解码阶段的小消息通信

![PCIe 四卡规约耗时对照。八个消息尺寸下，Push AllReduce 的耗时中位数均低于调优后的 FlashInfer。](docs/assets/allreduce.svg)

图中每点为五轮耗时的中位数，越低越好。表中的降幅按每轮与基线的比值计算。可查看[绘图数据](docs/ops/summary/tp-micro.csv)、[每轮对照](docs/ops/summary/tp-holdout.csv)和[数值校验](docs/ops/push.md)。

## 一条命令复核结果

在项目根目录使用 Python 3.12 运行，无需模型、GPU 或第三方依赖。

```bash
python3 -B -m benchmarks.results
```

命令读取[调度逐轮表](docs/pressure/main/rounds.csv)、[规约计时](docs/ops/summary/tp-holdout.csv)、[解码吞吐](docs/ops/summary/long-service-rounds.csv)、[双机传输](docs/ops/summary/pool-service-rounds.csv)和 [Agent KV 对照](docs/cluster-kv/natural/headroom/waves56-rounds.csv)，重算表中的相对变化与平均耗时。

仓库保留结果汇总和复现脚本。P95 等单轮指标取自实测汇总，逐请求轨迹和性能分析文件未随仓库分发。[复现指南](docs/results.md)说明如何在自己的设备上采集数据。

## 从请求到执行

网关通过 SSH 隧道访问后端组，默认使用加权路由，可切换为负载感知或 Token-Aware 调度。Dynamo 在组内选副本，vLLM 执行推理并管理 KV 页。图中三种部署可独立运行，各组间不共享缓存。预填充与解码分离（PD）部署在两台主机上时，两端需要直接互通。

| 代码入口 | 实现与适用范围 |
| --- | --- |
| [请求调度](infer/scheduler/hook.py)<br>`hook.py` | 网关采集运行中的请求数、队列长度与 KV 占用。[Token-Aware](infer/scheduler/tokens.py) 结合输入长度和历史输出估算剩余工作，随生成进度扣减。轻负载下，[Load-Aware](docs/token-aware.md) 也可能更快。 |
| [单机通信](infer/operators/allreduce.cu)<br>`allreduce.cu` | CUDA 内核将数据与就绪标记一起写入，用逐线程轮询消除块级同步。[vLLM 集成](infer/operators/tp_worker.py)将小消息算子接入解码 CUDA Graph。 |
| [跨机传输](infer/operators/connector.py)<br>`connector.py` | 扩展 NIXL 连接器，按缺页量选择整批读取或[分块流水](infer/operators/pipeline.py)，分别测量主线程提交、网络传输与显存写回的开销。 |
| [缓存租约](agent_kv/cluster/directory.py)<br>`directory.py` | Agent 等待工具时，租约保护 CPU 上的 KV 前缀，支持续期和撤销。换卡后若缺少 Dynamo 的拉取提示，可按租约通过 KVCR 补取。前缀仍在 GPU 时，租约会增加少量开销。 |

## 运行与复现

- [单卡启动与多机接入](docs/deployment.md)　从 Qwen3-0.6B 流式对话开始，按需启用多副本和负载感知路由。
- [多卡推理与通信](docs/communication.md)　配置张量并行、预填充与解码分离，查看[六卡联合压测](docs/p1/README.md)和[早期通信基准](docs/p0/README.md)。
- **复现实验**　[调度](docs/pressure/reproduce.md) · [通信](docs/ops/reproduce.md) · [单副本工具调用](docs/agent-kv/reproduce.md) · [跨副本恢复](docs/cluster-kv/natural/reproduce.md)

## 许可证

项目自有代码和文档采用 [MIT 许可证](LICENSE)。允许使用、修改、分发和商用，分发时请保留版权与许可声明。第三方依赖、模型和数据集适用各自的许可条款。
