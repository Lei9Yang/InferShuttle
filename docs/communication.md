# PD 分离与通信算子

[算子实测](ops/README.md) · [复现命令](ops/reproduce.md) · [源码与部署](../README.md)

运行 `./di operators report` 可从公开 CSV 汇总复算四卡规约、单并发解码和双机 KV 传输结果。

早期的 [P0 单机与双机基准](p0/README.md) 和 [P1 六卡联合实验](p1/README.md) 使用单 CTA 的 `push`。后续的 `push-auto` 更改了派发和同步协议。不同阶段只在各自的实验内做配对。

这组扩展给同一套 LiteLLM、Dynamo 和 vLLM 增加两种部署方式。网关保留原有 Token-Aware 调度算法。一个 PD 对作为一个目标注册，调度器通过 Decode 端的指标端口看到一个副本。Prefill 端指标单独提供给排障工具，尚未计入网关的排队代价。

```text
Mac · LiteLLM
  ├─ A  ── Dynamo ── vLLM TP4 ──── Push 或分层 AllReduce
  └─ PD ── Dynamo ─┬─ Prefill TP1 ─── NIXL / UCX ──┐
                  └─ Decode  TP1 ◀────────────────┘
```

图中两条路径可独立运行。只有一台四卡主机时，依次运行 TP4 与 1P1D 测试，或用两张卡做 PD、另外两张跑普通副本。不要让不同实验占用相同的 GPU。现有的 `cluster --kvcr` 用于 DP 副本间复用，PD 使用独立的 NIXL 连接器。

## 先验证 PD

Linux 侧使用项目锁定的 Python 3.12、Dynamo 1.8.0、vLLM 0.35.0、NIXL 1.5.2 和 CUDA 13 环境。参考 [部署指南](deployment.md)。每条 `--check` 命令完成后会关闭这次启动的服务。去掉它即可保留前台服务。使用 `--plan` 可在没有 GPU 的 Mac 查看命令和公开配置。

```bash
./di pd --gpus 0,1 --tcp --check
./di pd --gpus 0,1 --tcp --transfer fused --check
./di pd --gpus 0,1 --tcp --transfer adaptive --check
./di pd --gpus 0,1 --tcp --transfer selective --check
./di pd --gpus 0,1 --tcp --transfer fused --ucx-split-batch-size 224 --check
./di pd --gpus 0,1 --tcp --transfer tail --ucx-split-batch-size 224 --check
./di pd --gpus 0,1 --tcp --transfer pipeline --chunk-blocks 1 --check
./di pd --gpus 0,1 --tcp --transfer int8 --chunk-blocks 1 --check
```

第一张卡做 Prefill，第二张卡做 Decode。默认用本机临时目录完成发现。Dynamo frontend 只启动一次。每次验收会发起带随机前缀的流式请求，读取 Decode 的 `vllm:nixl_bytes_transferred_sum` 增量。自定义模式还会检查 CUDA 搬运日志、完整页字节数和分块调用。验收期间请保持实例独占，避免把其他请求的流量计入。响应中的 `chunks` 表示 SSE 响应片数，NIXL 分块数看 `decode.log` 中的 `DI_KV_PIPELINE`。

| 模式 | 发送与接收路径 | 限制 |
| --- | --- | --- |
| `native` | vLLM 原生 NIXL Pull | 默认使用 CPU 缓冲，可显式选择 `--buffer cuda` |
| `fused` | 一次 CUDA launch 从多层非连续 GPU 页收集至页优先的固定内存，接收端反向写回 | 无损 BF16 |
| `pipeline` | 在融合搬运上，按物理页分组，保留最多两个进行中的 NIXL READ，交替在两个 CUDA 流发起 H2D | 最后一个 READ 等待前面的 READ 完成后再提交，避免过早释放源页 |
| `adaptive` | ≤ 28 MiB 整批，之后按实际缺失页分块，目标 28 或 56 MiB | 窗口深度 2。4K 和 8K 端到端存在退化 |
| `adaptive-window` | 自适应分块，在大消息且没有其他流水批次在途时将窗口扩大到 4 | 单批窗口上限条件见[实现](../infer/operators/pipeline.py) |
| `selective` | 仅在 (28, 112] MiB 且至少有两页时按 28 MiB 目标分块，其余走整批 | 基于本次服务对照，换负载需重测 |
| `tail` | 在 (112, 896] MiB 范围内将多页请求顺序拆成约 7∶1 两段，其余按 `selective` | 末段向上取整至整页。临界时延见[实测](ops/kv.md) |
| `int8` | 按 256 个 BF16 值共享一个 FP32 scale，GPU 编解码，二维 DMA 仅复制每行有效前缀，再走分块传输 | 有损，512 B 变为 260 B。主机仍按原始页跨度预留空间 |

`--ucx-split-batch-size` 单独控制每次 READ 启用 UCX 线程池的描述符数门槛，省略则由插件决定。当前 BF16 配置下每页提交 28 个层索引。需要区分调节线程池和改变分块的影响时，先用相同门槛的 `fused` 对照。

自适应模式自动计算宽度，`--chunk-blocks` 只调节固定的 `pipeline` 和 `int8`。查看 `--check` 返回的 `read_plans` 可核对实际页数、每块页数、窗口和 READ 次数。

为自定义传输指定门槛后，worker 会从已创建的 NIXL UCX 后端回读 `split_batch_size` 和 `num_threads`。上面的两条 224 验收命令同时返回 `observed_ucx`，缺记录、门槛不符或两侧参数不一致都会报错。分机启动时，Decode 的验收结果只包含本机回读值，需与 Prefill 日志里的 `DI_KV_UCX` 对照。原生连接器不提供此回读。

自定义连接器限双方 TP=PP=1、同构稠密 BF16 KV、单一传输组和 CPU 缓冲。两端保持模型、页布局、传输模式和块大小一致。默认每个 worker 配置 2048 MiB 的 KV 预算，另需相应的 pinned host memory。调整 `--kv-mib` 前确认主机内存和显存。INT8 仅缩减传输载荷，模型权重与长期 KV 存储仍为 BF16。精度需用目标任务单独评估。

### 接回 Mac 网关

在四卡机运行 `./di pd --gpus 0,1 --tcp --transfer pipeline`，等到 `READY`。在 Mac 上执行以下命令，或在私有 `configs/local.toml` 写入对应 SSH 主机。

```bash
DI_SSH_HOST_PD=gpu-pd ./di gateway --targets pd --strategy token-aware --tunnels --check
```

Mac 端的 `18003` 转发至 Decode 主机的 `18103`，指标使用 `18203`，Prefill 指标使用 `18303`。如果 A 已在其他空闲 GPU 上运行相同模型，可以使用 `--targets a,pd`。Mac 不搬运 KV。Token-Aware 的 tokenizer、密钥与已有路由配置保持不变。

### 两台单卡机

需要两端一致的引擎依赖和模型，一个双方可访问的 etcd 服务，以及允许两台机器相互连接的可信网络。etcd 只负责服务发现，使用独立的实验环境。启动前在 Prefill 主机设置 `PREFILL_IP`，在 Decode 主机设置 `DECODE_IP`，地址应能从对端直接访问。两台机器都要设置 `ETCD_ENDPOINT`（同一服务的完整 URL）和 `UCX_DEVICE`（本机承载 UCX 流量的网卡名）。

```bash
# P
./di pd --role prefill --gpus 0 --host "${PREFILL_IP:?}" --device "${UCX_DEVICE:?}" \
  --etcd "${ETCD_ENDPOINT:?}" --tcp --transfer pipeline

# D，待 Prefill 就绪后启动
./di pd --role decode --gpus 0 --host "${DECODE_IP:?}" --device "${UCX_DEVICE:?}" \
  --etcd "${ETCD_ENDPOINT:?}" --tcp --transfer pipeline --check
```

只在 D 启动 frontend 和执行 `--check`。D 结束后手动结束前台的 P。HTTP 入口和指标绑定回环地址。除了两端的 NIXL side channel 端口 18603、18604，Dynamo TCP、事件通道与 UCX 还需要可达的动态端口。只具备 Mac 到两台主机的 SSH 通道无法满足此条件。没有互通条件时可用同机一对 worker。可选 `--conditional` 允许 Dynamo 根据请求选择是否分离，做强制分离验收时请保持关闭。

## 四卡 TP

```bash
./di cluster --name a --gpus 0,1,2,3 --tp 4 --allreduce push-auto --decode-graph --check
./di cluster --name a --gpus 0,1,2,3 --tp 4 --allreduce push --check
./di cluster --name a --gpus 0,1,2,3 --tp 4 --allreduce hierarchical --check
./di operators allreduce --gpus 0,1,2,3 --trials 9
./di operators kv --gpus 0 --trials 7
```

- `push` 通过 CUDA IPC 映射同机四张卡的通信缓冲，每个发送方写入独占槽位。双缓冲、按代递增的标志和系统范围 release/acquire 保证读取顺序。每个 rank 在本卡完成 FP32 规约与 BF16 舍入。
- `push-grid` 根据消息大小切换 CTA 数目。`push-auto` 在 2–16 KiB 的偶数档和 32 KiB 使用 32 位就绪字协议，其他可接管尺寸走 `push-grid`。启动时若任一 rank 报告不支持原生 P2P 原子操作，整组退到 `push-grid`。详见[协议和限制](ops/push.md)。
- `hierarchical` 在启动时逐个测量 12 条有向 P2P 写入路径。四卡共有三种两两匹配，枚举两阶段的六种组合。根据第一阶段最慢方向加上第二阶段最慢方向的两倍估算代价，第二阶段传输 FP32 局部和。日志中的 `DI_TP_LINKS` 记录定向测量与配对掩码，rank 与掩码做 XOR 即得到对端。探测只做一次，这个启发式不能保证每种消息长度都最优。
- 自定义规约仅在同机 TP4、CUDA BF16、非空、长度为 16 B 整数倍且不超过 32 KiB 时生效。其他输入交回 vLLM 原有通信器。所有有向链路都必须支持 GPU P2P 与 CUDA IPC，模型需支持四路切分。自定义后端默认使用 Eager。加 `--decode-graph` 可捕获 1–8 个 token 的解码图。主机调用日志不含图内回放次数，实际 GPU 路径可查[采样记录](ops/summary/tp-cli-trace.csv)。不要让多个独立请求线程直接并发操作同一个 IPC 实例。
- `--allreduce default` 保留 vLLM 默认选择，`nccl` 和 `flashinfer` 提供独立的基线配置。FlashInfer 依赖可用的运行环境与内核，配置开关本身不证明实际命中。自定义模式的 `--check` 要求四个 rank 都打印实际调用标记、退出计数非零且一致，遇到 CUDA 错误会失败。

## 实现位置

| 入口 | 源码 |
| --- | --- |
| 进程规划、指标验收与网关映射 | [pd.py](../infer/pd.py)、[engine.py](../infer/engine.py)、[lab.toml](../configs/lab.toml) |
| vLLM TP 接入、消息派发与 CUDA 规约 | [tp_worker.py](../infer/operators/tp_worker.py)、[push.py](../infer/operators/push.py)、[cuda.py](../infer/operators/cuda.py)、[allreduce.cu](../infer/operators/allreduce.cu) |
| NIXL 扩展、分块与页面生命周期 | [connector.py](../infer/operators/connector.py)、[pipeline.py](../infer/operators/pipeline.py) |
| 多层搬运与 INT8 编解码 | [staging.py](../infer/operators/staging.py)、[kv.cu](../infer/operators/kv.cu) |
| 微基准 | [bench.py](../infer/operators/bench.py)、[kv_bench.py](../infer/operators/kv_bench.py) |
| 独立复测、服务对照和 `./di operators report` | [benchmarks/ops](../benchmarks/ops) · [复核步骤](ops/reproduce.md) |

连接器使用 vLLM 0.35.0 的内部 NIXL 描述符构建接口，升级版本后应重新做真实传输验收。相关接口可参考 [Dynamo 1.8.0 分离启动示例](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/examples/backends/vllm/launch/disagg.sh) 和 [vLLM 0.35.0 NIXL 文档](https://docs.vllm.ai/en/v0.35.0/features/nixl_connector_usage/)。

## 初版验收结果与解释

四卡环境是四张 RTX PRO 5000 72GB Blackwell。卡间拓扑均标为 NODE，所有有向卡对均支持 P2P 写。模型使用 Qwen3-0.6B，KV 块大小为 64 token。完整的数值和卡对矩阵见[实验数据](communication-results.json)。

### 四卡 AllReduce

表内耗时单位为微秒。对比基线是直接调用 NCCL，并设置 `NCCL_P2P_LEVEL=PHB`。每个数据点包含 9 轮，每轮执行 4 次 CUDA Graph，每次 16 个输入不同的 collective。对各 rank 的单次平均耗时取最大值，再取 9 轮中位数。启动、IPC 建立、拓扑探测和 Python 调用开销均不在计时范围。

| 数据量 | NCCL | Push | 分层 | NCCL 耗时 / Push 耗时 | NCCL 耗时 / 分层耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 KiB | 10.353 | 3.361 | 5.156 | 3.08× | 2.01× |
| 4 KiB | 10.379 | 3.621 | 5.442 | 2.87× | 1.91× |
| 8 KiB | 10.410 | 4.232 | 6.413 | 2.46× | 1.62× |
| 16 KiB | 11.284 | 5.096 | 7.585 | 2.21× | 1.49× |
| 32 KiB | 11.408 | 7.110 | 10.106 | 1.60× | 1.13× |

所有 rank 都按 BF16 字节检查归约输出。覆盖正负值、连续多次发起、16 B、4080 B 和 32 KiB 的 FP32 累加与 BF16 舍入。原始计时输入的和可以在 BF16 中精确表示。额外的舍入测试针对两个自定义内核。

这次微基准把 0↔1 和 2↔3 分到第一阶段，0↔3 和 1↔2 分到第二阶段。真实 vLLM 启动的复测选出了相反的阶段顺序。12 个方向的写入耗时接近，测量噪声会改变结果。在本机的这五种消息大小下，Push 都比两阶段方案快。两种后端都通过真实 TP4 普通和 SSE 请求，四个 rank 各记录到 1,995 次算子调用，包含引擎预热，退出计数一致。这组早期微基准只衡量算子耗时。服务吞吐、TTFT、TPOT 和 FlashInfer PCIe 实测见 [P0 对照报告](p0/README.md)。

### PD 传输与数据正确性

**同机 1P1D**　两端使用独立 GPU、NIXL、UCX TCP 和 CPU 缓冲。对包含四个 KV 页的流式请求，原生、融合搬运和无损流水线在 Decode 指标中均增加 29,360,128 B。INT8 增加 14,909,440 B，传输载荷减少 49.21875%。每页包括 28 层，每层原始 262,144 B，编码后 133,120 B。指标反映 NIXL 载荷，不包含网络包头。无损流水线和 INT8 均实际观察到 4 个 READ 分块。

**并发和停机复测**　PD 通过 vLLM 的 `mp` 执行器分开管理 EngineCore 和 NIXL worker。无损流水线与 INT8 各自并发处理三条不同长度的合成请求，日志记录到 3、6、11 个传输分块。两组都正确取回了 `ORANGE`、`PURPLE`、`SILVER` 三个测试词。四个 P/D worker 均正常退出，四张卡的显存占用恢复到 0 MiB。这个样本仅用于发现串页和明显的传输错误。原生与独立融合路径的字节数来自改用 `mp` 前的单机验收。

**网关接入**　Mac 的 Token-Aware 路由通过 SSH 采到 `cluster-pd` 的 1 个 Decode rank。普通和 SSE 请求均成功返回，两次决策分别记录为 `load` 和 `affinity`。单目标测试验证了请求链路和指标采集，未衡量多目标负载均衡收益。

**单卡搬运测试**　使用 4 MiB 合成 BF16 KV，跨 4 层与 4 个非连续物理页，包含全零页和未参与传输的对照页。执行 2 次预热和 7 次计时，取主机墙钟中位数。融合搬运往返 238.28 μs，按页分块回写 240.09 μs，INT8 编解码与搬运 179.29 μs。无损结果逐值一致，INT8 与 PyTorch 量化参考逐值一致，相对原始 BF16 的最大绝对误差为 0.03125。此测试不包含网络、NIXL 或模型计算。

**跨主机数据测试**　两台单卡机使用 UCX TCP 直接读取合成的 KV 页，复用了项目 CUDA 搬运和编解码实现。无损路径传输 4,194,304 B，原始值逐一相等。INT8 传输 2,129,920 B，与 PyTorch 参考一致，相对原始数据的最大绝对误差为 0.0234375。还测试了与模型请求同等载荷的 28 层数据，每层张量为 `[10, 2, 64, 8, 128]`，随机种子 864，读取其中 4 个非连续页。此时无损为 28 MiB、INT8 为 14.21875 MiB，均通过对应的参考校验。未写入页均保持原值。跨机测试没有使用 Dynamo 服务发现、vLLM 或 NIXL 的分块调度器。之后的 [P0 测试](p0/README.md) 在两台机器上准备了相同的引擎环境，用真实模型运行了双机服务。
