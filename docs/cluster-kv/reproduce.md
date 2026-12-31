# 复现跨副本 Agent KV

[设计](design.md) · [结果与适用范围](README.md) · [全程由 Dynamo 选副本的回放](natural/reproduce.md)

从项目根目录执行，使用当前项目的 Linux 引擎环境和 Mac 网关环境。8B 回放沿用[压力测试的模型](../pressure/reproduce.md)，模型目录为 Linux 项目下的 `.cache/pressure-Qwen3-8B`。服务端固定 ai-dynamo 1.8.0、vLLM 0.35.0 和 KVCR 0.2.1。仓库不包含权重或虚拟环境。

可直接查看[开关补取的配对结果](ab.csv)与[双会话交接结果](duplex.csv)。完整逐请求回放使用下方命令新生成的数据。

## 无需 GPU 的检查

```bash
# Mac。DI_LIVE=1 会在本机开临时端口并启动真实 LiteLLM，后端使用受控测试服务。
DI_LIVE=1 .venv-gateway/bin/python -B -m unittest discover -s tests -p 'test_cluster*.py'

# Linux。保持 CUDA 不可见，仅注册主机内存。
CUDA_VISIBLE_DEVICES='' VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \
  .venv-engine/bin/python -B -m benchmarks.cluster_kv.check_cpu
CUDA_VISIBLE_DEVICES='' VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \
  .venv-engine/bin/python -B -m benchmarks.cluster_kv.check_peer

# 只打印参数，既不占卡也不生成密钥
./di agent-cluster --qwen8b --gpus 0,1 --gpu-blocks 136 --plan
```

`check_cpu` 使用两个 vLLM CPU 管理器和真正的 KVCR 提示解析器。它不做网络搬运。`check_peer` 通过 vLLM 扩展工厂创建两个独立进程、共享内存区域和原生 KVCR 次级层。测试固定 `secondary_g2_slots=0`，目标从未拥有该批数据。管道只交换控制信息和摘要。DP0 → DP1 构造一个上游提示，DP1 → DP0 只靠活跃租约补取，两端对随机内存页独立计算摘要。它不加载模型。

## 真实模型

先用 `nvidia-smi` 检查显存、利用率和计算进程。以下示例假定同一主机的 0、1 两张卡均已持续空闲。启动前会重复检查，运行时监督器也会检查其他计算进程。发现冲突就停掉本次服务。各次回放要使用全新的输出目录。

```bash
# Mac 发起。把 gpu-a 换成 SSH 别名。先运行关闭补取的对照。
./di agent-cluster-test --host gpu-a --gpus 0,1 \
  --remote-dir distributed-infer --out .run/compare/mac-off \
  --cases switch,pressure,bounce,rollback,auto,expire,cancel,isolate,local \
  --rounds 2 --settle 1.5 --pool-slots 256
./di agent-cluster-test --host gpu-a --gpus 0,1 \
  --remote-dir distributed-infer --out .run/compare/mac-on \
  --cases switch,pressure,bounce,rollback,auto,expire,cancel,isolate,local \
  --rounds 2 --settle 1.5 --pool-slots 256 --lease-fetch

# Linux 直连 Dynamo。省略 --host 后无需 Mac 代理。
./di agent-cluster-test --gpus 0,1 --out .run/compare/linux-off \
  --cases switch,pressure,bounce --rounds 12 --settle 1 --pool-slots 256
./di agent-cluster-test --gpus 0,1 --out .run/compare/linux-on \
  --cases switch,pressure,bounce --rounds 12 --settle 1 --pool-slots 256 --lease-fetch

# 在含一组或多组同名 -off / -on 目录的机器上执行。检查时追加 --verify。
python3 -B -m benchmarks.cluster_kv.compare .run/compare
python3 -B -m benchmarks.cluster_kv.explore .run/compare
```

Mac 入口向同一部署转发模型、指标和控制端口，直接通过 SSH 标准输入传递临时控制令牌。代理需要单独的分词器文件，可设置 `DI_TOKENIZER_FILE`。默认尝试项目已有的 `.cache/tokenizers/qwen3-0.6b/tokenizer.json`，只有它与 8B 版分词器的 SHA-256 完全一致才会使用。两种入口经过的网络和网关不同，要分别统计。

| 场景 | 操作 |
| --- | --- |
| `switch` | 源副本完成工具请求，目标副本首次接收相同历史和真实工具结果 |
| `pressure` | 在源副本插入 3 个长请求，再切到目标。可用 `--distractors` 调整干扰量 |
| `bounce` | 三个有依赖的工具调用，四轮在两端交替，交接后续期一次 |
| `rollback` | 人为丢弃第二轮输出，撤销候选，再发相同历史，工具只执行一次 |
| `auto` | 只指定第一轮，让 Dynamo 自行选择下一轮 |
| `expire` | 等待短租约过期，检查续期失败，然后带完整历史恢复 |
| `cancel` | 第一轮完成后直接取消，检查两端保护都已释放 |
| `isolate` | 不同租户在另一端发送相同消息，检查没有跨租户命中 |
| `local` | 继续使用源副本，记录本地对照 |

`--lease-fetch` 允许在没有 Dynamo 提示时按活跃租约补取。两组实验中保持 `--pool-slots` 和 `--opportunistic-query` 设置相同。默认只查询提示内的块。普通 `plain` 没有租约，所以即使开关打开也不能通过租约产生提示。`--pool-slots 0` 可单独验证没有 G2 次级池时的传输路径。

三组都启用 KVCR，`plain` 仅记录回执，`lease` 启用原生 CPU 软租约，`reserve` 在软租约之上限制部分竞争写入。每轮旋转顺序，奇偶轮交换源和目标，预热独立。标准配置为每卡 136 个 GPU KV 块、每块 64 token，每副本 2,000,000,000 字节 CPU 主缓存，写入保护额度为其页数的 60%。次级池是单独的预算。关闭次级池仍可通过 KVCR 从同伴主缓存取数。

## 怎样读数据

- `evidence.json.gz` 存配置、序列化测试回执、Worker 事件和指标快照。`--verify` 可仅凭该文件重建并对照 CSV 和 JSON。早期 Mac 关闭组沿用当时的回执，未记录 `lease_fetch` 字段，校验时按关闭补取处理。
- `requests.csv` 逐请求列出实际副本、上次与本次归属、连续可用页、加载、提升和 prefill 分解。模型提示 token 数必须等于 GPU 命中、外部命中与重算之和，外部命中必须与实际加载的 64-token 页数一致。工具参数错误会拒绝提交，不派发错误工具。
- `windows.csv` 保留相邻指标窗口。只在单次强制远端恢复、目标无 GPU 命中、实际次级提升页数与两个方向的计数核对无误时记录 `verified_remote_pages`。多次交接或计数延迟时，单个窗口记 0，不能据此断言没有传输。另看全程汇总，方法参照 [NVIDIA 的 KVCR 验证指南](https://docs.nvidia.com/dynamo/kv-offload/verify-and-monitor-kvcr-with-v-llm)。
- `summary.json` 分开列出正式任务、预热和包含预热的全程物理计数。`summary.csv` 按场景、模式归纳正确率、归属变更及有效恢复延迟。`paired.csv` 只比较相同历史、同一轮次且成功提交的模型请求。`saved_ms` 为基线减当前模式，正值表示节省。必须同时检查完成率。
- `ab-requests.csv` 把两次独立启动的同一历史逐次配对，检查模型配置、消息摘要、送达副本、提交状态。`auto` 的返回落点不受控，单独报告。`ab.csv` 按入口、场景、策略和工具轮次汇总。`saved_ms` 和 `reduction_pct` 是每对请求的时延差和相对降幅再取中位数，与两组中位数直接相减或相除会有差异。`on_offer_pages` 是由租约补充的提示页数，`on_verified_pages` 是严格核验通过的传输页数。
- `return_ttft_ms` 从执行器开始申请下一轮票据算到第一个非空文本或工具增量。`ttft_ms` 只从 HTTP 请求发出算起。上一轮工具耗时、主动等待、干扰、离线核验和上次提交不在这个窗口内。单轮回放适合功能验证，不能用于判断尾延迟收益。

## 同时交接两个工具会话

这组只检查正确性。默认关闭 G2，开启 `--lease-fetch`。两个独立会话分别从 DP0、DP1 开始。每个副本再接收两条长请求。执行器通过屏障同时发出方向相反的两次工具返回。等两个新归属确认后，轮流取消其中一个会话，另一个续期，继续执行余下的工具链并返回答案。各会话的输入缩短，以便两个方向在同一 CPU 主缓存中都能临时容纳新旧前缀。

```bash
# GPU 主机，另行使用两张持续空闲的卡。
.venv-engine/bin/python -B -u -m benchmarks.cluster_kv.duplex run \
  --gpus 0,1 --rounds 6 --out .run/duplex
# 从刚生成的本地数据复核并发交接。
python3 -B -m benchmarks.cluster_kv.duplex verify .run/duplex
```

`duplex.csv` 中的 `overlap_ms` 来自两条 HTTP 请求在执行器端的时间区间交集。它只能说明两个请求同时在途，不能证明 NIXL 同时发送数据。每次交换后，[双向核验](../../benchmarks/cluster_kv/duplex.py)检查会话的实际归属、原生租约数、另一会话被取消后的独立续期和最终工具结果。两端传输块数按全程方向累计，和每个目标的真实加载与提升页数交叉检查。

## 接入自己的执行器

```bash
# 信任域内的独立服务。只在已空闲的 GPU 上执行。
export DI_AGENT_CONTROL_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
./di agent-cluster --qwen8b --name a --gpus 0,1 --lease-fetch
```

令牌只在执行器与控制服务之间共享。默认控制端口 19400，8B 的 A 部署模型端口 31101。以下片段基于一个指向 LiteLLM 的 OpenAI 客户端 `client`。设置 `model` 为代理别名，并限定该别名只指向这一部署。

```python
import os
from agent_kv.cluster import ClusterKV

api = ClusterKV(19400, os.environ["DI_AGENT_CONTROL_TOKEN"])
session = api.session(tenant, conversation_id, branch="main", mode="lease", ttl_s=30)
ticket = session.begin(expect_tool=True)
reply = client.chat.completions.create(
    model=model, messages=history, tools=tools, **ticket.options
)
# 执行器先检查工具名、参数、权限和 ID。校验失败则 session.abort(ticket)。
calls = validate(reply)
receipt = session.finish(ticket, calls=[call.id for call in calls])
# 仅在 commit 后执行工具，长等待用 session.inspect(renew=True) 续期。
if calls:
    outputs = run_idempotently(calls)
    append_to_history(history, reply, outputs)
    next_ticket = session.begin(results=[output.call_id for output in outputs])
    answer = client.chat.completions.create(
        model=model, messages=history, **next_ticket.options
    )
    session.finish(next_ticket)
```

`validate`、`run_idempotently` 和 `append_to_history` 由业务执行器提供。例子只做一次工具往返。若下一轮仍可能调用工具，继续传 `expect_tool=True`。直连 Dynamo 可用 `body, headers = ticket.direct()`，将它们分别作为 `extra_body` 和 `extra_headers`。在途取消用 `session.cancel(ticket)`，等待工具时用 `session.cancel()`。控制超时要先查询或重试当前提交，避免重复执行工具。
