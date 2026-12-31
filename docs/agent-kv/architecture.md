# 工具等待期间，哪一份 KV 值得保留？

[实测结果](README.md) · [如何复现](reproduce.md) · [生命周期代码](../../agent_kv/lifecycle.py) · [CPU 管理器与 Worker](../../agent_kv/spec.py)

## 一次工具往返

1. 可信的 Agent 执行器持有一个与 Worker 对应的 `AgentKV` 实例。租户、会话名和分支确定稳定的会话标识。租约 ID 另含本次会话特有的随机值，使旧任务的迟到释放不会清掉重启后的租约。
2. 发模型请求前，执行器预估本轮会调用工具，用 `begin(expect_tool=True)` 携带 `cpu.retain`。CPU 层只写完整 prompt 页。vLLM 在请求结束时给本轮访问过且还在 CPU 池里的页授予租约。租约不负责复制 KV，也不会增加 GPU 页的引用计数。
3. 执行器确认模型实际返回的调用 ID，再执行工具。等待期间可以运行其他任务。同一分支不允许开启两个生成请求，多个工具的结果需要精确覆盖尚未完成的调用 ID，顺序不限。旧轮次的取消、重复完成或不完整的结果集合会被拒绝。
4. 返回后，Agent 将完整可信历史、工具调用与结果交给引擎。下一步仍会使用工具时复用租约 ID 续期。预期最后一轮则随请求携带 `cpu.release`。解除优先级不会删除缓存。vLLM 仍按 token 前缀和命名空间查找，优先命中本机 GPU，再从 CPU 恢复连续缺失的页，余下部分重算。
5. 如果模型提前给出最终答案、执行中断或工具被取消，执行器把释放指令附在同一 Worker 收到的后续请求上。成功完成请求后才从本地队列移除已携带的释放。队列默认容纳 256 份，每次最多捎带 16 份，超过上限时有丢弃计数。无后续流量、进程重启或丢包时依靠 vLLM 的租约过期清理。过期时间从引擎授予租约开始算，默认 30 秒。客户端的取消并不替代停止底层生成。

依据项目安装的 [vLLM 0.35.0 保留租约实现](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/cpu/retention.py)、[CPU 层 LRU](https://docs.vllm.ai/en/v0.35.0/api/vllm/v1/kv_offload/cpu/policies/lru/)和[原生 KV 卸载接口](https://docs.vllm.ai/en/v0.35.0/features/kv_offloading_usage/)。所有对照共用 vLLM 的哈希、分配、引用计数、完成通知和过期逻辑。

## 为什么需要限制新写入

在 Qwen3-8B、BF16、每页 64 token 的测试里，CPU 可存 211 页。A 需要 126 页，B 和 C 各 96 页。假定三者没有共享前缀。

| 时刻 | 普通 LRU | 只给 A 软租约 | A 租约加 60% 写入限制 |
|---|---|---|---|
| A 完成 | A 有 126 页 | A 有 126 页 | A 有 126 页 |
| 写入 B | A 最多剩 115 页 | 没有其他候选，A 仍得让出 11 页 | B 最多写入 85 页 |
| B 已写完，再写 C | A 剩 19 页 | B 可被淘汰，A 留 115 页 | C 可替换 B，A 留 126 页 |
| B 还在写，C 已经到达 | A 可能只剩 19 页 | B 的页还被传输占用，A 也可能只剩 19 页 | 跳过会挤占保留额度的新写入，A 留 126 页 |

[新增的准入检查](../../agent_kv/admission.py)放在 CPU 管理器的 `prepare_store` 之前。仅当 Worker 已启用该功能且池内存在本项目的有效保护租约时生效。

- 从空闲页和可淘汰页之和中扣掉本次请求已拥有的可淘汰页。传输中的页原本就不在可淘汰集合里。
- 再扣掉本次写入集合以外仍可淘汰的已租页数，最多扣 `floor(池的页数 × 比例)`。这是所有活动租约共享的上限，不为每个会话分别预留一份。
- 新页超出可写余额时按逻辑前缀位置优先接纳较早的页。保留本次已存在的键，未接纳的新页跳过本次 CPU 写入。模型仍正常计算 GPU 上的全部请求。释放或过期后恢复普通写入。

60% 是针对这组容量和输入选定的实验值。它恰好允许 211 页的 CPU 池保护 126 页，否则单条长请求就可能丢失尾部。租约很多时，哪些页先被淘汰仍依赖 vLLM 的 LRU 顺序。有限保留既不承诺对每个租约保底，也不保证吞吐上升。预计会回来的是 A、实际回来的是 B 时，B 有可能需要大量重算。

## 怎样接入现有服务

- **普通服务**沿用 `./di cluster`。通过 `./di agent-serve` 选择 `native`、`fused` 或 `int8` 时，[launch.py](../../agent_kv/launch.py) 才会挂载 CPU 层和版本固定的 [Dynamo 适配器](../../agent_kv/dynamo_worker.py)。只支持聚合式单副本 TP1，禁用 KVCR。已有跨机调度、PD 传输和路由评分保持原有行为。
- **传递意图**使用 [Dynamo 会话头](https://docs.nvidia.com/dynamo/v1.8.0/agents/identify-agent-sessions)、[前端可保留的采样和缓存字段](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/frontend/custom-chat-processors)。LiteLLM 处理稳定的 `x-litellm-session-id`，Dynamo 使用同值的 `X-Dynamo-Session-ID`。在 `vllm_xargs` 中传递执行器签名的私有指令，`nvext.cache_salt` 传递租户对应的缓存命名空间。Worker 只在本进程扩展 `_build_vllm_kv_hints`，向已有的 vLLM 提示追加 CPU 指令，不修改安装包。
- **信任边界**位于可信执行器和隔离的 Worker 之间。工具本身不持有签名密钥。测试程序为每次启动生成随机密钥，通过 SSH 的标准输入交给本次进程。适配器核对签名、时间、命名空间和重复请求。它不签名提示正文，不提供通用租户鉴权。保留普通无控制字段的请求路径，网关仍应负责认证和限制。一个进程的去重表最多 4,096 项，时间窗口约两分钟，重启时需要更换密钥。只有可信的代理可以设置回源请求头。
- **缓存隔离**用服务端确定的租户命名空间，分支之间在同一租户内可复用相同 token 前缀。会话 ID 只承载身份。修改 prompt 开头、切换模型、服务重启或上次 Worker 不可用时，准备好由完整对话重新计算。没有实现跨机共享、持久化快照或 GPU 页锁定。

### 给现有 Agent 增加两次请求

手动接入时，在**可信执行器和对应的单个 Worker** 中设置相同的 `DI_AGENT_BRIDGE_KEY`。每次启动用密码学随机源生成新的 32 字节，编码为 64 个十六进制字符。运行 `./di agent-serve --name b --gpu 0 --backend native`，将执行器的网关指向这一个目标。保留原有模型配置。若要直接复现实测的 8B 模型和受限页数，请使用[实验命令](reproduce.md)，其中的测试程序自动管理密钥。

下例展示可信调用侧需要增加的代码。假设已有 OpenAI 客户端 `client`、网关内的模型别名 `model`、完整对话 `history` 和工具定义 `tools`。`check_call` 由业务实现，负责解析模型消息并严格核对工具名、参数和调用 ID。`run_and_append` 执行已验证的只读工具，把助手调用和工具结果追加到历史中。带签名的请求只允许消费一次，关闭 SDK 自动重试，遇到超时先取消本轮。示例假设最后一轮直接回答。

```python
import os

from agent_kv import AgentKV
from agent_kv.bridge import openai_options

key = bytes.fromhex(os.environ["DI_AGENT_BRIDGE_KEY"])
manager = AgentKV(ttl_s=30, protect=True)  # 一个执行器对一个 Worker
session = manager.session(tenant, conversation_id, branch="main")

def generate(turn):
    return client.with_options(max_retries=0).chat.completions.create(
        model=model,
        messages=history,
        tools=tools,
        temperature=0,
        **openai_options(turn, key),
    ).choices[0].message

turn = session.begin(expect_tool=True)
try:
    call = check_call(generate(turn))
    session.finish(turn, calls=[call.id])
    run_and_append(history, call)
    turn = session.begin(results=[call.id])
    answer = generate(turn)
    session.finish(turn)
except BaseException:
    if session.state in ("running", "waiting"):
        session.cancel(turn)
    raise
```

`AgentKV(protect=False)` 使用普通软租约。开启有限保留后，若 CPU 池中有任意活动的保护租约，写入限制在整个池上生效，计算额度时会一起考虑同池的其他有效租约。各会话并不拥有独立的配额。只有执行器知道下一步将等待工具时才开启保护。若模型意外直接返回最终答案，调用 `session.finish(turn)`，下一次推理可以捎带释放。并行工具通过 `calls` 和 `results` 一次传完整的 ID 集合。

可运行的实现见[一次往返](../../benchmarks/agent_kv/http_trial.py)和[连续调用](../../benchmarks/agent_kv/chain.py)。实测使用标准库 HTTP 和 SSE，既处理结构化的函数参数，也解析 Qwen 直接返回的工具文本。标准 SDK 片段仅说明接口。使用 `--cpu-bytes` 和 `--reserve-fraction` 调整主存及上限。命令行的 `--plan` 只预览进程，不需要签名密钥。

### 输出字段校验失败时，怎样安全地重算一次

[连续工具实验](../../benchmarks/agent_kv/chain.py)的可选 `--cold-retry` 模式只对工具返回后的模型响应生效。初次调用时还没有历史 KV 可绕过。客户端根据最后一条已验证的工具输出，检查下一次工具名和 job ID 是否被允许。终轮校验原始工单号和回答格式，只认 PASS 与 FAIL 两种标签，不会通过查询预设答案判断是否重试。输出字段合法但结论错误时，这种检查无法发现。

模型已完整返回且尚未执行新工具，才允许执行器调用 `session.retry_cold(turn)`。该操作保留会话亲和和逻辑轮次，生成新的请求 ID、租约 ID 和本次会话专用的随机缓存命名空间。下一次发送使用原样的消息历史。它可以在同一张卡上直接重新计算全量前缀，无需清空其他会话的缓存。旧租约的释放指令随新请求传递，后续请求沿用新的命名空间。旧轮次不能再提交完成通知。

每个会话最多重试一次模型生成。工具仍未执行，先检查更正后的参数，再决定能否调用。第二次参数错误则终止，不会再次重试。已提交给工具的轮次不能回退。这里没有处理网络中断后外部工具究竟执行了几次的问题。进行中的模型请求若被本地提前取消，执行器也应停止该请求。若释放早于原请求的实际完成，原生租约可能延续到 TTL 过期。

## 让现有 CUDA 算子节省 CPU 空间

已有 PD 通信路径使用 [KVStage](../../infer/operators/staging.py) 和 [kv.cu](../../infer/operators/kv.cu)。它为 BF16 留有完整主机步长，INT8 只减小传输前缀。新增 [PackedWorker](../../agent_kv/worker.py) 使用同一份 CUDA 源码和 NVRTC 加载器，按实际编码长度重新分配 CPU 槽，物理 GPU 页号和 CPU 槽号各自独立。

| 路径 | 每页字节 | 20 亿字节能放的整页 | 持久化主机数据区字节 |
|---|---:|---:|---:|
| 原生与 Fused BF16 | 9,437,184 | 211 | 1,991,245,824 |
| 紧凑 INT8 | 4,792,320 | 417 | 1,998,397,440 |

每 256 个 BF16 数值转为 256 个有符号字节和一个 FP32 尺度。GPU 上的模型与活跃 KV 保留 BF16。Fused 直接访问映射的主机区。INT8 在设备上按最多 16 页一批编码或还原，再合并相邻 CPU 槽的异步 DMA。写回、加载、紧急加载使用独立流，等待当前计算流，CUDA 事件完成后才向引擎确认。已分配的临时区可以复用。测试中的写回和读取两个方向共用约 146.25 MiB GPU 临时空间，紧急读取流首次使用会再增加 73.125 MiB。CPU 槽预算不包含 Python 索引、运行时、进程其余内存和 GPU 临时区。

只支持同构 BF16 全注意力、单组、每槽一个完整 GPU 块、页对齐布局。每次提交校验所有层的物理地址、步长、长度、边界和目标唯一性。Worker 仅处理引擎给出的指针，不能从 HTTP 指定物理页。自研路径使用 vLLM 0.35.0 的实验性扩展接口，升级前需重跑校验。

[CUDA 往返结果](roundtrip.json) 内含 36 层、19 个乱序物理页和两次回写。每种格式各检查 89,653,248 个值。BF16 逐值一致，INT8 与独立 PyTorch 参考逐值一致，相对初始 BF16 最大绝对误差为 0.03125，RMSE 为 0.00713。第二次量化在这份随机输入上没有继续改变数值，未覆盖过的页和行尾保护值也未被改写。实际多轮生成还会依赖新算出的 KV，需要另行验证。
