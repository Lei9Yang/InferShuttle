# 基础链路与本机 KVCR 验证记录

本页保留初始骨架的验收数据。两台主机使用相同压测条件、交替运行两种路由策略的结果见[负载感知调度对比](load-aware.md)。

测试日期为 2026-12-26。使用本地已有的 Qwen3-0.6B 权重，未调用外部模型 API。这里只记录短请求的功能性回归，吞吐受 SSH、Mac、模型大小、缓存命中以及工作负载影响。

## 运行环境

| 角色 | 版本与配置 |
| --- | --- |
| Mac | Apple Silicon，Python 3.12.16，LiteLLM Proxy 1.115.1，单进程 |
| Linux | Python 3.12.3，RTX PRO 5000 72GB Blackwell，驱动 580.126.20 |
| 后端 | Dynamo 1.8.0，vLLM 0.35.0，PyTorch 2.14.0，KVCR 0.2.1，NIXL 1.5.2 |
| 模型 | BF16，上下文 2048，TP=1，每卡 1 个副本，KV 块大小 64 |
| 路由 | 会话亲和过期时间 3600 秒，A、B 配置权重 2:1 |

在这批驱动和 wheel 组合上，自动选择的 FlashAttention 路径触发 `cudaErrorUnsupportedPtxVersion`。显式选择 `TRITON_ATTN` 后完成推理。共享文件系统上的 Python 导入较慢，单副本和双副本冷启动分别约 3 和 5 分钟，不计入请求延迟。

## API 与路由

Mac 经过 LiteLLM、SSH 本地转发、Dynamo、vLLM 请求真实模型。两个端口的 `/v1/models` 均返回目标模型。普通对话能生成文本，流式对话接收到非空内容及 `[DONE]`。网关仅向客户端暴露 `qwen3-0.6b` 这个别名。

```bash
./di smoke
./di bench --sessions 100 --turns 3 --concurrency 4
```

每个会话使用独立的随机标识，3 次流式请求串行执行。每个请求都有同一会话内共享的提示前缀，并使用相同的 `x-litellm-session-id`。会话间最大并发为 4。先用 `smoke` 发两次预热请求，随后统计 300 次请求。两轮命令输出保存在 [benchmarks.json](benchmarks.json)。

| 测试 | 成功 / 总数 | A / B 请求 | 切换后端的会话 / 可观测会话 | TTFT P50 / P95 | 完整响应 P50 / P95 | 成功请求/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 同机双后端 | 300 / 300 | 204 / 96 | 0 / 100 | 115.3 / 213.8 ms | 165.1 / 277.6 ms | 21.49 |
| 跨主机双后端 | 300 / 300 | 207 / 93 | 0 / 100 | 134.7 / 243.6 ms | 188.0 / 295.2 ms | 19.22 |

- 同机测试将四卡机 GPU 0、1 编入 A，GPU 2 编入独立的 B。两个 Dynamo 前端分别监听 18101 和 18102。Mac 通过两条 SSH 隧道接入。
- 跨主机测试保留四卡机上的 A，把 B 放在另一台单卡机的 GPU 0。两个后端各用独立的文件服务发现和本地通信，Mac 分别建立 SSH 隧道。A 启用 KVCR，B 使用默认的单卡前缀缓存。两轮均为一次性短测试，延迟差异无法单独归因于网络。
- 测试统计使用响应头 `x-litellm-model-id`，并通过两个带不同返回值的模拟上游验证了该响应头与实际部署相符。权重按新会话随机生效，短窗口的请求比例会波动。会话亲和指向 Dynamo 部署，单次请求最终执行的 DP rank 由 Dynamo 决定。
- P50、P95 为客户端测量。TTFT 包含网络、代理及排队，结束时刻为首次非空文本或推理内容。测试不包含故障注入、长上下文、并发饱和或跨主机 KV 迁移。

## KVCR 本机跨卡验证

在独立于压测的测试窗口执行 `./di kv-test --name a`。参照 [NVIDIA 的 KVCR 验证方法](https://docs.nvidia.com/dynamo/kv-offload/verify-and-monitor-kvcr-with-v-llm)，对同一 worker 分别指定 DP0 和 DP1。每轮生成新前缀，源请求结束后等待 15 秒，随后发送相同输入。检查请求实际执行位置，并按 worker、engine 和 operation 比较两次指标快照。

| 检查项 | 观察结果 |
| --- | --- |
| 源请求 / 目标请求的 `cached_tokens` | 0 / 512 |
| DP0 的 `source_write` 增量 | 8 块 |
| DP1 的 `remote_deliver` 增量 | 8 块 |
| `partial` 或 `failed` 计数增量 | 0 |
| 两次贪心解码输出 | 一致 |

目标请求复用了 8 × 64 = 512 个 token，和远端传输的块数量一致。单个请求的缓存命中率不足以证明跨卡传输。该用例没有测量 KVCR 对响应时间的收益。

## 测试边界

Mac 执行 14 项测试均通过。Linux 执行 13 项通过，网关专用集成测试在 Linux 跳过。`tests/test_core.py` 覆盖配置、端口冲突、忙卡保护、启动参数、凭据权限、SSE 完整性、指标解析和压测统计。`tests/test_gateway_live.py` 使用真实 LiteLLM 及两个本地模拟后端，验证缺少密钥时拒绝请求、会话亲和与响应头。以上两节的推理和 KVCR 数字均来自实际 GPU。

