# distributed-infer

**分布式大模型推理服务，兼容 OpenAI Chat Completions API。**

[快速开始](#快速开始) · [部署指南](docs/deployment.md) · [请求路由](#请求路由) · [性能与复现](#性能与复现) · [MIT](LICENSE)

distributed-infer 将多台 GPU 主机上的模型副本接入同一个网关。你可以从单卡起步，按需增加主机和副本，应用始终使用同一个服务地址和模型名。

每台主机独立部署。只要网关能通过 SSH 分别访问各台主机，就能在它们之间分流请求。后端之间无需直连，也不需要 Kubernetes 或共享文件系统。

![双机三卡部署。应用连接 LiteLLM 网关。网关分别连接两台主机，A 上的 Dynamo 管理两个 vLLM 副本，B 上管理一个。](docs/assets/serving.svg)

图中 A 运行两个副本，B 运行一个。当 A 上的长文档请求排起队时，**LiteLLM 网关**可以把新对话发往空闲的 B。选定主机后，**NVIDIA Dynamo** 根据组内负载和缓存匹配情况选择副本，**vLLM** 执行推理并流式返回结果。

## 选择部署方式

- **增加并发**　用[数据并行](docs/deployment.md#本机多副本与-kvcr)在每张卡上部署一个副本。启用 `--kvcr` 后，同机副本可以复用彼此的 KV 前缀。
- **单卡放不下模型**　用[张量并行](docs/communication.md#四卡-tp)将模型切分到多张 GPU。四卡 PCIe 部署可选 [CUDA Push AllReduce](docs/ops/push.md)，减少解码时的小消息通信开销。
- **长输入与解码争用算力**　用[预填充与解码分离](docs/communication.md#先验证-pd)让两组 GPU 分工，通过 NIXL / UCX 整批或分块传输 KV。这种模式跨机部署时，两端需要[直接互通](docs/communication.md#两台单卡机)。
- **工具调用后恢复长对话**　[Agent KV](docs/cluster-kv/design.md) 在等待工具期间通过租约保护 CPU 上的 KV 前缀。换到同机另一副本时可按租约补取，未命中时按完整历史重算。

## 快速开始

下面用 **Qwen3-0.6B** 启动图中的双机三卡服务。已验证的环境为 Python 3.12、Linux x86_64 + CUDA 13 推理后端和 Apple Silicon Mac 网关。

在网关和 GPU 主机上分别克隆仓库。后续命令均在仓库根目录运行。

```bash
git clone https://github.com/Lei9Yang/distributed-infer.git
cd distributed-infer
```

### 1. 启动模型副本

在每台 GPU 主机上安装引擎，指定本机模型目录。各主机应使用相同的权重、聊天模板和上下文配置。用 `doctor` 检查环境并确认所选 GPU 空闲。

```bash
./scripts/install.sh engine
export DI_MODEL_PATH=/path/to/Qwen3-0.6B
./di doctor
```

在各自的终端启动对应的后端，输出 `READY` 后保持运行。

```bash
# 主机 A · 两个副本
./di cluster --name a --gpus 0,1
```

```bash
# 主机 B · 一个副本
./di cluster --name b --gpus 0
```

> **单卡启动**　只在 A 上运行 `./di cluster --name a --gpus 0`，跳过 B，后续使用 `--targets a`。给 `cluster` 加上 `--plan` 可在没有 GPU 的环境中预览部署。

### 2. 启动网关

将 `gpu-a` 和 `gpu-b` 换成网关能非交互登录的 SSH 别名。网关会建立推理和指标转发，无需复制模型权重。

```bash
./scripts/install.sh gateway
export DI_SSH_HOST_A=gpu-a
export DI_SSH_HOST_B=gpu-b
./di gateway --targets a,b --tunnels \
  --strategy load-aware --trace
```

看到 `READY` 后，在网关上另开终端。运行 `./di smoke` 可以一次检查模型发现、普通对话和流式响应。

### 3. 接入应用

将客户端的 `base_url` 指向 `http://127.0.0.1:14000/v1`，模型名设为 `qwen3-0.6b`。网关首次启动时生成本地密钥。在网关主机的项目根目录发起流式请求。

```bash
curl -sSN http://127.0.0.1:14000/v1/chat/completions \
  -H "Authorization: Bearer $(cat .run/gateway.key)" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-0.6b",
    "messages": [{
      "role": "user",
      "content": "用一句话解释张量并行。 /no_think"
    }],
    "max_tokens": 80,
    "stream": true
  }'
```

<details>
<summary><strong>使用 OpenAI Python SDK</strong></summary>

在网关主机的项目根目录运行。已安装网关依赖的环境包含 `openai` 包。

```python
from pathlib import Path

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:14000/v1",
    api_key=Path(".run/gateway.key").read_text().strip(),
)
stream = client.chat.completions.create(
    model="qwen3-0.6b",
    messages=[{"role": "user", "content": "解释一下 KV 缓存。 /no_think"}],
    max_tokens=80,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

多轮对话可以传入 `extra_headers={"x-litellm-session-id": session_id}`，让网关优先沿用同一后端组。客户端仍需在每轮提交完整历史。

</details>

### 4. 验证分流

```bash
./di metrics --targets a,b
./di bench --sessions 12 --turns 2 --concurrency 4
```

- `metrics` 复用网关的指标转发。按图部署时，应能看到 `cluster-a` 的两个副本和 `cluster-b` 的一个副本。
- `bench` 发送 12 组双轮对话。检查失败数 `failed` 和首字延迟 `ttft_ms`。如果响应带有 `x-litellm-model-id`，`requests_by_deployment` 会列出每组完成的请求数。

## 请求路由

通过 `./di gateway --strategy` 选择策略。上面的部署使用 `load-aware`，省略此参数时默认使用 `baseline`。

| 策略 | 选路方式 |
| --- | --- |
| `baseline` | LiteLLM 按权重分配请求，默认 A、B 的权重为 2∶1。 |
| [`load-aware`](docs/load-aware.md) | 综合运行中、排队和在途的请求数以及 KV 占用，比较各组的平均副本负载。 |
| [`token-aware`](docs/token-aware.md) | 混合长短请求时，按输入长度、输出预算和历史用量估算剩余工作，随生成进度扣减。 |

Token-Aware 使用与后端匹配的分词器估算 Qwen3 文本请求。遇到工具调用等无法估算的输入时，沿用 Load-Aware 评分。切换时保持后端运行，在原网关终端按 `Ctrl+C` 后执行以下命令。

```bash
export DI_TOKENIZER_FILE=/path/to/Qwen3-0.6B/tokenizer.json
./di gateway --targets a,b --tunnels \
  --strategy token-aware --trace
```

<details>
<summary><strong>配置、选路日志与运行边界</strong></summary>

- **配置**　参考 [local.example.toml](configs/local.example.toml) 创建 `configs/local.toml`，按主机覆盖[默认配置](configs/lab.toml)。更换模型时需同步调整模型名、上下文上限和显存预算，可参考 [Qwen3-8B 配置](docs/pressure/reproduce.md#固定环境)。
- **访问范围**　网关与推理接口默认只监听回环地址。后端 Dynamo 接口未启用应用层鉴权，请通过网关访问。
- **排查选路**　`--trace` 在 `.run/proxy-*/` 下记录选路原因和候选分数。查看 `load.json` 获取最近的负载快照，Load-Aware 和 Token-Aware 的决策分别保存在 `decisions.jsonl` 和 `token-decisions.jsonl`。
- **断连**　指标全部过期时，网关交由 LiteLLM 从健康候选中选择。托管的 SSH 进程退出会停止网关，需要重启网关来恢复转发。
- **缓存**　各后端组之间不共享 KV。跨副本租约在同一台主机的 Dynamo 部署内生效，需单独启动 [Agent KV 服务](docs/cluster-kv/reproduce.md)。
- **停止服务**　先停止网关，再在各后端终端按 `Ctrl+C`。本地配置、密钥和运行日志已由 Git 忽略。

</details>

## 开发与测试

[命令行入口](infer/__main__.py) · [网关与调度](infer/scheduler) · [CUDA 算子与连接器](infer/operators) · [Agent KV](agent_kv/cluster)

安装网关依赖后，可在本机启动真实 LiteLLM 和两个模拟后端，测试会话亲和、流式请求和指标过期回退，无需 GPU。

```bash
DI_LIVE=1 .venv-gateway/bin/python -B \
  -m unittest tests.test_gateway_live
```

## 性能与复现

[调度](docs/pressure/README.md) · [多卡通信](docs/ops/README.md) · [Agent KV](docs/cluster-kv/natural/README.md) · [复现指南](docs/results.md)

<details>
<summary>查看四组实测结果和离线复算命令</summary>

以下为 RTX PRO 5000 72 GB 上的独立对照。TTFT 指发出请求到收到首个 token 的时间。调度与通信取同轮配对变化的中位数，Agent KV 取 12 对合成任务的均值。

| 场景 | 结果 |
| --- | --- |
| [Qwen3-8B 双机三卡](docs/pressure/README.md)，KV 配额受限，长短请求混排，对比 LiteLLM 2∶1 加权路由 | Token-Aware 的 TTFT P95 降低 8.49%，请求吞吐提高 3.66%。 |
| [单机四卡 PCIe](docs/ops/push.md)，BF16、2–16 KiB，对比逐尺寸调优的 FlashInfer | 规约耗时降低 6.96%–11.47%。[Qwen3-0.6B 单并发解码](docs/ops/tp-service.md)的输出吞吐提高 1.85%。 |
| [Qwen3-0.6B 双机 PD](docs/ops/kv.md)，对比调整 UCX 线程池阈值前后的整批 KV 读取 | 1K 输入的 TTFT P95 降低 14.58%–29.69%，4K 高负载的达标吞吐下降 15.77%。 |
| [Qwen3-8B 单机双卡](docs/cluster-kv/natural/README.md)，直连 Dynamo，56 条长请求挤占缓存，对比原生 KVCR | 工具返回后的平均 TTFT 从 865.1 ms 降至 124.5 ms，完整任务平均耗时缩短 2.7%。 |

用 Python 3.12 复算公开汇总表，无需 GPU 或模型。

```bash
python3.12 -B -m benchmarks.results
```

[规约耗时图](docs/assets/allreduce.svg) · [六卡联合压测](docs/p1/README.md)

</details>

## 许可证

项目自有代码和文档采用 [MIT 许可证](LICENSE)，允许使用、修改和商用。分发时请保留版权与许可声明。第三方依赖、模型和数据集适用各自的许可条款。
