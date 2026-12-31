# 部署与验证

[项目首页](../README.md) · [调度对照](pressure/README.md) · [通信后端](communication.md) · [Agent KV](cluster-kv/README.md)

> 本页部署的是独立 LiteLLM 入口 `./di gateway`。需要多租户、维护排空、共享容量或多网关时，请从[平台网关部署](platform/quickstart.md)开始。两个入口默认都占用本机 14000 端口，如需串联请按[双层配置](platform/litellm.md)分配不同的地址。

只想复核随仓库提供的结果，可以直接运行[首页的离线命令](../README.md)。本页从一次真实推理开始，先用一张 GPU 验证链路，再按需增加副本或后端。所有命令都在各自机器的项目根目录执行。

## 准备环境

| 角色 | 已验证的环境 | 需要准备 |
| --- | --- | --- |
| 推理后端 | Linux x86_64、CUDA 13、Python 3.12 | 可用的 NVIDIA GPU 和 Qwen3-0.6B 模型目录。[引擎依赖](../requirements/engine.txt) |
| 网关与客户端 | Apple Silicon Mac、Python 3.12 | 能通过 SSH 访问后端。[网关依赖](../requirements/gateway.txt) |
| 第二组后端或 PD | 按需启用 | 两个独立后端只需能被网关访问。跨机 PD 的两台主机需能直接通信 |

把同一份项目放在网关和每台 GPU 主机上。下文使用 SSH 别名 `gpu-a`、`gpu-b` 和 `gpu-pd`，在自己的 SSH 配置里定义或替换它们。网关通过非交互式 SSH 建立回环转发，首次使用前先确认能正常登录。无需共享文件系统。

### Linux 推理后端

安装脚本优先使用 uv，找不到时使用 venv 和 pip。Linux 引擎与 Mac 网关分开安装。下列路径需替换为本机的模型目录，其中应包含 `config.json` 和权重文件。

```bash
./scripts/install.sh engine
export DI_MODEL_PATH=/absolute/path/to/Qwen3-0.6B
./di doctor
./di cluster --name a --gpus 0 --plan
```

`--plan` 只打印启动方案。使用 `DI_MODEL_PATH` 时，引擎从本地加载模型。新终端要重新设置该变量，也可以把路径写入本机 `configs/local.toml` 的 `[model]` 节。选择空闲 GPU 后再实际启动。

### Mac 网关

```bash
./scripts/install.sh gateway
cp -n configs/local.example.toml configs/local.toml
./di doctor
```

[默认配置](../configs/lab.toml)提供模型别名、端口和路由参数，[本地配置示例](../configs/local.example.toml)说明如何覆盖它们。先将 `clusters.a.ssh_host` 设为第一台机器的 SSH 别名。网关并不需要模型权重，只有 Token-Aware 需要与后端匹配的分词器。

## 跑通流式对话

### 1. 在 GPU 主机 A 启动一个副本

```bash
./di cluster --name a --gpus 0
```

等到输出 `READY` 再进入下一步。要单独验证后端，追加 `--check` 可发起普通与流式请求，检查完成后自动停止。如要连接网关，保留不带 `--check` 的前台服务。Linux 本机用 `./di smoke --target a` 可绕过网关检查 A。

### 2. 在网关启动 LiteLLM

```bash
./di gateway --targets a --tunnels
```

该命令为 A 建立 SSH 转发并启动单进程网关。默认监听 `127.0.0.1:14000`，首次启动在 `.run/gateway.key` 创建权限为 `0600` 的本地密钥。可用 `--check` 做一次性自检。各终端用 Ctrl+C 分别停止本次启动的进程。

### 3. 在网关另开一个终端发起请求

```bash
./di smoke
./di bench --sessions 10 --turns 3 --concurrency 3
```

也可以直接调用 OpenAI 兼容接口。同一个会话使用稳定的 `x-litellm-session-id`。每轮仍要提交完整对话历史。

```bash
curl -sSN http://127.0.0.1:14000/v1/chat/completions \
  -H "Authorization: Bearer $(cat .run/gateway.key)" \
  -H 'Content-Type: application/json' \
  -H 'x-litellm-session-id: demo-01' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"用一句话解释 KV cache。 /no_think"}],"max_tokens":80,"stream":true}'
```

`bench` 并发执行多个会话，每个会话串行多轮。首字延迟从客户端发出请求算到第一个非空文本或推理片段。P50 和 P95 使用成功请求的最近秩统计，包含网络开销。部署计数来自 `x-litellm-model-id`，缺少这个响应头时不推断路由结果。

## 增加第二组后端

在 B 上安装相同的引擎和模型并配置模型路径。在网关的 `configs/local.toml` 中填写 `clusters.b.ssh_host`。

```bash
# GPU 主机 B
./di doctor
./di cluster --name b --gpus 0
```

A 和 B 都就绪后，在网关停止之前的单目标进程，再执行下列命令。可先单独验证指标转发。

```bash
# 网关
./di metrics --targets a,b --tunnels
./di gateway --targets a,b --tunnels
```

两台主机应使用相同的权重、聊天模板和上下文能力。网关通过 `/v1/models` 校验模型名。默认按 A、B 的 2∶1 权重分流，建议根据可用副本数调整 `weight`。会话亲和保存在单个网关进程内，默认 3,600 秒。相同的后端组仍可能选中不同副本。

只有一台多卡主机时，A 和 B 可以使用互不重叠的 GPU。例如在两个终端分别运行 `./di cluster --name a --gpus 0,1 --kvcr` 和 `./di cluster --name b --gpus 2`，并让两个 SSH 别名指向同一台主机。

## 选择调度策略

以下命令共用本地端口，切换策略前先停止旧网关。推理端和 `/metrics` 分别通过 SSH 转发。本地默认使用 18201、18202 采集 A、B 的指标。

```bash
# Load-Aware
./di gateway --targets a,b --tunnels --strategy load-aware --trace
```

`--trace` 启用逐请求决策日志。最近的负载快照保存在 `.run/proxy-*/load.json`，Load-Aware 的决策保存在同目录的 `decisions.jsonl`。已建立指标隧道时，可用 `./di metrics --targets a,b` 复用转发。

```bash
# Token-Aware
export DI_TOKENIZER_FILE=/absolute/path/to/Qwen3-0.6B/tokenizer.json
./di gateway --targets a,b --tunnels --strategy token-aware --trace
```

分词器也可放到 `.cache/tokenizers/qwen3-0.6b/tokenizer.json`。Token-Aware 对 Qwen3 纯文本对话估算工作量，图片、工具调用等无法计数的请求沿用 Load-Aware 评分。流式客户端可传 `stream_options.include_usage=true` 返回准确用量。缺少最终用量的请求不更新预测器。`token-decisions.jsonl` 记录长度估计、剩余工作、并发槽位和选路原因。

### 长短请求混排

双机 24 并发、75% 短请求和 25% 长请求的实测中，LiteLLM 原生、Load-Aware、Token-Aware 的首响应 P95 依次为 440、477、487 ms。按副本数分配输出 token 时，A 的逐轮平均绝对偏差依次为 7.22、2.32、0.86 个百分点。Token-Aware 在三档并发下都提高了分配均衡度，整体首响应和吞吐仍落后于 Load-Aware。详见[结果和适用范围](token-aware.md)。完成下方压测后，将本次输出目录传给[决策复盘工具](token-aware.md)。

启动 A、B 后端后，先关闭 Mac 上的旧网关和转发。`compare-mixed` 同时启动三个独立的 LiteLLM 单进程网关，默认端口为 14000、14001 和 14002。它们共用模型实例和指标采集器，按顺序接收同样组成的流量。六轮覆盖所有运行顺序。

```bash
# 每组 120 个独立请求，短请求 75%，长请求 25%
./di compare-mixed --tunnels --requests 120 --concurrency 8,24,36 \
  --repeats 6 --long-percent 25 --seed 20261226

# 两类请求都允许最多生成 128 个 token，短回答自然结束
./di compare-mixed --tunnels --requests 120 --concurrency 24 \
  --repeats 6 --long-percent 25 --seed 20261226 --common-cap
```

同一台四卡机上分设 A、B 时给上述命令加 `--co-located`。临时改用其他主机时可设置 `DI_SSH_HOST_B`，它只覆盖 B 的 SSH 目标并沿用 B 的 SSH 配置文件。实验结果保存在 `.run/comparison-*/mixed.json`。`--requests` 是每个策略、每个并发档位、每轮的请求数。不同策略使用独立的首块前缀，测试会核验流式用量、路由回执、指标采样和回退次数。过短的计时窗口可能无法获得每台机器的采样。

### 单侧加压

先关闭 Mac 网关，保留两台 GPU 后端。`compare` 自行运行两个网关，使用同一组后端，轮换测试先后顺序。默认仅测无额外流量的场景。指定 `busy-a` 或 `busy-b` 后会在目标机器上产生真实后台推理负载，请在可独占测试资源时使用。

```bash
./di compare --tunnels --scenarios balanced,busy-b,busy-a \
  --sessions 50 --turns 3 --concurrency 4 --repeats 4 --pressure-per-rank 12
```

查看 `.run/comparison-*/report.json` 的逐轮统计和原始请求延迟、`samples.jsonl` 的采样历史以及 `decisions.jsonl` 的选路记录。`--follow-sessions` 令同一测试组的会话跨场景复用，用于观察负载变化时的切换行为。每组的请求前缀彼此独立。

## 本机多副本与 KVCR

在 GPU 主机停止原 A 进程，确认所选的两张 GPU 都空闲。`./di cluster --name a --gpus 0,1` 可启动两个独立副本。要验证 KVCR，改为以下命令。

```bash
./di cluster --name a --gpus 0,1 --kvcr
```

如果希望一次完成推理和跨卡传输验证并自动退出，可直接执行 `./di cluster --name a --gpus 0,1 --kvcr --check`。

对于已运行的服务，在 GPU 主机的另一个终端进入同一项目目录运行 `./di kv-test --name a`。脚本使用新前缀，依次定向请求 DP0 和 DP1，核对实际执行的 rank、两次输出，以及工作进程 `/metrics` 的传输计数增量。测试期间请暂停其他流量，避免全局计数混入外部请求。启动服务只说明初始化成功，传输验证结果单列在[实测记录](verification.md)。

## 通信和 Agent 实验

以下命令均可在没有 GPU 的环境中预览。去掉 `--plan` 会启用真实服务，需要相应数量的空闲卡、模型与依赖。每种部署单独运行。

```bash
# 四卡张量并行
./di cluster --name a --gpus 0,1,2,3 --tp 4 --allreduce push-auto --decode-graph --plan

# 同机预填充与解码分离
./di pd --gpus 0,1 --tcp --plan

# 单副本 CPU 前缀缓存
./di agent-serve --name b --gpu 0 --backend native --plan

# Qwen3-8B 双副本租约与恢复
./di agent-cluster --qwen8b --gpus 0,1 --gpu-blocks 136 --plan
```

- [TP 与 PD 部署](communication.md)说明可选后端、拓扑要求和真实 KV 传输验证。[算子实测](ops/README.md)列出不同负载的适用范围。
- [单副本工具调用](agent-kv/reproduce.md)、[固定副本切换](cluster-kv/reproduce.md)和 [Dynamo 自主路由](cluster-kv/natural/reproduce.md)使用独立的 8B 配置。Agent 实验通过 SSH 启动远端服务时，默认在登录主目录下查找 `distributed-infer`，可用 `--remote-dir` 指定其他相对目录或绝对路径。

## 使用限制与测试

- 示例模型为 Qwen3-0.6B，默认上限为 2,048 个上下文 token 和 8 条并发序列，每卡显存预算比例为 0.18。大模型需重新设置预算和上下文，参考 [Qwen3-8B 配置](pressure/reproduce.md)。
- 后端在启动前检查 `nvidia-smi`。已用显存超过 1,024 MiB 或利用率超过 10% 时退出。启动阶段会再次检查显存。共享机器仍需提前协调资源。
- 推理与指标端口使用回环地址。示例中的 Dynamo 接口没有应用层鉴权，仅用于可信实验环境。私钥、本地配置、模型、日志和 Nsight 原始文件应保留在发布目录之外或忽略目录内。
- `./di doctor` 显示当前角色的环境。没有安装的包显示 `null`。当前配置使用 `TRITON_ATTN`，[基础验证](verification.md)记录了驱动兼容性和 KVCR 检查结果。

运行 CPU 测试时，使用已安装对应依赖的 Python。网关集成测试会临时监听回环端口，启动 LiteLLM 和模拟后端，不需要 GPU。

```bash
# 后端环境
.venv-engine/bin/python -B -m unittest discover -v

# 网关环境，包含本地集成测试
DI_LIVE=1 .venv-gateway/bin/python -B -m unittest discover -v
```

完整日志未随仓库分发。依赖原始记录的历史回放测试会明确标为跳过。公开指标在[结果复核](results.md)中单独验证。
