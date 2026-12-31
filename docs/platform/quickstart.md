# 从一个模型服务接到两台主机

[平台手册](README.md) · [接口与权限](api.md) · [上线检查](compatibility.md) · [Kubernetes](delivery.md)

下面让客户端始终请求 `qwen3-0.6b`。一个**推理池**是网关可单独探测、限流和停用的一组模型服务。它可以小到一个 vLLM 进程，也可以是一个带多张卡的 Dynamo 前端。每个池独立加载权重。

## 先备好网关

从 [InferShuttle 仓库](https://github.com/Lei9Yang/InferShuttle)获取源码。网关和由本项目启动的 GPU 服务应使用相同的代码版本。使用源码包时直接进入解压后的目录。

```bash
git clone https://github.com/Lei9Yang/InferShuttle.git
cd InferShuttle
git rev-parse --short HEAD
```

在仓库根目录使用 Python 3.12 和 Bash。网关只运行 CPU 代码。安装脚本优先使用 uv，也支持 venv 和 pip。

```bash
./scripts/install.sh platform
./di drill
```

[演练](drill.md)会在回环地址上创建临时网关和两个模拟后端，过程中会主动制造拒绝和断流。检查最终断言是否通过。它和后面的真实服务使用同一个 `./di serve` 入口，端口、凭据和进程相互独立。

## 选择后端

### 已有本机兼容服务

先检查该服务的 `/v1/models`，记下实际模型名。复制[单池配置](../../configs/serve.single.toml)，将 `base_url` 改为该服务的 API 根地址，如 `http://127.0.0.1:8000/v1`。将 `upstream_model`、上下文和输出上限改成真实值。若上游需要鉴权，请在池中设置 `api_key_env`，把**专用上游密钥**放到对应环境变量。

```bash
cp -n configs/serve.single.toml configs/serve.local.toml
cfg=configs/serve.local.toml
```

上游模型不是 Qwen 时，请一并修改 `[[models]].id`、租户的 `models`、池的 `model` 和下文的调用示例。配置里的 `slots` 是准入上限，按后端实际可承载的并发数设置。不能用一次 `/models` 探测估算吞吐。

### 用项目启动 Dynamo 与 vLLM

在每台 GPU 主机上准备同一份代码、模型权重、聊天模板和分词器。[引擎配置](../../configs/lab.toml)默认对应 Qwen3-0.6B，示例在 Linux x86_64、CUDA 13 上验证。请替换模型目录、选择空闲 GPU，启动后等到终端出现 `READY`。

```bash
./scripts/install.sh engine
export DI_MODEL_PATH=/absolute/path/to/Qwen3-0.6B
./di doctor
./di cluster --name a --gpus 0 --plan
./di cluster --name a --gpus 0
```

网关和引擎在同一台主机时，另开终端，设置 `cfg=configs/serve.single.toml` 即可。默认 A 的直接端口为 18101。若仅通过 SSH 接入 A，在网关运行 `DI_SSH_HOST_A=gpu-a ./di tunnels --targets a`，把单池本地副本的端口改为 18001。

**双机部署**时，用下列命令替代最后一条单卡命令。在两台主机上分别安装环境并设置 `DI_MODEL_PATH`。冷启动受存储、编译缓存和并行度影响，首次启动可用 `--timeout` 扩展等候时间。

```bash
# A 主机，两个副本
./di cluster --name a --gpus 0,1 --timeout 900
```

```bash
# B 主机，一个副本
./di cluster --name b --gpus 0 --timeout 900
```

在网关机上单独开一个终端运行[托管 SSH 转发](tunnels.md)。将下面的别名替换为可非交互登录、已核对主机密钥的 SSH 目标。只需要网关能分别访问 A、B。

```bash
export DI_SSH_HOST_A=gpu-a DI_SSH_HOST_B=gpu-b
./di tunnels --targets a,b
```

在网关的工作终端设置 `cfg=configs/serve.toml`。[双池配置](../../configs/serve.toml)已指向本机 18001、18002 和指标端口 18201、18202。若有内网直达地址，可以跳过 SSH，将这四个地址改为网关可达的服务地址。请将自定义文件命名为 `configs/*.local.toml`，Git 会忽略这些文件。

## 运行网关并验证

下面在**同一终端**操作，`cfg` 取上一步选定的文件。演示生成两枚临时密钥。正式部署请从密钥管理服务注入，应用进程只需要业务密钥。

```bash
export INFER_API_KEY="$(openssl rand -hex 32)"
export INFER_ADMIN_KEY="$(openssl rand -hex 32)"
./di serve --config "$cfg" --check
./di verify-pool --config "$cfg" --pool a --timeout 30
# 双池时也运行下面这条
# ./di verify-pool --config "$cfg" --pool b --timeout 30
```

`--check` 在本地校验配置和分词器。`verify-pool` 会发一条真实短请求，确认模型可见且能返回文本。需要工具调用时，请另读[能力声明与探测](compatibility.md)。

```bash
./di serve --config "$cfg" &
gateway_pid=$!
curl -fsS --retry 12 --retry-delay 1 --retry-connrefused http://127.0.0.1:14000/readyz
./di admin status
./di smoke --model qwen3-0.6b
```

检查 `ready_by_model`、每个池的 `state` 和 `metrics_fresh`。普通响应和 SSE 都应通过[客户端自检](smoke.md)。未提供指标的上游仍可使用健康检查和权重分流。若期望按 token 调度，将 `strategy = "token-aware"`，并设置匹配的本地 `tokenizer_file`，再检查 `effective_strategy`。文件路径相对于配置文件所在目录解析。

## 用同一个客户端完成扩池和维护

```bash
curl -sSN http://127.0.0.1:14000/v1/chat/completions \
  -H "Authorization: Bearer $INFER_API_KEY" -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen3-0.6b",
    "messages":[{"role":"user","content":"用一句话解释张量并行。 /no_think"}],
    "max_tokens":80, "stream":true
  }'
```

如果从单池开始，等 B 通过独立预检后，把它的 `[[pools]]` 段加入网关正在使用的本地配置。执行 `./di admin reload`，在 `./di admin status` 确认两个池都已健康。频繁变更可以改用[文件目录注册](catalog.md)。只有同一权重版本、分词器和模板的后端才建议共用一个别名。

以下只在两个池都健康的**单进程测试网关**运行。排空会停止向 A 发新请求，已有流可以继续生成。`--wait` 超时后 A 保持排空，需先核实在途状态。

```bash
./di admin drain --pool a --wait 30
./di smoke --model qwen3-0.6b
./di admin status
./di admin resume --pool a
```

多网关要使用[全局排空](fleet.md)，并分别确认所有入口。需要判断维护时用户是否仍能按时收到答案，继续做[逐池撤离验收](resilience.md)。只想看突然断线的损失，可在另一台开发机运行[连续流量故障演练](transition.md)。

## 停止本次示例

```bash
if ./di admin drain --wait 120 && kill -TERM "$gateway_pid"; then
  rc=0
  wait "$gateway_pid" || rc=$?
  case "$rc" in
    0|143) unset INFER_API_KEY INFER_ADMIN_KEY gateway_pid ;;
    *) echo "网关退出码为 $rc，请保留当前密钥并检查进程日志" >&2 ;;
  esac
else
  ./di admin status
fi
```

若排空超时，请保留当前终端和密钥，先读 `./di admin status`。确认网关已停止后，分别在 SSH 转发和引擎终端按 Ctrl+C。已有的第三方模型服务仍由原来的管理方式控制。
