# 把已运行的 LiteLLM 接到平台网关

[返回首页](../../README.md) · [转发与恢复](tunnels.md) · [负载调度](../load-aware.md) · [接入代码](../../infer/platform/chat.py) · [双层集成测试](../../tests/test_platform_litellm.py)

如果已经有 `./di gateway` 管理多台 Dynamo 主机，可以把它作为一个推理池接入 `./di serve`。保留现有的 LiteLLM 路由策略，外层统一提供租户鉴权、配额、并发限制、排队与请求追踪。两层都是独立的前台进程。

```text
客户端请求 model=chat
        │  租户密钥
        ▼
./di serve      127.0.0.1:14100   对外模型 chat，池 legacy
        │  LiteLLM 密钥，模型名改为 qwen3-0.6b
        ▼
./di gateway    127.0.0.1:14000   LiteLLM + load-aware
        ├── 本机转发端口 A  ── Dynamo ── vLLM
        └── 本机转发端口 B  ── Dynamo ── vLLM
```

## 启动内层网关

示例采用 [lab.toml](../../configs/lab.toml) 中的默认模型。先在网关机配置能分别访问两台推理主机的 [SSH 别名](tunnels.md)。如果已有相同服务，可直接使用其地址、别名和凭据。

```bash
./scripts/install.sh gateway
./di gateway --targets a,b --tunnels --strategy load-aware --trace
```

等待该命令就绪并保持前台运行。内层首次启动会生成私有的 `.run/gateway.key`。

## 添加一个 LiteLLM 池

在第二个终端进入仓库，将以下内容保存为 `configs/litellm.local.toml`。两个命令默认都会监听 14000，这里把外层显式调整为 14100。

```toml
[server]
host = "127.0.0.1"
port = 14100
strategy = "baseline"
admin_key_env = "INFER_ADMIN_KEY"

[[tenants]]
id = "example"
key_env = "INFER_API_KEY"
models = ["chat"]
max_concurrency = 4

[[pools]]
id = "legacy"
adapter = "litellm"
model = "chat"
upstream_model = "qwen3-0.6b"
base_url = "http://127.0.0.1:14000/v1"
api_key_env = "INFER_LITELLM_KEY"
slots = 4
```

`upstream_model` 填 LiteLLM 对外提供的别名。外层只看见一个名为 `legacy` 的池，`slots` 限制通过该池的总并发。示例值为 4，请按实际容量调整。单台 GPU 的队列和 KV 占用由内层采集，外层无需填写这台 GPU 的指标地址。

```bash
./scripts/install.sh platform
export INFER_LITELLM_KEY="$(cat .run/gateway.key)"
export INFER_ADMIN_KEY="$(openssl rand -hex 32)"
export INFER_API_KEY="$(openssl rand -hex 32)"
./di serve --config configs/litellm.local.toml --check
./di serve --config configs/litellm.local.toml
```

这里为本地试用生成独立的管理员和租户密钥。客户端只需要租户的 `INFER_API_KEY`。长期服务请用部署环境的密钥管理方式分别注入凭据，避免在终端记录或公开配置中粘贴密钥。

## 验证会话和流式响应

在已获得租户密钥的客户端终端调用外层接口。

```bash
curl -sS -N http://127.0.0.1:14100/v1/chat/completions \
  -H "Authorization: Bearer $INFER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "chat",
    "messages": [{"role": "user", "content": "简要介绍 KV Cache"}],
    "metadata": {"session_id": "demo-conversation"},
    "max_tokens": 128,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

- 在同一租户的后续请求中复用 `metadata.session_id`。外层结合租户 ID、进程随机密钥和会话标识生成摘要，通过 `x-litellm-session-id` 交给 LiteLLM。不同租户复用同一个会话名时，内层得到不同的标识。外层进程重启后摘要会改变。客户端自己设置同名请求头无法覆盖此逻辑。
- 只有显式配置 `adapter = "litellm"` 才会发送该头。普通 OpenAI 兼容端点保留默认 `openai` 适配方式。会话亲和只影响选址，调用方仍需提供对话上下文。
- 客户端会收到模型名 `chat`。响应头 `X-InferShuttle-Pool` 和外层请求追踪显示 `legacy`。要查看最终选中的主机，请检查内层本次运行目录中的 `decisions.jsonl`。这两层追踪没有共用逐请求的路由记录。

## 运行边界

外层通过 LiteLLM 的模型列表检查池是否就绪。内层即使暂时失去所有 GPU 连接，仍可能列出模型。排障时同时检查 [转发状态](tunnels.md) 和实际聊天请求。只有一个 LiteLLM 池时，内层进程自身退出会使该池不可用。已有流在中途断开时不会跨主机续写。

如果希望外层直接对每台主机做健康隔离、排空和按指标路由，可将各个 Dynamo 前端分别注册成池。避免将同一组 GPU 同时按聚合池和独立主机重复计入容量。

## 无 GPU 回归测试

```bash
DI_LIVE=1 .venv-gateway/bin/python -B -m unittest -v tests.test_platform_litellm
```

测试启动真实的两层 CLI 和两个本机模拟后端，检验模型别名转换、独立凭据、跨租户会话隔离、普通响应、SSE、用量、请求追踪与日志脱敏。终止 A 的模拟转发进程后，下一次流式请求应由 B 返回。此测试不连接 SSH 服务器，也不衡量 GPU 性能。
