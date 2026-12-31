# 从客户端验证推理服务

[返回首页](../../README.md) · [默认配置](../../configs/serve.toml) · [推理池增减](catalog.md) · [客户端实现](../../infer/platform/smoke.py) · [回归测试](../../tests/test_platform_smoke.py)

在 `./di serve` 启动后，用普通租户的密钥检查客户端实际使用的接口。检查会发出一次模型查询和两次短生成，生成请求会使用推理资源并计入租户配额。每次生成最多请求 16 个输出 token。

## 运行

将租户密钥注入客户端环境变量 `INFER_API_KEY`，并使用该租户有权访问的模型别名。默认地址是 `http://127.0.0.1:14000/v1`。

```bash
./di smoke --model qwen3-0.6b
```

如果地址或密钥变量不同，可显式指定。将 `--key-env` 设置为变量名，密钥值只从环境中读取。

```bash
./di smoke --base-url http://127.0.0.1:14000/v1 \
  --model qwen3-0.6b --key-env INFER_API_KEY
```

明文 HTTP 只接受回环 IP 地址，如 `127.0.0.1` 或 `[::1]`。远端服务请使用明确指定且受信任的 HTTPS 地址和该服务专用的凭据。地址应以 `/v1` 结尾，不能含账号、查询参数或片段。客户端禁用环境代理和自动重定向，保持 HTTPS 证书校验。

**原有用法仍保留。** 不带参数的 `./di smoke` 和 `./di smoke --target a` 继续使用原先的本地配置及输出格式，可能展示生成正文。面向平台的检查请始终指定 `--model`。

## 如何读结果

成功时退出码为 0，标准输出是一份 JSON。客户端不会打印密钥、模型列表、生成内容或服务端返回的错误正文。

| 字段 | 检查内容 |
| --- | --- |
| `model_listed` | 携带租户凭据读取 `GET /v1/models`，确认目标别名存在。 |
| `non_stream.elapsed_ms` | 一次普通聊天的客户端耗时，响应需要含有非空文本或推理内容及正常结束原因。 |
| `stream.first_text_ms` | 从发出流式请求到首个非空文本或推理片段的时间，单位为毫秒。 |
| `stream.text_events` | 含有效文本的 SSE 事件数量。一个事件可以携带多个 token。 |
| `stream.done` | 生成已结束且收到了 `[DONE]`。中途断流、错误事件和空响应都会失败。 |
| `trace_id` | 每个聊天请求各自生成追踪 ID，验证响应中的 `traceparent` 一致后才输出。直连未提供追踪头的 OpenAI 兼容服务时为 `null`。 |

出现 `X-InferShuttle-Pool` 响应头时，客户端还会检查 `X-Request-Id` 和 `traceparent` 是否完整。具备管理员权限时，可把输出中的 `trace_id` 赋给 `TRACE_ID`，再查看本次请求实际落到哪个池。

```bash
./di admin --base-url http://127.0.0.1:14000 traces --trace-id "$TRACE_ID"
```

检查失败会返回非零退出码。先看报错阶段，`models` 通常需要核对租户凭据和别名，`non_stream` 涉及推理或普通响应格式，`stream` 则需关注事件格式、超时和传输中断。命令只做单次检查，不自动重试。单次时延不代表服务容量或稳定性。

## 验证扩缩容

保持客户端地址、模型别名和凭据不变，在单池上线、增加新池、排空原池和移除原池之后分别执行同一条检查。通过管理端追踪和后端请求计数确认排空后新流量都由剩余池接收。

```bash
DI_LIVE=1 .venv-platform/bin/python -B -m unittest -v tests.test_platform_smoke
```

该测试使用真实 `./di serve`、`./di catalog`、`./di admin` 和 `./di smoke` 入口，通过本机两个模拟后端完成上述过程。它还验证无追踪头的直连接口、无效凭据和中断流，全程无需 GPU。
