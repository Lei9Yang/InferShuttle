# 网关接口与权限

[平台手册](README.md) · [接入真实后端](quickstart.md) · [OpenAPI 契约](openapi.yaml) · [实现](../../infer/platform/server.py) · [流式校验](../../infer/platform/protocol.py)

以下约定适用于 `./di serve`。默认根地址为 `http://127.0.0.1:14000`。它支持 OpenAI 风格的**文本对话、函数工具请求与 SSE**。独立 `./di gateway` 入口使用 [LiteLLM 的接入方式](../deployment.md)。

## 把权限分开

| 谁在访问 | 身份 | 可用接口 |
| --- | --- | --- |
| 应用 | `[[tenants]].key_env` 指向的租户密钥 | `GET /v1/models`、`POST /v1/chat/completions` |
| 监控 | `server.metrics_key_env` 指向的只读密钥 | `GET /metrics` |
| 值班巡检 | `[[operators]]` 中的 `viewer` | `GET /admin/status`、`GET /admin/fleet` 和 `GET /metrics` |
| 池维护者 | `[[operators]]` 中的 `maintainer` | 巡检权限，另可在指定池执行本地和跨入口排空、恢复 |
| 管理员 | 具名 `admin` 或 `server.admin_key_env` 对应的管理密钥 | `/admin/*` 与 `/metrics`，包括查询追踪及审计、换代、重载和整网关操作 |
| 编排器 | 无密钥，限内网访问 | `GET /livez`、`GET /readyz` |
| 网关访问上游 | 该池的 `api_key_env` 指向的专用密钥，按需配置 | 该池的模型查询与对话请求 |

每个受保护的请求只带一个 `Authorization: Bearer <key>`。租户、运维和监控密钥分别生成，至少 24 个可打印的非空格 ASCII 字符。上游可单独要求认证。网关会重新构造上游请求，不转发客户端的 Cookie 或 Authorization，也不会把一个上游的会话 Cookie 发给下一位用户。

### 给值班任务分配权限

用[服务配置](../../configs/serve.toml)里的 `[[operators]]` 示例，为巡检程序和池维护者各分配一把独立凭据。以下例子假设维护者只负责池 `a`。读取权限覆盖全部池，以便查看维护期间的剩余容量。只有写权限按池 ID 限定。同一 ID 更换后端仍沿用原权限，请在换代前复核名单。该权限不限制操作者从哪个网关进入，应在所有入口部署同样的授权策略。

```toml
[[operators]]
id = "pool-a-maintenance"
role = "maintainer"
key_env = "INFER_MAINTAINER_KEY"
pools = ["a"]
```

```bash
./di admin --key-env INFER_MAINTAINER_KEY status
```

- 每份配置最多 64 个运维账号。`id` 必须唯一，使用非敏感标识，最长 64 个字符，`admin` 和 `shared-admin` 为保留名。使用 `role = "admin"` 可以为完整管理员分配可审计的凭据。只有 `maintainer` 填写 `pools`，须列明至少一个已配置的池。
- 仅在启动时加载名单、角色和凭据。使用 `--check` 逐份校验，再滚动重启，确认每个入口都撤销了过期权限。网关仍需保留独立的 `admin_key_env`。配置不会在 Redis 中自动同步。
- 请求中缺少凭据、凭据无效或用运维身份访问租户接口，返回 401。具名运维身份越权访问管理接口返回 403。两类拒绝均不会返回审计标识。
- [跨入口核对](check.md)只需巡检凭据。受限角色读到的 `drain_owner` 是以 `ref:` 开头的比较标记。它不能作为恢复参数。执行维护时妥善保留随机生成的原始标识。

**部署边界**　示例监听回环地址。网关本身不终止 TLS。跨主机请使用受保护的内网、SSH 转发或带 TLS 的受信任入口。公开入口只路由上表两条精确客户端路径，关闭 SSE 缓冲，给长流配置合适的空闲超时和连接限制。监控、配置和运维接口在私网独立管理。不要把管理密钥分发给业务应用。[Helm 与 HTTPRoute 示例](delivery.md)

## 客户端契约

[双钥轮换](rotation.md)期间同一租户的两把密钥拥有相同的模型访问范围和准入预算。可用[客户端自检](smoke.md)逐入口确认迁移。

`GET /v1/models` 返回当前租户有权使用的模型别名。返回列表不保证每个模型此刻都有可用副本。错误密钥返回 401，无权使用的模型与不存在的模型均返回 404。

```bash
curl -fsS http://127.0.0.1:14000/v1/models \
  -H "Authorization: Bearer $INFER_API_KEY"
```

`POST /v1/chat/completions` 只接受 `application/json`。应用始终给出模型别名和完整消息历史。上游拿到 `upstream_model`，返回给客户端的模型名会改回别名。

```json
{
  "model": "qwen3-0.6b",
  "messages": [{"role": "user", "content": "为什么推理服务需要排空？ /no_think"}],
  "max_tokens": 80,
  "stream": true,
  "stream_options": {"include_usage": true},
  "metadata": {"session_id": "conversation-17"}
}
```

- 支持 `system`、`developer`、`user`、`assistant` 和 `tool` 消息。内容支持字符串和文本块，函数调用及结果按消息历史回传。具体聊天模板、采样字段和工具能力还取决于上游。网关不执行工具。
- `n` 只支持 1。`max_tokens` 与 `max_completion_tokens` 二选一，省略时使用该模型的 `default_output_tokens`。上限用于预留，模型可以自然提前结束。未提供多模态、向量、Responses API 或任意厂商私有字段透传。
- `metadata` 只接受可选的 `session_id`。它用来尽量将同租户的后续轮次留在原池。亲和性受兼容性、健康和负载约束，不保留对话历史，也无法保证跨网关命中。LiteLLM 适配器只收到与原会话值隔离的标识。
- 客户端可附加合法 W3C `traceparent`。经模型授权的生成请求可以用响应头 `X-Request-Id` 和 `traceparent` 查找[请求轨迹](observability.md)。成功选择的池见 `X-InferShuttle-Pool`。`X-InferShuttle-Instance` 是本进程启动时生成的随机值，重启会改变，验收工具用它识别连接到同一进程的两个地址。它不代表节点身份或授权。
- `stream=false` 返回一个 JSON 对话结果。`stream=true` 按 SSE 返回。正常结束时应有终止原因和 `data: [DONE]`。上游可能缺失 usage，一个内容事件也可能携带多个 token。不要用 SSE 事件数充当输出 token 数。

### 用 OpenAI Python 客户端

应用环境需自行安装 `openai`。以下关闭 SDK 自动重试以便观察网关自己的重试边界。

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:14000/v1",
    api_key=os.environ["INFER_API_KEY"],
    max_retries=0,
)
stream = client.chat.completions.create(
    model="qwen3-0.6b",
    messages=[{"role": "user", "content": "给出一个部署建议。 /no_think"}],
    max_tokens=80,
    stream=True,
    stream_options={"include_usage": True},
)
for event in stream:
    if event.choices and event.choices[0].delta.content:
        print(event.choices[0].delta.content, end="", flush=True)
```

## 失败时客户端会看到什么

| HTTP 状态 | 典型原因 | 应用处理 |
| --- | --- | --- |
| 400、413、415、422 | 参数、请求大小、编码或模型能力不匹配 | 缩短输入或修正请求，必要时核对工具能力 |
| 401、404 | 密钥错误、模型未授权或不存在 | 核对身份与 `/v1/models` |
| 408 | 读取请求体超过总时限 | 检查客户端上传和链路 |
| 429 | 网关连接上限、排队超时、租户额度或上游忙 | 读取 `error.code` 与可用的 `Retry-After`，退避并限制重试次数 |
| 502 | 上游传输、内容或协议异常 | 按请求 ID 核查已发起的尝试 |
| 503 | 池不可用、正在维护，或共享状态失联 | 先检查就绪、排空与共享域，避免大量重试 |
| 504 | 等待首个有效片段或总时限超时 | 检查排队、模型和网络各段耗时 |

在响应尚未发出时，普通请求遇到可重试的上游传输异常、超时、429、529 或特定 5xx，默认最多向另一个合格池再试一次。工具请求及带工具历史的请求禁用这类重放。`retry_on_failure=false` 可关闭网关重试。多个代理和客户端各自重试会增加上游尝试数，生产接入要统一预算。

**开始返回流之后**，HTTP 状态可能仍是 200。若上游断开，连接仍可写时网关会发送 `stream_interrupted` 错误事件并结束，不补造 `[DONE]`。客户端应将错误事件、缺少完成标志或连接中断视为不完整响应。已经发出的内容不会在另一个池续写。传输异常发生在用户看到内容前，上游仍可能已经执行，应用需自行处理有副作用动作的幂等性。

## 网关状态与维护

管理 CLI 使用 `INFER_ADMIN_KEY`，通过 `--base-url` 指向**单个网关的根地址**。HTTP 仅允许回环 IP，远端请使用受信任的 HTTPS 地址。

```bash
./di admin status
./di admin traces --limit 5
./di admin audit --limit 5
./di admin --key-env INFER_METRICS_KEY metrics
```

| 接口 | 作用 |
| --- | --- |
| `GET /livez` | 服务进程存活。池故障不会让它主动失败 |
| `GET /readyz` | 进程排空时返回 503。裸机默认 `ready_policy="any"` 允许有任一模型可用。Helm 默认 `"all"` 要求每个模型均有可用池 |
| `GET /admin/status` | 本进程实例 ID、配置版本、各模型就绪情况、实际策略、池状态、准入、配额和观测汇总 |
| `GET /admin/traces` | 最近请求，可用 `trace_id`、`request_id` 和 `limit` 过滤 |
| `GET /admin/audit` | 最近管理写操作。默认 50 条，最多 256 条。只读请求不产生写入审计 |
| `POST /admin/drain`、`/admin/resume` | 本进程停止或恢复接收新生成请求 |
| `POST /admin/pools/{id}/drain`、`.../resume` | 只改变本进程的一个池，其他网关仍可能使用该池 |
| `POST /admin/reload` | 单进程重新读取池定义。不能原地改变模型、租户、监听地址或共享池成员 |
| `GET /admin/fleet` | 从 Redis 读取全局版本、成员能力、维护与在途租约情况 |
| `POST /admin/fleet/pools/{id}/drain`、`.../replace`、`.../resume` | 携带 `If-Match` 和 `X-Drain-Owner` 修改整个共享域的成员状态 |

本地操作和全局操作的版本号互相独立。遇到 409、412 或 428，先重新读取状态，核对维护人和版本。客户端等待超时不能证明写入失败。可用响应中的 `X-InferShuttle-Audit-Id` 关联[管理写入记录](observability.md#查一次管理变更)。具名凭据会留下账号 ID 和角色，不能据此证明使用密钥的自然人身份。

详见[单池运维](pools.md)、[共享池换代](fleet.md)、[租户和配额](quota.md)、[监控与审计](observability.md)。
