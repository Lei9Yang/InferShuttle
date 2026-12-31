# 新池接入前的模型兼容性检查

同一个模型名下，可能有一台机器只能处理 2K 上下文，另一台支持 8K 和工具调用。即使两台的 `GET /v1/models` 都成功，长对话切到前一台仍会失败。InferShuttle 在选择后端前，先检查模型兼容标识和请求需要的能力。负载、权重、亲和性和重试只在合适的候选池之间生效。

## 先声明哪些池可以一起服务

以下是双池示例。将它保存为独立的预检配置 `configs/check.local.toml`，将地址与上游模型名换成自己的测试部署。给运行命令的进程提供两枚不同的随机密钥 `INFER_ADMIN_KEY` 和 `INFER_CHAT_KEY`，每枚至少 24 个可打印、无空格的 ASCII 字符。如果后端自身需要鉴权，按[上游凭据说明](catalog.md#凭据与权限)另行配置。

```toml
[[tenants]]
id = "demo"
key_env = "INFER_CHAT_KEY"
models = ["chat"]

[[models]]
id = "chat"
contract = "chat-r4-tok3-template2"
max_model_len = 8192
max_output_tokens = 1024

[[pools]]
id = "east"
model = "chat"
upstream_model = "org/chat"
base_url = "http://127.0.0.1:8000/v1"
contract = "chat-r4-tok3-template2"
context_limit = 8192
supports_tools = true

[[pools]]
id = "west"
model = "chat"
upstream_model = "org/chat"
base_url = "http://127.0.0.1:8001/v1"
contract = "chat-r4-tok3-template2"
context_limit = 2048
supports_tools = false
```

`contract` 是运维人员核对模型权重版本、分词器与聊天模板后填写的兼容标识。示例中的 `r4`、`tok3`、`template2` 是部署者约定的名字。网关只按完整字符串精确比较，无法从这个标识鉴定模型文件。池的 `version` 单独表示运维版本，用于多网关协同。

| 配置 | 对路由的影响 |
| --- | --- |
| 别名未设置 `contract` | 兼容已有部署。未声明工具能力的池仍可参与分流，显式设置的上下文上限和 `supports_tools = false` 仍然生效。 |
| 别名已设置 `contract` | 启用严格检查。池缺少标识或标识不同都会被阻止接流。只有显式声明 `supports_tools = true` 的池才可接工具请求。 |
| 池设置了 `context_limit` | 该池每条请求的输入量与预留输出上限之和，不能超过池上限和模型 `max_model_len` 中的较小值。严格模式未提供池上限时使用模型上限。 |
| 池设置了 `token_capacity` | 控制整个池同时在途的 token 预算，和单条请求的上下文上限分开核算。 |

例如，在上述配置中，预计占用 1,000 个 token 的普通请求两池都可接。预计占用 3,000 个 token 的请求只去 east。带函数定义、要求调用函数，或历史中包含工具调用和工具结果的请求，即使很短也只去 east。

普通文本能用本地分词器测量时，网关按测得的输入量加输出上限做准入检查。没有可用分词器、包含工具或复杂消息时，会以相关 JSON 字段的 UTF-8 字节数估算输入量。这种估算在中文、长工具定义等场景可能提前拒绝请求，也不能精确反映模板开销。应结合实际模型设置并留出余量。

## 显式预检

先运行本地配置校验。然后按池执行接口探测，确认结果后再将该池加入[活动目录](catalog.md)或正式服务配置。下列 `verify-pool` 命令会消耗少量真实推理资源。

```bash
./di serve --config configs/check.local.toml --check
./di verify-pool --config configs/check.local.toml --pool east --tools --timeout 10
./di verify-pool --config configs/check.local.toml --pool west
```

1. 检查声明。版本不一致，或此次要求验证工具但声明不允许时，命令直接失败，不发网络请求。
2. 向选定的上游请求 `GET /v1/models`，核对模型名和上游自报的 `max_model_len`。预检要求的上下文窗口为模型上限与池 `context_limit` 中的较小值。没有填写池上限时，预检按模型 `max_model_len` 检查，即使模型没有设置 `contract` 也如此。若上游报告的窗口更小，命令在发送生成请求前失败。
3. 发送一条固定短文本，要求返回非空助手消息，最多生成 16 个 token。
4. 仅在指定 `--tools` 时，再发一条要求调用 `verify_pool` 的样例请求，最多生成 64 个 token。检查是否返回了带 ID 的函数调用、指定的函数名以及空对象参数。只解析响应，全程不执行函数。两次生成上限还会受模型的 `max_output_tokens` 限制。

预检使用完整服务配置做离线校验。发送至上游的凭据仅来自该池的 `api_key_env`，不会转发租户密钥、管理员密钥、客户端会话或历史请求。命令拒绝跟随重定向，不读取系统代理，输出检查结果和固定原因码。上下文不足时会另给配置提示。默认网络探测总时限为 10 秒。

以 west 为例，若上游没有返回上下文长度，正常结果如下。示例仅说明字段含义。

```json
{
  "pool": "west",
  "required_context_limit": 2048,
  "status": "pass",
  "reason": null,
  "declarations": {
    "evidence": "declared",
    "eligible": true,
    "contract": "matched",
    "context_limit": 2048,
    "effective_context_limit": 2048,
    "supports_tools": false,
    "tool_eligible": false
  },
  "observed": {
    "models": true,
    "text": true,
    "tools": null,
    "advertised_context_limit": null
  }
}
```

`observed` 的前三项中，`true` 表示检查通过，`false` 表示该步骤失败，`null` 表示未执行。`advertised_context_limit` 是上游自报值。若上游没有提供有效的正整数，该值为 `null`，窗口大小未得到验证。预检只覆盖短请求，不能证明最大输入长度、长流稳定性、函数执行效果或真实吞吐。预检结果不会自动修改路由配置或覆盖已有声明。

| 退出码 | 含义和处理 |
| --- | --- |
| 0 | 选定的检查通过。再按业务负载做容量测试。 |
| 1 | 声明不匹配或网络探测失败。检查 `reason`，例如 `contract_missing`、`advertised_context_too_small`、`upstream_auth`、`missing_tool_call`、`timeout`。 |
| 2 | 参数、池 ID、配置或所需环境变量有误。先检查 `serve --check` 和池名。 |

### 同名池只能处理短请求怎么办

以 [单池样例](../../configs/serve.single.toml) 为例，别名的上下文上限是 2,048 个 token，单次最大输出为 512。接入同名池 B 时，若它只报告 256 个 token 的窗口，一条短探测请求可能成功，但仅用户要求的输出上限就可能超过整个窗口。

未设置 `contract` 和池上限时，`declarations.effective_context_limit` 仍是 `null`，表示正常路由沿用旧配置的限制方式。此时显式预检会显示 `required_context_limit=2048`、`advertised_context_limit=256` 和 `reason=advertised_context_too_small`，退出码为 1。

- 若 B 必须能完全替代原池，先部署支持至少 2,048 个 token 上下文的后端，再运行预检。
- 若 B 仅用于短请求，在 B 的 `[[pools]]` 条目内显式添加 `context_limit = 256` 或更小的安全值，再次预检并按正常流程发布。网关会用输入量加输出上限来筛选候选池，不会把 512 个 token 的输出要求截短后发给 B。

本地双池回归覆盖了第二种配置。原池 A 可用时，设置 `max_tokens=512` 的请求走 A。排空 A 后，同一请求在网关返回 503，B 不会收到它。此时短请求仍可走 B。若彻底删除 A，配置中不再有兼容长请求的池，网关返回 422。

## 上线后看哪里

`./di admin status` 中的 `pools.<id>.capabilities` 显示该池的声明和有效限制。`eligible` 说明声明是否匹配，能否立即接流还要看 `ready`、`blocked` 和剩余容量。自动健康探测只检查模型列表，不会周期性生成文本或调用工具。

若上述 east 正在维护，west 仍可服务短文本。只有 east 能接的请求会因当前无可用池收到 503。若没有任何池满足请求所需的能力，网关返回 422 和 `no_compatible_pool`。若请求超过所有已配置池的单池在途预算上限，则返回 400 和 `exceeds_pool_budget`。这些情况均可结合[健康检查与排空](pools.md)和[请求追踪](observability.md)排查。

在已安装网关依赖的环境中，运行 `DI_LIVE=1 python -B -m unittest -v tests.test_platform_compat` 可用本地模拟服务复验声明、路由和命令行预检。无需连接 GPU。

[动态注册推理池](catalog.md) · [容量测试](capacity.md) · [返回项目首页](../../README.md)
