# 推理池的健康检查、排空与恢复

客户端只需要指定模型别名，例如 `chat`。这个别名可以同时指向一套 Dynamo 集群和一台独立的 vLLM 服务器。网关把每个独立的 OpenAI 兼容入口看作一个**推理池**，只要求网关能够连接它们。池内部的工作节点、GPU 分配和 KV 缓存仍由各自的推理引擎管理。

[动态接入新池](catalog.md) · [网关准入与租户配额](admission.md) · [实现](../../infer/platform/pools.py) · [测试](../../tests/test_platform_pools.py) · [返回首页](../../README.md)

## 把同一模型接到两个入口

下面是配置中的池定义。`base_url` 要以 `/v1` 结尾，`upstream_model` 必须与该服务 `GET /v1/models` 返回的 `data[].id` 完全一致。`metrics_url` 可省略。请在接入前核对同一别名的模型版本、工具格式、上下文长度和分词器是否兼容。健康检查只核对上游声明的模型名。

```toml
[[pools]]
id = "east"
model = "chat"
upstream_model = "local-chat"
base_url = "http://127.0.0.1:8000/v1"
slots = 4
token_capacity = 24000
weight = 2
metrics_url = "http://127.0.0.1:8100/metrics"
namespace = "east"

[[pools]]
id = "west"
model = "chat"
upstream_model = "local-chat"
base_url = "http://127.0.0.1:8001/v1"
slots = 2
token_capacity = 8000
```

默认的 `adapter = "openai"` 直接连接上游。如果入口是一套已有的 LiteLLM 网关，在该池显式设置 `adapter = "litellm"`，并将 `upstream_model` 填为 LiteLLM 对外提供的别名。客户端可通过 `metadata.session_id` 表达会话亲和性。LiteLLM 适配器会按租户对会话标识做摘要，转为 `x-litellm-session-id`，不会转发客户端指定的同名请求头。

这是同机或本地端口转发的示例。跨主机部署时优先使用受保护的 HTTPS 地址。需要鉴权时用 `api_key_env` 指定凭据环境变量名，动态目录还需设置[凭据绑定](catalog.md#凭据与权限)。探测器只把该池的 Bearer 凭据发给模型入口，不传给指标端点，不跟随重定向，也不会复用 HTTP 客户端的 Cookie 或默认凭据。不要把凭据放在地址、池名或模型名中。

## 为什么还有空位却接不下请求

准入层先检查一个模型的总预算，路由层再检查每个池。单条请求只能放在一个池中。

| 请求到来时的情况 | 网关的判断 |
| --- | --- |
| 两池都健康且空闲 | 模型总容量为 6 个槽位、32,000 个在途 token |
| 请求需要 10,000 个 token | 只有 east 可接，因为 west 的单池上限是 8,000 |
| east 已用 16,000 个 token，west 空闲 | 两池总计还剩 16,000，但各自只有 8,000，单条 10,000 的请求暂时无法派发 |
| 请求需要 25,000 个 token | 两个池即使都空闲也放不下，等待不会增加单池上限 |
| east 排空或熔断 | 模型服务容量降至 2 个槽位和 8,000 个在途 token，已发到 east 的请求可以继续完成 |

**排空时怎么看准入计数**

假设 east 上仍有一条流式请求占用 6,000 个 token。排空 east 后，west 空闲且可独立接收 2 条、合计 8,000 个 token 的请求。由于准入层仍计入旧请求，`admission.models.chat` 临时显示 3 个槽位和 14,000 个 token。扣掉旧请求就得到 west 的真实余量。旧请求结束后这部分补偿自动撤销。熔断和缩容导致的超额占用也按同样方法处理。若没有任何健康池，准入容量直接归零。

`slots` 限制并发请求数，`token_capacity` 限制在途请求预留的 token 总数。设为 0 表示该池不限在途 token，此时模型汇总额度也显示 0，其他池各自的额度仍然有效。`weight` 参与候选池的加权选择，不会放宽任何上限。网关预留的 token 是请求预算估计值，模型上下文长度、实际 KV 显存和租户每分钟限额各自检查。

## 什么时候停止和恢复接单

探测器默认每 2 秒检查一次模型列表，每次最多 1 秒。推理请求本身的成功和失败也会反馈给网关。两个信号独立计数，避免模型列表能访问却连续无法生成的池一直被选中。

| `state` | 可接新请求 | 进入和退出条件 |
| --- | --- | --- |
| `probing` | 否 | 新增或换代后立即检查。第一次成功后进入 `ready` |
| `ready` | 有余量时可接 | 主动探测或推理请求任一类连续失败达到阈值时熔断 |
| `open` | 否 | 默认冷却 5 秒，之后要求连续 2 次主动探测成功。期间失败会重新冷却 |
| `recovering` | 限制并发 | 从 1 个槽位开始，每次探测成功将槽位翻倍，达到配置上限后进入 `ready`。此时任一次有效失败都会重新熔断 |
| `draining` | 否 | 操作员暂停新流量，后台仍继续检查，`health` 显示底层健康状态。恢复接单仍需满足健康条件 |
| `closed` | 否 | 网关关闭监视任务。已发出的请求仍可结算 |

例如 east 有 4 个槽位。达到默认失败阈值 2 后，它的有效槽位归零。冷却结束后，连续四次成功探测对应的槽位是 0、1、2、4。恢复阶段保持单池原有 token 上限，只逐步增加并发。旧请求仍会占用槽位。

可在 `[server]` 中调整 `probe_interval_s`、`probe_timeout_s`、`failure_threshold`、`recovery_threshold`、`cooldown_s`。缩短探测周期有利于更快发现故障，也会增加探测流量。模型列表响应最大 1 MiB，指标响应最大 4 MiB，两者都请求未压缩内容并在读取过程中检查上限。

## 看懂健康状态与负载指标

通过 `./di admin --base-url http://127.0.0.1:14000 status` 查看 `pools`。状态不包含上游地址、凭据、原始异常或响应正文。

- `ready=true` 表示健康且允许服务。`full=true` 表示槽位或 token 已满。`available_slots`、`available_tokens` 分开显示剩余量，不限 token 的可用池显示 `null`。
- `configured_slots` 和 `configured_token_capacity` 是配置上限。`slots` 和 `token_capacity` 是当前提供给准入层的总量，包含正在使用的部分。`in_flight` 和 `in_flight_tokens` 反映实际预留。
- `probe_error` 是最近一次主动检查的错误。`missing_model` 表示检查上游模型名，`http_401` 提示核对凭据，`timeout`、`transport` 提示排查可达性。`probe_failures` 与 `request_failures` 分别统计两条失败路径。
- `metrics_ok` 反映最近一次指标抓取，`metrics_age_s` 从最后一次完整样本开始抓取时算起。抓取失败保留最近一次完整数据，超过 `stale_s` 后调度器不再使用，`metrics_fresh` 显示是否仍满足时效要求。仅指标失败不会使健康池熔断。健康检查与指标抓取各有独立的轮询任务和超时。
- `metrics_url` 需要提供目标模型同一 worker、同一 engine 的运行请求数、等待请求数与 KV 使用比例。支持普通 vLLM 的单引擎样本和 Dynamo 的多 worker 样本。多命名空间同时输出同名模型时请指定 `namespace`。缺字段、重复或超出范围的样本会被丢弃。详见[指标解析](../../infer/scheduler/telemetry.py)。

## 换代和运维边界

调整 `slots`、`token_capacity` 或 `weight` 会沿用原有健康状态和在途预留。下调额度不会终止已经接单的请求。更换地址、模型、适配器、凭据或指标源时会获得新的 `generation`，必须重新通过模型检查。旧探测结果和旧请求的成功或失败不会改变新一代的健康状态。熔断前已经发出的探测也不能用来提前恢复。

日常维护可以只暂停一个池。先将管理密钥放在 `INFER_ADMIN_KEY` 环境变量中。下面命令使用默认网关地址，在网关机器上执行。

```bash
./di admin status
./di admin drain --pool east --wait 120
./di admin status
# 完成维护并确认 east 的 health 恢复正常后执行
./di admin resume --pool east
```

`--wait` 到期时池仍然处于排空状态，先检查在途请求。省略 `--pool` 会作用于整个网关。多个网关进程需分别操作，管理命令应直连目标进程。

网关热更新时，若旧池还有在途请求，改变代次或删除都会被拒绝。可按以下步骤操作。

1. 在[目录](catalog.md)中用新 ID 注册替代池，等到模型探测成功。确保它指向独立实例。同一地址重复注册会导致重复计算容量。
2. 将旧池排空，观察 `in_flight` 归零。人工排空且没有 `drain_owner` 的池此时可以删除。由自动化任务持有的排空需先由原持有者解除。
3. 若要原地更换同一个池的配置，需先解除该池的排空。可在维护窗口内暂停整个网关接单，避免换代时又有新请求进入。重载失败时检查 `reload_error` 与当前版本，原有池继续提供服务。

这里的额度、熔断、排空和代次属于**单个网关进程**。多个独立网关共享后端时，请拆分预算，或在其前方使用共享限额服务。网关本身不会跨站点同步 KV 数据。

## 本地验证

在安装 [CPU 网关依赖](../../requirements/platform.txt) 的环境中运行以下命令。测试使用 `httpx.MockTransport`，无需真实后端或 GPU。

```bash
.venv-platform/bin/python -B -m unittest tests.test_platform_pools tests.test_platform_protocol -v
```

测试包含并发预留与取消、缩容、跨模型热更新、探测超时、超大响应、密钥隔离、指标过期、冷却后逐步恢复，以及旧请求和迟到探测的隔离。[协议测试](../../tests/test_platform_protocol.py)进一步检查 JSON、流式分帧、工具调用和上游异常终止。
