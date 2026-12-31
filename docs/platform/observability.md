# 从一条请求追到整个推理池

`./di serve` 把同一条逻辑请求的排队、选池、重试、首字和最终结果串起来。即使向客户端发出了 HTTP 200，后续流中断仍会计入失败。每个网关独立采样，Prometheus 按进程抓取，跨网关查一次请求则使用同一个 trace ID。

[项目首页](../../README.md) · [配置样例](../../configs/serve.toml) · [准入](admission.md) · [池健康](pools.md) · [热重载](catalog.md)

## 先看一次请求

复制 `configs/serve.toml` 为 `configs/serve.local.toml`，按部署环境填入模型与池地址。在已有 `[server]` 中启用独立的指标密钥。下列两个延迟目标仅为示例，设为 0 可单独关闭。

```toml
[server]
metrics_key_env = "INFER_METRICS_KEY"
ttft_slo_ms = 1000
tpot_slo_ms = 100
# 可选。相对路径以配置文件所在目录为准
# log_dir = "../.run/traces"
# otlp_endpoint = "http://127.0.0.1:4318"
```

通过密钥管理工具注入三个不同的随机值 `INFER_API_KEY`、`INFER_METRICS_KEY`、`INFER_ADMIN_KEY`。每个至少 24 个可打印且无空格的 ASCII 字符。确认后端能接收请求，再启动网关。

```bash
./di serve --config configs/serve.local.toml --check
./di serve --config configs/serve.local.toml
```

另开终端，使用同一组环境变量。以下请求要求上游在流尾报告实际用量。改模型名时同步改为租户获准使用的别名。

```bash
base=http://127.0.0.1:14000
curl -iNsS "$base/v1/chat/completions" \
  -H "Authorization: Bearer $INFER_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"解释张量并行"}],"stream":true,"stream_options":{"include_usage":true}}'
```

复制响应头 `X-Request-Id` 的值到下方。查询时优先访问承接请求的那个网关。多副本 Service 可能将查询转发到另一个 Pod。

```bash
request_id=替换为响应头中的值
curl -fsS "$base/admin/traces?request_id=$request_id" -H "Authorization: Bearer $INFER_ADMIN_KEY"
curl -fsS "$base/admin/status" -H "Authorization: Bearer $INFER_ADMIN_KEY"
curl -fsS "$base/metrics" -H "Authorization: Bearer $INFER_METRICS_KEY"
```

- `/admin/traces` 按结束时间倒序保存本进程最近 256 条记录。按 `request_id` 定位一次逻辑请求，按 `trace_id` 查同一链路。两者同时传入时取交集。`limit` 默认 50，范围 1 至 256。
- 先读 `attempts` 的池名、原因和派发时间，再看 `stages_ms`。重试的同名阶段在单条记录内累加，Prometheus 则按每次调用采样。`upstream_first` 已包含等待上游响应头的时间，阶段相加可能超过总时长。
- `/admin/status` 的 `observation` 返回进程启动以来的终态计数、在途数、达标计数和平均达标请求数每秒。`observation.control` 与 `/metrics` 使用同一份健康和控制状态快照。累计计数在重启后清零。
- `/metrics` 接受独立的只读指标凭据、管理密钥及[具名运维凭据](api.md#给值班任务分配权限)。给监控采集器使用权限最小的独立指标密钥，它无法访问管理接口。将管理端口保留在受信网络中，跨网络使用受保护的传输通道。

## 查一次管理变更

例如，某个模型突然不再接单。先查 `ready_by_model` 和 `pools`，判断是后端探测失败、被策略阻止，还是管理员主动排空。再到处理写请求的进程上查记录。以下两种方式均使用管理员凭据，只读指标凭据不能查审计。

```bash
./di admin --base-url "$base" audit --limit 10
curl -fsS "$base/admin/audit?limit=10" -H "Authorization: Bearer $INFER_ADMIN_KEY"
```

管理 POST 响应的 `X-InferShuttle-Audit-Id` 对应 `events[].audit_id`。记录包括 UTC 结束时间 `recorded_at`、进程标识 `instance_id`、作用域、操作、目标、HTTP 状态和结果。可用 `/admin/status` 的 `instance_id` 核对进程。记录按结束时间倒序返回，默认 50 条，`limit` 取 1 至 256。重启会生成新的进程标识并清空内存窗口。

| 作用域 | 记录的管理请求 | 排查时的边界 |
| --- | --- | --- |
| `local` | 网关或单池的 `drain`、`resume`，以及手动 `reload` | 仅影响当前网关。目录自动重载请看 `reload_error` 和 `reload_failures_total` |
| `fleet` | 共享池的 `drain`、`resume`、`replace` | 只在接收管理请求的进程留一条记录。共享状态的传播与执行结果还需对照[共享池状态](fleet.md) |

只记录可信配置清单中的池 ID。无法确认的目标显示 `target=unknown`、`pool_id=null`。具名凭据的写入记录含 `operator_id` 和 `operator_role`，两者都由网关查表确定。沿用共享管理员密钥时省略这两个字段。记录不含原始 owner、比较标记、请求头、URL、正文或密钥。

HTTP 401 和 403 仅增加 `denied` 计数，不生成审计 ID。其余失败、取消和拒绝在每进程滚动 60 秒内合计最多保留 64 条详情，超限继续累计指标。成功写操作不受此限。HTTP 成功只说明管理接口完成处理，判断是否确实变更还要对照版本和当前状态。

`observation.audit` 汇总结果及留存量。独立的 256 条内存窗口不会挤出推理追踪。启用 `log_dir` 后，审计使用独立的 128 条后台队列和 `audit.jsonl`，文件权限为 `0600`，单文件 1 MiB，保留 3 个备份。进程异常退出可能丢失排队记录。共享管理员密钥不能鉴别具体操作者，本地文件也能被有权限的操作者修改。若需身份归属和不可抵赖性，应在受控入口接入身份提供方和独立防篡改存储。

## 吞吐、达标与未知

网关在鉴权、读取 JSON 和确认可用模型别名之后开始计时。之前被拒的请求不会进入这些指标。计时覆盖参数检查、准入、重试和写流过程，首字计到网关准备发送第一条有效内容的时刻。客户端网络和渲染开销需单独测量。

用 `failure_reason` 查最终失败原因。一次请求即使重试过多个池，也只在 `request_failures_total` 中按最终原因计一次。由于连接上限返回的 `gateway_busy` 发生在模型确认之前，仅计入准入拒绝。准入拒绝和终态失败有交集，不能把两个计数相加。参数类错误统一记为 `invalid_request`，未识别的失败码记为 `other`。

| 观测项 | 计算口径 |
| --- | --- |
| TTFT | 首个包含正文、推理内容、工具调用或拒绝信息的有效 SSE 事件相对开始时间。空角色、心跳、用量和结束帧不计 |
| TPOT | 从首个到末个有效事件的时长除以 `completion_tokens - 1`。至少两个有效事件且上游报告至少两个实际输出 token 才能计算 |
| 最大停顿 | 相邻有效事件的最长间隔。单个事件可以包含多个 token |
| 总时长 | 从开始计时到逻辑请求结束，包括失败、拒绝、超时、取消和中断 |
| 达标吞吐 | 时间窗口内 `met` 请求数除以窗口秒数。重试会多一次派发，一条逻辑请求只结算一次 |

例如，在第 100、140、160 毫秒发出有效内容，上游报告 4 个输出 token。TTFT 为 100 毫秒，TPOT 为 `(160 - 100) / (4 - 1) = 20` 毫秒，最长停顿为 40 毫秒。即使用量帧在 1 秒时才到，TPOT 也保持不变。这里使用演算数据。

| `result` | 进入该组的条件 |
| --- | --- |
| `met` | 请求成功，至少启用一个目标，所有启用的目标均可测且达标。恰等于阈值也达标 |
| `missed` | 请求失败、拒绝、取消、超时、流中断，或任一可测目标超限。另一项目标缺数据时也保留已知的超限 |
| `unknown` | 成功但未启用目标，或没有已知超限且缺失必要数据。典型情况有非流式响应，或启用了 TPOT 目标却没有可信用量 |

`unknown` 不计入达标吞吐。比较不同模型或版本时，同时看目标设置、未知比例、拒绝率和负载。没有可用的用量数据时，不用分块数量代替 token 数。TTFT、TPOT 和最长停顿的直方图仅包含成功且可测的请求。所有终态均计入总时长直方图。

## 接入 Prometheus 与 Grafana

1. 单网关使用 [prometheus.yml](../../deploy/observability/prometheus.yml)。示例地址 `infershuttle:14000` 对应同命名空间中名为 `infershuttle` 的 Helm release。独立进程部署时替换为实际可达地址。
2. 多副本使用 [prometheus-kubernetes.yml](../../deploy/observability/prometheus-kubernetes.yml)，按 Pod 单独抓取。示例假定 Prometheus 与应用位于同一个受信命名空间，Prometheus 的 ServiceAccount 需要读取、列举和监视该命名空间的 Pods。按实际 release 调整实例选择器。经由负载均衡地址抓取多个进程会混合不同的计数器，产生错误速率。
3. 只将 Secret `infershuttle-credentials` 中的 `INFER_METRICS_KEY` 只读挂载为 Prometheus 容器内的 `/run/secrets/infershuttle-metrics-key`，内容为原始密钥。将 [alerts.yml](../../deploy/observability/alerts.yml) 放在所选抓取配置旁。两份抓取示例二选一，已有 Prometheus 可合并相应的 job 和规则文件。实际通知需要另行接入 Alertmanager。
4. 在 Grafana 导入 [grafana.json](../../deploy/observability/grafana.json)，选择上述 Prometheus 数据源。按实例和模型筛选。阶段、派发、准入拒绝原因和控制状态面板显示所选实例上的全部模型。

### 随部署安装看板

自动部署可以跳过第 4 步的手工导入。先在 Grafana 找到已接入的 Prometheus **数据源 UID**（示例为 `prom-infershuttle`）。[生成脚本](../../deploy/observability/dashboard.py)会将它写入筛选变量、面板和每条查询。脚本只读仓库模板，无需 API 凭据。

```bash
mkdir -p .run/observability
uid=prom-infershuttle
.venv-platform/bin/python deploy/observability/dashboard.py --prometheus-uid "$uid" \
  > .run/observability/infershuttle.json
```

将生成的文件放入 [Grafana 文件提供器](https://grafana.com/docs/grafana/latest/administration/provisioning/)监视的目录。看板 UID 固定为 `infershuttle-serving`，重复安装会更新同一份看板。保留一份受版本控制的模板，避免直接在共享面板上编辑后被覆盖。

如果 Kubernetes 中已有监视 `grafana_dashboard=1` 的看板 sidecar，则改用下面的 ConfigMap。确认命名空间在它的监视范围内，再应用到目标集群。只有安装了相应的控制器或同步组件，创建 ConfigMap 才会触发导入。

```bash
.venv-platform/bin/python deploy/observability/dashboard.py --prometheus-uid "$uid" --configmap di-panels \
  > .run/observability/di-panels.json
kubectl -n monitoring diff -f .run/observability/di-panels.json
kubectl -n monitoring apply -f .run/observability/di-panels.json
```

### 查看服务状态

![Grafana 展示请求结果、延迟目标、首个输出和后续逐 token 延迟](../assets/gateway-dashboard.png)

这 60 秒来自本地网关、Prometheus 和 Grafana 的联合演练。两个 CPU 模拟后端分别注入延迟、探测失败和断流，图中没有 GPU 性能数据。左侧 `interrupted` 的蓝色峰值表示流中断。右侧 `missed` 统计所有未达标请求，包含断流、其他失败以及完成但超时的请求。两处同时出现的峰值可能来自同一批请求，不能相加。

过去 5 分钟每个模型的达标吞吐可直接查询。先对每个进程的计数器算速率，再按模型求和。

```promql
sum by (model) (
  rate(infershuttle_slo_requests_total{job="infershuttle",result="met"}[5m])
)
```

所有指标带 `infershuttle_` 前缀。直方图和池状态中的时间单位为秒，单条请求记录与 SLO 配置使用毫秒。各进程可能访问相同的物理池，不能直接把多个网关看见的池容量相加。

| 观察目的 | 重点指标，略去前缀 |
| --- | --- |
| 终态与尝试 | `requests_total{model,outcome}`、`slo_requests_total{model,result}`、`attempts_total{pool,reason}`、`in_flight`、`tokens_total{model,direction}` |
| 失败和接入压力 | `request_failures_total{model,reason}`、`chat_connections`、`admission_rejected_total{reason="gateway_busy"}` |
| 时延分布 | `request_duration_seconds`、`ttft_seconds`、`tpot_seconds`、`max_gap_seconds`、`stage_seconds{stage}` |
| 准入和容量 | `admission_queued`、`admission_active`、`admission_slots`、`admission_tokens`、`admission_token_limit`、`admission_rejected_total{reason}`。准入拒绝包含合并的全局配额拒绝，不能再次相加 |
| 池状态 | `pool_ready`、`pool_draining`、`pool_available_slots`、`pool_in_flight`、`pool_metrics_enabled`、`pool_metrics_fresh`、`pool_metrics_age_seconds`、`pool_cooldown_remaining_seconds` |
| 模型与共享域 | `model_ready{model}`、`pool_blocked{model,pool,reason}`、`fleet_enabled`、`fleet_error`、`policy_mismatch`、`domain_uninitialized`、`domain_incomplete`、`domain_changed` |
| 管理写入 | `admin_writes_total{scope,operation,result}` 统计成功、拒绝、越权、取消和失败。审计 ID、实例标识、HTTP 状态码和目标池均不进入此指标的标签 |

### 告警后如何定位

| 现象 | 下一步检查 |
| --- | --- |
| 指标抓取失败 | 检查 Prometheus 的 `up`、目标发现、凭据和进程存活。遇到 401 先核对挂载的密钥 |
| 无可用池 | 对照 `ready_by_model`、`pools[].blocked` 和探测状态。即使 `ready_policy=any` 时整体仍就绪，单模型失去全部池也会告警。整个网关主动排空时抑制该告警 |
| 请求失败或 SLO 超限 | 对照 `outcome`、`result`、阶段耗时和重试。规则分别要求 5 分钟内至少 50 条和 100 条请求，低流量仍需单独查看样本 |
| 队列压力 | 区分队列满、等待超时和租户限额，检查排队、并发槽位和 token 预算。只有前两类触发队列告警 |
| 负载数据丢失 | `stale_pools` 只统计已就绪、启用负载采集但没有新鲜样本的池。检查 `metrics_error`、`metrics_age_s`、命名空间与 `fallback` 派发 |
| 配额失联或租约丢失 | `quota_available` 表示最后一次 Redis 调用结果，包含后台策略和共享池检查。未启用或尚无调用时状态为 `null`，指标为 `NaN`。读指标不会额外探测 Redis。结合 `quota_failures_total`、`quota_lost_total` 和流中断排查 |
| Redis 可达但拒绝接单 | 用 `quota.policy_error`、`fleet.error` 和池的 `blocked` 定位。`policy_mismatch` 指向策略差异。`domain_uninitialized`、`domain_incomplete`、`domain_changed` 分别表示共享域未建立、状态不完整或运行中域标识改变。先核对命名空间和已有持久化数据，参照[共享配额恢复步骤](quota.md)处理 |
| 配置重载失败 | `reload_error` 表示上次加载失败，`reload_failures_total` 累计失败次数。先核对当前有效版本与目录配置，修复后确认错误状态消失 |
| 日志丢失 | 检查 `log_dropped_total`、目录权限、可用空间和写入速度。指标与内存追踪仍独立工作 |
| 审计详情减少 | `audit_log_dropped_total` 表示审计队列满或写盘失败。`audit_suppressed_total` 表示超出非成功详情限额。核对 `admin_writes_total`，检查运维命令是否反复重试 |

## 追踪与数据边界

网关接受 W3C 版本 00 的 `traceparent`，沿用有效 trace ID 并生成自己的 span ID。缺失、格式错误或全零标识会创建新链路。响应和上游请求携带 `traceparent` 与 `X-Request-Id`。trace ID 可来自调用方，只用于关联，不能作为唯一请求凭证。

仅配置 `otlp_endpoint` 才会启用 OpenTelemetry OTLP/HTTP protobuf 导出。根地址自动补上 `/v1/traces`，自定义路径保持原样。一个网关请求产生一个服务端 span 和阶段、派发、首字事件，原链路未采样时不导出。需要后端也提取并导出上下文才能看到引擎内部 span。异步导出队列有界，采集器长期不可用时可能丢失追踪。

本地 JSONL 默认关闭。启用后为每个进程指定独立的私有可写目录。后台队列上限 512 条，`requests.jsonl` 每个文件上限 8 MiB，保留 3 个备份，文件权限为 `0600`。队列满或写入失败会增加丢失计数。近期记录和本地日志仅保留时间、请求标识、配置别名、阶段、用量及结果，最多保留前 16 次派发明细。不记录提示词、回答、工具参数、会话 ID、原始请求头、密钥或上游地址。

Prometheus 不使用租户、请求或 trace ID 作为标签。每个进程为逻辑请求计数保留最多 128 个模型别名，为派发计数保留最多 256 个池名，超出部分归入 `other`。管理接口和本地记录仍含租户别名及关联标识，应限制访问并按部署要求清理。

## 离线校验

安装平台依赖，另备 PyYAML 和 `promtool`。此处使用 [Prometheus 3.13.7 LTS](https://prometheus.io/download/) 校验。在仓库根目录运行下列命令。此测试模块的 `DI_LIVE=1` 用临时回环端口启动模拟后端、实际网关和 OTLP 接收器，不调用真实模型。

```bash
promtool check config --syntax-only deploy/observability/prometheus.yml deploy/observability/prometheus-kubernetes.yml
promtool check rules deploy/observability/alerts.yml
promtool test rules deploy/observability/alerts.test.yml
DI_LIVE=1 .venv-platform/bin/python -B -m unittest -v tests.test_platform_observe
```

[测试](../../tests/test_platform_observe.py) 通过 ASGI 网关验证成功流和缺少结束帧的中断流，并检查导出样本、仪表盘 PromQL 与标签、告警模拟序列、采样、日志轮转和隐私边界。缺少相应工具或依赖时，部分测试会跳过。语法检查无法验证实际网络、RBAC 或凭据挂载，部署后仍应检查每个网关目标的 `up` 值。

## 用真实 Prometheus 验收告警

[回环验收](../../tests/test_platform_prometheus_live.py) 启动三个独立的本机监听端口，分别运行实际的 `./di serve`、Prometheus 和模拟推理后端。准备平台依赖、PyYAML 和已核验发行包摘要的 `prometheus` 可执行文件。在仓库根目录将以下绝对路径替换为本机实际路径。缺少任一开关时测试跳过。

```bash
DI_LIVE=1 INFERSHUTTLE_TEST_PROMETHEUS=/absolute/path/to/prometheus \
  .venv-platform/bin/python -B -m unittest -v tests.test_platform_prometheus_live
```

测试从[单网关配置](../../deploy/observability/prometheus.yml)和[告警规则](../../deploy/observability/alerts.yml)生成临时副本，在隔离的时序数据库中检查实际抓取、查询和规则求值。每 500 毫秒抓取一次，每 250 毫秒求值一次。为缩短测试时间，副本中仅把下表两条告警的 `for` 调整为 2 秒，保留原表达式、严重级别及标签。

| 操作 | 通过条件 |
| --- | --- |
| 先放入错误密钥，再换成只读指标密钥 | Prometheus 目标显示 HTTP 401，`up` 从 0 恢复为 1。只读密钥无法访问模型和管理接口 |
| 完成流式推理，随后主动排空并恢复网关 | 读到成功请求和输出 token 计数。排空时写操作计数上升，模型就绪值为 0，`InferShuttleNoReadyPool` 保持静默 |
| 单独关闭模拟后端的负载指标，再恢复 | `InferShuttleMetricsStale` 从等待变为触发。期间仍能推理，出现 `fallback` 派发。恢复采集后告警解除 |
| 关闭模拟后端的健康响应，再恢复 | 网关仍可抓取，`InferShuttleNoReadyPool` 从等待变为触发。请求收到 503，失败原因是 `no_capacity`。恢复后告警解除，推理再次成功 |

所有连接限于 `127.0.0.1`。测试进程退出时清理子进程、临时凭据和数据库。此验收覆盖 Prometheus 内部告警状态，部署环境中的通知投递和跨 Pod 网络仍需单独验证。

## 在本机核对看板

在上一节的环境中再准备 [Grafana OSS 独立发行包](https://grafana.com/grafana/download?edition=oss)。校验发行包后解压，将 `INFERSHUTTLE_TEST_GRAFANA_HOME` 指到包含 `bin/grafana` 和静态资源的根目录。测试使用临时数据库、随机管理员凭据和单独的回环端口。

```bash
DI_LIVE=1 INFERSHUTTLE_TEST_PROMETHEUS=/absolute/path/to/prometheus \
  INFERSHUTTLE_TEST_GRAFANA_HOME=/absolute/path/to/grafana \
  .venv-platform/bin/python -B -m unittest -v tests.test_dashboard
```

[验收程序](../../tests/test_dashboard.py)对比 ConfigMap 与文件内容，再通过文件加载看板，向网关发起流式请求，并让 Grafana 代理所有面板的查询。在 Grafana 13.4.1 和 Prometheus 3.13.7 上，28 个面板的 43 条查询均成功执行，首个面板读到非零请求速率。按事件触发的序列可能没有样本，部署后应再核对时间范围、数据源的抓取间隔和目标实例。

[观测实现](../../infer/platform/observe.py) · [管理写入审计](../../infer/platform/audit.py) · [请求处理](../../infer/platform/chat.py) · [控制状态](../../infer/platform/runtime.py) · [告警用例](../../deploy/observability/alerts.test.yml)
