# 按请求延迟评估容量与版本回归

当一个池在每秒 4 个请求时持续排队，单看成功响应的平均延迟会漏掉排队超时和拒绝。`./di capacity` 按预定时刻发起请求，记录每次尝试，算出在给定服务目标下**每秒真正达标的请求数**。结果供部署人员选择配置，命令不会调整线上权重、并发槽位或路由。

[返回首页](../../README.md) · [发流实现](../../benchmarks/capacity/probe.py) · [统计口径](../../benchmarks/capacity/report.py) · [回归判定](../../benchmarks/capacity/compare.py) · [本机故障演练](drill.md) · [单池下线演练](resilience.md) · [发布验收](release-gate.md)

## 先在本机验证

在仓库根目录执行。测试只启动回环 HTTP 模拟服务，检查 64 个正常请求和 64 个断流请求，再通过 `./di` 重新生成报告并验证三个退出码。多入口测试另外启动两个临时 `./di serve` 进程，检查一份 33 请求计划是否分别送达 17 和 16 次，并与两个后端收到的请求数核对。模拟服务使用固定用量，结果仅用于验证工具。

```bash
./scripts/install.sh platform
DI_LIVE=1 .venv-platform/bin/python -B -m unittest discover -s tests -p 'test_capacity*.py' -v
```

## 测一个池或整个网关

下面假设隔离测试网关监听 `127.0.0.1:14000`，已加载模型别名 `chat`，环境变量 `INFER_CHAT_KEY` 已保存租户密钥。每个速率单独发 40 次请求。请把硬件、配置版本和模型换成实际部署的公开标识，先确认测试端点和租户额度可用。

```bash
./di capacity run --base-url http://127.0.0.1:14000/v1 \
  --key-env INFER_CHAT_KEY --model chat --pool all \
  --hardware gpu-dp2 --config-id rev1 --phase healthy --source inference \
  --profile mixed --prefix-mode unique --rates 1,2,4 --requests 40 --seed 1 \
  --max-inflight 32 --timeout-s 30 --max-tokens 64 \
  --out .run/capacity/rev1
```

- **池的边界由访问路径决定。** `--pool all` 表示整个网关。要验证 A 池，改为直连 A 的 `/v1` 地址及其模型名，填 `--pool a`，按实际需要使用该池自己的凭据。也可以用只接入 A 的测试网关。`--pool` 和 `--phase` 都是记录标签，不改变选路，不注入故障。不能按网关分流比例反推单池容量。
- **标明测量来源。** 真实模型填 `--source inference`，模拟后端填 `--source simulation`。未指定时记为 `unspecified`。这是操作者对测试环境的声明，程序不会据此认证硬件。模拟数据与真实数据分开统计。
- **请求按固定速率到达。** 第 `i` 个请求的计划时间为 `i / rate` 秒，从零开始，无重试。达到并发上限时记为 `dropped`，后续请求继续按时调度。单请求超时覆盖建连和读取完整 SSE 流。每个窗口结束时等待最后一个到达间隔及所有在途请求。
- **长短顺序可复现。** `mixed` 中长请求数为 `max(1, requests // 4)`，其余为短请求。也可选 `short` 或 `long`。`--short-input 16` 与 `--long-input 512` 表示[合成提示词](../../benchmarks/workload.py)中的填充词数，实际 token 用量由服务返回。在一次多档运行中，每个窗口的种子递增 1。种子相同，长短请求的排列顺序相同。
- **运行边界。** 每次最多 100 个窗口、总计 100,000 次尝试，并发上限 1,024，每次请求的生成上限为 4,096 个 token。单个 SSE 响应超过 4 MiB 会中止。仅通过 `--key-env` 指定凭据的变量名，匿名测试可省略。HTTP 只接受 `127.0.0.1` 或 `[::1]`，远程使用可信的 HTTPS 地址或本地隧道。客户端禁用环境代理和自动重定向。样本不记录 URL、请求头、提示词、输出文本或异常正文，标签会原样保存。

## 同时测多个网关入口

负载均衡器可能把不同连接送往同一进程。需要确认每个网关实例都承接了请求时，按固定顺序传入 **2 到 32 个直接入口**。每个入口都应运行支持 `X-InferShuttle-Instance` 的 InferShuttle 网关并提供相同模型。以下示例假设两个测试进程监听不同的回环端口，两个租户密钥分别在 `CHAT_KEY_A` 和 `CHAT_KEY_B` 中。

```bash
./di capacity run \
  --base-url http://127.0.0.1:14000/v1 --key-env CHAT_KEY_A \
  --base-url http://127.0.0.1:14001/v1 --key-env CHAT_KEY_B \
  --topology-id chat-pair --pool all --model chat \
  --hardware gpu-dp2 --config-id rev1 --source inference \
  --profile mixed --rates 2,2 --requests 120 --max-inflight 32 \
  --out .run/capacity/pair-rev1
```

**示例中每个窗口共 120 次尝试，合计每秒 2 次。** 两个入口分别收到 60 次计划分配。单个计时器按全局序号 `seq` 发流，入口下标为 `seq % gateway_count`，因此奇数个请求会让前面的入口多分到一次。所有入口共用 `--max-inflight`，不会在丢弃、超时或重定向后把请求改发给另一个入口。

- `--topology-id` 是整组入口及其顺序的公开代号。变更入口集合或顺序时请更换代号。入口使用 `g0`、`g1` 等匿名名称。每个入口有独立的 HTTP 客户端。使用凭据时按 URL 顺序逐一传入 `--key-env`，共用同一凭据时重复传入同一变量名，匿名测试则全部省略。
- 多入口 URL 路径使用 `/v1`。提交前会拒绝重复来源、嵌入式凭据、查询参数和非回环明文 HTTP。客户端不跟随重定向。网关每次启动生成一个随机实例标识。工具只保存其指纹，不保存原始标识、主机地址或密钥。
- `gateway_scope=fleet` 表示此次测量覆盖多个直接入口。`by_gateway.g0` 等条目包含尝试数、状态、达标率、延迟、吞吐和嵌套的 `by_workload`。入口和类别的吞吐都以完整窗口时长为分母。`receipt_observed` 统计有效回执数，包括带回执的 429、503 等失败响应。`distinct_instances` 统计回执中的不同实例数。
- 只有每条尝试都有有效实例回执、同入口始终对应一个实例、各入口对应不同实例，才有 `gateway_verified=true`。同一进程的两个别名、入口后方轮换实例或请求未收到回执，都会产生 `gateway_unverified`。保留失败计数，停止确认容量。若某个入口没有覆盖全部负载类别，则出现 `gateway_workload_coverage`，可增加请求数后再测。
- 多入口与单入口单独统计。旧单入口整组没有回执时仍可复算，不能据此证明进程身份。只要出现过回执，同一次测试中各速率、各轮的入口都应完整回传且保持进程不变。换进程、轮次混用有无回执的记录会产生 `different_gateway_receipts`。回执不能证明进程共用同一份并发预算，另见[多网关演练](fleet-resilience.md)。

### 长短请求是否真的有差别

使用内置 `mixed` 模板且声明 `--source inference` 时，工具检查每个窗口及各入口。两类都有成功请求、且长类至少多填 5 个词时，长类实际 `prompt_tokens` 中位数应高于短类。若 16 词和 512 词的请求都只返回 33 个输入 token，工具以 `collapsed_mixed_inputs` 暂停确认容量，建议先排查截断和用量统计。

这是区分两类负载的最低检查，不要求一个词对应一个 token，也不能排除部分截断。填充量相差 4 词以内时，数字前缀的分词波动可能影响排序，跳过这一检查。模拟数据和其他模板也跳过。整类被拒时继续按失败计数。

## 控制前缀复用

例如先测全池，再撤下 A 池。若两轮逐字发送相同的提示词，第二轮可能复用第一轮留下的 KV 缓存，掩盖撤池造成的吞吐损失。对照时先确定两轮是否应该复用相同内容。

| 参数 | 对照方式 |
| --- | --- |
| `--prefix-mode unique`，默认 | 每个窗口独立生成随机的 `prefix_id`，跨运行也重新生成。用它和请求序号在首个用户消息开头生成固定 18 位十进制记录号，不取用户、主机或时钟数据。仍按原种子排列长短请求，填充词数和生成上限保持一致 |
| `--prefix-mode replay` | 用种子确定 `prefix_id`。相同模板、种子及负载参数生成逐字相同的请求。用于评估重复访问时，在各配置上先用同一组参数分别预热，再用相同种子测量，预热结果单独存放 |

**前缀变化不能证明缓存已清空。** 系统提示、聊天模板或分词后的公共块仍可能被复用。`replay` 也不能保证已经命中，实际情况取决于路由、驱逐和后端缓存策略。用 `prompt_tokens_p95` 和 `completion_tokens_p95` 检查实际 token 量。等长十进制标识保证相同的文本宽度，不保证每种分词器产生完全相同的 token 数。

每行的 `cached_tokens` 优先读取 `usage.prompt_tokens_details.cached_tokens`，也兼容 `usage.cached_tokens`。服务返回 0 表示观测到零个缓存 token，缺失、非法或超过输入 token 数时记 `null`。报告按成功请求统计 `cached_tokens_observed`，并只在有观测的请求中合计 `cached_tokens_total` 和统计正数请求 `cache_hit_requests`。例如 40 个成功请求中只有 2 个返回该指标，值为 0 和 5，则上述三项分别为 2、5、1。完全没有观测时后两项为 `null`。缺少缓存计数不会单独造成延迟目标不可测。

## 读懂报告

`--out` 必须指向新目录。`samples.jsonl` 每个计划请求一行，`report.json` 包含 `schema_version=1`、`policy`、`windows` 和 `capacity`。命令成功表示完成了测量，是否达标以报告为准。

| 字段 | 口径 |
| --- | --- |
| `counts` | `ok` 要求 HTTP 200、有效的 `finish_reason`、SSE 结束事件 `[DONE]` 以及正常传输结束。与[网关流式协议](../../infer/platform/protocol.py)共用校验逻辑。`rejected` 包含 429 和 503，`interrupted` 表示 200 后断流或事件格式错误。另计 `timeout`、`error` 和客户端 `dropped` |
| `ttft_ms_p95` | 从客户端开始提交 HTTP 请求到首个非空内容或推理增量的时间。角色事件不计。取成功且有首字计时的请求 |
| `tpot_ms_p95` | 单请求末次与首次内容事件的间隔除以 `completion_tokens - 1`，再在可完整计量的成功请求中取 P95。SSE 合并事件会影响结果，这个值描述客户端看到的生成节奏 |
| `unknown` | 成功流缺少输入或输出用量、仅生成一个 token、只有一次有效增量或缺少计时。未知请求计入总尝试数，不计入达标数，不从 SSE 分片数猜 token 数 |
| `lag_ms_p95`、`lag_ms_max` | 已发请求的实际提交时间减计划时间。这里的提交时间在进入 HTTP 客户端前采集，连接池等待和网络耗时包含在首字时间内 |
| `duration_ms`、`drain_ms` | 窗口时长取 `尝试数 / 目标速率` 和最后请求结束时间的较大值。超出计划窗口的部分为排空时间 |
| `attainment`、`miss_rate` | 同时满足 TTFT 和 TPOT 的请求占全部尝试的比例及其补数。`rejection_rate` 和 `interruption_rate` 也使用全部尝试作分母 |
| `goodput_rps`、`throughput_rps` | 达标数和成功数分别除以含排空时间的窗口秒数。`by_workload` 按类别拆开，每类仍使用同一窗口时长 |

例子中，若按每秒 4 次发出 40 次尝试，最后一个请求在第 12 秒结束，38 次达标、1 次拒绝、1 次断流，达标率为 95%，排空时间为 2 秒，达标吞吐为 38 ÷ 12 ≈ 3.17 请求/秒。还要查看长短请求各自的达标率。

P95 使用最近秩法，取从小到大排列后的第 `ceil(0.95 × 样本数)` 项。默认单请求目标为 TTFT ≤ 500 ms、TPOT ≤ 15 ms。窗口至少 30 次尝试，整体和各类达标率都要达到 95%，多入口模式还要求每个入口及其各类请求分别达标，各自的发流延迟 P95 都不得超过 50 ms。缺少负载信息、未知计量、客户端丢弃或请求配置错误都会使窗口失去资格，原因见 `reasons`。

`capacity` 按入口范围、拓扑代号、入口数量、来源、池、模型、硬件、配置、故障阶段、负载类别、前缀模式、输入模板与分布、并发上限和超时分组。按目标速率由低到高检查，同档重复窗口全部合格才取其中最低达标吞吐。一旦遇到失败档位停止向上确认，`blockers` 给出这一档的失败窗口及原因。已通过档位中的最大保守值写入 `verified_goodput_rps`，证据窗口见 `windows`。没有可用证据时为 `status=unverified` 和 `null`。该下限仅描述本次负载与环境下的观察值，不能保证未来容量。

## 离线重算与版本检查

```bash
./di capacity report .run/capacity/rev1/samples.jsonl \
  --ttft-ms 500 --tpot-ms 15 --min-attainment 0.95 \
  --min-requests 30 --max-lag-ms 50 \
  --out .run/capacity/rev1/recomputed.json

# 更换待测配置，保持其他参数相同，将上面的 run 改用 rev2 和新输出目录
./di capacity compare .run/capacity/rev1/report.json \
  .run/capacity/rev2/report.json --tolerance 0.05
```

`report` 可以接收多份 JSONL，每个窗口的 `window` 标识必须唯一。`compare` 匹配入口范围、入口数量、拓扑代号、来源、模型、池、硬件、阶段、策略阈值、请求速率、输入分布、请求顺序与种子、前缀模式、并发及超时。允许 `config_id` 和窗口名变化。可以通过 `--rates 2,2` 在同一速率执行两个独立窗口，默认种子分别为 1 和 2。重复实验在基线与候选配置间要保持一一对应。

`plan_id` 包含前缀模式、模板版本、种子和有序负载形状，省略随机窗口标识。`unique` 模式下独立窗口复用同一 `prefix_id` 会被拒绝，`replay` 模式按种子检查标识。旧版 v1 样本缺少这两个字段时记为 `legacy`，可以单独复算，不能与新模式配对。

| 退出码 | 使用方式 |
| --- | --- |
| `0` | 候选配置的所有窗口均达标，且整体、各负载类别、每个入口及其分类均通过回归检查 |
| `1` | 任一候选窗口未达标，即使基线同样未达标也失败。整体或某类别出现下列任一退化也失败，包括达标吞吐相对下降超过 5%、TTFT / TPOT P95 相对增加超过 5%、达标率下降超过 5 个百分点。上述为默认容差 |
| `2` | 证据不足或无法比较，例如基线没有可用成功样本、投递延迟过大、计量缺失、同计划重复匹配、负载或 SLO 不一致。检查输入后重测 |

## 接入自己的演练

`from benchmarks.capacity import run_window, summarize, compare` 可直接复用。`await run_window(client, ...)` 接受调用方管理的 `httpx.AsyncClient`，关键字与 `run` 参数对应，单次传 `window` 和 `rate`。请求明细可交给 `summarize(rows)`。[多池故障演练](resilience.md)可按 `healthy`、`without-a`、`without-b` 分窗，保持负载和种子相同，使用 `./di resilience analyze` 比较撤池前后表现。

多入口调用时使用 `await run_window(gateways=[(client_a, url_a), (client_b, url_b)], topology_id="chat-pair", ...)`，省略单入口的 `client` 和 `base_url`。请为每个地址分别创建独立的 `httpx.AsyncClient`，显式设置 `trust_env=False` 并在调用结束后关闭。明细按行记录 `gateway_scope`、`gateway_count`、`gateway_policy`、`topology_id`、`gateway_index` 及 `gateway_fingerprint`，离线复算会逐行验证分配规则和计数。管理端可用 `gateway_fingerprint(instance_id)` 核对受测实例。

持续发流时可传同步回调 `on_start(start_monotonic)` 和 `on_response(seq, response)`。前者收到单调时钟起点，单位为秒。后者可在内存中关联请求 ID，避免在回调里读取响应正文或执行阻塞操作。测量结束后，可用 `benchmarks.capacity.report.request_stats(rows, seconds, policy)` 对非空的已验证行子集按故障阶段切片。此时需要显式给出统计时长，切片结果只描述该阶段，容量确认仍使用完整窗口。

自定义导入时，每个 JSON 对象对应一次尝试。以下仅展示一行的格式，分析完整窗口还需余下各行。

```json
{"schema_version":1,"source":"simulation","prefix_mode":"unique","prefix_id":"123456789012345678","cached_tokens":null,"window":"trial-1","pool":"a","model":"chat","hardware":"gpu-dp2","config_id":"rev1","phase":"healthy","profile":"short","workload":"short","rate":4,"planned_count":40,"seq":0,"planned_ms":0,"sent_ms":1,"end_ms":130,"outcome":"ok","status":200,"input_size":16,"max_tokens":64,"seed":1,"timeout_s":30,"max_inflight":32,"prompt_tokens":48,"completion_tokens":3,"ttft_ms":80,"tpot_ms":12}
```

`seq` 必须从零连续递增。计划、提交、结束时间均为窗口起点后的毫秒数，TTFT 从提交起算。客户端丢弃时 `sent_ms` 填 `null`，没有的用量与延迟也填 `null`。`template_id` 可标识自定义模板版本。旧的闭环压测、只有汇总表的历史报告或缺少完整到达计划的日志不能直接证明固定速率下的可用容量。
