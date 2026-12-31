# 用服务实测决定一次改动能否推广

[返回首页](../../README.md) · [发布预检样例](../../benchmarks/release_gate/preflight.example.toml) · [预检实现](../../benchmarks/release_gate/preflight.py) · [算子验收清单](../../benchmarks/release_gate/reference.toml) · [离线测试](../../tests/test_release_gate_preflight.py)

同一个传输设置，可能让 1K 请求更快，也可能让 4K 请求更慢。发布前先列出必须守住的流量，再逐档检查有效输出、延迟和达标吞吐。任何一档的损失都不能用另一档的增益抵消。

| 退出码 | 状态 | 如何处理 |
| --- | --- | --- |
| 0 | `pass` | 此次声明的所有档位都通过，可进入下一项发布检查 |
| 1 | `block` | 检出了明确的错误或超限，保留现有配置，检查失败档位 |
| 2 | `inconclusive` | 缺对照、样本不足、环境不一致或证据有缺口，补齐证据再评估。命令行参数错误也返回 2 |

先看总状态。有明确阻断项时，总状态为 `block`，同时保留其他档位缺失的证据。两个验收命令用 Python 标准库读取本地文件，无需在线推理环境，均不会发送推理请求、切换流量或自动发布。下面另列的容量采集和撤池命令需要安装平台依赖。

## 发布前检查一个候选版本

在项目根目录执行。仓库只附清单样例，下面第一条命令**应返回 2**，提示缺少实测文件。准备本次发布的实测后，再用第二条命令验收。

```bash
./di release-gate preflight --plan benchmarks/release_gate/preflight.example.toml --candidate chat-build-18
./di release-gate preflight --plan .run/release.toml --candidate chat-build-18 --json
```

把[样例清单](../../benchmarks/release_gate/preflight.example.toml)复制为 `.run/release.toml`。先固定两侧部署标识、同一模型与硬件、完整池列表、速率和待改组件。在 CI 中让 `--candidate` 取自待发布版本，跟清单及两组候选测量交叉核对。建议用能定位构建、权重和脱敏配置的唯一标识。目录内容摘要与管理员看到的网关修订号各自反映不同状态，都不能单独代表部署版本。

每次预检都要求至少两个能独立承接同一模型的服务池。一个完整的 Prefill/Decode 部署只算一个池，两端各自无法完成一次请求。单池部署可以先做容量或算子对照。

- **默认单网关**。直连一个测试进程，撤池时使用 `shared_pools=false`。原清单和单网关记录无需添加入口字段。
- **多个网关共用推理池**。用[多网关清单](../../benchmarks/release_gate/preflight.fleet.example.toml)显式声明范围、入口数和拓扑标签。所有测量直连各进程。每个入口单独测试后相加，或者只压一个负载均衡地址，均不足以验证共同容量。

单入口记录若已有实例回执，也会核对每轮和每个撤池阶段。候选容量与撤池必须指向同一进程，或两份旧记录均无回执。旧版容量可来自另一进程。演练只要记录过 `effective_strategy`，所有阶段、请求与演练声明均须一致。另查[混合请求的实测长度](capacity.md#长短请求是否真的有差别)，防止同一处截断同时改变所有对照。

| 默认输入，相对于清单目录 | 需要什么 |
| --- | --- |
| `baseline/samples.jsonl`、`candidate/samples.jsonl` | [容量测试](capacity.md)两次独立的 `capacity run` 原始逐请求记录，统一 `--pool all --phase healthy --source inference`。每一侧仅变更对应版本和入口 |
| `resilience.json` | 候选版本的原始 `--output` 文件。[单网关](resilience.md)用 `resilience run`，[多入口](fleet-resilience.md)用 `resilience fleet`。保留所有阶段的请求、接流槽位、排空与恢复回执 |
| `operators.toml` | 仅在 `changes` 包含 `pd` 或 `agent` 时需要。按下面的算子流程采集，并绑定本次版本 |

### 单网关采集

以下命令会实际发压并在隔离的候选测试网关上依次摘池。仅在已经准备好两个独立的测试环境、实际推理后端、租户凭据 `INFER_API_KEY` 及不同的管理员凭据 `INFER_ADMIN_KEY` 时运行。两侧使用同一测试负载，示例把旧版与候选分别监听在本机 14001 和 14002 端口。将示例名称替换成实际部署标识，使用新的输出目录。不要把生产网关用作摘池测试。

```bash
./di capacity run --base-url http://127.0.0.1:14001/v1 --key-env INFER_API_KEY \
  --model chat --pool all --hardware two-gpu --source inference --config-id chat-build-17 \
  --prefix-mode unique --rates 2,2 --out .run/baseline
./di capacity run --base-url http://127.0.0.1:14002/v1 --key-env INFER_API_KEY \
  --model chat --pool all --hardware two-gpu --source inference --config-id chat-build-18 \
  --prefix-mode unique --rates 2,2 --out .run/candidate
./di resilience run --isolated-test --admin-url http://127.0.0.1:14002 \
  --model chat --pools a,b --hardware two-gpu --source inference --config-id chat-build-18 \
  --prefix-mode unique --rate 1 --output .run/resilience.json
```

### 多网关采集

以下为两个隔离环境的示例，旧版用 14001、14002，候选用 14003、14004。两个候选网关加入同一个测试用共享池域，配置 `shared_pools=true`。清单的 `gateway_scope="fleet"`、`gateway_count=2`、`topology_id="chat-pair"` 必须与采集一致。按入口顺序传各自的凭据变量名。请先确认测试域和所有后端均独占，演练会改变**整个测试域**的排空状态。

```bash
mkdir -p .run/pair
cp benchmarks/release_gate/preflight.fleet.example.toml .run/pair/release.toml
./di capacity run --base-url http://127.0.0.1:14001/v1 --base-url http://127.0.0.1:14002/v1 \
  --key-env OLD_API0 --key-env OLD_API1 --topology-id chat-pair --model chat --pool all \
  --hardware two-gpu --config-id chat-build-17 --source inference --requests 120 \
  --rates 2,2 --out .run/pair/baseline
./di capacity run --base-url http://127.0.0.1:14003/v1 --base-url http://127.0.0.1:14004/v1 \
  --key-env API0 --key-env API1 --topology-id chat-pair --model chat --pool all \
  --hardware two-gpu --config-id chat-build-18 --source inference --requests 120 \
  --rates 2,2 --out .run/pair/candidate
INFER_ADMIN_KEY="$ADMIN0" ./di admin --base-url http://127.0.0.1:14003 fleet-status
```

核实共享域、池和空闲状态后，将本次 `fleet-status` 返回的 `revision` 赋给 `FLEET_REVISION`。勿使用单进程的 `status` 修订号。候选容量采集后保持进程和入口顺序不变。

```bash
./di resilience fleet --isolated-test --fleet-revision "$FLEET_REVISION" \
  --base-url http://127.0.0.1:14003/v1 --base-url http://127.0.0.1:14004/v1 \
  --key-env API0 --key-env API1 --admin-key-env ADMIN0 --admin-key-env ADMIN1 \
  --topology-id chat-pair --model chat --pools a,b --hardware two-gpu \
  --config-id chat-build-18 --source inference --requests 120 --rate 1 \
  --output .run/pair/resilience.json
./di release-gate preflight --plan .run/pair/release.toml --candidate chat-build-18 --json
```

每窗 **120 次总尝试**按序号轮询两个入口，每个入口 60 次。`--rate 1` 表示全体入口每秒合计 1 次。每窗逐入口、逐入口中的长短类别分别检查达标率、达标吞吐、拒绝及中断，默认每类至少 5 条。入口越多，越需要增加每窗的样本量。任一入口样本不足返回 `inconclusive`。

预检按服务端回执重算 `gateway_instances`。旧版可以使用另一组进程。候选容量与撤池演练中的每个入口都要绑定同一进程，且各入口必须互异。演练另查同一共享域、池清单、每个进程对排空与恢复的确认。两个地址实际指向同一进程、缺任一请求的实例回执、采集中途换进程、缺恢复确认，均不能放行。完整回执下某一入口长请求失约，即使全局达标也会阻断。

验证范围只覆盖这些直连进程、指定顺序和本次速率下的稳态。预检不计负载均衡器开销，不为切换耗时设上限，也无法证明声明之外没有其他客户端或网关。切换中的在途请求另见[故障演练](drill.md)。[本机串联测试](../../tests/test_release_gate_fleet_live.py)仅用模拟后端检验链路，始终保留 `simulation` 来源，预检预期返回 2。

### 怎样避免重复请求把缓存预热

旧版、候选各自来自一次独立的 `capacity run`，每批窗口 ID 的前 12 位相同，末尾序号从 0 开始。预检禁止混拼多批窗口，也不允许把同一批分别当作对照和候选。使用相同种子能保持长短请求顺序与输入规模。提示词是否相同，另由 `[workload]` 下的 `prefix_mode` 决定。

- **默认 `unique`。** 每个容量窗口、每个撤池阶段使用不同的随机前缀标识。样例中旧版两窗、候选两窗、正常与两个摘池阶段共 7 个标识，必须全部不同。这样能减少先进行的实验给后续测量预热提示词的机会。
- **显式 `replay`。** 要研究重复前缀复用，将清单和三条采集命令一起切换到 `replay`。相同种子会重放相同的提示词。实验顺序和缓存预热仍会影响结论。禁止混用两种模式，缺少前缀信息的旧记录不能用于正式预检。

前缀策略描述发送方式，真实缓存命中以服务返回的用量为准。JSON 中的 `capacity_runs` 记录两批容量标识，`prefixes` 分窗口记录前缀标识、有缓存计数的成功请求数 `cached_tokens_observed`、这部分请求的缓存 token 总数和命中请求数。无观测时后两项为 `null`。不能据此断言缓存命中为零，也不能仅凭 `replay` 推断缓存已经预热。

### 会拦住哪些问题

- **没有可信对照。** 即使两侧恰好缺少同一轮，仍会按清单要求补齐。版本相同、共用同一测量窗口、来源为模拟或导入、模板指纹或到达次序不同、长短负载形状变化、样本不足、发压延误和用量不可计量都不能通过。预检从逐请求记录重算容量和撤池结果，单独提供写着 `pass` 的摘要无效。
- **通过缩短请求或回答提高吞吐。** 旧版容量和每个撤池阶段均对照候选容量中相同种子、相同序号的成功请求。`unique` 输入默认允许相差 2 个 token，`replay` 输入严格相等。实际输出长度默认相等。`[limits]` 下的 `max_prompt_token_delta` 和 `max_output_token_delta` 可调，偏差还须不超过候选对应长度的 10%。例如 4 个输出 token 只允许差 0 个。若撤池时把 523 个输入 token 换成 22 个，即使所有阶段互相吻合，仍为 `inconclusive`。`metrics.token_comparison` 记录匹配数、无法匹配候选成功请求的条数与输入输出最大偏差。拒绝和中断继续计入达标率分母，不要求它们返回 token 用量。内容质量需另做业务回放。
- **两边都慢。** 默认每个速率至少 2 轮，样例的 `rates = [2, 2]` 对应两个 2 请求/s 窗口，种子依次是 1 和 2。候选每轮整体和长短类别都要满足绝对目标，还要通过与旧版逐轮、逐类的[相对回归检查](capacity.md)。`limits.max_regression = 0.05` 对延迟、达标吞吐表示相对 5%，对达标率表示 5 个百分点。
- **靠拒绝或拖长排空换取较低延迟。** 以声明的业务类别各自计算。样例限制拒绝率最多 1%、流式中断为零，达标吞吐至少达到这类计划到达率的 90%。40 条请求中若有 10 条长请求，1 条长请求被拒绝，整体达标率仍可能有 97.5%，长请求达标率只有 90%，无法通过默认 95% 目标。
- **撤池后服务不足。** 预检要求所有计划阶段都完成、每个被摘池都已恢复、`inference_gate=pass`，并且在各阶段再次检查拒绝率、中断率和达标吞吐。样例的 `withdrawal_rate = 1` 只验证 1 请求/s 下的正常与逐池排空后稳态，不能推断掉线瞬间的在途流损失或最大可承载速率。

路径可以在清单的 `[files]` 里用 `baseline`、`candidate`、`resilience` 和 `operators` 覆盖。可在顶层增加带时区的 TOML 日期时间 `expires_at`，超过预定有效期后暂停。JSON 的 `checks` 按检查项列明结论，`sha256` 记录读到的原始容量与撤池文件摘要，便于对照归档。来源和版本由采集方声明，预检能检查一致性，无法独立鉴定物理设备。请在受信任环境采集并保留回执。

### 当改动涉及跨机 KV 或 Agent KV

每次预检都检查容量和撤池。把 `changes = ["gateway"]` 改为实际涉及的组件，例如 `["gateway", "pd"]` 或 `["agent"]`。保留相应的算子清单与 CSV，再在 `operators.toml` 末尾加入本次发布对应的信息。

```toml
[release]
baseline = "chat-build-17"
candidate = "chat-build-18"
model = "chat"
hardware = "two-gpu"
source = "inference"
```

五个字段必须与本次实测相符。历史样例、缺少绑定或缺少对应服务表时不会放行。每个服务同一版本内也要保留真实配对对照。不同模型、不同硬件的 PD 与 Agent 分开验收。可在 `release.toml` 的 `[operator_policy]` 中用下方参数的下划线形式配置算子门槛，例如 `min_rounds = 6`。算子参数名中的 `pct` 使用百分数，`5` 表示 5%。

## 单独复核算子和 Agent 的服务表现

```bash
./di release-gate
./di release-gate --suite pd --json
./di release-gate --suite agent --min-pairs 24
```

在仓库根目录用 Python 3.11 及以上运行。默认检查仓库中的历史服务实验，无需 GPU、SSH、在线服务或第三方依赖。**默认返回 1 是预期结果。** 这些记录用于演示如何拦下有回退的改动，当前代码和生产部署仍需各自的实测。指定 `--suite pd` 或 `--suite agent` 时，结论仅覆盖所选实验。

## 默认清单为什么阻止推广

| 服务对照 | 负载 | 候选相对对照的变化 | 判定 |
| --- | --- | --- | --- |
| 默认 Fused → Fused 224 | 1,024 输入、最多 256 输出，5.507365 请求/s | 首字 P95 −29.69%，达标吞吐 +45.80%，达标数 69 → 88，分母各 160 | 阻断。候选的逐轮首字 P95 中位数 1,307 ms，仍超过 500 ms 预算 |
| 同一传输改动 | 4,096 输入、最多 128 输出，15.53733 请求/s | 首字 P95 +7.63%，达标吞吐 −15.77%，仅 1/4 轮吞吐更好 | 阻断。尾延迟和达标吞吐均退化 |
| 普通请求 → Agent KV | 工具等待期间无竞争，12 对 | 两组都重算 88 个 token，恢复首字 +14.03%，整任务 +1.25% | 阻断。恢复首字明确变慢，整任务区间跨越 1% 容忍线 |
| 同一 Agent 改动 | 工具等待期间分 28 批完成 56 条后台请求，12 对 | 重算 7,960 → 88 个 token，恢复首字 −85.61%，整任务 −2.71% | 该档通过。整任务平均节省约 712 ms，包含工具等待时间 |

**跨机 KV** 使用双机各一张 RTX PRO 5000 72 GB、Qwen3-0.6B BF16、Dynamo 1.8.0、vLLM 0.35.0、NIXL 1.5.2 与 UCX TCP。`stock` 和 `fused` 都用项目的 CUDA 融合页搬运、一次整批读取。候选显式设置 UCX 线程池门槛为 224 个描述符。结论只覆盖这个配置差异，不能归为分块或单个 CUDA 内核的收益。第 11–14 轮每档每组各 40 条，逐轮重启。这批记录早于后续错误清理改动。详见[服务报告](../ops/kv.md)、[逐轮两组指标](../ops/summary/pool-service-rounds.csv)和[同轮配对](../ops/summary/pool-paired-rounds.csv)。

**Agent KV** 使用同机两张 RTX PRO 5000 72 GB、Qwen3-8B BF16、同版 Dynamo、vLLM 和 NIXL，另用 KVCR 0.2.1。选择 Linux 直连的 `headroom`，每副本 139,776 个 GPU KV token，关闭额外探测，由 Dynamo 自主选卡。`native` 在同一部署绕过会话控制，`agent` 启用保护和补取。56 条是回放的背景流量，不能用作线上启用阈值。

即使 `waves56` 一档通过，[整个配置](../cluster-kv/natural/headroom/totals.json)仍有 `transport_reconciled=false`。另一个 `busy` 样本里原生提示 123 页，只提升了 70 页。答案正确，但没有达到严格的传输核验条件。命令会保留这项全组风险。查看[自主路由报告](../cluster-kv/natural/README.md)、[配对结果](../cluster-kv/natural/overview.csv)与[尝试和成功数](../cluster-kv/natural/headroom/summary.csv)。

## 在新结果上使用

1. **回放前固定范围。** 将[清单](../../benchmarks/release_gate/reference.toml)复制到自己的实验目录，填写两边实际的 `control_context` 和 `candidate_context`。建议使用包含模型、权重版本、运行时、GPU、网络、缓存状态和负载计划的环境标识，剔除唯一待测变量。两边必须相同。预先确定对照、候选、轮次、档位及验收阈值。只对一种服务做实验时，保留对应的表和 `schema = 1`，运行时明确指定 `--suite`。
2. **从配对实验导出。** 采用[双机重放](../ops/reproduce.md)中的 `benchmarks.ops.reproduce pool`，或[自主路由重放](../cluster-kv/natural/reproduce.md)中的 `natural_report` 和 `natural_explore`。保留同组同输入的真实对照，勿拼接不同批次的结果。Agent 回放需记录两副本真实容量，以便导出的 `overview.csv` 包含 KV 预算。
3. **绑定本次导出的文件。** `directory` 相对于清单所在目录。PD 指向包含 `pool-service-rounds.csv` 和 `pool-paired-rounds.csv` 的目录。Agent 指向包含 `overview.csv` 和配置子目录的目录，子目录中需有 `summary.csv` 和 `totals.json`。把实际文件的 SHA-256 填到各自的 `sha256` 表，子目录名与 `profile` 一致。摘要用于检出意外换表，不能独立证明环境标识真实，保留采集日志供核查。
4. **验收并留档。** 下例只评估新的双机结果。将环境信息、验收清单、原始导出和 JSON 结论保存在同一批次。本地分析结束后按自己的流程复核，勿提交含私人环境信息的材料。

```bash
shasum -a 256 .run/pool-tables/pool-{service,paired}-rounds.csv
./di release-gate --plan .run/campaign.toml --suite pd --json > .run/decision.json
```

JSON 的 `studies` 记录对照、候选、环境和摘要，`policy` 记录实际阈值。每个 `cases[]` 包含 `metrics`、`blockers` 和 `missing`，顶层 `missing` 另列跨档位的缺口。遇到缺文件、摘要变化、重复轮次、没有配对基线、零基线达标吞吐、非有限数或统计口径冲突，不会静默丢掉该档。

## 指标和可调门槛

| 参数 | 默认值 | 用途 |
| --- | ---: | --- |
| `--min-rounds` | 4 | 每档 PD 至少几轮独立配对，不能用单轮的请求条数替代 |
| `--min-pairs` | 12 | 每档 Agent 最少任务对数，仍需有效的配对区间 |
| `--max-regression-pct` | 5 | PD 的首字、逐 token 延迟和达标吞吐，以及 Agent 恢复首字的相对损失上限 |
| `--max-task-regression-pct` | 1 | Agent 整任务耗时的相对损失上限 |
| `--ttft-budget-ms`、`--tpot-budget-ms` | 500、15 | PD 候选各轮 P95 的中位数上限，单位 ms |

- **PD** 先查输出长度和摘要、失败数、轮次、输入、输出上限和到达率。每轮用成功且 TTFT ≤ 500 ms、TPOT ≤ 15 ms 的请求数除以包含排空的块时长，复核原表达标吞吐。调整验收预算不会重算历史逐请求达标数。百分比取同轮 `(候选 / 对照 − 1) × 100` 的中位数，不能拿两列中位数直接相除。JSON 同时报变化范围和胜轮数。四轮足以演示规则，无法说明跨机器的长期稳定性。
- **Agent** 分别看恢复首字与含控制调用、工具等待的整任务均值。报告的 95% 配对重采样区间使用“对照减候选”的节省毫秒数。以对照均值乘容忍比例并取负作为下限。区间整体低于下限时阻断，跨线则证据不足。还会核对入口、额外探测、缓存容量、成功任务、租约交付及最终清理。回放对少于 12 对的场景不生成区间，单独调低 `--min-pairs` 无法补足证据。

这些结论只针对清单中的工作负载。线上准入容量、单侧故障存活能力和流式请求中断语义需要另外验证。
