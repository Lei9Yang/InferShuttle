# 少一个推理池，还能按时完成多少请求？

[返回首页](../../README.md) · [多网关验收](fleet-resilience.md) · [故障演练](drill.md) · [验收清单](release-gate.md) · [演练代码](../../benchmarks/resilience/exercise.py) · [统计代码](../../benchmarks/resilience/report.py)

维护前，先用同一份请求到达计划测全池服务，再依次排空一个池，测其余池能交付多少。每次恢复并确认全池可用后才继续。这个实验回答的是**在给定流量下，最不利的一次计划下线会损失多少达标吞吐**。突然断线、首字后中断以及重试语义由 [`./di drill`](drill.md) 单独检查。

## 本机试跑

在仓库根目录执行。安装平台依赖后，演示只使用回环端口、一次性密钥、真实的 `./di serve` 子进程和两个模拟 SSE 后端，无需 GPU、模型、SSH 或外部服务。

```bash
./scripts/install.sh platform
./di resilience demo
```

模拟池 A 有两个槽位。B 只有一个，每次响应前等待 120 ms。客户端每秒发起 20 个请求，每阶段 30 短、10 长，沿用同一个种子及到达顺序。以下是一次使用独立前缀的本机运行，拒绝数和耗时会随主机调度变化。

| 可用池 | 短请求达标 | 长请求达标 | 共拒绝 | 全部尝试达标率 | 达标请求/秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A + B | 30/30 | 10/10 | 0 | 100% | 19.62 |
| 仅 B | 13/30 | 3/10 | 24 | 40% | 7.51 |
| 仅 A | 30/30 | 10/10 | 0 | 100% | 20.00 |

排空 A 后，余下的池完成了 16 条，全部按时。若只看成功响应，达标率会写成 100%。算上 24 条拒绝，实际只有 16/40。最后几条还要等待排空，达标吞吐约为健康时的 38.3%。**这是模拟后端的计数示例，无法推断任何 GPU 的容量。**

希望保留证据时，给每次运行一个新文件名。以下命令可离线复算，并分别保存测量与汇总。命令不会覆盖已有文件。

```bash
mkdir -p .run
./di resilience demo --output .run/demo-run.json
./di resilience analyze .run/demo-run.json --output .run/demo-report.json
```

## 在隔离测试服务上排空

仅在获得授权、独占的测试网关上使用 `run`。它会向模型发流，并修改该网关的池状态。先核对端口和后端归属，尤其留意本地端口是否转发到了生产服务。此工具无法从地址自动识别生产环境。

**`run` 要直连一个网关进程。** 请勿指定负载均衡器或多个 Pod 共用的 Service 地址。演练只调用单进程排空接口，无法证明其他网关已经停用该池。`/admin/status` 必须明确返回 `shared_pools: false`。启用共享池、缺少该字段或字段类型不正确时，工具在发送推理请求或管理写入前退出，返回 2。`--allow-remote` 不会绕过此项检查。若排空后发现管理范围或进程身份发生改变，工具停止后续阶段，保留维护状态待人工核查。仅在独占整个测试共享域时，使用[多网关验收命令](fleet-resilience.md)。

管理员密钥放在环境变量 `INFER_ADMIN_KEY`，业务密钥放在 `INFER_API_KEY`，两者必须不同。业务变量名可用 `--key-env` 指定。命令不接受明文密钥参数。下例假定网关只配置了两个池，均服务模型别名 `chat`，且测试团队已在环境中设置密钥。

```bash
mkdir -p .run
./di resilience run --isolated-test --admin-url http://127.0.0.1:14000 \
  --pools a,b --model chat --source inference \
  --hardware test-fleet --config-id model-v1-kv-v2 \
  --profile mixed --rate 5 --requests 160 --seed 17 --prefix-mode unique \
  --ttft-ms 500 --tpot-ms 30 --min-attainment 0.95 \
  --output .run/maintenance-5rps.json
./di resilience analyze .run/maintenance-5rps.json --require-slo
```

- `--admin-url` 为网关根地址。业务请求自动使用同一地址下的 `/v1`。默认只允许 `127.0.0.1` 或 `[::1]`，非回环地址必须同时使用 HTTPS 和 `--allow-remote`。客户端禁用环境代理和重定向。
- `--pools` 必须列出该测试网关的全部池，至少两个。启动时全部池必须就绪、未排空且无在途或排队请求。已处于排空状态的池不会被重新启用。
- `--hardware` 和 `--config-id` 是要写入报告的公开标签。请在变更模型版本、量化方式、拓扑、并行度、KV 预算或路由策略后更换标识。`--source inference` 由操作者声明，只有真实模型请求才应使用。仿真请写 `--source simulation`。
- `--short-input` 和 `--long-input` 指合成提示词的填充词数。模型分词后的长度见窗口的 `prompt_tokens_p95`。`--max-tokens` 控制输出上限。`--requests` 是每阶段的请求数，`N` 个池共执行 `N + 1` 个阶段。

## 先选定前缀复用条件

假设健康阶段的长请求都由 B 执行，接着排空 A。若逐字重发同一批输入，B 可能直接复用刚算过的缓存。此时看到的结果同时包含缓存预热效果。

- `demo` 和 `run` 默认使用 `--prefix-mode unique`。各阶段共用相同的长短顺序、输入规模、速率和输出上限，但在提示词开头使用独立的等长数字标识，减少跨阶段意外命中。这不会清空引擎缓存，也不保证不同数字的实际分词长度完全相同。
- 选择 `--prefix-mode replay`，同一随机种子会重放相同输入，适合观察重复访问。各窗口共用相同标识。比较时请分别报告两种模式，并核对模型实际报告的缓存用量。
- `analyze` 会拒绝混用两种模式、在独立模式复用标识或在重放模式更换标识。历史测量没有前缀标识时记作 `legacy`，只能按旧口径解读。

单入口和多入口都核对以下信息。出现矛盾时返回 `unknown`，不据此判断哪一侧性能更好。

- **生效策略**。一旦记录 `effective_strategy`，演练、每个阶段和每条请求必须齐全且相同。整份旧记录都没有该字段时，报告为 `null`，仅能追溯声明的配置标签。
- **入口身份**。同一入口的实例回执应完整并在各阶段保持一致。单入口旧记录全部缺回执时可按旧口径复算，多入口必须逐请求验证。
- **实际输入输出**。真实推理按相同种子和序号比较各阶段成功样本。输出长度必须相同。`unique` 输入最长与最短至多相差 2 个 token，`replay` 要求相同。内置混合模板还要检查[实际长短是否可区分](capacity.md#长短请求是否真的有差别)。拒绝和中断继续计为未达标。

## 如何读结果

客户端按固定间隔发起请求，前一条尚未结束也继续发。每条请求都进入分母。只有完整结束、具备用量和可测时序、首字延迟（TTFT）与后续平均每 token 耗时（TPOT）均达标，才计入分子。

| 字段 | 解释 |
| --- | --- |
| `windows.healthy`、`windows.without-a` | 全池和排空 A 的窗口。看 `attempts`、`met`、`counts` 和分短长的 `by_workload` |
| `attainment` | 达标数除以计划请求数。慢响应、拒绝、超时、断流、错误以及发生器丢弃都在分母内 |
| `goodput_rps` | 达标数除以实际窗口秒数。分母取“计划请求数 ÷ 到达率”和“最后请求结束时刻距窗口开始的时长”中的较大值，含尾部排空 |
| `n_minus_one` | 所有单池下线窗口中，分别取最低达标吞吐、最低达标率并标明下线的池。两项最差值可能来自不同窗口。按类别也分别统计 |
| `retained_fraction` | 最差达标吞吐除以健康达标吞吐。健康基线为零时无定义，返回 `null` |
| `transitions` | `serving_slots` 记录每阶段接流的池和槽位。`drain_ms` 从发出排空到确认隔离，`restore_ms` 从开始恢复到全池就绪。两者含轮询耗时，与 `windows.*.drain_ms` 的请求尾部排空时间分开 |
| `cached_tokens_observed` | 返回缓存计数的成功请求数。`cached_tokens_total` 和 `cache_hit_requests` 只汇总有计数的样本。未报告时为 `null`，不能解读为零命中 |

默认每窗口至少 30 条、每类至少 5 条，可用 `--min-requests` 和 `--min-per-workload` 调整。缺池、缺样本、源标签或到达计划不一致、服务未恢复、成功样本缺时序或用量、发流器丢请求、发流偏移 P95 高于 `--max-lag-ms` 均会给出 `status=unknown`、`n_minus_one=null` 和原因 `issues`。如果请求全部被拒且证据完整，达标吞吐为零。

默认退出码 0 表示测量完整，是否达标看 `meets_slo`。指定 `--require-slo` 后，只有真实推理来源、证据完整、健康及全部退化窗口的总体与各类达标率均达标才返回 0。未达标或证据不足返回 1，查看 `inference_gate` 区分 `fail` 和 `unknown`。参数错误或执行失败返回 2。中断返回 130。演示和外部导入的 `inference_gate` 始终为 `unknown`。

一次运行仅覆盖一个到达率，无法确定持续容量上限。需要判断不同负载时，预先确定多个速率，分别保存运行记录，重复验证并检查最近的失败档。相同输入在后续阶段可能命中前缀缓存，池间共享资源、限额、缓存预热和测试顺序也会影响结果。

## 已有测量与恢复

可直接导入 [capacity](capacity.md) 的逐请求 JSONL。每阶段恰好一个窗口，阶段名用 `healthy`、`without-a`、`without-b` 等，`--pool` 固定为同一服务标签。模型、硬件、配置、速率、种子、输入模板、长短顺序、请求数、超时和并发上限要一致。导入只重算数字，不验证现场排空是否发生。

```bash
./di resilience analyze healthy/samples.jsonl without-a/samples.jsonl \
  without-b/samples.jsonl --pools a,b
```

在线演练使用版本条件和随机维护标识。可使用管理员或已获所有测试池权限的 `maintainer`。排空后，恢复必须沿用本次排空回执中的版本和操作标识。即使发流中断、收到 Ctrl+C 或 SIGTERM，也要先确认同一进程、相同权限范围和维护归属、各池探测新鲜且无错误，并等待在途和排队请求结束。核对失败会阻止自动恢复。

若排空回执丢失，工具只核对原状态，不会拿新查到的版本去恢复。若恢复回执丢失，工具只读复查并停止，不重复写入，也不继续下一阶段。可查看原始记录的 `stages[].recovery` 与 `restored`，状态含义同[多入口恢复表](fleet-resilience.md#恢复与验收边界)，单网关没有 `shared_drain_cleared`。无法确认或进程被强制杀死时，请由管理员在私有环境检查 `/admin/status` 的 `draining`、`drain_owner` 和 `revision`，与测试负责人确认归属后再决定是否恢复。请勿公开原始响应。

[离线与异常测试](../../tests/test_resilience.py) · [真实 CLI 联调测试](../../tests/test_resilience_live.py)

```bash
DI_LIVE=1 .venv-platform/bin/python -B -m unittest tests.test_resilience tests.test_resilience_live
```
