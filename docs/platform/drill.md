# 本机故障演练

在笔记本上启动真实的 `./di serve`，用两个可控的 OpenAI 兼容 HTTP 后端模拟模型池。所有推理请求都从网关进入，演练用客户端响应、后端计数和管理状态交叉核验结果。

[返回首页](../../README.md) · [演练入口](../../benchmarks/drill/cli.py) · [模拟后端](../../benchmarks/drill/backend.py) · [验收测试](../../tests/test_drill.py)

| 想验证的问题 | 命令 |
| --- | --- |
| 两个入口共用一个池，能否安全维护和回收失联入口的槽位？ | [`./di drill fleet`](#双网关维护与崩溃恢复) |
| 单个网关遇到过载、指标过期和断流时怎样响应？ | [`./di drill`](#单网关故障演练) |
| 流量持续进入时，故障窗口损失了多少请求？ | [`./di drill transition`](transition.md) |

## 运行条件

在仓库根目录执行。安装依赖需要可用的软件源，安装完成后可离线运行。

```bash
./scripts/install.sh platform
```

所有进程只在 `127.0.0.1` 监听临时端口，演练自动生成配置和密钥，不需要 SSH、Kubernetes、GPU 或模型文件。完成、检查失败、按 Ctrl-C 或收到 SIGTERM 时，演练会关闭本次创建的进程并清理临时目录。为每个模式选择独立的 `--out` 目录，复用目录会替换其中的 `report.json`。

## 双网关维护与崩溃恢复

另需本机已安装的 `valkey-server` 或 `redis-server` 可执行文件。命令优先从 `PATH` 寻找 Valkey，也可以用 `--server` 指定可信程序的绝对路径。演练单独启动一个带随机密码、关闭持久化的临时实例，不接受数据库连接地址，也不会复用已有服务。

```bash
./di drill fleet --out .run/drill-fleet
cat .run/drill-fleet/report.json

# 程序不在 PATH 时改用绝对路径
./di drill fleet --server /absolute/path/to/valkey-server
```

两个独立网关连接相同的 A、B 两个池，每池只有一个槽。演练让 B 上报较长队列，两个入口都会优先尝试 A。按顺序观察以下行为。

1. **两个入口只共享两个名额。** 运行 [`./di fleet-check`](check.md) 确认两个入口对共享池的状态一致。入口一在 A 上收到首个内容块后保持连接，入口二的请求进入 B。第三个请求收到 429，两个模型池都没有多接单。
2. **跨入口排空。** 放行 B 后，从入口二排空 A。此时 `fleet-check --resume-pool a` 因 A 仍有在途请求而拒绝恢复。入口一的新请求转到 B，A 继续完成原来的流并发出 `[DONE]`。
3. **拒绝错误恢复。** 让 A 的探针失败，验证恢复预检不通过。直接调用恢复接口也会返回 409，排空标记和共享版本均保持不变。待两个入口都确认 A 健康，再对同一版本预检并恢复，最后检查两个入口已经同步新版本。
4. **持有槽位的进程突然消失。** 仅在入口二本地暂停 B，让它只能申请 A。入口一持有 A 的槽位并已返回首块时，强制结束本次创建的入口一。旧流中断，入口二在租约有效时收到 429。待共享槽位及预留 token 回收后，入口二经 A 返回完整流。

七个 `PASS` 对应报告 `steps` 的七项检查。重点看 `unsafe-resume.revision_unchanged`、`gateway-loss.overflow` 和 `lease-recovery.observed_reclaim_ms`。后者从发出终止信号计到入口二观察到租约回收，包含轮询误差。演练配置的租期为 1.2 秒，从发放或最近续期算起。**租约到期只说明共享名额可再次分配，不能证明模型已经停止计算。** 演练会显式放行被暂停的模拟后端。

退出码 0 表示通过，1 表示启动或检查失败，2 表示参数有误或找不到服务端程序。成功或检查失败的报告均不记录端点、密钥或原始请求。模拟结果标注为 `source=simulation`，实际部署请另做[多入口撤池容量评估](fleet-resilience.md)。

[共享池原理](fleet.md) · [演练实现](../../benchmarks/drill/fleet.py) · [回归测试](../../tests/test_drill_fleet.py)

## 单网关故障演练

默认启动一个采用 `load-aware` 策略的网关，对外暴露一个模型 `chat`，后接 A、B 两个池，每池 2 个并发槽位。无需额外安装 Valkey 或 Redis。

```bash
./di drill --out .run/drill
cat .run/drill/report.json
```

### 验收哪些行为

| 阶段 | 注入或操作 | 通过条件 |
| --- | --- | --- |
| `startup` | 启动网关与两个模拟后端 | 存活探针成功，管理接口确认两个池均可用 |
| `service-and-retry` | B 报告积压，A 在首字前返回一次 502 | 正常请求选 A，失败请求只尝试 A、B 各一次，流式和非流式用量可读，响应可关联请求追踪 |
| `expired-telemetry` | 两池的指标端点同时返回 503，模型端点仍健康 | 最近样本超过 0.8 秒后仍能服务，追踪显示 `fallback`，恢复采集后两个池都有新指标 |
| `isolate` | A 的模型探测和业务请求均返回 503 | 网关自动隔离 A，仍对外就绪，后续请求全部由 B 处理 |
| `recover` | 让 A 重新可达 | 等待冷却并连续探测成功，先放开 1 个槽位，再恢复到 2 个 |
| `bounded-queue` | 暂停 4 个在途请求，填满 1 个排队位，再增加请求 | 队满和等待超时都在上限内返回 429，拒绝请求没有进入任一后端，放行后槽位全部归还 |
| `drain-and-resume` | 在一个池仍有在途请求时调用管理端排空接口 | 已接单请求正常完成，新请求只进另一个池，管理员恢复后重新可用 |
| `client-cancellation` | 后端停在首个内容事件后，客户端主动断开 | 网关将请求记为取消，在后端仍暂停时就归还全部准入和路由槽位 |
| `interrupted-stream` | 发送首个内容事件后强制中断 HTTP 分块传输 | 客户端保留首块，没有伪造 `[DONE]`，两个池合计只收到一次请求，追踪标记中断 |
| `all-unavailable` | 两个池同时失效 | `/livez` 返回 200，`/readyz` 与推理接口返回 503，不向故障池发送推理请求 |
| `access-and-telemetry` | 分别使用无凭据、租户凭据和管理员凭据 | 本次配置中只有管理员可读管理接口和指标。请求计数相符，测试密钥和提示词未泄漏，模拟后端未收到网关凭据 |
| `log-redaction` | 网关退出后检查本次临时日志 | 每个请求 ID 和追踪记录一一对应，日志不含两把测试密钥或提示词标记 |

负载用同步信号维持，检查时按真实服务状态推进。队列等待配置为 0.3 秒，过载和全池离线的拒绝响应上限设为 1.5 秒，给本机调度留出余量。这些是演练条件，不代表真实模型的服务承诺。

### 如何读报告

- 进程返回 0 表示全部检查通过。失败时会停止后续步骤，返回非零状态。先看最后一个失败阶段，再看报告中的 `error`。报告不包含原始响应、日志、端点或凭据。
- `duration_ms` 按单调时钟测量。总时间含启动、检查和清理，阶段时间可能包括注入故障与等待状态变更，不能当作模型首字延迟。
- `chat_responses` 统计客户端收到的聊天 HTTP 响应，每阶段的 `http_status` 按状态码分类。`upstream_attempts` 来自两台模拟后端各自收到的聊天 POST 次数。指标抓取、健康探针和管理查询均不算推理请求。
- 一次请求可能因首字前切池产生两次后端尝试，也可能在准入阶段直接拒绝，后端次数为零。流式请求已经返回 HTTP 200 后仍可能断开，因此还要看 `client-cancellation` 和 `interrupted-stream` 是否通过。
- 在 `access-and-telemetry` 阶段，`outcomes` 按网关实际完成情况区分完成、拒绝、客户端取消和上游断流。演练要求追踪、管理状态与 Prometheus 中各类计数一致，同时将追踪里的每次派发与后端独立计数核对。
- `steps` 数组中，`recover` 的 `first_slot_ms` 表示从恢复模拟后端到观察到首个可用槽位的时间，包含轮询误差。`bounded-queue` 分开记录队满和等待超时的实际时长及状态码。

## 排查与扩展

`startup` 失败时先检查 `./di serve --help`、平台依赖以及当前环境是否允许创建本地监听端口。若 `DI_PYTHON` 已显式设置，它会覆盖自动选择的虚拟环境。队列或恢复阶段失败时，先检查本机是否持续满载，再对照[准入规则](admission.md)和[池状态实现](../../infer/platform/pools.py)。

单入口测试需设置 `DI_LIVE=1` 才会监听本机端口。双入口集成测试需显式提供本地程序路径，未设置时仅检查参数与脱敏。

```bash
DI_LIVE=1 .venv-platform/bin/python -B -m unittest -v tests.test_drill
INFERSHUTTLE_TEST_REDIS_SERVER=/absolute/path/to/valkey-server \
  .venv-platform/bin/python -B -m unittest -v tests.test_drill_fleet
```

可复用[测试环境](../../benchmarks/drill/harness.py)编写其他故障测试。`LocalBackend.update()` 仅影响后续请求，`hold()` 和 `release()` 可暂停与放行已接单工作。只要在上下文管理器中使用，异常退出也会清理本次创建的进程。

演练验证网关的 HTTP 行为与故障处理逻辑。模拟后端使用固定的输出和 token 计数，无法测量真实 GPU 吞吐、跨机网络抖动、KV 命中率或生产集群的剩余容量。
