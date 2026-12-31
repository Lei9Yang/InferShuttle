# 维护时能承接多少流量

已有原始记录可直接[离线复算](#复算一组实验)。需要采集时，`fleet-sweep` 能一次安排多档速率和多个种子，逐池排空、恢复并核算结果。结论仅适用于受测入口和负载，不能推算最大容量、突发故障恢复速度或未测试的中间档。

## 批量采集

**执行排空会影响整个 Redis 共享域，包括未列出的网关。** 仅在已获授权、独占的隔离测试域使用。首次部署可直接按[双入口双池示例](pair.md)建域，核对两个入口并完成预览。已有环境请按[多网关演练](fleet-resilience.md)准备凭据，逐入口运行 `./di admin --base-url http://127.0.0.1:14000 fleet-status`，核对共享域、池和版本一致。批量命令只接受回环 IP。可用端口转发，每个端口固定对应一个不同的网关进程。

将核对过的初始共享 `revision` 传给 `read`，按实际环境替换模型和公开标签。下面默认**只预览**，不联网、不读取密钥、不写目录。若用模拟后端请改为 `--source simulation`。

```bash
read -r revision
./di resilience fleet-sweep --isolated-test --fleet-revision "$revision" \
  --base-url http://127.0.0.1:14000/v1 --base-url http://127.0.0.1:14001/v1 \
  --topology-id pair --pools a,b --model qwen3-0.6b --source inference \
  --hardware test-fleet --config-id pair-load-aware-v1 \
  --rates 8,12,16,20,24 --seeds 1,2,3 --requests 96 --profile mixed \
  --short-input 16 --long-input 512 --max-tokens 64 --prefix-mode unique \
  --max-inflight 128 --timeout-s 30 --ttft-ms 500 --tpot-ms 15 \
  --min-attainment 0.95 --min-requests 30 --max-lag-ms 50 \
  --output maintenance
```

预览会列出各入口长短样本数。示例共 15 轮，每轮依次测全池、撤 A、撤 B，合计 45 个阶段、4,320 次计划请求。单次最多 100 轮、500 个阶段、100,000 次尝试。确认后在同一命令末尾加 `--execute`。输出目录必须尚不存在。

- 每轮仅沿用上轮恢复写入返回的版本。若版本、进程、共享域、池配置或生效策略变化，程序停止。可测的性能失约仍会保留，继续完成预定档位。
- 新目录下 `plan.json` 为计划，`runs/`、`reports/` 分别保存每轮原始记录和报告，`summary.json` 为整组复算结果。异常或 SIGTERM 时只尝试恢复本次持有的排空，已完记录保留，当前未完成记录另存为 `partial.json`。
- **自动恢复可能被拒绝。** 恢复前若任一列出入口失联、目标池健康探测失败或过期、池代次或共享版本发生异常变化，程序会停止，保留未完成证据。核查每个入口的 `fleet-status` 和 `admin status`、排空归属与在途请求，修复后按[共享池恢复流程](fleet.md#恢复前的健康检查)复核再恢复。强制杀进程可能连未完成记录也无法写出。

## 复算一组实验

`sweep` 仅读取本地文件，不发流量、不连接管理端。**复核批量采集结果时，传入原始 `plan.json` 和同一目录下的全部 `runs/*.json`。** 不要混入汇总报告或 `partial.json`。按[双入口示例](pair.md)采集时，将下方第一行改为 `batch="$pair_dir/maintenance"`。

```bash
batch=maintenance
./di resilience sweep --plan "$batch/plan.json" \
  --output maintenance.json "$batch"/runs/*.json
```

指定 `--output` 时，终端显示简表，完整结果写入新文件，已有文件不会被覆盖。省略它时，标准输出为完整 JSON。

- `--plan` 自动沿用采集来源、全部速率和种子，以及附加吞吐门槛。显式指定的参数若与计划冲突，或计划缺字段、数量不一致，命令返回 2。
- 新批次记录各轮开始与结束的 UTC 毫秒时间。按计划复算还会核对实际策略、窗口顺序、逐次排空和确认恢复的回执。版本重复、采集时间交叠、起止时间不足以容纳各窗口和排空恢复耗时都会判为证据不足。证据完整时，`final_revision_id` 表示最后一次确认恢复的版本摘要，不能直接作为写入条件。整批均无时间记录的旧文件仍可离线复算。
- 每轮都要符合原计划的模型、硬件与配置标签、入口拓扑、池顺序、负载和 SLO。首轮须从计划中的共享版本开始，后续每轮须衔接上一轮最后一次恢复后的版本。文件顺序不限。记录不齐或不符时，维护结论为 `unknown`。报告的 `plan_sha256` 可用于核对所读文件，不能证明文件来源。

## 计划维护哪台主机

知道要停哪一池时，可按该池做决定。两卡 A、一卡 B 的[实测](acceptance.md)里，每秒 16 个请求，停 A 未通过，停 B 通过。下面沿用上一步的 `batch` 路径重读你的记录，命令不会实际撤池。

```bash
./di resilience sweep --plan "$batch/plan.json" \
  --check-rate 16 --check-pool b "$batch"/runs/*.json
```

- 省略 `--check-pool` 时，要求能撤掉任意一个池。指定 `b` 时，要求每轮的全池阶段和撤 B 阶段均达标。所有更低的计划档也要满足同一条件。其他池的失约仍保留在报告中。
- `by_pool` 分别列出各池的 `highest_verified_rate`、`first_stop` 与首个失约档的 `first_failures`。后者可以定位到种子、阶段、具体入口和请求类型。整个矩阵仍须完整，不能通过删去某个池的证据获得放行。
- 加 `--check-rate` 后以 `maintenance_check.status` 为准。`pass` 返回 0，`block` 和 `unknown` 都返回 1。`blocked_pools` 是不满足条件的维护对象。未测档位、未知池、模拟流量或证据不全都返回 `unknown`。格式错误返回 2。

检查只回答这些记录在给定门槛下能否通过。若仍在使用同一批网关，可用[维护预检](precheck.md)把原始记录和现场状态绑定。另行核实限流策略和业务分布，再按[共享排空流程](fleet.md#排空换代与回滚)执行。

## 独立记录或另设吞吐门槛

用独立[多网关演练](fleet-resilience.md)或[单网关演练](resilience.md)的输出，或想试算其他吞吐要求时，省略 `--plan`，明确列出全部速率和种子，每组传一份原始 JSON。单网关用 `--scope single`，模拟演练用 `--source simulation`，模拟结果只给出 `highest_simulated_rate`。

```bash
./di resilience sweep --scope fleet --source inference \
  --rates 8,12,16,20,24 --seeds 1,2,3 \
  --min-goodput-fraction 0.9 "$batch"/runs/*.json
```

**独立复算不会读取旁边的计划文件。** 若不传 `--min-goodput-fraction`，只检查原始记录中的 SLO。即使采集时加了吞吐门槛，独立复算也不会自动带上，结论可能不同。

## 怎么看结果

以下解释未指定 `--check-rate` 的全局结果与退出码。指定速率后按[目标维护对象](#计划维护哪台主机)读取 `maintenance_check.status`。

- 每个种子都要通过健康阶段和所有撤池阶段。每阶段按原始 `policy` 检查总体、各类请求、各入口及每个入口的每一类。慢请求、拒绝、超时和中断都留在分母。简表的 `met/planned` 合计该档全部种子和阶段，不能用这个合计替代分组门槛。
- `worst` 分别记录撤池后最低达标吞吐和最低达标率，括号中的 `-a` 表示撤掉池 a。两项最差值可能来自不同池或种子。可沿 `levels → trials → phases → failed` 找到失约的入口和请求类型。
- 采集或独立复算时设置 `--min-goodput-fraction 0.9`，要求各组达标吞吐至少达到其计划速率的 90%。吞吐的分母包含最后一批请求收尾时间，这个额外约束可能单独造成失约。
- 从最低档依次检查。假如 8、12 达标，16 失约，即使 20、24 达标，`highest_verified_rate` 也只报 12 请求/秒。缺失、重复、越界或证据不一致会让整组为 `unknown`，最高值留空。退出码 0 表示证据完整且至少最低档通过，1 表示证据不足或最低档未过，2 表示参数或文件写入错误。

## 哪些数据能放在一起

必须保持模型、硬件与配置标签、策略、门槛、请求模板、长度设置、窗口请求数、入口进程和池清单一致。共享池还要核对同一共享域、版本、槽位和所有入口的排空及恢复回执。新采集记录管理端实际策略。旧记录只凭相同的 `config_id` 声明，标为 `config_id_only`，不能与新记录混用。

工具按种子重建长短请求顺序，按相同种子及序号对齐成功样本。输出 token 数必须一致。`unique` 的前缀在所有窗口间独立，输入 token 数最多相差 2。`replay` 按种子复用前缀，输入 token 数也必须一致。各轮另查[内置混合模板的实测长度](capacity.md#长短请求是否真的有差别)。矩阵验收需要跨轮核对进程，旧的无回执单入口记录只能在单次 `analyze` 中按旧口径复算。记录能核对实验条件，无法独立认证原始文件的来源。

[批量采集](../../benchmarks/resilience/batch.py) · [离线复算](../../benchmarks/resilience/sweep.py) · [边界测试](../../tests/test_resilience_sweep.py) · [双网关联调](../../tests/test_resilience_fleet_live.py)
