# 在维护前后核对多个网关

[共享推理池](fleet.md) · [模型兼容性](compatibility.md) · [多入口撤池演练](fleet-resilience.md) · [返回首页](../../README.md)

把 east 换到新机器后，入口 A 已经连通，入口 B 的隧道却仍指向已下线的端口。两边的共享版本可能完全一致。用 `./di fleet-check` 同时核对各入口实际看到的池、健康探测和正在使用的策略。若旧端口仍能提供同名模型，这项检查无法发现权重或模板不一致。需要同时核对部署制品的版本和来源。

命令只读取管理状态。它不会启动推理、修改池、排空、恢复服务或申请租约。适用于启用 `shared_pools = true` 的网关。只有租户配额共享的部署没有统一池清单。

## 给核对任务只读权限

在每个网关的服务配置中加入以下顶层条目。示例中的 `health-check` 是这个运维账号的名字，`CHECK_VIEWER` 是网关进程读取密钥的环境变量名。通过密钥管理服务为每个网关分别注入独立的随机值。不要复用租户、管理员、指标或上游密钥。

```toml
[[operators]]
id = "health-check"
role = "viewer"
key_env = "CHECK_VIEWER"
```

在各网关按[部署步骤](fleet.md)校验配置并滚动重启。新账号可通过 GET 或 HEAD 查看 `/admin/status`、`/admin/fleet` 和 `/metrics`。它无权修改状态、读取审计或请求追踪，也不能用这把密钥调用模型。已有的管理员账号仍可使用。

## 先核对正常接流

把每个网关进程的管理端口分别转发到本机。假设运行检查的终端已把两份网关的只读密钥分别放入 `VIEWER_A` 和 `VIEWER_B`。请直接连接受信任的管理端口，绕开轮转地址或公共负载均衡器。

```bash
gateways=(
  --base-url http://127.0.0.1:14000 --key-env VIEWER_A
  --base-url http://127.0.0.1:14001 --key-env VIEWER_B
)
./di fleet-check "${gateways[@]}"
```

上面使用 Bash 数组。每个入口单独配置时，变量与地址按出现顺序一一对应。共用一个只读凭据时可以只指定一次 `--key-env`。省略全部 `--key-env` 会使用默认的 `INFER_ADMIN_KEY`。只填写变量名，避免把密钥放进命令历史。

- 指定 2 至 32 个不同的根地址，不含 `/v1`、路径或凭据。明文 HTTP 仅接受回环 IP。其他管理地址需要 HTTPS，保留证书校验。命令禁用环境代理和重定向。
- 默认每个入口每轮总时限为 5 秒，`--timeout` 接受大于 0 且不超过 60 的秒数。各入口并发读取，进行两轮。每个入口每轮先读取本地 `GET /admin/status`，再读取共享 `GET /admin/fleet`，避免后一次读取刷新缓存后掩盖先前的差异。
- 正常模式要求全部列出入口的全部池能接流。探测必须新鲜、成功且健康状态为 `ready`。服务现有请求导致槽位暂满可以通过检查。声明 Token-Aware 却回落到 Load-Aware 会报告 `strategy_fallback`。

成功示例中的版本为示意值。

```json
{"status":"pass","mode":"serving","revision":"0123456789abcdef0123456789abcdef","gateways":[{"index":0,"issues":[]},{"index":1,"issues":[]}]}
```

## 恢复 east 之前

先按[排空与换代步骤](fleet.md#排空换代与回滚)完成维护。保留最后一次成功变更返回的共享 `revision` 和本次维护的 `owner`。下例假设变量 `revision` 已设置为该共享版本。不要使用单个进程的本地配置版本。

```bash
./di fleet-check "${gateways[@]}" --resume-pool east --revision "$revision"
```

此模式要求 east 在所有入口仍受同一次全局排空保护，具有一致的维护者标识，且每个入口和共享控制面报告的在途请求与预留 token 都为零。各入口的 east 探测必须正常，其他池必须健康且未排空。若 east 是某个模型的唯一池，该模型当前不可接流是预期行为。此时设置 `ready_policy = "all"` 的网关可返回就绪检查 503，仍能通过恢复前核对。

通过后，由原维护者带上本次的 `owner` 和核对过的 `revision` 执行[显式恢复](fleet.md#排空换代与回滚)。检查只能确认各方记录的维护者一致，无法代替操作者核实维护权。待入口同步后再次运行普通模式。如果维护期间有其他人改动共享记录，请先确认其操作目的，避免用新的版本号覆盖对方的维护状态。

### 核对人员和维护人员分开操作

若需要让维护人员单独负责 east，可以另加下面的顶层条目，`east` 必须是配置中真实存在的池 ID。为该账号注入另一把独立密钥。

```toml
[[operators]]
id = "maintain-east"
role = "maintainer"
key_env = "MAINTAIN_EAST"
pools = ["east"]
```

该账号具有上述只读权限，另可对 east 执行本地或全局排空与恢复。不能更换池定义、操作其他池、排空整个网关或重载配置。使用 `./di admin` 时把 `--key-env` 放在子命令之前，例如 `./di admin --base-url http://127.0.0.1:14000 --key-env MAINTAIN_EAST fleet-status`。

排空前由维护人员生成并保管随机 `owner`。只读人员和维护人员看到的 `drain_owner` 都是以 `ref:` 开头的稳定引用，可以跨入口比较，不能直接用于恢复。管理员能看见原值。`fleet-check` 可同时核对不同角色的入口，输出不包含原值或引用。恢复时仍须使用排空时保存的原值。

需要追查由谁执行了排空时，请管理员在实际操作的入口查询 `./di admin audit`。已认证的命名账号会留下 `operator_id` 和 `operator_role`。沿用共享管理员密钥时没有个人身份字段。管理写入返回 401 或 403 时只计入拒绝次数，不保存该次操作的审计明细。

## 失败时如何定位

输出为单行 JSON。退出码 0 表示通过，1 表示至少一项异常或无法核实，2 表示参数或环境变量有误。失败时不返回可用的版本。入口 `index` 从 0 开始，按命令中的顺序排列。`pool[0]` 指该入口共享清单中按池 ID 排序的第一个池。对照各自的 `admin status` 和 `admin fleet-status` 查看具体池名。

| 典型原因 | 下一步 |
| --- | --- |
| `duplicate_instance`、`instance_changed`、`missing_instance` | 核实是否转发到了同一进程、进程刚重启，或代理移除了身份头。 |
| `domain_mismatch`、`local_domain_mismatch`、`policy_mismatch` | 核对共享域、租户和模型策略、就绪策略、实际调度方式。 |
| `revision_changed`、`unexpected_revision`、`local_revision_mismatch` | 检查是否存在并发操作或入口尚未应用新版本，等同步后再核对。 |
| `members_mismatch`、`member_mismatch`、`fleet_mismatch` | 核对池集合、版本、容量、模型能力与共享维护者记录。 |
| `pool_unhealthy`、`pool_probe_stale` | 从该网关检查上游地址、隧道、模型列表及探测周期。等下一次成功探测。 |
| `unexpected_drain`、`local_pool_draining`、`gateway_draining` | 查看目标之外的共享排空以及入口独有的本地排空。 |
| `target_not_drained`、`drain_not_applied`、`missing_drain_owner`、`target_in_flight` | 先查原维护记录，确认已有请求结束和全部入口均已应用排空。 |
| `authentication_failed`、`timeout`、`transport_error` | 核对入口与凭据变量顺序、回环转发、TLS 和网络可达性。 |

本命令只核对指定进程在两轮采样时的状态。它无法枚举未列出的入口、区分内容相同的独立存储副本、证明 GPU 后台计算已结束，或推断负载均衡器后的服务质量。实际生成请用[客户端自检](smoke.md)，判断某个池退出后还有多少请求能按时完成请用[多入口撤池演练](fleet-resilience.md)。

## 在本机复验权限

在已安装平台依赖的 Python 环境中运行[运维权限验收](../../tests/test_platform_operator_live.py)。把下面的路径替换为本机 Valkey 或 Redis 服务端可执行文件的绝对路径。测试会在回环地址启动独立临时进程、两份网关和两个模拟后端，结束后自动清理，不需要已有数据库或 GPU。

```bash
INFERSHUTTLE_TEST_REDIS_SERVER=/absolute/path/to/valkey-server \
  .venv-platform/bin/python -B -m unittest -v tests.test_platform_operator_live tests.test_platform_check
```
