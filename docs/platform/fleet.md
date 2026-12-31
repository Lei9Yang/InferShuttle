# 多网关共享推理池

网关 A 和 B 都能访问同一台推理服务器。它只能同时运行 4 个请求，A 和 B 却分别看到 4 个槽位。只限制租户时，两个不同租户仍可能合计获得 8 个槽位。开启 `shared_pools` 后，两个网关向同一份池记录申请名额，所有已发放的有效租约合计受 4 个槽位和池 token 容量的共同约束。

[本地准入](admission.md) · [共享租户配额](quota.md) · [池的健康状态](pools.md) · [共享池实现](../../infer/platform/fleet.py) · [验收用例](../../tests/test_platform_fleet.py) · [返回首页](../../README.md)

## 何时开启

| 部署 | 配置 | 哪些状态共享 |
| --- | --- | --- |
| 单个网关或每个入口独占后端 | 默认配置 | 都在本地运行，无需 Redis |
| 多个网关分别管理不同的后端 | 配置 `redis_url_env` | 同一租户的并发、RPM、TPM |
| 多个网关使用同一组推理池 | 另设 `shared_pools = true` | 加上各池的槽位、在途 token、排空状态和成员版本 |

三种模式都在各网关本地排队、探测健康状态并选择候选池。开启共享池会增加 Redis 请求次数。每个网关仍能分别管理自己的网络连接和进程，不需要 Kubernetes。

## 最小配置

要在两台主机上分别运行 A、B，再用两个网关测撤池容量，请直接走[双入口双池接入](pair.md)。以下单池示例只演示共享状态和维护命令。它的限额和模型别名不适合直接照搬到压测中。

以下示例面向两个网关访问同一套模型服务的场景。将文件保存为 `shared.toml`，让两份网关指向同一个 Redis 主端点和数据库。若在同机启动两个进程，修改第二份配置的监听端口。环境中需要事先设置不同的 `INFER_ADMIN_KEY` 和 `INFER_API_KEY`，每个至少 24 个可打印字符。

```toml
[server]
host = "127.0.0.1"
port = 14000
redis_url_env = "INFER_REDIS_URL"
redis_namespace = "chat-production"
redis_registration = "join"
redis_lease_s = 30
redis_timeout_s = 1
shared_pools = true

[[tenants]]
id = "team-a"
key_env = "INFER_API_KEY"
models = ["chat"]
max_concurrency = 3
rpm = 120
tpm = 60000

[[pools]]
id = "east"
version = "east-v1"
model = "chat"
upstream_model = "Qwen/Qwen3-0.6B"
base_url = "http://127.0.0.1:18001/v1"
slots = 4
token_capacity = 8192
context_limit = 4096
supports_tools = false
```

```bash
export INFER_REDIS_URL=redis://127.0.0.1:6379/0
./di serve --config shared.toml --check
# 仅在已经核实的新部署中，选择一个管理终端执行一次
./di init-domain --config shared.toml
./di serve --config shared.toml
```

`--check` 只校验本地设置。示例启用[严格加入](quota.md#首次建域与严格加入)，只允许显式建立新域。未设置 `redis_registration` 时默认使用 `auto`，冷启动时遇到空库会自动登记全部池。若旧部署出现空库，先按[恢复流程](quota.md#redis-重启和状态丢失)检查持久化数据，避免将仍在维护的池重新开放。

加入已有域时，每份网关必须提供相同的池集合，匹配每个池的 `version`、模型别名、并发上限、token 上限，以及可选的模型契约 `contract`、上下文上限 `context_limit`、工具能力 `supports_tools`。明确声明不支持工具和没有提供工具能力是两种不同的配置。

同一个物理池需要稳定的 `id`。两台机器通过不同的本地端口转发到同一个后端时，允许 `base_url` 不同。网关不能靠端口自动核实后端身份。请勿把同一组 GPU 用不同的池 ID 注册两次。切换后端或调整容量时需要新的池版本。

同域网关还要通过[模型与租户策略检查](quota.md#同域策略检查)。池清单和策略摘要在 Redis 内一次登记。即使两个网关的池配置完全一致，如果其中一个网关删除了模型契约或提高租户配额，仍会因 `policy_mismatch` 被阻止加入。单机模式不需要登记策略。

| 标识 | 用途 | 何时变化 |
| --- | --- | --- |
| `domain_id` | 核对多个入口是否连接同一份中央记录 | 新建共享域时生成，排空、恢复或替换单池时保持不变 |
| `revision` | 防止两个维护者用旧状态相互覆盖 | 全局维护操作实际改变状态时更新 |
| `version` | 标记单个推理池的定义 | 更换该池或调整其预算时指定从未用过的新值 |
| `redis_namespace` | 区分独立计量域 | 改变全域策略时按[升级步骤](quota.md#变更策略)切换 |

## 一次请求如何拿到名额

1. 网关先通过本地准入，再为租户申请一次共享配额。租户额度覆盖整次请求。
2. 网关根据本地可达性、模型能力与路由策略选择一个候选池。转发前，Redis 原子检查成员版本、排空状态、槽位与 token 是否足够。检查通过才发放本次尝试的池租约。即使网关还没有刷新排空状态，Redis 也会拒绝新申请。
3. 若所选池已满，可以尝试其他兼容池。所有候选均不能转发，且尚未尝试上游时，撤销租户的并发和窗口预扣。若已尝试过上游，切换池也不会再次扣减一次租户 RPM。
4. 流式响应在输出期间继续持有并续租名额。结束或异常时按租约 ID 归还。进程失联时，过期租约会在下一次查询或申请中清理。已过期的旧票不能释放后来发给其他请求的名额。

例如 `east` 已预留 6,000 个 token，虽然并发数只占 1 个槽位，申请 3,000 个 token 的新请求仍无法放入 8,192 的预算。另一个只需 1,000 个 token 的请求可以获得名额。这里计算的是网关为在途请求预留的总量，无法从它推算 GPU 上当前真实的 KV 占用。

## 排空、换代与回滚

**本地排空**只影响当前网关。滚动重启一份网关时使用 `./di admin drain`。维护某台 GPU 服务器时，需要对对应的池执行**全局排空**，让每份网关都停止向它签发新租约。

全局控制面有独立的 `revision`。操作时同时提交刚读取的版本和本次维护的 `owner`。状态变更后用新版本继续。请求和租约的增减不会改变控制面版本。

| 阶段 | 需要看到的状态 | 可以进行的操作 |
| --- | --- | --- |
| 全局排空 | `draining=true`，`drain_owner` 与本次维护一致 | 新请求被拦截，已有流可以续租并结束 |
| 等待在途清零 | 全局 `in_flight=0` 且 `tokens=0` | 核对后端已无旧计算，再维护服务器或更新池定义 |
| 更新版本 | 改为从未用过的版本，池仍处于排空中 | 按新配置滚动重启网关。旧网关对该池显示 `compatible=false` |
| 恢复 | 所有计划接流的入口已核对，目标池空闲、健康且仍在排空 | 原维护者使用同一共享版本恢复接单 |

只做维护时，可跳过更新版本的步骤。需要回滚旧配置时，使用新的版本号重新登记原来的容量和模型契约，防止陈旧网关重新获得调度资格。共享模式要求池 ID 集合固定，不能与本地 `catalog_dir` 合用，也不能通过本地热更新覆盖中央定义。

### 用命令行将 east 从 4 个槽位缩为 2 个

在有 `INFER_ADMIN_KEY` 的终端操作，直接连接一份网关。以下命令分阶段执行，保留当前终端里的维护者标识和上一步的返回值。任何一步报错，都应重新查看 `fleet-status` 并查明原因。

```bash
fleet_revision() {
  .venv-platform/bin/python -c 'import json, sys; print(json.load(sys.stdin)["revision"])'
}
owner="$(.venv-platform/bin/python -c 'import secrets; print(secrets.token_hex(16))')"
before="$(./di admin fleet-status)"
printf '%s\n' "$before"
```

确认连接的网关对 `east` 显示 `compatible=true`，然后停止全局派发。等待超时会保留排空状态。若等待期间有人改动共享版本，命令会停止，避免继续操作已变化的配置。

```bash
drained="$(./di admin fleet-drain --pool east --owner "$owner" \
  --revision "$(printf '%s' "$before" | fleet_revision)" --wait 120)"
printf '%s\n' "$drained"
```

确认已经排空，检查后端实际运行情况，再登记新的版本和槽位数。`fleet-replace` 要求传 `--version`。省略的字段沿用现有定义。可选项有 `--slots`、`--token-capacity`、`--contract`、`--context-limit` 以及 `--supports-tools` 或 `--no-supports-tools`。

```bash
updated="$(./di admin fleet-replace --pool east --owner "$owner" \
  --revision "$(printf '%s' "$drained" | fleet_revision)" \
  --version east-v2 --slots 2)"
printf '%s\n' "$updated"
```

把每份网关配置里的 `east` 更新为 `version = "east-v2"`、`slots = 2`，按顺序重启。以下示例通过本机两个独立端口直连两份使用同一管理密钥的网关。按实情列出**所有**计划接流的入口。每份入口使用不同凭据时，按[核对手册](check.md)指定各自的变量名。

从最后一次成功写入的回执取共享版本。仅排空、没有换代时，用 `$drained` 替代 `$updated`。核对失败将保留排空。不能用负载均衡地址替代两个入口，也不要跳过核对单独粘贴最后一条命令。

```bash
revision="$(printf '%s' "$updated" | fleet_revision)" &&
  ./di fleet-check --base-url http://127.0.0.1:14000 \
    --base-url http://127.0.0.1:14001 --resume-pool east --revision "$revision" &&
  ./di admin --base-url http://127.0.0.1:14000 fleet-resume \
    --pool east --owner "$owner" --revision "$revision"
```

等待状态同步，再用相同的入口执行普通 `fleet-check` 检查接流。只读核对与写入间仍有时间差。共享版本可以拦住期间的配置变更，无法阻止网络突然中断。

### 恢复前的健康检查

直连各个入口执行 [`./di fleet-check --resume-pool east --revision …`](check.md)。它会检查指定入口的进程身份、共享版本、排空状态、探测与生效策略。核对不会生成模型请求，也不会解除排空。确保检查覆盖全部预期入口。

全局排空期间，网关继续探测后端模型。查看各入口 `/admin/status` 中的 `pools.east`。排空生效时 `blocked=pool_draining`、`ready=false` 是正常现象。恢复前需要 `health=ready`、`probe_error=null`，且 `probe_age_s` 不超过该入口的 `server.stale_s`。建议给 `stale_s` 留出一次轮询间隔和探测耗时的余量。

`fleet-resume` 核对维护者、共享版本和成员定义后，会通过**接收命令的这个入口**再请求一次目标池的 `GET /v1/models`，核对配置的上游模型 ID。可选的性能指标暂时缺失不影响恢复。模型探测不能保证生成质量、推理时延或其他入口的网络可达性。

`./di admin` 也会在 HTTP 状态后显示以下已知错误码。上游返回的任意消息和未识别代码不会显示。

| 管理 API 的 HTTP 状态和 `error.code` | 处理方法 |
| --- | --- |
| 409 `pool_unhealthy` | 后端还在探测、熔断或预热中，或最近一次模型检查失败。检查网络、凭据和上游模型 ID，等待后台探测恢复。 |
| 409 `pool_probe_stale` | 上次观测已过期，或复核耗时超过新鲜度上限。检查探测间隔与超时，等到取得新样本后再试。 |
| 412 `stale_revision` | 复核期间也可能发生其他维护操作。重新读取共享状态，查清变更后再决定是否恢复。 |

健康检查拒绝时，该请求不会更改排空状态、维护者或共享版本。若只有一个入口失联，先从负载均衡摘除它，能直连时再做本地排空。核对其余入口的共享域、版本和后端健康后，直连一份健康的兼容网关，用原维护者和已核对的共享版本执行全局恢复。失联入口修复后，复核版本和健康状态，再解除其本地排空并放回负载均衡。如果没有任何健康的兼容入口，保留全局排空并修复后端。

### 直接使用管理 API

所有接口都需要管理密钥。通过 `GET /admin/fleet` 获取权威状态，响应包含 `revision` 和带引号的 `ETag`。以下 POST 请求都要将该 `ETag` 放入 `If-Match`，将本次的维护者标识放入 `X-Drain-Owner`。标识为 16 至 64 位 ASCII 字母、数字、下划线或连字符。每次写入后使用最新返回的 `ETag`。

| 请求路径 | JSON 请求体 |
| --- | --- |
| `POST /admin/fleet/pools/east/drain` | `{}` |
| `POST /admin/fleet/pools/east/replace` | `{"version":"east-v2","slots":2}` |
| `POST /admin/fleet/pools/east/resume` | `{}` |

## 故障时先看哪些字段

- `/admin/status` 的 `fleet` 显示本进程同步到的版本、刷新时间和错误。实际全局占用要查询共享控制面。排空和缩容时使用全局计数，单个网关的 `in_flight=0` 可能只说明本进程已空闲。
- `fleet_mismatch` 表示成员定义不一致。对照两份配置里的版本、容量与能力声明。启动不会覆盖已有定义。网关运行中若旧池被换代，旧定义不能用于继续获取租约。
- `domain_uninitialized` 表示找不到已登记的域，`domain_changed` 表示已绑定的域身份发生变化。即使数据库地址相同，旧网关也不能向重新初始化的域派发请求。发生此类错误时不要把 `join` 改回 `auto` 来绕过检查。
- 管理操作返回 412 时重新读取共享版本。遇到 409 时先核对维护者、在途数和版本是否已用过。缺少共享版本会拒绝执行变更。
- `fleet-replace` 返回 409 `contract_mismatch` 时，拟替换的池不满足现有模型契约。更换模型本身的契约需要按[全域策略升级](quota.md#变更策略)切换，不能仅通过替换单个池完成。
- Redis 不可达时网关停止签发新票。持有有效租约的请求可在余下租期内尝试续期，超过截止时间后网关中止上游调用。

共享状态依赖单个权威 Redis 主端点。成员定义和版本历史需要保留，使用专用命名空间并避免淘汰。清空数据库、切换到落后副本或绕过网关直连后端都会削弱约束。即使租约过期，后端也可能暂时继续计算。物理下线之前还要确认服务器没有遗留工作。

## 验证

按[共享配额测试环境](quota.md#在本机验收)准备 `fakeredis[lua]` 或专用回环 Redis，然后在仓库根目录运行。

```bash
.venv-platform/bin/python -B -m unittest tests.test_platform_fleet tests.test_platform_pools tests.test_platform_policy -v
```

测试使用独立客户端争抢最后一个槽位，检查跨池隔离、并发排空、错误维护者、过期版本、已用版本重放、进程中断后的回收、未派发时退回租户额度和 Redis 失联。每个用例使用随机命名空间，只清理由该用例创建的共享池状态。

设置 `INFERSHUTTLE_TEST_REDIS_SERVER` 为本机测试用 `redis-server` 或 `valkey-server` 的绝对路径后，运行 `.venv-platform/bin/python -B -m unittest tests.test_platform_fleet_live -v`。测试会创建独立的临时服务与两个网关进程，模拟一个入口的模型探测持续返回 503，验证它无法解除全局排空，后端恢复后能正常接单。
