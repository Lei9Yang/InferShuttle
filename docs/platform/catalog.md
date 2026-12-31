# 动态注册独立推理池

网关已运行时，可以把另一个 OpenAI 兼容的推理端点接入同一模型名。管理员在网关机器上维护一个本地目录，网关周期性读取它。后端之间无需互通，也无需 Kubernetes、共享文件系统或额外的注册服务。

一个来源是一个 TOML 文件，里面可以放多个 `[[pools]]`。下面按站点分文件，方便单独修改和下线。示例假设网关能通过本地端口访问模型服务，实际部署时请换成自己的地址，外部网络优先使用 HTTPS。

动态目录适用于由一个网关进程管理的推理池。启用多网关共享池管理 `shared_pools = true` 时，池集合由静态配置定义，不能同时使用 `catalog_dir`。

## 先注册一个池

在仓库根目录运行。示例使用已被 Git 忽略的 `.run/`，将待提交的输入文件与网关实际读取的目录分开。

```bash
mkdir -p .run
cat > .run/east.toml <<'TOML'
[[pools]]
id = "east"
model = "chat"
upstream_model = "local-chat"
base_url = "http://127.0.0.1:8000/v1"
slots = 4
weight = 2
TOML

./di catalog --directory .run/catalog add east --file .run/east.toml
./di catalog --directory .run/catalog validate
```

`id` 是池的唯一标识，`model` 是客户端看到的别名，`upstream_model` 要与上游 `/v1/models` 公布的模型名一致。两种模型名都支持 `Qwen/Qwen3-8B` 这类带斜线的形式。相同别名下的权重版本、聊天模板、工具格式和上下文长度需要部署者核对。

| 可选字段 | 用途 |
| --- | --- |
| `adapter` | 默认为 `"openai"`。接已有 LiteLLM 网关时使用 `"litellm"`，带 `metadata.session_id` 的请求会获得按租户隔离的上游会话标识，原始会话 ID 留在外层网关。 |
| `contract`、`context_limit`、`supports_tools` | 声明模型兼容标识、单条请求上限和工具调用能力。建议先在独立配置里运行 [`./di verify-pool`](compatibility.md)，再加入活动目录。 |
| `version` | 池的运维版本标识，独立于目录内容摘要和模型兼容标识。 |
| `slots`、`weight` | 分别控制并发上限和分流权重。 |
| `token_capacity` | 限制池内所有在途请求的 token 预算，0 表示不限制。 |
| `metrics_url`、`namespace` | 提供指标地址和命名空间。模型探测独立运行，接入时可以不提供指标。 |
| `api_key_env` | 上游密钥的环境变量名，需要在服务配置中绑定到指定地址。 |

以下是最小的 `configs/serve.local.toml`。如果已有服务配置，将目录和轮询周期加入原来的 `[server]`，再检查现有租户的模型授权。目录相对于服务配置文件所在位置，CLI 的 `--directory` 则相对于仓库根目录。两者应指向同一个目录。

```toml
[server]
catalog_dir = "../.run/catalog"
reload_interval_s = 2

[[tenants]]
id = "demo"
models = ["chat"]
key_env = "INFER_CHAT_KEY"
```

通过运行环境分别注入 `INFER_ADMIN_KEY` 和 `INFER_CHAT_KEY`，两者应为不同的随机密钥，长度至少 24 个可打印 ASCII 字符且不含空格。管理终端也需要相同的 `INFER_ADMIN_KEY`。确认目录中的 ID 与服务配置中的静态池没有冲突，然后检查完整配置并启动服务。

```bash
./di serve --config configs/serve.local.toml --check
./di serve --config configs/serve.local.toml
```

## 增加、修改和移除

另开终端，注册第二个容量较小的池。若网关已运行，无需重启。

```bash
cat > .run/west.toml <<'TOML'
[[pools]]
id = "west"
model = "chat"
upstream_model = "local-chat"
base_url = "http://127.0.0.1:8001/v1"
slots = 2
weight = 1
TOML

./di catalog --directory .run/catalog add west --file .run/west.toml
./di catalog --directory .run/catalog list
./di admin --base-url http://127.0.0.1:14000 status
```

目录命令输出一行 JSON，含来源文件及池 ID 映射 `sources`、池总数 `pool_count` 和整份目录的内容摘要 `revision`。先核对 `list`，把看到的版本号用于下一次写操作。目录摘要和 `admin status` 中的运行时版本号各自独立。下面以编辑 `.run/west.toml` 将 `slots` 改为 3 为例，执行 `read` 时粘贴刚才核对过的目录摘要。

```bash
read -r revision
./di catalog --directory .run/catalog replace west --file .run/west.toml --revision "$revision"
./di admin --base-url http://127.0.0.1:14000 reload
./di admin --base-url http://127.0.0.1:14000 status
```

`replace` 替换整个文件。运行中可直接调整 `slots`、`weight`、`token_capacity`。迁移到其他地址时，可以先以新 ID 增加目标池，待其就绪后再逐步下线旧池。同一地址切换适配器时，先确认旧池没有在途请求。新增模型别名、改动租户授权等操作需要更新服务配置并重新启动。

下线前先排空旧池，确认剩余容量足够。下面的 `drain` 命令会停止向 west 派发新请求并等待已有请求结束，若等待超时应先检查状态。重新运行 `list` 核对目录版本，再以新摘要执行 `remove`。移除会影响该文件中的所有池，目录必须至少保留一个池。

```bash
./di admin --base-url http://127.0.0.1:14000 drain --pool west --wait 30
./di catalog --directory .run/catalog list
read -r revision
./di catalog --directory .run/catalog remove west --revision "$revision"
./di admin --base-url http://127.0.0.1:14000 reload
./di admin --base-url http://127.0.0.1:14000 status
```

只要还有在途请求，网关就会拒绝删除和更换后端，保留当前配置继续服务。已排空的池可以删除，但不能同名替换。如果排空操作使用了 `--owner`，运行时会保护该池，先由原持有者结束操作，再进行维护。

## 凭据与权限

需要上游鉴权时，只在池条目中写 `api_key_env = "DI_EAST_KEY"`。将密钥值注入网关进程的环境，并在受信任的服务配置中登记该变量允许发往的完整地址。下例对应使用 HTTPS 的池，其 `base_url` 必须与配置匹配。

```toml
[server.catalog_credentials]
DI_EAST_KEY = "https://east.example.org/v1"
```

目录命令不读取上游密钥。请勿把密钥放进 URL、池 ID、模型名或备注。CLI 写入时只保留允许的配置字段，丢弃注释。目录写权限可以改变请求去向，只应授予受信任的服务管理员。网关和写入工具应使用能访问同一批文件的系统账户，活动目录与其中的来源均不能向组或其他用户授予写权限。

## 变更失败时

| 现象 | 检查与处理 |
| --- | --- |
| 版本冲突 | 有人改动了目录中的文件。重新检查 `list`，合并变更再提交。`add` 也支持传入 `--revision`。 |
| 校验失败 | 命令返回 2。检查文件名、条目编号、重复 ID、地址和数值。手工写坏的 TOML 可用报错中的当前版本号提交完整替换。 |
| 写入成功但不能接流量 | `catalog validate` 仅检查目录结构与池定义。用 `serve --check` 检查凭据绑定和完整配置，用 `admin status` 确认重载和模型就绪状态。 |
| 热加载被拒绝 | 运行中的网关继续用上次有效配置。检查是否有尚未排空的旧池、凭据缺失、静态 ID 冲突或外部编辑。修复后等待下次轮询，或执行 `admin reload`。首次启动时没有可回退的内存快照。 |

## 文件协议

- `--directory` 默认是 `pools.d`。`add` 可创建末级目录，目录权限为 `0700`，写入的来源文件权限为 `0600`。来源名不带扩展名，以小写字母开头，最多 63 个字符，只接受小写字母、数字、下划线和连字符。
- 每个 `*.toml` 必须包含非空的池列表。单个来源最多 1 MiB，总计最多 4 MiB。CLI 拒绝路径回退、符号链接、多重硬链接和非常规文件。
- 相同模型别名与上游模型不能重复登记相同的规范化 API 地址。只检查地址字符串，无法识别两个域名或 SSH 转发是否通向同一台设备。做故障演练前请确认实际故障域相互独立。
- 使用支持目录锁和原子替换的本地 POSIX 文件系统。CLI 在同一目录锁内检查版本、验证完整候选配置、同步临时文件后原子替换，读者按文件名字典序加载。多次写命令各自独立，需要一起切换的池放在同一个来源。
- 不要在活动目录中直接编辑、重定向覆盖或使用其他写入器。这些操作可能绕过文件锁。版本号表示当前文件名和内容，不能用它判断网关是否已经采用了新配置。

## 本地验收

在已安装网关依赖的环境运行 `DI_LIVE=1 python -B -m unittest -v tests.test_platform_catalog tests.test_platform_hot_reload`。测试用两个本地 HTTP 服务模拟上游，在第一条流式响应尚未结束时加入新池并排空旧池。新池只有一个并发槽位，也应立即接到第二个请求。原流必须正常收到 `[DONE]`，两个后端各执行一次。这项测试验证服务切换语义，无法据此估算 GPU 吞吐。

[健康检查与排空](pools.md) · [接入 LiteLLM](litellm.md) · [故障演练](drill.md) · [返回项目首页](../../README.md)
