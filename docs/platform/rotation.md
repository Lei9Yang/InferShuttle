# 租户 API 密钥轮换

同一个租户可以在交接期同时接受两把 API 密钥。先让全部网关都认识新密钥，再切换客户端，最后撤下旧密钥。**撤销完成的标志是每个仍可访问的入口都拒绝旧密钥。**

[网关配置](../../configs/serve.toml) · [本地准入](admission.md) · [共享配额](quota.md) · [共享池](fleet.md) · [验收测试](../../tests/test_platform_rotation.py) · [返回首页](../../README.md)

## 配置重叠期

以下片段对应示例配置的 `default` 租户。只在已有的 `[[tenants]]` 中添加 `secondary_key_env`，不要重复创建租户，也不要顺带改变限额或权限。

```toml
[[tenants]]
id = "default"
key_env = "INFER_API_KEY"
secondary_key_env = "INFER_API_KEY_NEXT"
models = ["qwen3-0.6b"]
max_concurrency = 24
```

这里写的是环境变量名。通过现有密钥管理系统向网关注入实际值。每把租户密钥须为 24 至 4096 个不含空格的可打印 ASCII 字符。已声明的备用密钥缺失、为空或格式不合法时，配置检查失败。两把密钥不能相同，也不能与其他租户的任一密钥、管理密钥、监控密钥、上游服务密钥或已绑定的目录凭据重复。即使变量名不同，网关仍会核对实际值。

## 分三阶段切换

| 阶段 | 网关上的配置 | 客户端与验收 |
| --- | --- | --- |
| 旧密钥 | `key_env = "INFER_API_KEY"` | 确认旧密钥正常。若准备滚动重启，先确认剩余入口能承接流量。 |
| 两把密钥 | 保留原 `key_env`，增加 `secondary_key_env = "INFER_API_KEY_NEXT"` | 逐个更新网关。每个入口对两把密钥均返回 200、可见模型一致后，再逐个切换客户端。 |
| 新密钥 | 改为 `key_env = "INFER_API_KEY_NEXT"`，删除 `secondary_key_env` 以及旧密钥注入 | 逐个更新网关。新密钥应返回 200，旧密钥应返回 401。确认所有旧进程都已退出，再从密钥管理系统移除旧值。 |

每轮都对新配置执行 `./di serve --config configs/serve.toml --check`。它只验证本地配置。密钥由进程启动时读取，`/admin/reload` 仅支持兼容的池配置变更，修改租户凭据会返回 409。更新 Kubernetes Secret 后仍需滚动替换进程。网关不提供写入密钥的管理接口。

替换旧进程前，先保证有其他已就绪的入口。将待替换实例从流量入口摘除，直连该实例执行本地排空。下面的地址表示本机直连或已建立的本机端口转发。

```bash
./di admin --base-url http://127.0.0.1:14000 drain --wait 120
```

本地排空允许已经派发的请求继续运行。所有流完成后再停止进程。等待超时时检查在途请求并保留排空状态，强制终止可能截断 SSE。轮换无需执行全局 `fleet-drain`。单个进程重启本身无法保证连续可用。

## 逐个验证入口

在能读取两把密钥的受控验证环境执行下面的只读检查。每次直连一个网关。命令仅打印变量名和 HTTP 状态，不把密钥放进命令行参数。最终阶段不要把旧密钥重新注入网关。

```bash
.venv-platform/bin/python - <<'PY'
import os
import httpx

with httpx.Client(base_url="http://127.0.0.1:14000", trust_env=False, timeout=5) as client:
    for name in ("INFER_API_KEY", "INFER_API_KEY_NEXT"):
        headers = {"Authorization": "Bearer " + os.environ[name]}
        response = client.get("/v1/models", headers=headers)
        print(name, response.status_code)
PY
```

`/v1/models` 用来确认认证和授权。还需检查 `/readyz`，用新密钥发出一条小请求确认后端可用。重叠期若部分客户端尚未完成迁移，保留双密钥配置并查清调用方。若旧密钥已泄露，应尽快隔离仍接受它的入口，直接部署仅新密钥的配置，避免回滚到含旧密钥的版本。此时尚未迁移的客户端会被拒绝。

## 配额和会话如何延续

- 一个请求只携带一个 `Authorization: Bearer …`。两把密钥都映射到同一租户，沿用相同的模型权限、优先级、队列与并发限制。租户密钥不会作为上游服务凭据转发。
- 单进程中，两个客户端共用该租户的 RPM 和 TPM。多副本或重启期间需要延续计量时，启用[共享配额](quota.md)，保持租户 ID、策略、Redis 地址、数据库和命名空间不变。轮换不需要重建域。仅用本地准入时，进程之间独立计量，重启会清空本地窗口。
- 同一进程内切换密钥，给定租户和会话 ID 的路由亲和关系不变。其他租户使用相同会话 ID 仍然隔离。进程重启或切换网关后，本地亲和记录和会话盐不会跨进程迁移。共享 Redis 配额不能保证 KV 缓存命中。

## 本机验收

```bash
.venv-platform/bin/python -B -m unittest tests.test_platform_rotation.RotationTests -v
INFERSHUTTLE_TEST_REDIS_SERVER="$(command -v valkey-server)" \
  .venv-platform/bin/python -B -m unittest tests.test_platform_rotation.RollingRestartTests -v
```

第二条也可使用本机 `redis-server` 的绝对路径。测试会启动临时回环服务、模拟推理后端和最多两个并行的 `./di serve` 进程，验证旧请求结束、跨网关并发和 RPM/TPM 计量、旧密钥撤销及日志脱敏。没有提供可执行文件时该测试会跳过。
