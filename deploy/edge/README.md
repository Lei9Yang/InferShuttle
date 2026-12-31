# 给两个网关一个客户端地址

[双入口配置](../../docs/platform/pair.md) · [HAProxy 配置](haproxy.cfg) · [工作节点失联实测](../e2e/node-loss.md) · [平台手册](../../docs/platform/README.md)

已有两份网关时，可以用现成的负载均衡器给客户端一个固定地址。下面的例子使用 HAProxy 3.2，监听 `127.0.0.1:14800`，直接探测 `14000` 和 `14001` 两个网关。每份网关再按模型能力、负载和预算选择推理池。两台网关共用的配额和排空由 Redis 或 Valkey 协调。

```text
客户端 → HAProxy :14800 ┬→ 网关 :14000 ┬→ 推理池 A
                       └→ 网关 :14001 ┴→ 推理池 B
                            ↕ 共享配额与维护状态
```

## 接到两份本机网关

按[双入口部署步骤](../../docs/platform/pair.md)完成建域、两份网关的启动和 `fleet-check`。保持服务运行。在另一个终端从仓库根目录执行以下命令。示例只在回环接口接收明文 HTTP，无需向 HAProxy 提供任何平台密钥。

```bash
haproxy -c -f deploy/edge/haproxy.cfg &&
  haproxy -db -f deploy/edge/haproxy.cfg
```

回到持有测试租户密钥的终端，等两个后端健康后验证客户端路径。它会发出模型查询、一次普通生成和一次流式生成。

```bash
./di smoke --base-url http://127.0.0.1:14800/v1 --model qwen3-0.6b
```

客户端使用这个地址，运维仍然直连 `14000` 与 `14001`。对外只路由 `/v1/models` 和 `/v1/chat/completions`，其他路径由代理返回 404。租户凭据由目标网关检查。代理不记录请求头、请求体或生成正文。

在专用测试环境中，可以先[对其中一个网关做本地排空](../../docs/platform/api.md)，观察 HAProxy 报告它下线后继续从 `14800` 运行自检。使用原网关的管理端口解除本地排空，等它再次被标为健康，重新核对两份网关。结束时在代理前台按 Ctrl+C，再按双入口手册关闭这次测试的网关。

## 为什么直接探测每个入口

探测单个轮转地址时，健康的网关可能替失联的网关回答。这里每 500 ms 单独请求各网关的 `/readyz`，连续两次失败后摘除，连续两次成功后重新接入。服务连接超时 400 ms，设定 `retries 0`，避免外层重发已经执行的生成。检测期间仍可能返回 503，收到部分正文的旧流也不能转移。具体时序受连接、健康检查耗时和并发影响。[HAProxy 3.2 配置参考](https://docs.haproxy.org/3.2/configuration.html)

这些值针对本地低时延部署。跨机时请按网络质量重新选择阈值，匹配最长生成、空闲超时和网关就绪策略。过短的超时会摘除慢但可用的后端。若入口承载多种模型，全局就绪不能取代逐模型的可用性检查。

### 只在未发出请求时换一个入口

默认配置关闭重试。如果希望在 TCP 建连失败、还没发出请求时尝试另一入口，可在启动或校验代理时显式设 `DI_CONNECT_FALLBACK=1`。使用相同参数正常重启或重载你自己的代理。下例用于替代首次启动的命令，同一端口只启动一份代理。

```bash
DI_CONNECT_FALLBACK=1 haproxy -c -f deploy/edge/haproxy.cfg &&
  DI_CONNECT_FALLBACK=1 haproxy -db -f deploy/edge/haproxy.cfg
```

配置只允许 [`retry-on conn-failure`](https://docs.haproxy.org/3.2/configuration.html#4-retry-on) 并且只尝试一次改连。目标已收到 POST 后返回 503、未发响应就断开或中途断流时，前置代理不会向另一份网关重发。客户端 SDK 和网关到模型池之间还有自己的重试逻辑，应分别核对。[回环测试](../../tests/test_delivery_proxy.py)使用独立端口和两个模拟网关，能核实这三种失败下的实际调用次数。

```bash
DI_LIVE=1 INFERSHUTTLE_TEST_HAPROXY="$(command -v haproxy)" \
  .venv-platform/bin/python -B -m unittest -v tests.test_delivery_proxy
```

## 部署边界

- 这是一份单代理、两个固定地址的配置。生产入口仍需自己的冗余、TLS、访问控制、流量限制和监控。跨网络转发租户凭据时使用受保护且验证身份的连接。不要把样例的明文监听直接开放到公网。
- Kubernetes 内优先使用已有的 [HTTPS Gateway](../../docs/platform/delivery.md)。需要主动健康检查时，确认数据面可以独立跟踪、探测和更新各个后端。直接写入临时 Pod IP 的配置只用于[隔离实验](../e2e/node-loss.md)，重建后地址可能变化。
- 计划维护一台 GPU 主机时应使用[全局排空](../../docs/platform/fleet.md)，让所有网关停止向该池派发。只摘掉一个网关仍允许其他网关继续使用该池。
