# InferShuttle 的位置与阶段验收

[首页](../../README.md) · [平台手册](README.md) · [真实服务结果](acceptance.md) · [集群验收](../../deploy/e2e/README.md)

**适合已经有几组模型服务、希望把它们放到同一入口独立运维的团队。** 例如两台 GPU 主机分别由不同团队管理，只允许网关访问。应用希望一直用同一套请求格式和模型名。维护人员要知道新池是否可以替换旧池、移走一台主机会损失多少服务能力，以及失败后怎样恢复。

## 这个项目值得演示的三件事

1. **更换一台主机，客户端保持不变。** 先核对新服务的模型、上下文和工具能力。排空旧池时保留在途流，用新的版本登记容量和能力。过期网关不能给新池签发请求。恢复前核对每个入口的状态。[用同一个 SDK 客户端走完整个流程](../../tests/test_platform_sdk.py) · [共享池换代](fleet.md)
2. **多开网关不会自动多出 GPU 预算。** 在共享池模式下，租户并发、速率、池槽位和在途 token 受跨进程约束。扩容、Pod 被驱逐、轮换密钥或维护入口时，能从另一份网关核对剩余预算与派发状态。[运行双网关演练](drill.md#双网关维护与崩溃恢复) · [只读核对](check.md) · [双钥轮换](rotation.md)
3. **把维护风险算到每类请求。** 分别测两池在线、撤 A、撤 B，保留拒绝和超时。对每个入口的长短请求单独验收，在维护前核实容量证据是否还适用于当前部署。突发断线和流式中断另外演练。[三卡实测](acceptance.md) · [维护预检](precheck.md) · [连续流量演练](transition.md)

## 各阶段如何对照

下面对照公开的功能和运维方式。没有在同一组机器上对这些框架进行性能排名。链接中的上游版本会继续变化。

| 阶段与对照 | InferShuttle 的选择 | 验收与适用边界 |
| --- | --- | --- |
| **1　接入与路由**　[LiteLLM Router](https://docs.litellm.ai/docs/routing) 提供部署选择、重试和冷却。[Dynamo Global Router 1.8](https://docs.nvidia.com/dynamo/v1.8.0/reference/components/global-router-configuration) 可在聚合池和拆分的预填充、解码池间选择。 | 通过 OpenAI 兼容地址连接独立网络中的服务。按模型契约、工具能力、上下文和预算过滤，再使用负载或 token 估计分流。池内 KV 路由交给 Dynamo。 | [池预检](compatibility.md)和[真实 LiteLLM 进程联测](../../tests/test_platform_litellm.py)覆盖别名、鉴权与切换。不同主机无需相互可达。网关不读取上游 GPU 显存或自动跨池搬运 KV。 |
| **2　故障隔离**　[SMG 健康检查](https://smg-project.github.io/smg/concepts/reliability/health-checks/) 使用探测阈值控制可服务状态。[Dynamo](https://docs.nvidia.com/dynamo/v1.8.0/reference/components/global-router-configuration) 支持在首次流式输出前改投其他池。 | 主动探测结合转发失败、冷却与分级恢复。网关已向客户端提交流后不重放。SSH 链路可单独重连。 | [真实断链记录](acceptance.md#维护切换时已开始的流怎么办)记录首个槽位与全量恢复的不同时间。网关不能在另一台机器续写已发到用户端的半条回答。 |
| **3　多入口与准入**　[LiteLLM 限额](https://docs.litellm.ai/docs/proxy/rate_limits)覆盖请求、token 和并发。[llm-d 路由高可用](https://github.com/llm-d/llm-d/blob/main/docs/operations/components/router-high-availability.md)描述多副本间协调与切换。 | Redis 或 Valkey 执行原子预留与续租。用共享版本号、维护者和池代次保护排空、换代与恢复。严格模式要求显式初始化。 | [并发演练](../../tests/test_platform_fleet_live.py)和[空库恢复](../../tests/test_platform_bootstrap_live.py)验证无法静默回到本地放量。队列和亲和保持在进程内。存储持久化、复制与备份恢复仍由运营方负责。 |
| **4　可部署与可观测**　[llm-d 代理](https://llm-d.ai/docs/dev/architecture/router/proxy)支持独立代理和 Gateway API 形态。[Dynamo Kubernetes](https://docs.nvidia.com/dynamo/v1.8.0/kubernetes/getting-started/quickstart)提供集群内服务部署方式。 | CPU 进程、只读容器、Helm 共用配置模型。可接入已有 Gateway API 的 HTTPS 监听器，按 Pod 抓取指标，关联请求、追踪和运维动作。 | [K3s 验收](../../deploy/e2e/README.md)使用真实控制器和模拟模型。[GPU 工作负载示例](engines.md)需要目标集群的设备插件、权重和对应运行时。HPA 只增加网关。 |
| **5　容量与发布**　[inference-perf](https://github.com/kubernetes-sigs/inference-perf)提供模型服务负载测试。[Argo Rollouts 分析](https://argo-rollouts.readthedocs.io/en/stable/features/analysis/)按度量和条件作发布决策。 | 将入口身份、有效策略、实际 token 长度、移除和恢复的回执纳入一次验收。按连续速率档判断失去任意一池时的服务能力，发布前再与基准配对比较。 | [双入口逐池测试](sweep.md)和[发布检查](release-gate.md)给出可供 CI 读取的结果与退出码。没有自动改变生产流量、部署新版本或执行回滚。 |
| **6　谁能维护哪一池**　[LiteLLM 角色](https://docs.litellm.ai/docs/proxy/access_control)覆盖全局管理、只读查看与团队权限。[Kubernetes 拓扑分布](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/)约束新副本的位置。 | 先按[实测的维护对象和速率](sweep.md#计划维护哪台主机)判断是否达标，巡检任务只读核对，具名维护者只能排空和恢复清单内的池。可要求同一网关版本跨节点放置。 | [双入口角色验收](../../tests/test_platform_operator_live.py)核实身份、写入边界和审计归属。运维账号在配置中管理。角色不含组织目录或单点登录，调度约束也不会自动搬迁已有 Pod。 |
| **7　入口节点失联**　[Kubernetes 节点控制器](https://kubernetes.io/docs/concepts/architecture/nodes/)通过心跳判断节点状态，[EndpointSlice](https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/)描述可用后端，[HAProxy](https://docs.haproxy.org/3.2/configuration.html)可以直接检查每个后端。 | 把节点失联和主动驱逐分开。提供[双入口代理](../../deploy/edge/README.md)和可选的[同节点优先](delivery.md)，同时观察老流、共享占用与新请求。 | [工作节点实测](../../deploy/e2e/node-loss.md)以客户端结果和后端执行回执检验恢复，记录控制面摘除后仍有超时的负例。没有验证 Redis 高可用或跨地域切流。 |
| **8　测完后还能相信这批数据吗**　[Argo Rollouts](https://argo-rollouts.readthedocs.io/en/stable/features/analysis/#inconclusive-runs) 区分分析未决与失败，[Kubernetes](https://kubernetes.io/docs/reference/using-api/api-concepts/#resource-versions) 用对象版本检测并发更新。[Redis 复制说明](https://redis.io/docs/latest/operate/oss_and_stack/management/replication/)界定副本确认的保障范围。 | [维护预检](precheck.md)从原始文件核算指定池和速率，再用两轮只读采样核对实例、策略、池定义和最终恢复版本。只有通过才返回条件写入所需的共享版本。 | [版本与时间反例](../../tests/test_resilience_precheck.py)覆盖双入口同时漂移、批次过期和在途请求。[存储验收](storage.md)覆盖快照重启与追平后的计划切换，未验证失联自动选主或数据零丢失。 |

## 组合与边界

- 已用 LiteLLM 管理多供应商和费用时，可[把现有 Proxy 当作一个池](litellm.md)。需要更广的 OpenAI API 覆盖或用户计费后台时，保留相应上游服务。
- 需要跨集群 KV 可见性时，先评估 [Dynamo Pool Relay 1.8](https://docs.nvidia.com/dynamo/v1.8.0/reference/components/pool-relay-configuration) 的事件汇总能力与网络要求。这里的[Agent KV 实验](../cluster-kv/design.md)针对工具等待期间的前缀保留与恢复，工作范围见独立实验。
- 需要自动分配 GPU、管理模型权重、弹性扩缩推理副本时，结合现有引擎、集群控制器和容量规划。这里没有实现 GPU 资源管理器、托管数据库或完整的企业身份系统。

最有效的验收是使用自己的模型、请求分布和可用性目标，独立检查一次[正常接入](quickstart.md)、一次[计划维护](fleet.md)与一次[突发故障](transition.md)。
