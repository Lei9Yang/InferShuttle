# InferShuttle 使用手册

[首页](../../README.md) · [双入口双池接入](pair.md) · [接口契约](openapi.yaml) · [运行结果](acceptance.md) · [与相关项目的分工](milestones.md) · [贡献指南](../../CONTRIBUTING.md)

如果手头已有一个推理服务，从[单池接入](quickstart.md)开始。想先了解系统在故障时的行为，只需 Python 3.12，按下面的命令运行。所有临时进程都在本机，模型回复来自模拟服务。

```bash
./scripts/install.sh platform
./di drill
./di resilience demo
```

第一条演练回答“断开时用户看到了什么”，第二条回答“少一个池后，有多少请求仍按时完成”。[阅读结果](drill.md)

本机有 Valkey 或 Redis 服务端程序时，还可以运行 [`./di drill fleet`](drill.md#双网关维护与崩溃恢复)。从一个入口排空另一个入口正在使用的池，再让持有槽位的网关退出，观察存活的网关如何接管后续请求。

## 服务是怎样连起来的

![两个独立的推理池共用 OpenAI 兼容入口，可选共享状态](../assets/platform.svg)

- **应用**只知道网关地址、租户凭据和模型别名。每次都发送完整的消息历史。网关选择一个符合要求的池，把请求中的别名换成上游模型名，收到结果后再换回来。
- **推理池**是一组共享同一个上游服务地址的模型副本。Dynamo 可以在池内为请求选择 vLLM 实例。也可以直接接入 vLLM 或 LiteLLM。两组独立的池可以分别维护，网关需要能访问它们。
- **网关副本**各自处理连接、排队、探测和会话亲和。多个网关共用同一批 GPU 时，可通过 Redis 或 Valkey 共享租户额度、池容量和排空状态。停一份网关和停一台 GPU 主机使用不同的管理命令。

## 按任务查找

| 我想做的事 | 操作入口 |
| --- | --- |
| 启动或接入模型，发送第一次对话 | [从一个服务到两台主机](quickstart.md) · [自动恢复 SSH 转发](tunnels.md) · [现有 LiteLLM](litellm.md) |
| 接入应用，核对 SSE 与工具调用 | [鉴权、OpenAI Python 示例与错误行为](api.md) · [客户端自检](smoke.md) · [OpenAPI 3.1](openapi.yaml) |
| 增加或替换后端 | [核对模型契约](compatibility.md) · [单网关热更新](catalog.md) · [多网关排空与换代](fleet.md) |
| 决定如何选池和应对过载 | [选池、熔断与恢复](pools.md) · [租户准入与排队](admission.md) |
| 部署多个网关，更新密钥 | [共享配额与首次初始化](quota.md) · [统一客户端地址](../../deploy/edge/README.md) · [跨入口只读检查](check.md) · [凭据轮换](rotation.md) |
| 使用容器和 Kubernetes | [镜像、Helm、路由和 HPA](delivery.md) · [Dynamo 或 vLLM 工作负载](engines.md) · [隔离集群验收](../../deploy/e2e/README.md) |
| 定位慢请求或服务异常 | [请求追踪、监控、告警和审计](observability.md) · [中断与恢复演练](transition.md) · [工作节点失联](../../deploy/e2e/node-loss.md) |
| 准备维护或验证恢复 | [核对容量证据和当前部署](precheck.md) · [共享存储切换与重启](storage.md) |
| 比较调度和底层算子 | [调度实验](../pressure/README.md) · [CUDA 规约和 KV 传输](../ops/README.md) · [Agent KV](../cluster-kv/README.md) |

## 维护一台 GPU 主机

假设 A 两卡、B 单卡，计划更新 A 的模型。先核实一台单卡主机是否有足够的剩余容量。

**在独占测试环境测容量。** 按[单池容量](capacity.md)确定输入长度、输出预算、速率与业务目标。分别在[单入口](resilience.md)或[多入口](fleet-resilience.md)运行逐池撤除测试。需要多个速率和重复时，用[批量采集与离线复算](sweep.md)。这类实验会主动排空整个共享域，不能拿在线流量试跑。用[发布检查](release-gate.md)把候选与基准配对。[一组真实结果](acceptance.md)解释为什么成功率看起来很好时，维护仍可能失败。

**复核现场。** 用 [`fleet-check`](check.md)核对所有预期的直接入口。若手中有原来这组网关的原始测量，可用[维护预检](precheck.md)核对容量、时效与两轮现场快照。其他测试集群的证据不能直接放行当前部署。

**执行已计划的维护。** 按[全局排空流程](fleet.md#排空换代与回滚)让目标池停止接收新请求，等共享在途数清零，并到后端确认任务完成。换代后核对新配置、上游版本与各入口的模型探测。用原维护者和对应版本恢复，最后从业务入口跑[自检](smoke.md)。检查未通过时保留排空，优先修复缺失的入口或模型。

## 快速排查

| 现象 | 先查什么 |
| --- | --- |
| 模型列表里有模型，生成却返回 503 | 列表表示租户有使用权限。查看 `./di admin status` 中对应模型的 `ready_by_model` 与各池 `blocked`、`health`、`probe_error`。 |
| 维护后仍返回 429 | 区分租户额度、共享槽位和本地排队限制。网关扩容不会让共享 GPU 变多。检查[准入原因](admission.md)及[指标](observability.md)。 |
| 生成到一半连接中断 | 已提交的流不会自动改投。保留请求 ID 和结束状态，按[流式协议](api.md)区分完整输出与截断。涉及外部工具时，先确定调用有没有产生副作用。 |
| 刚启动的所有 Pod 都未就绪 | 检查模型可达性、全局排空状态和共享域。只有确认这是新环境时才做[首次初始化](quota.md)。空库不能证明没有历史状态。 |
| 多入口的结果不一致 | 直连各份网关运行[只读核对](check.md)，比较进程、共享域、版本和实际分流策略，避免把同一负载均衡地址填写两次。 |

[返回首页](../../README.md)
