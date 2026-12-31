# InferShuttle

**把独立部署的大模型推理池接成一个 OpenAI 兼容服务，在维护前测清哪台主机可以下线。**

[快速开始](#快速开始) · [部署手册](docs/platform/README.md) · [API](docs/platform/api.md) · [Kubernetes](docs/platform/delivery.md) · [可靠性验收](docs/platform/acceptance.md) · [性能与复现](#性能与复现)

应用只配置一个服务地址和模型别名。InferShuttle 根据模型能力、实时负载和剩余容量选择后端，统一处理租户配额、流式响应、故障隔离和维护排空。各推理池可以使用不同数量的 GPU，独立启动、升级和恢复。

![应用通过 OpenAI 兼容 API 访问 InferShuttle。网关分流到两个独立的 Dynamo 与 vLLM 推理池。多网关可选 Redis 共享配额和维护状态。](docs/assets/platform.svg)

图中两台 GPU 主机互不直连，网关分别通过内网或 SSH 访问它们。A 上的 Dynamo 管理两个 vLLM 副本，B 上管理一个。计划维护时，网关把新请求交给另一池，旧池上的流继续生成。客户端始终使用原地址。

**同样每秒 16 个请求，维护 A 和 B 有什么差别？** 在[默认 Load-Aware 的三卡实测](docs/platform/precheck.md#两台主机的实际结果)中，撤 B 后 288 次请求全部按时完成。撤 A 后只剩单卡 B，288 次请求中有 34 次被拒绝。

<details>
<summary>查看同一流量下的三种情况和验收条件</summary>

双入口，Qwen3-0.6B，长短请求混合。首个输出需在 500 ms 内，后续平均每 token 不超过 15 ms。每轮分入口、分长短请求至少 95% 达标。

| 在线主机 | 达标 | 拒绝 | 最低达标吞吐 |
| --- | ---: | ---: | ---: |
| A 和 B | 288/288 | 0 | 14.84/s |
| 仅 B 单卡 | 254/288 | 34 | 13.11/s |
| 仅 A 双卡 | 288/288 | 0 | 14.85/s |

最后一列取三轮中最低的达标吞吐，包含最后一批请求的收尾时间。换模型、换负载后可[用自己的服务重测](docs/platform/pair.md)。即使网关仍然健康，若测量后又发生过一次维护，[预检](docs/platform/precheck.md)也会识别版本变化并拒绝复用旧结果。

</details>

## 快速开始

使用 Python 3.12，在[源码根目录](docs/platform/quickstart.md#先备好网关)执行。基础演练只需要 CPU。

```bash
./scripts/install.sh platform
./di resilience demo
.venv-platform/bin/python -B -m benchmarks.results
```

`resilience demo` 启动真实网关和两个模拟后端，逐个撤池，把拒绝和超时算进达标率，结束后回收服务。最后一条命令离线复算公开汇总，查看其中的 Load-Aware 表即可核对上面的三卡结果。想看排队、故障切换和断流处理，再运行 [`./di drill`](docs/platform/drill.md)。

本机装有 Valkey 或 Redis 服务端程序时，运行 [`./di drill fleet`](docs/platform/drill.md#双网关维护与崩溃恢复) 可以在一台电脑上验证两份网关如何协同排空、恢复服务和回收失联进程的槽位。演练启动独立的临时存储，无需连接已有数据库。

### 接入已有服务

下面假定本机 `127.0.0.1:18101/v1` 已提供 `Qwen/Qwen3-0.6B`。其他服务请先修改[单池配置](configs/serve.single.toml)里的地址、模型与限制。[从零启动后端或接入第二台主机](docs/platform/quickstart.md)

```bash
export INFER_API_KEY="$(openssl rand -hex 32)"
export INFER_ADMIN_KEY="$(openssl rand -hex 32)"
cfg=configs/serve.single.toml

./di serve --config "$cfg" --check
./di verify-pool --config "$cfg" --pool a
./di serve --config "$cfg" &
gateway_pid=$!
curl -fsS --retry 12 --retry-delay 1 --retry-connrefused http://127.0.0.1:14000/readyz
./di smoke --model qwen3-0.6b
```

在同一终端发起流式对话，或把应用的 `base_url` 设置为 `http://127.0.0.1:14000/v1`，使用 `INFER_API_KEY` 和模型别名 `qwen3-0.6b`。

```bash
curl -sSN http://127.0.0.1:14000/v1/chat/completions \
  -H "Authorization: Bearer $INFER_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen3-0.6b",
    "messages":[{"role":"user","content":"什么是 KV Cache？ /no_think"}],
    "max_tokens":80, "stream":true
  }'
```

```bash
./di admin status
if ./di admin drain --wait 120 && kill -TERM "$gateway_pid"; then
  wait "$gateway_pid" || test "$?" -eq 143
fi
```

`./di serve` 默认只监听回环地址。应用使用租户密钥，管理操作使用独立密钥。对外部署请使用 TLS，只开放[两条客户端路径](docs/platform/api.md)。模型后端、管理接口和 Redis 留在受控网络。

## 按现有环境部署

| 已有环境 | 推荐入口 |
| --- | --- |
| 一台或多台独立 GPU 主机 | [双池配置](configs/serve.toml) · [本机与 SSH 部署](docs/platform/quickstart.md) · [独立重连](docs/platform/tunnels.md) |
| 现有 LiteLLM Proxy | [作为一个池接入](docs/platform/litellm.md)，也可保留 [`./di gateway` 独立入口](docs/deployment.md) |
| 多个网关共享同一批 GPU | [双入口双池](docs/platform/pair.md) · [统一客户端地址](deploy/edge/README.md) · [共享配额](docs/platform/quota.md) · [排空与恢复](docs/platform/fleet.md) |
| 已有 Kubernetes | [网关镜像和 Helm](docs/platform/delivery.md) · [vLLM 与 Dynamo](docs/platform/engines.md) · [集群验收](deploy/e2e/README.md) |

单进程部署无需 Redis 或 Kubernetes。多网关可以共用 Redis 或 Valkey 协调配额、槽位和池版本。队列与会话亲和保留在各个网关进程内。一个推理池内如何分配 GPU、复用 KV 和执行生成，仍由上游引擎负责。

## 接入、运行与发布

- **增加推理池**　[校验模型与工具能力](docs/platform/compatibility.md)，通过[目录注册](docs/platform/catalog.md)更新单进程路由。运行中按[负载或预计 token 工作量](docs/platform/pools.md)选池。
- **维护服务**　为[巡检和维护分配不同权限](docs/platform/api.md#给值班任务分配权限)。[跨入口核对](docs/platform/check.md)可以发现版本错位和策略降级。[换代](docs/platform/fleet.md)时让旧网关失去向新池派发的资格。[轮换租户密钥](docs/platform/rotation.md)时共用原有的额度。
- **处理过载和故障**　[限制并发、每分钟请求数和 token](docs/platform/admission.md)。已发出内容的流[中断后不会自动重放](docs/platform/transition.md)。[节点断电演练](deploy/e2e/node-loss.md)分别检查旧流、新请求和共享名额。
- **定位慢请求**　按请求 ID 查看排队、选池和首次输出。接入 [Prometheus、Grafana 和 OpenTelemetry](docs/platform/observability.md)，从[看板](docs/platform/observability.md#查看服务状态)区分断流和延迟超标。
- **决定是否维护或升级**　[分档测量容量](docs/platform/capacity.md)，[逐个撤池](docs/platform/resilience.md)，[复核多轮结果](docs/platform/sweep.md)。[维护预检](docs/platform/precheck.md)会核对运行中的网关是否仍与测量时一致。[发布预检](docs/platform/release-gate.md)比较候选版本和基准。

## 深入引擎

- [数据并行与 KVCR](docs/deployment.md#本机多副本与-kvcr) 支持在多张卡上部署独立副本并复用同机前缀。
- [张量并行](docs/communication.md#四卡-tp) 可以将大模型拆到多张卡。四卡 PCIe 部署支持可选的 [CUDA Push AllReduce](docs/ops/push.md)。
- [预填充与解码分离](docs/communication.md#先验证-pd) 支持通过 NIXL / UCX 整批或分块传输 KV。跨机 PD 的两端需要[直接互通](docs/communication.md#两台单卡机)。
- [Agent KV](docs/cluster-kv/design.md) 在等待工具时用租约保留 CPU 上的 KV 前缀。切到同机另一副本可以补取，未命中时按完整历史重算。普通跨池路由不会迁移 KV。

## 性能与复现

[调度](docs/pressure/README.md) · [多卡通信](docs/ops/README.md) · [Agent KV](docs/cluster-kv/natural/README.md) · [复现指南](docs/results.md)

<details>
<summary>查看调度、通信和 Agent KV 实测结果与离线复算命令</summary>

以下为 RTX PRO 5000 72 GB 上的独立对照。TTFT 指发出请求到收到首个 token 的时间。调度与通信取同轮配对变化的中位数，Agent KV 取 12 对合成任务的均值。

| 场景 | 结果 |
| --- | --- |
| [Qwen3-8B 双机三卡](docs/pressure/README.md)，KV 配额受限，长短请求混排，对比 LiteLLM 2∶1 加权路由 | Token-Aware 的 TTFT P95 降低 8.49%，请求吞吐提高 3.66%。 |
| [单机四卡 PCIe](docs/ops/push.md)，BF16、2–16 KiB，对比逐尺寸调优的 FlashInfer | 规约耗时降低 6.96%–11.47%。[Qwen3-0.6B 单并发解码](docs/ops/tp-service.md)的输出吞吐提高 1.85%。 |
| [Qwen3-0.6B 双机 PD](docs/ops/kv.md)，对比调整 UCX 线程池阈值前后的整批 KV 读取 | 1K 输入的 TTFT P95 降低 14.58%–29.69%，4K 高负载的达标吞吐下降 15.77%。 |
| [Qwen3-8B 单机双卡](docs/cluster-kv/natural/README.md)，直连 Dynamo，56 条长请求挤占缓存，对比原生 KVCR | 工具返回后的平均 TTFT 从 865.1 ms 降至 124.5 ms，完整任务平均耗时缩短 2.7%。 |

用 Python 3.12 复算公开汇总表，无需 GPU 或模型。

```bash
python3.12 -B -m benchmarks.results
```

[规约耗时图](docs/assets/allreduce.svg) · [六卡联合压测](docs/p1/README.md)

</details>

## 参与开发

[命令入口](infer/__main__.py) · [网关实现](infer/platform) · [调度策略](infer/scheduler) · [测试与贡献](CONTRIBUTING.md) · [安全说明](SECURITY.md) · [对标与范围](docs/platform/milestones.md)

## 许可证

项目自有代码和文档采用 [MIT 许可证](LICENSE)，允许使用、修改和商用。分发时请保留版权与许可声明。第三方依赖、模型和数据集适用各自的许可条款。
