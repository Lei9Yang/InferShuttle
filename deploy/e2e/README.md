# 在一次性 Kubernetes 集群验收网关

[网关部署](../../docs/platform/delivery.md) · [共享推理池](../../docs/platform/fleet.md) · [验收脚本](cluster.py) · [集群内探针](probe.py) · [CI 配置](../../.github/workflows/platform.yml)

这套验收回答一个具体问题。当网关 A 正在转发一条流式请求，网关 B 排空它占用的推理池，后续扩容、重启和回滚是否仍能正确处理流量？

| 环境 | 状态 |
| --- | --- |
| 单节点 K3s v1.37.4+k3s1，Debian 13 ARM64，Helm 4.3.3，Redis 7.4 | 在隔离虚拟机实际运行。扩展验收使用 Metrics Server、K3s 网络策略、Gateway API 和 Traefik 3.8.1 |
| 两节点 K3s v1.37.4+k3s1，独立的 Debian 13 ARM64 虚拟机，同一台宿主机 | 两个网关分布到不同节点，`--spread` 基础检查 12/12 通过。另起命名空间，加 HTTPS、网络隔离和 HPA 的扩展检查 16/16 通过。使用同版本 Helm、Redis 和 Traefik。 |
| GitHub Actions 的 kind v0.33.0，Kubernetes 与 kubectl v1.36.4，Linux amd64 | 一个带污点的控制节点和两个工作节点。查看[每次提交的验收结果](https://github.com/Lei9Yang/InferShuttle/actions/workflows/platform.yml)中的 `Cross-node rollout and shared pool drain`。 |

Kubernetes、Helm、网关进程和 Redis 都实际运行。上游由[测试后端](../../benchmarks/drill/backend.py)模拟，不需要 GPU、模型、现有服务凭据或私有镜像仓库。负载下关闭工作节点的实测见[节点故障演练](node-loss.md)。推理性能见[独立的三卡实测](../../docs/platform/acceptance.md)。

## 验收经过哪些步骤

1. 脚本创建随机的 `infer-check-<12 位十六进制后缀>` 命名空间，启用受限 Pod 安全标准。一次性租户、监控、管理员和 Redis 凭据通过标准输入写入 Secret。测试使用本地导入的镜像，拉取策略为 `Never`。
2. 启动 Redis、两个各有一个共享槽位的模拟池和一个客户端。Helm 安装两个网关副本。严格加入模式下，两份网关都保持未就绪。执行一次显式初始化，再从另一份网关重复调用，核对共享域一致。通过 Service 检查 SSE、监控凭据和租户访问管理接口时的 401。再以巡检与指定池维护身份直连两个网关，验证越权被拒、授权写入和本地审计记录一致。
3. 第一副本保持一条在途流，第二副本确认该槽位已占用，并把另一条请求发到空闲池。全局排空繁忙池后，新请求绕开它，在途流仍收到完整结果与 `[DONE]`。
4. 用 Helm 扩至三个副本，逐 Pod 确认维护状态。随后缩回两个副本并改变 `secretRevision` 触发滚动重启，再次检查排空状态。这里验证重启行为，凭据内容保持不变。
5. 恢复该池、回滚至 Helm 第一个修订版本，再通过 Service 发起流式对话。随后向 [Eviction API](https://kubernetes.io/docs/concepts/scheduling-eviction/api-eviction/) 请求驱逐正在转发流的 Pod，核对旧流结束、另一 Pod 能接新单以及替代 Pod 就绪。
6. 为另一测试租户滚动增加第二把密钥。旧密钥从 Pod 1 占用唯一名额时，Pod 2 上的新密钥应收到 429。旧流结束后，新密钥能接单。滚动移除旧密钥，逐 Pod 确认旧密钥失效、共享版本保持不变。
7. 排空池 A，登记新一代并更新上游地址和模型 ID。旧网关恢复时收到版本不匹配，新网关在上游未启动时收到健康拒绝。此时 B 继续服务。启动新上游，等两份网关都探测成功，恢复 A 并暂时排空 B，检查原模型别名仍可获得完整结果。最后恢复 B。
8. 删除专用、无持久化的测试 Redis Pod。逐入口确认存活、未就绪且不能以本地槽位接单。空库替代后，旧进程不能自动加入新域。仅在本实验中重新初始化空域并受控滚动替换网关。退出前核对命名空间 UID，仅清理脚本创建且身份未变的命名空间。

本例只服务一个模型别名 `chat`。Helm 默认 `ready_policy: all`，要求每个别名都有可用池。若同一 Deployment 上两个别名中的一个失去最后一个池，所有副本都可能返回 `/readyz` 503，导致 Service 无法访问另一个健康别名。需要隔离故障时可按模型拆分 Deployment 和 Service。使用 `any` 时仍需处理部分模型返回 503 的情况。单独直连 Pod 的容灾测试无法证明经 Service 的请求仍能成功。

## 本地用 kind 复现

在仓库根目录使用 Bash。准备可独占的本机 Docker 环境、Python 3.12、[kind v0.33.0](https://github.com/kubernetes-sigs/kind/releases/tag/v0.33.0)、kubectl 1.36.4 和 Helm 4.3.3。构建网关及首次取得公共镜像需要网络。下面使用独立 kubeconfig 和一次性镜像标签，避免覆盖已有开发镜像。

```bash
(
  set -euo pipefail
  umask 077
  export KIND_EXPERIMENTAL_PROVIDER=docker
  workspace=$(mktemp -d)
  unset HELM_KUBEAPISERVER HELM_KUBETOKEN HELM_KUBECONTEXT
  export KUBECONFIG="$workspace/config"
  cluster="di-$(python3 -c 'import secrets; print(secrets.token_hex(8))')"
  context="kind-$cluster"
  gateway="localhost/infershuttle:$cluster"
  cache="localhost/lab-redis:$cluster"
  node="kindest/node:v1.36.4@sha256:099e049362a1526b2db71494e1947aae99bd16290d7c895f2b7ea312e3cbfaed"
  redis="redis@sha256:7f7d30b7fdd09467bac58198a1f166dd69789d348d4fe859cccb20e0cf287fbe"

  docker build -f deploy/container/Dockerfile -t "$gateway" .
  docker pull "$redis"
  docker tag "$(docker image inspect --format '{{.Id}}' "$redis")" "$cache"

  existing=$(kind get clusters)
  if grep -Fxq "$cluster" <<< "$existing"; then
    echo "拒绝复用已有集群" >&2
    exit 1
  fi
  trap 'kind delete cluster --name "$cluster" --kubeconfig "$KUBECONFIG"' EXIT
  kind create cluster --config deploy/e2e/kind.yaml --name "$cluster" --image "$node" \
    --kubeconfig "$KUBECONFIG" --wait 180s
  test "$(kubectl config get-contexts -o name)" = "$context"
  test "$(kubectl config current-context)" = "$context"
  kind load docker-image "$gateway" "$cache" --name "$cluster"
  kubectl --context "$context" -n kube-system rollout status deployment/coredns --timeout=120s
  python3 deploy/e2e/cluster.py --context "$context" --spread \
    --image "$gateway" --redis-image "$cache"
)
```

[kind 配置](kind.yaml)创建一个控制节点和两个工作节点。上面启用了 `--spread`，预期有 12 组 `PASS` 和 `Removed test namespace`。子 shell 退出时还会清理本次创建的 kind 集群，宿主机仍保留镜像和构建缓存。被强制终止时清理可能来不及执行，检查 `kind get clusters` 和本次运行输出，先核对集群名称和归属。

## 已有一次性 K3s 测试环境

使用只包含测试集群的[独立 kubeconfig](https://docs.k3s.io/cluster-access)。脚本要求显式的 `--context`，无法判断传入的集群能否丢弃。不要对生产或共用集群运行。命名空间由脚本自行分配，无需传入命名空间参数。

在所有可调度节点上[预先导入](https://docs.k3s.io/add-ons/import-images)与节点架构匹配的网关和 Redis 7.4 镜像。仅在宿主 Docker 中存在镜像时，K3s 的 containerd 可能仍然看不到它。下例展示脚本默认的本地镜像名，使用其他标签时请相应替换。网关镜像需要 `仓库:标签` 形式。

```bash
(
  set -euo pipefail
  unset HELM_KUBEAPISERVER HELM_KUBETOKEN HELM_KUBECONTEXT
  export KUBECONFIG=/absolute/path/to/disposable-k3s.yaml
  context=disposable-k3s
  test -r "$KUBECONFIG"
  test "$(kubectl config get-contexts -o name)" = "$context"
  test "$(kubectl config current-context)" = "$context"
  python3 deploy/e2e/cluster.py --context "$context" \
    --image localhost/infershuttle:dev \
    --redis-image localhost/lab-redis:7.4
)
```

### 额外检查副本分布、HPA、网络策略与真实 HTTPS 入口

基础验收包含 11 组检查。以下参数可以单独启用，全部打开时共 16 组 `PASS`。kind 默认配置不具备这里的全部依赖，线上使用的控制器也需要自己验收。

| 参数 | 前提和断言 |
| --- | --- |
| `--spread` | Kubernetes 1.30+ 且有两个可调度节点。通过 Chart 开启跨主机分布。读取就绪 Pod 的实际节点，在扩缩、驱逐与更新后再次核对。 |
| `--hpa` | 资源指标可用。先[交接副本数](../../docs/platform/delivery.md#固定副本数切换为-hpa)，在 Helm 升级期间采样，确认期望和就绪副本均未低于 2。短时查询测试模型列表触发 CPU HPA 扩到 3，核对每个池共享槽位仍为 1。8% 目标只用于本例。 |
| `--network-policy` | CNI 支持策略。创建第二个一次性命名空间，从不带凭据的 Pod 能访问对照服务，但不能直接连接网关。原命名空间仍能访问。 |
| `--edge` | 启用 Gateway API v1，安装下述隔离控制器，执行端有 OpenSSL 3。临时生成一份只用于本次随机主机名的证书，客户端校验主机名和证书。确认 HTTPRoute 的 `Accepted`、`ResolvedRefs`，未认证的模型列表返回 401，已认证的请求和流式对话可用。测试流首个正文分片到结束间隔超过 2 秒。管理、监控、探针及多余路径均返回 404。 |

实测环境关闭了 K3s 自带的默认 Traefik 实例，保留 Gateway API CRD 和离线镜像。以下命令只适用于**专用的、可整体销毁的测试集群**，不要安装到已有网关控制器的环境。配套 Chart 会创建集群级 CRD、角色与 GatewayClass，使用同一版 K3s 包内的 Chart 和镜像。测试[配置](traefik-test.yaml)仅创建 443 端口的 ClusterIP，不分配公网地址。示例在 K3s 节点上执行，使用只指向该集群的 kubeconfig。

```bash
context=$(kubectl config current-context)
charts=/var/lib/rancher/k3s/server/static/charts
helm install di-edge-crd "$charts"/traefik-crd-41.6.101+up42.4.1.tgz \
  --kube-context "$context" -n di-edge-lab --create-namespace --wait
helm install di-edge-lab "$charts"/traefik-42.4.101+up42.4.1.tgz \
  --kube-context "$context" -n di-edge-lab -f deploy/e2e/traefik-test.yaml --wait
kubectl --context "$context" -n di-edge-lab get gatewayclass,service
python3 deploy/e2e/cluster.py --context "$context" --edge --hpa --network-policy \
  --image localhost/infershuttle:dev --redis-image localhost/lab-redis:7.4
```

在两个可调度节点上复现 16 项检查时，给最后一条命令再加 `--spread`，将相同的两个本地镜像导入每个节点。网络策略阻断、TLS 验证、跨 Pod 租户密钥轮换、替换池和空库恢复均使用真实请求检查。HPA 在测试中把网关从 2 份扩到 3 份，两池的共享槽位各自仍为 1。

脚本清理本轮命名空间，不管理预装的控制器、CRD、镜像和集群。测试完成后应销毁本次专用集群。网关的真实 Kubernetes 部署可直接复用已有的 [Gateway](https://gateway-api.sigs.k8s.io/guides/tls/) 和 [Traefik Gateway API 提供器](https://doc.traefik.io/traefik/reference/install-configuration/providers/kubernetes/kubernetes-gateway/)，无需安装这些测试组件。

## 常见失败

| 现象 | 先检查 |
| --- | --- |
| `ErrImageNeverPull` | 节点镜像存储中的完整名称和标签是否与两个镜像参数一致 |
| 扩到第三个网关时停在 `2/3` | 用 `kubectl describe pod` 查看 `FailedScheduling`。若提示拓扑偏差，核对[节点分布配置](../../docs/platform/delivery.md#把网关分到不同节点)中的 `nodeTaintsPolicy: Honor`，并检查两个工作节点的剩余资源。 |
| 网关一直未就绪 | CoreDNS、Redis 和两个模拟池是否启动，网关能否解析 `cache`、`pool-a` 和 `pool-b` |
| Helm 更新发生字段冲突 | 验收期间让 Helm 独占副本数配置，避免手动扩缩同一 Deployment |
| `namespace identity changed` | 脚本已拒绝清理名称相同但 UID 改变的对象。先确认对象归属，不要按前缀批量删除 |

## CI 与本地检查的区别

[Serving gateway 工作流](../../.github/workflows/platform.yml)的 `kind` 作业在独立 GitHub 托管 runner 上校验工具 SHA-256，构建并导入本地镜像，再运行同一脚本。它不使用已有集群凭据、不推送镜像，也不发布到其他集群。

不具备容器运行时时，可在装有 Helm 和平台依赖的环境运行 `.venv-platform/bin/python -B -m unittest -v tests.test_delivery`。这些检查模拟集群命令，并用实际 Chart 和 `./di serve --check` 检查生成配置，无法代替真实集群验收。
