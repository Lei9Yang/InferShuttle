# 部署推理网关

已有 Dynamo、vLLM 或 LiteLLM 服务时，可以把网关作为独立 CPU 进程运行，也可以用容器或 Helm。三种方式都执行 `./di serve --config …`，读取同一套 TOML 配置。镜像和 Chart 只负责接入现有推理池，不创建 GPU 实例、下载权重或部署 Redis。

[首页](../../README.md) · [镜像](../../deploy/container/Dockerfile) · [Chart 默认值](../../deploy/helm/infershuttle/values.yaml) · [部署 GPU 服务](engines.md) · [共享池](fleet.md) · [监控](observability.md) · [真实集群验收](../../deploy/e2e/README.md)

| 运行方式 | 建议场景 | 后端地址 |
| --- | --- | --- |
| 本机 `./di serve` | 一台网关连接多台独立 GPU 主机 | 本机回环、[SSH 转发](tunnels.md)或内网地址 |
| 只读容器 | 已有主机、编排器或托管容器平台 | 容器网络能访问的私有 DNS 或 HTTPS 地址 |
| Kubernetes + Helm | 需要服务发现、滚动发布和多网关管理 | 集群内 Service DNS 或受保护的外部入口 |

## 先验证交付链

从仓库根目录运行。需要 Python 3.12、Helm 和 PyYAML，构建镜像时还需要 Docker。`--local` 仅临时监听 `127.0.0.1:14000` 和 `127.0.0.1:18000`，请确保两个端口空闲。

```bash
./scripts/install.sh platform
helm lint --strict deploy/helm/infershuttle
.venv-platform/bin/python -B -m unittest -v tests.test_delivery
.venv-platform/bin/python -B deploy/container/smoke.py --local

docker build -f deploy/container/Dockerfile -t localhost/infershuttle:dev .
.venv-platform/bin/python -B deploy/container/smoke.py --image localhost/infershuttle:dev
```

[冒烟测试](../../deploy/container/smoke.py)从 Chart 生成配置，使用一次性密钥和仅供测试的回环 HTTP 服务。它先检查无后端时进程存活、就绪探针失败，再接入模拟池，验证角色隔离、模型列表和聊天转发。收到首个流式分片后触发排空，确认新请求被拒绝、在途请求收到结束标记。容器模式保留默认入口，关闭外部网络，检查运行用户、镜像文件和只读根文件系统，然后发送 SIGTERM。模拟池不进入镜像。这些检查不衡量 GPU 性能。

Docker 26.1.5 的 BuildKit 和经典构建器均已通过这条镜像测试。修改 [.dockerignore](../../.dockerignore) 时保留每个 Python 子包的父目录规则，否则经典构建器可能跳过整个子包，直到启动网关时才会暴露。

## 单机容器接入现有后端

准备一个由网关用户可读的 `serve.toml`，保存在仓库外。下面的内网地址、模型名和容量需要按实际后端修改。`base_url` 以 `/v1` 结尾，`upstream_model` 对应上游 `GET /v1/models` 返回的 ID。容器内的 `127.0.0.1` 指向容器自身。

```toml
[server]
host = "0.0.0.0"
port = 14000
admin_key_env = "INFER_ADMIN_KEY"
metrics_key_env = "INFER_METRICS_KEY"
shutdown_timeout_s = 30

[[tenants]]
id = "default"
key_env = "INFER_API_KEY"
models = ["chat"]

[[pools]]
id = "a"
model = "chat"
upstream_model = "Qwen/Qwen3-0.6B"
base_url = "https://dynamo-a.example.org/v1"
slots = 8
```

由密钥管理器分别注入 `INFER_ADMIN_KEY`、`INFER_METRICS_KEY` 和 `INFER_API_KEY`。三者必须互不相同，至少 24 个可打印 ASCII 字符，不能带空格或换行。上游需鉴权时，另设 `api_key_env = "INFER_POOL_A_KEY"`，并把对应环境变量传给容器。不要复用租户、监控或管理员密钥。

```bash
export SERVE_TOML=/absolute/path/to/serve.toml
./di serve --config "$SERVE_TOML" --check

docker run --rm --name infershuttle \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777 \
  --stop-timeout 45 -p 127.0.0.1:14000:14000 \
  --mount "type=bind,src=$SERVE_TOML,dst=/etc/infershuttle/serve.toml,readonly" \
  -e INFER_ADMIN_KEY -e INFER_METRICS_KEY -e INFER_API_KEY \
  localhost/infershuttle:dev
```

`--check` 离线验证配置、凭据和可选分词器。启动后用另一个终端检查就绪状态和模型列表，确保该终端也有租户凭据。

```bash
curl -fsS http://127.0.0.1:14000/readyz
printf 'Authorization: Bearer %s\n' "$INFER_API_KEY" |
  curl -fsS -H @- http://127.0.0.1:14000/v1/models
```

维护前可执行 `docker exec infershuttle python lifecycle.py drain`，随后 `docker stop infershuttle`。网关以 UID/GID 10001 运行。镜像内没有本机配置、密钥、权重或 SSH 工具链。主机上的配置文件、环境变量和容器管理权限仍需限制访问。

## Kubernetes 部署

Chart 支持 Kubernetes 1.27 及以上的稳定 API。默认创建一个 Deployment、一个仅集群内部可达的 ClusterIP Service 和一份 ConfigMap。网关使用 Service DNS 发现后端，无需访问 Kubernetes API，也不挂载 ServiceAccount 令牌。

### 1. 准备已有资源

- 在目标命名空间准备名为 `infershuttle-credentials` 的 [Secret](https://kubernetes.io/docs/concepts/configuration/secret/)，包含上述三个同名键。Chart 逐项引用必要键，不创建 Secret。下例第二个池还需要 `INFER_POOL_B_KEY`。
- 使用集群可拉取的自建镜像，或在每个目标节点预加载本地镜像。默认 `localhost/infershuttle:dev` 只适合本地使用。正式发布应配置 `image.digest`，优先级高于 `image.tag`。私有仓库可通过 `imagePullSecrets` 引用已有凭据。
- 每个后端先验证模型列表和网络可达性。同一个模型别名下的模型版本、分词器、聊天模板和上下文上限应兼容。

### 2. 保存站点配置并预检

以下内容保存为集群环境自己的 `site.yaml`。Helm 数组会整组替换，修改租户或池时需写出完整列表。不要在 values、命令行参数、ConfigMap 或 URL 中保存密钥。

```yaml
image:
  repository: registry.example.org/inference/infershuttle
  tag: "build-42"
existingSecret: infershuttle-credentials
secretRevision: "1"
replicaCount: 2
gateway:
  server:
    strategy: load-aware
    max_queue: 64
    queue_timeout_s: 2
    request_timeout_s: 120
    shutdown_timeout_s: 125
    # 需要跨网关共享租户配额时启用，并在 Secret 中增加 INFER_REDIS_URL
    # redis_url_env: INFER_REDIS_URL
    # redis_namespace: inference-prod
  tenants:
    - id: default
      key_env: INFER_API_KEY
      models: [chat]
      max_concurrency: 6
      rpm: 60
      tpm: 120000
  pools:
    - id: a
      model: chat
      upstream_model: Qwen/Qwen3-0.6B
      adapter: openai
      base_url: http://dynamo-a.gpu.svc.cluster.local:8000/v1
      slots: 4
      token_capacity: 32768
      metrics_url: http://vllm-a.gpu.svc.cluster.local:8080/metrics
      namespace: di-a
    - id: b
      model: chat
      upstream_model: qwen-chat
      adapter: litellm
      base_url: https://litellm.example.org/v1
      api_key_env: INFER_POOL_B_KEY
      slots: 2
```

可用 `gateway.models` 指定模型上下文、输出预算和分词器。启用 Token-Aware 时，将真实分词器放在已有 PVC 中，填写 `tokenizerClaim` 和 `gateway.models[].tokenizer_file`，文件路径须位于只读挂载的 `/tokenizers/` 下。缺少可用估算时，调度器不会把字节数当作真实 token 数。跨主机传输令牌需要可信网络或 TLS。

为巡检程序和某个池的维护者分配[独立权限](api.md#给值班任务分配权限)时，可把以下 `operators` 合并进上面的 `gateway`。把两份密钥分别加入已有 Secret。轮换密钥值时更新 `secretRevision`，等待旧 Pod 全部退出后再验证旧凭据已撤销。

```yaml
gateway:
  operators:
    - id: monitor
      role: viewer
      key_env: INFER_VIEWER_KEY
    - id: service-a
      role: maintainer
      key_env: INFER_MAINTAINER_KEY
      pools: [a]
```

```bash
chart=deploy/helm/infershuttle
helm lint "$chart" -f site.yaml --strict
helm template infershuttle "$chart" -n inference -f site.yaml
```

检查清单中的 Secret 键名、Service 端口、模型别名及实际镜像。若已获准向目标集群发布，再执行下面的命令。命名空间和 Secret 需预先存在。若首次启用严格共享域，请先按下节初始化，直接等待就绪会超时。

```bash
helm upgrade --install infershuttle "$chart" -n inference \
  -f site.yaml --wait --timeout 5m
kubectl -n inference rollout status deployment/infershuttle
kubectl -n inference get pods -l app.kubernetes.io/instance=infershuttle
kubectl -n inference port-forward service/infershuttle 14000:14000
```

端口转发后可复用单机的 `curl` 命令。该操作只抽查一个 Pod。用 `./di admin status` 核对 `ready_by_model`，再逐个模型发出短请求。

### 第一次建立共享域

需要多副本共用池预算时，在已有 `site.yaml` 的 `gateway.server` 下设置如下字段。Secret 中加入独立的 `INFER_REDIS_URL`，并给每个 `gateway.pools[]` 增加唯一的发布版本，如 `version: east-v1`。同一池在不同副本上的定义必须一致。

```yaml
redis_url_env: INFER_REDIS_URL
redis_namespace: inference-prod
redis_registration: join
shared_pools: true
```

在确认是**全新部署**后，先安装但不要使用 `--wait`。在容器启动且网关报告 `domain_uninitialized` 后，从其中一个 Pod 显式初始化一次。以下命令要求 Bash、Helm 和 kubectl 都已选中同一个目标集群。检查选择器只匹配本次发布。

```bash
helm install infershuttle "$chart" -n inference -f site.yaml
pod=$(kubectl -n inference get pods -l app.kubernetes.io/instance=infershuttle \
  -o jsonpath='{.items[0].metadata.name}')
kubectl -n inference wait "pod/$pod" --for=jsonpath='{.status.phase}'=Running --timeout=3m
kubectl -n inference exec "$pod" -- ./di init-domain \
  --config /etc/infershuttle/serve.toml
kubectl -n inference rollout status deployment/infershuttle --timeout=5m
```

其他 Pod 会在后台重试加入。后续升级再使用 `helm upgrade … --wait`。不要把初始化放入每次启动都会执行的钩子。运行中的共享域意外变空时，先停止派发、恢复可信状态，按[共享存储恢复说明](quota.md)检查租约和维护记录。无数据时建立新域会丢失原配额与排空状态，旧网关也不会自动加入新域。K3s 验收只在可丢弃的独立测试域验证了这种更换。

Chart 默认使用 `gateway.server.ready_policy: all`。每个模型至少有一个可用池时，Pod 才通过 `/readyz`。这能避免缺少一个模型的新 Pod 在滚动升级时替换健康旧 Pod。如果某个模型的所有后端同时故障，同一 Service 下的所有网关也可能被摘除。需要隔离影响时，按业务分别部署网关和 Service，或显式选择 `any`，让仍有可用模型的网关继续接流。后者是裸机默认值，故障模型可能返回 503。两种模式下 `/livez` 都只报告进程存活，满槽本身不会触发重启。

安装后可在独立测试集群运行[滚动升级、全局排空与回滚验收](../../deploy/e2e/README.md)。

### 3. 可选外部入口

默认不创建公网入口。若集群已有 [Gateway API](https://gateway-api.sigs.k8s.io/guides/multiple-ns/) 的 v1 HTTPRoute CRD、实现控制器和 HTTPS 监听器，可在 `site.yaml` 增加以下设置。跨命名空间时，Gateway 的 `allowedRoutes` 必须允许本命名空间。

```yaml
httpRoute:
  enabled: true
  hostname: chat.example.org
  parentRef:
    name: edge
    namespace: gateway-system
    sectionName: https
networkPolicy:
  enabled: true
  allowedNamespaces: [gateway-system, monitoring, inference-admin]
```

离线预览时需显式模拟该 API。真实安装会检查集群能力。

```bash
helm template infershuttle deploy/helm/infershuttle -f site.yaml \
  --api-versions gateway.networking.k8s.io/v1/HTTPRoute \
  --show-only templates/httproute.yaml
```

[HTTPRoute](../../deploy/helm/infershuttle/templates/httproute.yaml)仅精确匹配 `/v1/models`、`/v1/chat/completions`，不设置兜底规则、正则或路径重写。HTTP 方法仍由网关校验。`/admin/*`、`/metrics` 和探针路径只保留在内部 Service。管理员用专用令牌，监控系统只分发只读指标令牌。发布后检查 HTTPRoute 的 `Accepted`、`ResolvedRefs`，并确认公网请求管理与探针路径由边缘直接拒绝。避免其他路由或 Ingress 以路径前缀 `/` 重新公开内部 Service。

[NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/)仅限制入站来源，要求 CNI 支持策略。名单中应写实际代理 Pod 所在的命名空间，可能与 Gateway 所在命名空间不同。它按来源和端口过滤，无法区分 HTTP 路径。出口策略需由集群侧放行 DNS、推理池、可选 Redis 和遥测收集器。由既有监听器处理 TLS、流式传输超时和响应缓冲。

## 扩容、变更与回滚

- **副本和容量**。每个 Pod 一个进程，路由历史、会话亲和、排队和熔断相互独立。默认池槽位也按进程计算。两副本各设 `slots: 4` 时可能同时向同一池发出 8 条请求，滚动时还可能临时新增一个 Pod。按峰值副本数分摊预算，并在后端保留并发保护。
- **共享租户配额**。默认每个网关独立限制租户并发、RPM 和 TPM。配置 `redis_url_env` 后，使用同一 Redis、命名空间与租户 ID 的副本共享这三项额度。不同环境要隔离命名空间。Redis 连接信息只来自 Secret。详见[跨网关配额](quota.md)。
- **共享池容量与排空**。仅设置 Redis 租户配额时，各进程仍独立控制池槽位和排空。需要协同的副本在 `gateway.server` 中额外设置 `shared_pools: true`，并为每个池显式填写版本，例如 `version: east-v1`。各副本上同一个池的 ID、版本、容量与能力声明必须一致。此时池槽位、在途 token、成员版本与全局排空状态按池共享。普通 `/admin/drain` 仍只排空当前网关，跨网关维护使用[共享池命令](fleet.md)。
- **弹性与干扰预算**。设置 `autoscaling.enabled: true` 后，[HPA](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) 根据 CPU 使用率调节网关副本数，要求集群提供资源指标。默认范围为 2–4，目标为 CPU 请求量的 70%，不扩缩 GPU。最低副本数至少为 2 时默认创建 [PodDisruptionBudget](https://kubernetes.io/docs/tasks/run-application/configure-pdb/)，一次允许一个自愿中断。
- **变更**。Service DNS 后的 Pod 增减由 Kubernetes 处理。每个池只代表一个地址。要单独观测和排空不同实例，就为各池提供独立稳定的入口。修改 values 后执行 Helm 升级，配置摘要变化触发滚动。配置使用 [ConfigMap subPath](https://kubernetes.io/docs/concepts/configuration/configmap/) 挂载，现有 Pod 不会自动更新。密钥轮换优先创建版本化 Secret，再修改 `existingSecret`。若原地更新 Secret，需要同步递增 `secretRevision`。
- **排空**。滚动策略为 `maxUnavailable: 0`、`maxSurge: 1`。新 Pod 的后端探测成功后才替换旧 Pod。旧 Pod 的 [preStop](https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/) 通过回环调用 `POST /admin/drain`，预留 5 秒让就绪状态传播，再由 SIGTERM 触发应用收尾。终止宽限期为 `shutdown_timeout_s + 15` 秒。长流可能超过默认的 30 秒等待上限，应据实际请求时长调整。
- **回滚**。先用 `helm history infershuttle -n inference` 找到上次成功版本，再运行 `helm rollback infershuttle <版本号> -n inference --wait`。Helm 不回滚外部 Secret、PVC、推理池或 Redis 数据。轮换期间旧密钥和新密钥可能分别由不同 Pod 接受，需规划客户端切换并保留可回退版本。

若唯一的共享池已全局排空，所有网关都可能保持未就绪，`helm upgrade --wait` 也会等待。先用 `kubectl -n inference port-forward pod/<新网关名称> 14000:14000` 直连已启动的新版 Pod，核对 `./di admin fleet-status` 中的版本与兼容状态，再由维护者恢复全局派发。不要只依赖负载均衡后的 Service 来完成恢复。

### 把网关分到不同节点

默认优先把副本放在不同主机，只有一个节点也能运行。要求同一版本跨节点部署时，把以下内容合并到已准备好[共享池](fleet.md)和相应密钥的 values 中。

```yaml
replicaCount: 2
topologySpread:
  enabled: true
```

要求 Kubernetes 1.30+、至少两个可调度节点和至少两个副本。开启 HPA 后看 `autoscaling.minReplicas`。保留 `MatchLabelKeysInPodTopologySpread` 特性，按 `pod-template-hash` 分开计算新旧版本的分布，避免旧 Pod 掩盖新版本集中在单台机器的情况。

Chart 按 `kubernetes.io/hostname` 设置 [Kubernetes 拓扑分布约束](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/)，最少两个域，最大偏差 1。`nodeTaintsPolicy: Honor` 会从分布计算中排除网关无法容忍的 `NoSchedule` 污点节点。例如，一个带该污点的控制节点加两个工作节点，第三个网关可以落在任一工作节点，形成 2 + 1 分布。Kubernetes 1.30–1.32 请保留默认启用的 `NodeInclusionPolicyInPodTopologySpread`。

如果只剩一个合格节点，第二个副本可能保持 `Pending`。滚动更新也需要能再运行一个 Pod 的余量。上线前用下列命令查看同一版本的实际位置。

```bash
kubectl -n inference get pods -l app.kubernetes.io/instance=infershuttle \
  -o custom-columns='POD:.metadata.name,VERSION:.metadata.labels.pod-template-hash,NODE:.spec.nodeName,READY:.status.containerStatuses[0].ready'
```

约束只在调度时生效。缩容、节点失效后，已有副本不会自动重新均衡。两个节点可能属于同一物理主机或同一可用区，推理池和共享存储还需各自的容灾方案。可用[多节点验收](../../deploy/e2e/README.md)独立核实驱逐、扩容与回滚。

### 优先连接附近的网关

如果调用方和网关常驻同一批节点，可以让集群内访问 ClusterIP 的**新连接**优先选择本机网关。例如，节点 A 和 B 各有一个网关，A 上的调用方可以优先连接 A，减少跨机流量。将下列内容合并到站点 values。

```yaml
service:
  trafficDistribution: PreferSameNode
```

Chart 仅在 Kubernetes 1.35+ 开放这两种[流量偏好](https://v1-35.docs.kubernetes.io/docs/concepts/services-networking/service/#traffic-distribution)。默认值 `""` 会省略该字段，沿用集群代理的分流策略。开启前确认 kube-proxy 或替代实现支持 EndpointSlice 的拓扑提示，按可用区分流时还需正确设置节点标签 `topology.kubernetes.io/zone`。

| 选项 | 优先使用 | 没有可用端点时 |
| --- | --- | --- |
| `PreferSameNode` | 调用方节点上的网关 | 先找同可用区，再扩大到全集群 |
| `PreferSameZone` | 调用方可用区内的网关，可能跨节点 | 扩大到全集群 |

Chart 保留跨节点回退，不设置 `internalTrafficPolicy: Local`。回退取决于[代理看到的可用端点](https://v1-35.docs.kubernetes.io/docs/reference/networking/virtual-ips/#traffic-distribution)，连接超时不会自动重放请求。节点突然掉电后，故障端点可能暂时仍在列表中。偏好无法加快故障检测，也无法迁移现有连接或 SSE 流。直连 Pod 会绕过 Service。Ingress 或 Gateway 可能自行选择 Pod，经过 ClusterIP 时也通常以代理所在节点判断距离。

如果大部分调用方集中在 A，本机网关可能过载，即使 B 仍有余量。观察各网关的请求量、排队和延迟，出现明显倾斜时可恢复空值。`gateway.pools[].weight` 影响网关接到请求后选择推理池的过程，不调节 Service 到各网关的分流比例。即使命中本机网关，访问 GPU 后端仍可能跨机。

### 固定副本数切换为 HPA

如果使用 Helm 4 服务端应用配置，首次从固定副本数改为 HPA 时，直接移除 Deployment 的 `spec.replicas` 可能使期望值短暂回到 1。在测试集群中，即使 `minReplicas: 2` 也观察到了这个窗口。按 Kubernetes 的[副本数字段交接方式](https://kubernetes.io/docs/reference/using-api/server-side-apply/#transferring-ownership)，先用新的字段管理者共同持有**当前值**，再由 Helm 移交给 HPA。

先将固定 `replicaCount` 调至预期下限以上或相等，等滚动完成。确保没有其他伸缩控制器正在写副本数。在 `hpa.yaml` 中准备 `autoscaling.enabled: true`、`minReplicas: 2` 和相应上限。以下给出切换命令，显式指定 kubeconfig 上下文。脚本默认做服务端预览，只有加 `--apply` 才会提交共管请求。

```bash
context=$(kubectl config current-context)
handoff=(python3 deploy/helm/prepare_hpa.py --context "$context"
  --namespace inference --release infershuttle --min-replicas 2)
"${handoff[@]}"
"${handoff[@]}" --apply &&
  helm upgrade infershuttle "$chart" --kube-context "$context" -n inference \
    -f site.yaml -f hpa.yaml --wait --timeout 5m
kubectl --context "$context" -n inference get deployment,hpa
```

[交接脚本](../../deploy/helm/prepare_hpa.py)检查 Helm 标签、就绪副本、现有 HPA、资源版本和 UID。遇到并发变更时不要强制覆盖。HPA 取得控制后避免再用手动扩缩或固定副本数的旧 values 反复覆盖它。新装 HPA 的初始收敛、回滚到固定副本和整机故障是独立场景。

### 轮换租户凭据

按[双钥轮换](rotation.md)把 `secondary_key_env` 加在原租户上。等所有 Pod 都接受新旧两把密钥后再迁移客户端，最后删除旧引用并逐 Pod 验证。两个密钥共享原租户的限额。滚动窗口中，`Service` 的一次成功返回不能证明所有 Pod 已切换。逐个入口用[只读检查](check.md)核对版本，直接对各入口用[租户自检](smoke.md)核对撤销。

## 故障定位

| 现象 | 先检查 |
| --- | --- |
| `CreateContainerConfigError` | Secret 所在命名空间、名称和引用键，特别是可选上游和 Redis 密钥 |
| `CrashLoopBackOff` | 配置与密钥格式、模型上下文设置、分词器挂载及文件权限 |
| 存活正常但未就绪 | Pod 到后端的 DNS、端口、TLS、`GET /v1/models`、模型名以及是否正在排空 |
| 扩容后吞吐不升 | 查看逐 Pod [监控](observability.md)和上游容量。增加网关不增加 GPU 算力 |
| 内部请求成功但外部不通 | 检查监听器、域名、路由绑定、实际代理命名空间与入站策略 |

[CI](../../.github/workflows/platform.yml)运行离线单测、回环网关测试、共享配额测试、Helm 和 Kubernetes schema 校验、镜像构建与隔离启动。工作流仅请求仓库读取权限，不发布镜像、不向集群部署。模板校验不能验证实际 CNI、网关控制器、存储和 GPU 性能。
