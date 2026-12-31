# 将 GPU 服务接入 Kubernetes 网关

模型放在 GPU 侧，网关只保存服务地址、容量和鉴权引用。已有可用的 OpenAI 兼容推理服务时，直接从[接入网关](#接入网关)开始。没有 Kubernetes 的机器可以继续使用[裸机部署](../deployment.md)和 [SSH 转发](tunnels.md)。

[首页](../../README.md) · [容器与 Helm](delivery.md) · [推理池](pools.md) · [离线测试](../../tests/test_platform_engines.py)

| 路线 | 需要的资源 | 客户端流量经过的服务 |
| --- | --- | --- |
| [原生 vLLM](../../deploy/engines/vllm.yaml) | 一张可独占 GPU、已装好权重的 PVC、Kubernetes 原生资源 | 网关 → `qwen3-vllm.gpu.svc:8000` |
| [官方 Dynamo DGD](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/examples/backends/vllm/deploy/agg.yaml) | NVIDIA Dynamo 平台及其 Operator、单卡 worker 和独立 Frontend | 网关 → `vllm-agg-frontend.gpu.svc:8000` → worker |

两条路线任选一条即可。示例用 `gpu` 命名空间放后端，`inference` 放网关。两者的 `localhost` 不相通，不能把主机端的回环地址直接复制给网关 Pod。已有其他命名空间时，同时调整 Service DNS 和 NetworkPolicy。

## 路线 A　单 GPU 与已有权重

[引擎依赖](../../requirements/engine.txt)固定 vLLM 0.35.0。[清单](../../deploy/engines/vllm.yaml)基于[官方 Kubernetes 部署方式](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/deployment/k8s.md)，将官方镜像固定到版本和摘要，采用[镜像内置的非 root 账户](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/deployment/docker.md#run-as-a-non-root-user) 2000:0。模型文件和容器根目录只读，缓存写入受限的临时卷。

### 检查前置资源

- 节点需有可用的 NVIDIA 驱动、容器运行时以及 [GPU Operator 或设备插件](https://github.com/NVIDIA/k8s-device-plugin)。示例申请一个 `nvidia.com/gpu`，需要 GPU 支持 BF16，并预留足够的主机内存和临时磁盘。示例将显存使用目标设为 80%，这是单卡独占配置，与裸机实验的显存预算不同。
- 在 `gpu` 命名空间准备已有的 `qwen3-0-6b` PVC。其根目录应直接包含 `config.json`、分词器、聊天模板及完整权重，UID 2000 可读。容器以本地路径 `/models/qwen3` 加载并启用模型离线模式。节点仍需能拉取镜像，隔离环境请预先导入对应摘要的镜像。
- 由密钥管理器将同一枚独立的上游凭据作为 `INFER_VLLM_KEY` 写入 `gpu/vllm-credentials` 和 `inference/infershuttle-credentials`。网关 Secret 另需管理员、指标和租户密钥，见[部署说明](delivery.md)。不要把网关的其他密钥复制到引擎侧。

```bash
kubectl get nodes -o custom-columns='NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
kubectl -n gpu get pvc qwen3-0-6b
kubectl -n gpu get secret vllm-credentials
kubectl -n inference get secret infershuttle-credentials
kubectl -n gpu apply --dry-run=server -f deploy/engines/vllm.yaml
```

[官方安全说明](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/security.md#api-key-authentication-limitations)指出，API Key 只覆盖部分路径。示例使用 ClusterIP 和 NetworkPolicy，仅放行 `inference` 命名空间内带有 `app.kubernetes.io/name=infershuttle` 标签的网关 Pod 访问 TCP 8000，并禁止引擎主动出站。需要支持 NetworkPolicy 的 CNI。检查同一 Pod 上是否另有扩大访问范围的策略，并限制谁能在网关命名空间创建带该标签的 Pod。跨不可信网络应使用 TLS 或服务网格。

### 发布和验收

仅在确认资源空闲、目的集群正确且有发布权限后执行。`--dry-run=server` 不会验证权重内容、显存或实际推理。

```bash
kubectl -n gpu apply -f deploy/engines/vllm.yaml
kubectl -n gpu rollout status deployment/qwen3-vllm --timeout=20m
kubectl -n gpu get endpointslice -l kubernetes.io/service-name=qwen3-vllm
kubectl -n gpu port-forward service/qwen3-vllm 18000:8000
```

在另一个有上游凭据的终端检查服务。模型列表应包含 `Qwen/Qwen3-0.6B`。

```bash
curl -fsS http://127.0.0.1:18000/health
printf 'Authorization: Bearer %s\n' "$INFER_VLLM_KEY" |
  curl -fsS -H @- http://127.0.0.1:18000/v1/models
```

Deployment 使用 `Recreate`，避免更新时同时占用两张 GPU 或重复挂载卷。单池更新会有短暂停机。需要连续服务时先接入另一个健康池，确认网关可接单，再[排空旧池](pools.md)。不要把单卡模板直接改成多个副本并假设负载指标能代表整个 Service。

## 路线 B　复用官方 NVIDIA Dynamo

Dynamo 1.8.0 与 vLLM 0.35.0 的组合见[官方兼容矩阵](https://docs.nvidia.com/dynamo/v1.8.0/reference/compatibility)。这里直接使用已知的单卡 `DynamoGraphDeployment`（DGD）清单，跳过 `DynamoGraphDeploymentRequest` 的自动性能分析。NVIDIA 的 CUDA 镜像使用 Python 3.14，仓库裸机引擎使用 3.12。自定义算子、KVCR、PD 和跨机通信需要按各自环境重新验收。

这条路线的[官方快速开始](https://docs.nvidia.com/dynamo/v1.8.0/kubernetes/getting-started/quickstart)要求 Kubernetes 与 kubectl 1.30 及以上、Helm 3 及以上，以及 NVIDIA GPU 支持。以下命令沿用官方公共模型下载行为。无法从模型仓库下载权重时，优先使用路线 A 的离线 PVC 示例。

### 独立安装平台

已有合适版本的 Operator 和 DGD CRD 时跳过安装。官方 Chart 包含集群级角色、准入 Webhook 与 CRD 安装步骤，应由集群管理员审核后操作。InferShuttle 网关 Chart 不安装这些组件。

```bash
workdir=$(mktemp -d)
curl -fsSL --proto '=https' \
  https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-1.8.0.tgz \
  -o "$workdir/platform.tgz"
echo "89933e196b62f83bb3871270a1f2cd9d118438ea0f6e9a03d53773f6fd82a31b  $workdir/platform.tgz" |
  shasum -a 256 -c -
helm template dynamo-platform "$workdir/platform.tgz" -n dynamo-system --kube-version 1.32.0
```

确认摘要匹配并审查清单后，平台管理员可安装官方 Chart。

```bash
helm upgrade --install dynamo-platform "$workdir/platform.tgz" \
  -n dynamo-system --create-namespace --wait --timeout 10m
kubectl wait --for=condition=Established \
  crd/dynamographdeployments.nvidia.com --timeout=2m
kubectl -n dynamo-system get pods
```

### 从固定版本的 DGD 创建一个池

官方示例引用 `gpu/hf-token-secret` 的 `HF_TOKEN`。公开模型可使用空值，若已有 Secret 则保留。该模板不提供上游 API 密钥。将 Frontend 限制在可信私网，仅向获准客户端开放。不要直接公开 Frontend 或 worker。为避免阻断 Dynamo 内部的发现和通信，请勿照搬路线 A 的单 Pod 网络策略。

```bash
# 仅在使用公开模型且该 Secret 尚不存在时执行
kubectl -n gpu create secret generic hf-token-secret --from-literal=HF_TOKEN=
```

```bash
dgd_dir=$(mktemp -d)
curl -fsSL --proto '=https' \
  https://raw.githubusercontent.com/ai-dynamo/dynamo/v1.8.0/examples/backends/vllm/deploy/agg.yaml \
  -o "$dgd_dir/agg.yaml"
echo "0e451a87f0f5fded647a72b42500f6cfe7c0f9c782f4a374f3c40b67eb1921ec  $dgd_dir/agg.yaml" |
  shasum -a 256 -c -
sed 's|vllm-runtime:my-tag|vllm-runtime:1.8.0|g' "$dgd_dir/agg.yaml" > "$dgd_dir/dgd.yaml"
kubectl -n gpu apply --dry-run=server -f "$dgd_dir/dgd.yaml"
```

检查两个镜像均为 `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0`，且集群接受 [DGD v1beta1 规范](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/deploy/operator/config/crd/bases/nvidia.com_dynamographdeployments.yaml)。确认 GPU 和网络满足条件后再发布。

```bash
kubectl -n gpu apply -f "$dgd_dir/dgd.yaml"
kubectl -n gpu wait --for=condition=Ready dgd/vllm-agg --timeout=30m
kubectl -n gpu get service vllm-agg-frontend
kubectl -n gpu get endpointslice -l kubernetes.io/service-name=vllm-agg-frontend
kubectl -n gpu port-forward service/vllm-agg-frontend 18000:8000
```

在另一个终端检查 `curl -fsS http://127.0.0.1:18000/v1/models`。接入的是 Frontend 的 OpenAI 入口。它的指标不一定包含各 worker 的并发、队列和 KV 使用量，所以 DGD 配置默认省略 `metrics_url`。若要接入负载数据，先确认工作进程的指标端点及 `dynamo_namespace`。

## 接入网关

选用 [vLLM values](../../deploy/engines/values-vllm.yaml) 或 [Dynamo values](../../deploy/engines/values-dynamo.yaml)。这两份文件覆盖完整的模型和池列表，同时传入两份时，后者会覆盖前者。如需接入双池，请在本地合并 `gateway.pools`，按真实的模板、分词器与能力设置契约。示例保守地将上下文上限定为 2,048，并关闭工具调用能力声明。

```bash
chart=deploy/helm/infershuttle
overlay=deploy/engines/values-vllm.yaml
# 选择 Dynamo 时将上一行改为 overlay=deploy/engines/values-dynamo.yaml
helm lint "$chart" -f "$overlay" --strict
helm template infershuttle "$chart" -n inference -f "$overlay"
```

按[网关交付指南](delivery.md)准备镜像与密钥。将 `IMAGE_REPOSITORY` 和 `IMAGE_DIGEST` 设置为已发布到可信仓库的网关镜像名称和完整 `sha256:…` 摘要，确认目标命名空间后执行。

```bash
helm upgrade --install infershuttle "$chart" -n inference -f "$overlay" \
  --set-string image.repository="$IMAGE_REPOSITORY" \
  --set-string image.digest="$IMAGE_DIGEST" --wait --timeout 5m
kubectl -n inference port-forward service/infershuttle 14000:14000
```

另开一个终端，用租户令牌请求模型别名。看到流式分片和结束标记才验证了这条端到端路径。

```bash
curl -fsS http://127.0.0.1:14000/readyz
printf 'Authorization: Bearer %s\n' "$INFER_API_KEY" |
  curl -fsSN -H @- -H 'Content-Type: application/json' \
    --data '{"model":"chat","messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":true}' \
    http://127.0.0.1:14000/v1/chat/completions
```

只有 CPU 时，在仓库根目录运行 `.venv-platform/bin/python -B -m unittest -v tests.test_platform_engines`。安装 Helm 与平台依赖后，测试会渲染两份 values，并分别用 `./di serve --check` 检查实际 TOML。CI 还会按 Kubernetes schema 校验原生资源。这些步骤不会启动 GPU、验证 PVC 内容或测量延迟。
