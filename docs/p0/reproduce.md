# 重跑早期基线

[结果](README.md) · [设计](method.md) · [当前版本复测](../ops/reproduce.md)

以下命令从项目根目录运行。仓库只保存汇总表。收集自己的完整 `raw/` 目录后才能生成本次实验的报告和校验清单。

## 实机准备

- TP 节点使用同机 4 张 GPU，所有方向需支持 CUDA IPC 和 P2P。P、D 各使用另一台机器的一张 GPU。保留同一对物理 GPU 运行双副本对照。三台机器必须能通过控制机已有的 SSH 配置访问。
- 双机使用可信、可互访的专用网络。两台 GPU 主机上的 Dynamo TCP、事件通道、NIXL side channel 和 UCX 必须直接可达。示例中的 `192.0.2.x` 是占位地址。填写 GPU 主机间实际使用的接口地址，不要填 Mac 的隧道入口。
- GPU 端使用 Linux x86_64、Python 3.12、[项目引擎约束](../../requirements/engine.lock) 和本地 Qwen3-0.6B。缺少环境时可运行 `scripts/install.sh engine`。两端的模型绝对路径要相同，NIXL 兼容校验包含模型名或路径。校验权重、模型配置、tokenizer 的 SHA-256。此轮使用 Ninja、CUDA 13 轮子和机器现有驱动。没有修改系统 Python、驱动和 GPU 时钟。
- 数值汇总和 SSH 启动器可用 Mac 上的 Python 3.12。控制机需有 [etcd v3.6.6](https://github.com/etcd-io/etcd/releases/tag/v3.6.6) 可执行文件。仅在 127.0.0.1 监听客户端端口 23971 和 peer 端口 23972。控制器通过两条 SSH 反向回环转发提供服务发现，每次只管理自己的进程。需要允许 SSH TCP 转发。数据平面走两台 GPU 主机的网卡，Mac 不代理生成响应和 KV。
- 运行前用 `nvidia-smi` 检查 GPU。脚本会检查所选 GPU 的已用显存和当前利用率。相同 GPU 上的服务和微基准依次执行，等待前一个释放资源。根据采样周期，刚结束的服务可能仍显示为短时忙碌。输入端不走正在服役的生产入口。
- 公共参数在 [lab.toml](../../configs/lab.toml)。保留相同模型和公共配置，检查私有 `configs/local.toml` 中是否有覆盖。Linux 代码路径和输出目录可以各不相同。以下示例在三台主机都使用独立本地路径 `/data/p0-run-new`。实际采集在专用临时副本中执行。将结果取回并验证后即可释放临时目录。

三台 GPU 机器各自执行下列环境设置和目录准备。若使用其他路径，后面所有命令与主机配置保持一致。

```bash
umask 077
export DI_MODEL_PATH=/data/models/Qwen3-0.6B
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OUT=/data/p0-run-new
mkdir -p "$OUT"
PY=.venv-engine/bin/python
```

在控制机放置私有主机配置，示例文件只包含占位值。

```bash
umask 077
mkdir -p .run
cp -n benchmarks/hosts.example.json .run/p0-hosts.json
```

填写 `host`、`project`、`output`、`model`、`gpu`、`ip` 和 `device`。P 与 D 共用顶层 `ssh_config`。仅采集四卡结果时可以在 `tp` 内设置单独的 `ssh_config`，设为 `null` 时使用 SSH 默认设置。主机配置、模型、etcd 数据、服务日志均不属于可发布结果。

## A　算子微基准

四卡机执行以下命令。每个 `--out` 指向此前不存在的目录。FlashInfer 对照使用 vLLM 的 PCIe workspace，精确调优并检查所有形状，未命中时退出。

```bash
"$PY" -B -m benchmarks.environment --out "$OUT/hardware/tp.json"
"$PY" -B -m benchmarks.collective --p2p PHB --trials 21 --sweep --out "$OUT/tp_phb"
"$PY" -B -m benchmarks.collective --p2p auto --trials 21 --out "$OUT/tp_auto"
"$PY" -B -m benchmarks.decode --trials 21 --out "$OUT/decode"
```

P 侧运行固定内存搬运、编解码和 NIXL 回环。D 侧只采集当前机器信息。将 `bond0` 替换为真实接口。

```bash
# P
"$PY" -B -m benchmarks.environment --device bond0 --out "$OUT/hardware/prefill.json"
"$PY" -B -m benchmarks.kv --trials 31 --out "$OUT/kv"
# D
"$PY" -B -m benchmarks.environment --device bond0 --out "$OUT/hardware/decode.json"
```

在 Mac 发起双机 READ 微基准。只把注册信息通过内存中的 SSH 管道传给对端，未写入结果。P 侧预先准备固定内存，D 侧发起真实跨机 NIXL READ，完成 H2D 后校验数据。输出在 D 的 `$OUT/peer`。

```bash
python3.12 -B -m benchmarks.peer --hosts .run/p0-hosts.json --trials 31 --run peer
```

## B　四卡 TP4 服务

在四卡机执行。三个轮次分别采用所列顺序、逆序、从中间轮转。每种配置重新启动独立服务。执行时会在项目 `.run` 中创建本次 supervisor 日志，正常完成会输出 `VERIFIED`。这些日志留在私有环境，数据集只收录解析后的路径证据。

```bash
"$PY" -B -u -m benchmarks.tp --out "$OUT/tp" --rounds 1,2,3 \
  --clients 1,4,8 --lengths 128,1024 --limit 64 --minimum 36 --waves 9
```

路径由 [tp.py](../../benchmarks/tp.py) 定义。默认和显式 NCCL、Push、分层都分别跑 Eager 与 CUDA Graph。FlashInfer PCIe 只在 Graph 配置运行。Graph 使用 `FULL_DECODE_ONLY`、捕获大小 1–8、编译模式 0。该配置独立于网关和常规 `./di cluster` 命令。首次启动会生成内核或调优缓存，计时从预热结束后开始。

## C　双机 1P1D 与双副本

在 Mac 执行，两个节点需同时空闲。先等 P 指标就绪，再启动 D 与 frontend。两台单卡各运行 TP1。客户端与前端放在 D 节点。双副本对照在相同节点上移除 PD 模式与 KV transfer 配置，保留同一入口，两个 worker 都必须实际处理请求。

```bash
python3.12 -B -u -m benchmarks.dual --hosts .run/p0-hosts.json \
  --etcd-bin "$(command -v etcd)" --run pd --rounds 1,2,3 \
  --arms native,fused,pipeline,int8-bulk,int8,dp2 \
  --clients 1,4,8 --lengths 128,1024 --limit 64 --minimum 36 --waves 9
```

本轮双机传输固定使用 NIXL Pull、CPU 缓冲与 UCX TCP。Fused 与原生路径传输相同 BF16 页。Pipeline 每个 READ 一页，窗口上限为 2。INT8 整批将分块阈值设为 65536 页，本实验最多传 16 页。分块 INT8 与 Pipeline 的块配置相同。每个 worker 的逻辑 KV 预算统一为 2 GiB，额外主机和临时缓冲不计入该值。

### 重跑与收集

若前置服务未就绪，保留失败记录，在新目录重启有问题的整组，不合并半批结果。双机使用 `--run pd-resumed --start pipeline-1` 可从指定作业继续。采集时在 `prefill` 与 `decode` 内设置 `"run": "pd-resumed"` 和 `"overrides": {"native-1":"pd","fused-1":"pd"}` 即可从不同目录精确定位已完成的组。这也是本轮出现启动期 503 后的处理方式。未计时就绪检查对首个探针的 503 有限重试，正式请求不重试。四卡服务可用 `--arms` 与 `--rounds` 指定剩余配置。

在控制机执行以下步骤。采集脚本只读取指定实验目录中的白名单文件，逐个检查 SHA-256。已经存在且内容不同的文件会触发错误。若模型、轮数或负载形状改变，请为新实验另建统计协议，不要与当前基线混算。

```bash
result=$(mktemp -d .run/p0-data.XXXXXXXX)
python3.12 -B -m benchmarks.fetch --hosts .run/p0-hosts.json --root "$result"
python3.12 -B -m benchmarks.fetch --hosts .run/p0-hosts.json --root "$result" --verify
python3.12 -B -m benchmarks.report --root "$result"
python3.12 -B -m benchmarks.report --root "$result" --check
```
