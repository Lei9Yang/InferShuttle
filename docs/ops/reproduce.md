# 复现四卡规约与双机 KV

[通信实测](README.md) · [部署与接入](../communication.md) · [汇总口径](../results.md)

在项目根目录用 Python 3.12 运行 `./di operators report`，可以用公开的 CSV 复算首页的四卡和双机数字。下列步骤用于重新采集。三项测试各自独立，无需补跑其余历史实验。

## 环境与比较范围

原测使用 Qwen3-0.6B BF16、RTX PRO 5000 72 GB、Dynamo 1.8.0、vLLM 0.35.0、NIXL 1.5.2、FlashInfer 0.7.6.post1。四卡机通过 PCIe 通信，需要所有卡对都支持 P2P 和 CUDA IPC。双机实验通过 UCX TCP 直连，控制机通过 SSH 访问两端。

先按[部署指南](../deployment.md)安装引擎或网关，并为各主机指定本地权重目录。以下命令使用 Bash。仅在 GPU 空闲时执行，每次选用新的输出目录。采集到的数据留在本机，勿将本地 SSH 配置、逐请求文件或性能分析原件提交到仓库。

## 四卡微基准与长解码

在同一台 Linux 主机上使用 GPU 0–3。运行前确认 `DI_MODEL_PATH` 指向 Qwen3-0.6B。先做数值和边界检查。

```bash
export DI_PYTHON="$PWD/.venv-engine/bin/python"
: "${DI_MODEL_PATH:?set DI_MODEL_PATH to the local model first}"
dir=.run/ops-new
bash benchmarks/ops/run_tp.sh check "$dir"
```

通过后，按需运行下面两组中的一组或两组。每行命令成功后再运行下一行。

```bash
# 微基准，五轮独立调优，逐尺寸选择更快的对照
bash benchmarks/ops/run_tp.sh holdout "$dir"
"$DI_PYTHON" -B -m benchmarks.ops.reproduce holdout "$dir" .run/holdout-tables

# 服务，六轮独立启动，1,024 输入、256 输出，并发 1 和 8
bash benchmarks/ops/run_tp.sh long "$dir"
"$DI_PYTHON" -B -m benchmarks.ops.reproduce long "$dir" .run/long-tables
```

- 对照 [tp-holdout.csv](summary/tp-holdout.csv) 的 `push-auto_median_us` 和 `best_median_us`。每个窗口用四卡中最慢的耗时，每个尺寸在同一轮里选择重新调优和预选配置中耗时中位数更低的 FlashInfer。
- 服务对照用 vLLM 实际派发的 FlashInfer。对照 [long-service-rounds.csv](summary/long-service-rounds.csv)，先按每轮 `tokens / seconds` 计算输出吞吐，再配对比较。不能把微基准降幅直接计入服务端吞吐。
- [驱动脚本](../../benchmarks/ops/run_tp.sh) 还支持 `smoke`、`serve`、`repeat`、`search`、`rsag` 和 `profile`。带分析器的计时不能混入正式结果。

## 双机整批读取和分块对照

参考 [hosts.example.json](../../benchmarks/p1/hosts.example.json) 在控制机准备私有清单。替换两台主机的 SSH 别名、互通地址、网卡、GPU 编号以及绝对路径。两端部署同一份项目，`project/.venv-engine/bin/python` 必须可用。每组实验使用空的远端 `output` 目录，保留同一组内的各轮输出。控制机上指定 `P1_HOSTS` 和 `ETCD_BIN`。原测 etcd 3.6.6 监听控制机回环，通过 SSH 反向转发。

`stock` 和 `fused` 都使用项目的整批读取路径。前者保留默认配置，后者显式配置 UCX 线程池门槛 224。`tail` 同样设为 224，但启用按传输量分块。三者共享[负载计划](../p1/plan.json)。该比较覆盖 128、1K、4K、8K 和混合输入，各三档请求速率。

在控制机的同一个 Bash 终端执行。命令使用第 11–14 轮的输入编号和原测的启动顺序。每个部署有 9 次预热与 600 次正式请求，共需完成 12 次独立部署。

```bash
py=.venv-gateway/bin/python
: "${P1_HOSTS:?set P1_HOSTS}" "${ETCD_BIN:?set ETCD_BIN}"
run_pd_round() {
    local round=$1 arm
    shift
    local -a opts
    for arm in "$@"; do
        case "$arm" in
            stock) opts=(--run stock --arms fused) ;;
            fused|tail) opts=(--run pool --arms "$arm" --ucx-split-batch-size 224) ;;
            *) return 2 ;;
        esac
        "$py" -B -m benchmarks.ops.pd --hosts "$P1_HOSTS" --etcd-bin "$ETCD_BIN" \
            --rounds "$round" --profiles chat,qa,rag,document,mixed "${opts[@]}" || return
    done
}
run_pd_round 11 stock fused tail &&
run_pd_round 12 tail fused stock &&
run_pd_round 13 fused stock tail &&
run_pd_round 14 tail stock fused
```

全部完成后，在同一终端拉取两端的计时、计数和回执。采集器仅读取约定的文件，并核对 SHA-256。导出目录必须是新目录。

```bash
runs=()
for round in 11 12 13 14; do
    runs+=("stock-fused-$round" "pool-fused-$round" "pool-tail-$round")
done
"$py" -B -m benchmarks.p1.fetch --hosts "$P1_HOSTS" --root .run/pd-results \
    boundary "${runs[@]}" &&
"$py" -B -m benchmarks.ops.reproduce pool .run/pd-results/services .run/pool-tables
```

先看 [pool-service-rounds.csv](summary/pool-service-rounds.csv)，再看[配对统计](summary/pool-paired.csv)和[短请求子集](summary/mixed-paired.csv)。TTFT 和 TPOT 同时不超过 500 ms 和 15 ms 的成功请求计为达标。达标吞吐使用整批时长作分母，短请求子集也沿用这一分母。低档有一批的输出摘要不同，另列[排除该配对负载块的敏感性分析](summary/pool-matched-blocks.csv)。

## 复现边界

[独立汇总入口](../../benchmarks/ops/reproduce.py)调用原来的[计时统计](../../benchmarks/ops/metrics.py)和[服务对照](../../benchmarks/ops/serving.py)，只处理本次实验的输出。更换模型、消息尺寸或负载计划需要同步调整统计条件。不同机器和不同版本的测量请单独报告。

公开仓库保留当前实现和实测摘要，不附带所有历史分支及其源码压缩包。历史双机测试先于后续 NIXL 配置回读和错误清理改动。逐项 BF16 舍入等探索版本仅作为实验对照。完整历史归档的逐文件校验需要当时的全部输入和快照。
