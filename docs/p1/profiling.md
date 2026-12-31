# 怎样复现实测与分析器采样

[结果摘要](README.md) · [服务端实验](reproduce.md) · [分析代码](../../benchmarks/p1)

这套流程把无分析器计时、GPU 时间线和硬件计数器分开运行。时间线用来判断并发和启动次数，NCU 用来观察停顿与数据流量。比较速度时，请用独立计时。重复采样可能受到动态频率、缓存和 FlashInfer 调优结果的影响。

## 运行环境

在只含公开项目代码的独立副本中运行，如 `/opt/p1/app`。四卡机与两台单卡机各自具有本地 `.venv-engine`、同版本权重和独立的输出目录。使用 Python 3.12，依赖版本见 [engine.lock](../../requirements/engine.lock) 与 [gateway.lock](../../requirements/gateway.lock)。Mac 使用 `.venv-gateway`。请在一次性环境里准备好 [主机清单](../../benchmarks/p1/hosts.example.json)，通过 `--hosts` 传入实际的私有路径。各主机的 `scratch`、`project`、`output` 和 `model` 均为该机器自己的绝对路径。

下列 Linux 命令从项目目录运行。模型使用 Qwen3-0.6B BF16。示例假定当前四卡机的卡号为 0、1、2、3，单卡机为 0，且活动设备都空闲。工作目录、临时环境与模型应当放在权限受控的路径里。每项实验要求新输出路径。

```bash
umask 077
export DI_MODEL_PATH=/data/models/Qwen3-0.6B
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
mkdir -p ../profiles ../raw ../cache
py=.venv-engine/bin/python
```

## 1　无分析器的微基准

在四卡机上执行。`tp-repeats.csv` 的第一轮复用 [P0 同协议实验](../p0/reproduce.md)的第一轮结果，另外启动两次独立进程组。`tp-grid.csv` 全部重新采样，31 轮，每轮 128 次调用，固定随机种子打乱测试顺序。每个网格独立分配同步计数器，直接调用现有 `push4`，服务中的生产配置保持不变。

```bash
for r in 2 3
do
  "$py" -B -m benchmarks.decode --out "../raw/dec_r$r"
done
for name in grid grid_r2 grid_r3
do
  "$py" -B -m benchmarks.p1.grid --out "../raw/$name"
done
```

每次试验先取四张卡中耗时最长者。按消息长度与后端求该次启动内的中位数。汇总时再对三次启动取中位数。另存各轮记录和配对胜出次数。93 次同一启动内部的重复测量并不提供 93 个独立的部署样本。

## 2　Nsight Systems 时间线

使用 Nsight Systems 2025.1.1。四卡机测 `profile_tp`，Decode 机测 `profile_kv`。跟踪每个 Graph 节点，避免把多次规约看作一个内核。四卡服务和四进程微基准各自用真实 CUDA IPC。下列函数先采集，再导出 SQLite，最后抽取带 NVTX 范围的已校验数据。

```bash
capture_activity() {
  name="$1"
  target="$2"
  shift 2
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
    --cpuctxsw=none --stats=false --output="../profiles/$name" "$py" -B -m "$@"
  nsys export --type=sqlite --output="../profiles/$name.sqlite" "../profiles/$name.nsys-rep"
  "$py" -B -m benchmarks.p1.extract "../profiles/$name.sqlite" "../raw/$target.jsonl"
}
# Run on TP4
capture_activity graph profileTP/graph benchmarks.p1.profile_tp --trials 9
# Run on Decode
capture_activity stage profile/kv-stage benchmarks.p1.profile_kv --trials 11
```

对双机 READ，在 Mac 上运行以下命令。它通过 SSH 编排两端，数据走两台 Linux 主机之间的 UCX TCP。`peerfinal` 采用实际的生产端 GPU 初始化流程与主机缓冲区，无需启用 `--cpu-source`。网卡由私有清单指定，本次为 `bond0`。

```bash
.venv-gateway/bin/python -B -m benchmarks.p1.profile_kv --role pair \
  --hosts "$P1_HOSTS" --run peerfinal --trials 13
```

在 Decode 机导出双机时间线。

```bash
nsys export --type=sqlite --output=../profiles/peerfinal.sqlite ../profiles/peerfinal.nsys-rep
"$py" -B -m benchmarks.p1.extract ../profiles/peerfinal.sqlite ../raw/profile/kv-network.jsonl
```

本次导出的 `kv-network.jsonl` 中，`activity_ns` 的每条记录依次给出起止纳秒、流编号、事件类型，随后是内核名、网格块数、线程数和寄存器数，或复制类型和字节数。时间相对于该 NVTX 窗口。`read_ns` 记录调用 transfer 至主机轮询到 DONE 的区间与分块序号。重叠时间为两类区间并集的交集长度，除以 GPU 写回区间并集长度得到重叠率。同一时刻两个 READ 只计一次。它包含软件等待时间，无法拆出网卡的实际忙碌时间。

## 3　Nsight Compute 硬件计数

单卡计数用 2025.1.0，四卡范围用 [2026.4.1 官方包](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-compute-2026.4.1_2026.4.1.3-1_amd64.deb)，该包 SHA-256 为 `2a3ed6988b1e95f967182bec47cbf88a1bd70ae4dc0436bf6d91c1fee27f6950`。在本次临时目录解包调用。需要设备已有性能计数器访问能力。没有修改驱动、系统时钟或 GPU 配置。

多进程 IPC 规约要求其他 rank 同时推进。逐内核采样的预试出现过同步错误及等待，均未纳入统计。正式计数使用 [Application Range Replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#application-range-replay) 和 [CLI 范围选项](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。一个进程管理四张卡，用 CUDA P2P 地址调用相同内核，GPU 0 发出 `cuProfilerStart/Stop`。每个范围四张卡各执行一张含 128 次规约的图。两份报告各有 10 次应用回放，每次都检查四卡输出。不要在此模式加 `--devices 0` 或 `--profile-from-start off`。本机前者没有找到可采集范围，后者与范围回放不兼容。

```bash
metrics=$("$py" -B -c 'from benchmarks.p1.extract import METRICS; print(",".join(METRICS))')
range_metrics=$("$py" -B -c 'from benchmarks.p1.extract import METRICS; print(",".join(x for x in METRICS if not x.startswith("launch__")))')
# Run on Decode
ncu --clock-control none --cache-control none --target-processes all --devices 0 \
  --nvtx --nvtx-include Counters/ --replay-mode kernel -k 'regex:(fused_copy|quant_copy)' \
  --metrics "$metrics" --export ../profiles/local "$py" -B -m benchmarks.p1.profile_kv --counter --trials 1
ncu --import ../profiles/local.ncu-rep --csv --page raw --print-units base > ../profiles/local.csv
"$py" -B -m benchmarks.p1.extract ../profiles/local.csv ../raw/profile/kv-ncu.jsonl --kind stage

# Run on TP4. Set NCU to the 2026.4.1 executable.
capture_ranges() {
  label="$1"
  blocks="$2"
  "$py" -B -m benchmarks.p1.range_tp --grid "$blocks"
  "$NCU" --target-processes all --clock-control none --cache-control none \
    --replay-mode app-range --metrics "$range_metrics" --export "../profiles/$label" \
    "$py" -B -m benchmarks.p1.range_tp --grid "$blocks"
  "$NCU" --import "../profiles/$label.ncu-repz" --csv --page raw --print-units base > "../profiles/$label.csv"
  "$py" -B -m benchmarks.p1.extract "../profiles/$label.csv" "../raw/profileTP/$label.jsonl" --kind "$label"
}
capture_ranges range 1
capture_ranges grid8 8
```

计数器有观察开销。规约范围内包含跨卡等待，INT8 的单卡 NCU 只采编解码内核，另行提交的 DMA 在系统时间线中。采样没有锁时钟也没有重置缓存。多次回放的派生比值可能越界，例如 8 KiB Push 的 L2 命中率为 100.24%。保留该读数，结论不使用该比值。项目保存经筛选、脱敏的逐事件时间戳与硬件计数，未纳入含服务器标识、进程命令行或文件路径的分析器二进制报告。

## 4　数值参考与模型质量

四卡机跑两种规约，Decode 机跑 KV 映射与模型评估。TP 输入含普通值、离散值、幂次、抵消和混合尺度，分层路径轮换六种掩码。包含 16 B 和 32 KiB 两端以及相邻非整批尺寸。压力测试循环使用 128 个输入位置并改变数据，交替检查 Graph 与 Eager。

```bash
# TP4
"$py" -B -m benchmarks.p1.check_tp --out ../raw/accuracy/tp
# Decode
"$py" -B -m benchmarks.p1.numeric --out ../raw/accuracy/kv.jsonl
```

在可联网的独立数据环境用 `duckdb==1.4.3` 准备测试子集。下载源、文件校验值与采样种子均固定在 [corpus.py](../../benchmarks/p1/corpus.py)。将生成的 `inputs` 目录放在 Decode 的私有 `scratch` 下，在线 GSM8K 执行器从该目录读取。数据源为 [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext)、[MMLU](https://huggingface.co/datasets/cais/mmlu) 和 [GSM8K](https://github.com/openai/grade-school-math)。报告只保存行号、答案判定、分数、统计值及输出摘要。

```bash
# Data environment
python3.12 -B -m benchmarks.p1.corpus "$PRIVATE_DATA"
# Decode
"$py" -B -m benchmarks.p1.quality --inputs ../cache/inputs --out ../raw/accuracy/quality

```

在控制机用[采集脚本](reproduce.md)收集这些文件。

本地质量测试使用 Transformers 5.25.1、BF16、SDPA。前缀经真实 CUDA KVStage 往返，随后用同一个干净的查询 token 计算预测。WikiText 固定 32 个互不重叠的文本窗口，在每个窗口的相同 128 个目标位置改变上下文长度。256、1024、2048 三种长度各含一个干净查询位置。共 4,096 个不同的目标位置，每个打分三次。合并 PPL 先累加负对数似然，再除以计分位置数后取指数。以整个窗口为单位配对重采样 4,000 次，保留同一窗口内三个长度的相关性，报告百分位区间。MMLU 每科随机抽 8 道，零样本比较四个选项字母的下一个 token。GSM8K 走在线服务，贪心解码上限 384 token，优先解析 `####` 后首个数字，否则取全文最后一个数字。两项均报告双侧精确 McNemar 检验，仅供本次小样本诊断。
