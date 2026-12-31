# 六卡联合实验复现

[结果摘要](README.md) · [采样与精度](profiling.md) · [采集代码](../../benchmarks/p1)

公开目录含[到达率计划](plan.json)和[复验清单](confirmation.json)，可用于理解旧结果。重跑时使用自己的空目录，按校准结果重新选点。下列完整流程需要三台 GPU 主机。如果只需要复测首页的两项通信优化，使用[独立复现步骤](../ops/reproduce.md)即可。

## 在另一套集群重跑

先按[采样说明](profiling.md)准备 GPU 主机和模型。Mac 需能通过 SSH 访问三台机器，P、D 之间要能直连，使用可信的私有网络。四卡机需要全对 P2P。工作程序不停止现有推理服务。请选取未占用的 SSH 回环端口，确认网卡与地址属于本次项目。命令使用独立目录，避免覆盖已有数据。

- 复制 [hosts.example.json](../../benchmarks/p1/hosts.example.json) 到私有路径，填写各主机的 SSH 别名和绝对目录。只在 P 和 D 节点填写两台主机之间可达的地址。若主机需要不同的 SSH 配置，给该主机设置 `ssh_config`，也可用 `null` 让 OpenSSH 按默认文件查找。私有清单不放入报告。
- 每台 GPU 机的 `project` 下需要项目代码与 `.venv-engine/bin/python`。准备好 `output` 和 `scratch`，将语料放在 Decode 的 `scratch/inputs`。Mac 需要项目的 `.venv-gateway`、Qwen3 对应的 `tokenizer.json` 和可执行的 etcd，实测为 3.6.6。可通过 `DI_TOKENIZER_FILE` 指定本地分词器。
- 控制器复用 [P0 的真实启动参数](../../benchmarks/service.py)，使用三台机器各自的空闲 GPU，通过动态回环发现服务隔离每轮。Mac 使用 23981、23982、24000–24002、28001、28003、28201、28203。节点端口在 [lab.toml](../../configs/lab.toml) 之上偏移 10,000。每个代理只监听本机，每次随机产生临时密钥。服务结束后关闭本次进程与转发。
- 运行下面的命令组时，先令 `P1_HOSTS` 与 `P1_ETCD` 分别指向私有清单和 etcd 二进制的绝对路径。请先在相同的项目快照上完成 [profile 和离线质量测试](profiling.md)。下方命令采用 Bash。

```bash
umask 077
mkdir -p .run
study=$(mktemp -d .run/new-p1.XXXXXXXX)
export P1_RAW="$study/raw"
py=.venv-gateway/bin/python
cluster=(--hosts "$P1_HOSTS" --etcd-bin "$P1_ETCD")
fetch_p1() {
  "$py" -B -m benchmarks.p1.fetch --hosts "$P1_HOSTS" --root "$P1_RAW" "$@"
}
fetch_p1 profiles
```

### 在线精度和预跑

```bash
"$py" -B -u -m benchmarks.p1.control "${cluster[@]}" --purpose gsm \
  --run qa --count 128 --arms native,fused,int8-bulk,pipeline,int8
fetch_p1 gsm qa-{native,fused,int8-bulk,pipeline,int8}-1

"$py" -B -u -m benchmarks.p1.joint "${cluster[@]}" --run pre1 \
  --out "$study/preflight/gateway" --clients 8 --count 16 --pairs both --rounds 1
"$py" -B -m benchmarks.p1.fetch --hosts "$P1_HOSTS" --root "$study/preflight" gateway pre1-both-1
```

### 全系统闭环实验

```bash
"$py" -B -u -m benchmarks.p1.joint "${cluster[@]}" --run system \
  --out "$P1_RAW/gateway" --pairs ref,push,both,fused,fi-fused,fi --rounds 1,2,3
fetch_p1 gateway system-{ref,push,both,fused,fi-fused,fi}-{1,2,3}
```

`ref` 与 `fused` 使用 PyNCCL，`push` 与 `both` 使用单 CTA Push，`fi` 与 `fi-fused` 使用 FlashInfer PCIe。每对中的前者用原生 CPU 暂存，后者用 Fused。服务配置的最终核验取自引擎日志中的派发记录，去掉了主机和文件路径。

### PD 收益边界

```bash
"$py" -B -u -m benchmarks.p1.control "${cluster[@]}" --purpose boundary \
  --suite scout --run pilot --arms dp2
fetch_p1 boundary pilot-dp2-1
"$py" -B -m benchmarks.p1.plan rates \
  --input "$P1_RAW/services/decode/pilot-dp2-1" --out "$study/plan.json"

"$py" -B -u -m benchmarks.p1.control "${cluster[@]}" --purpose boundary \
  --suite sweep --rates "$study/plan.json" --run sweep --rounds 1,2,3 \
  --arms dp2,native,fused,pipeline,int8-bulk,int8
fetch_p1 boundary sweep-{dp2,native,fused,pipeline,int8-bulk,int8}-{1,2,3}
```

### 固定复验清单与双机补测

```bash
"$py" -B -m benchmarks.p1.plan select \
  --input "$P1_RAW/services/decode" --out "$study/confirmation.json"
"$py" -B -u -m benchmarks.p1.controls "${cluster[@]}" --run detail \
  --rates "$study/plan.json" --rounds 1,2,3 --arms dp2,native,fused,pipeline,int8-bulk,int8
"$py" -B -m benchmarks.p1.fetch --hosts "$P1_HOSTS" --root "$P1_RAW/controls" \
  boundary detail-{dp2,native,fused,pipeline,int8-bulk,int8}-{1,2,3}
```

补测复用原控制器与服务，把新的压测客户端作为单独的 SSH 进程放在 Decode 端运行。全新重跑可直接使用上面的 `detail-` 命令。需要在该主机也部署 `benchmarks/p1/controls.py`。重放窗口使用主扫描的同一批输入编号，并且只在新的独立部署中执行。

### 全系统开环复验

```bash
"$py" -B -u -m benchmarks.p1.joint "${cluster[@]}" --run confirm \
  --out "$P1_RAW/gateway" --pairs ref,both,fi-fused --rounds 4,5,6 \
  --confirm "$study/confirmation.json" --count 96
fetch_p1 gateway confirm-{ref,both,fi-fused}-{4,5,6}
```

### 六卡长输出补测

本次清单的第一个点是 `generation`。补测仅运行该点，沿用原始请求编号、计划到达和原生后端。客户端在 Mac 上运行，生成上限为 384，与六卡开环原始实验分开存放。若新机器通过选点程序生成了其他顺序或其他形状，补测会拒绝错误配对。请对照[当时选出的复验清单](confirmation.json)检查本次负载是否满足该前提。

```bash
"$py" -B -u -m benchmarks.p1.recheck "${cluster[@]}" --run capped \
  --out "$P1_RAW/recheck/gateway" --rounds 4,5,6 --confirm "$study/confirmation.json"
"$py" -B -m benchmarks.p1.fetch --hosts "$P1_HOSTS" --root "$P1_RAW/recheck" \
  gateway capped-ref-{4,5,6}
```

### 六卡同输入对照与汇总

完整报告还会读取 [P0 微基准](../p0/reproduce.md)的首轮计时。在控制机设置 `P0_RESULT` 指向自己的 P0 结果目录，确保同一项目副本的 `docs/p0/raw` 尚无历史数据。只在此临时副本中使用这些文件，`raw/` 已被 Git 忽略。

```bash
: "${P0_RESULT:?set P0_RESULT to the result directory}"
mkdir -p docs/p0/raw/micro/decode
cp -n "$P0_RESULT/raw/micro/decode/ranks.jsonl" docs/p0/raw/micro/decode/
```

仍用开环原始上限。在前面三个 `confirm-ref-` 实验上补两种循环排列。第二次将轮次逆序执行。保留原来的策略名称与配置，只调整传入的列表顺序。不要重跑或复制作为第一个排列的原始参考组。下面的命令按顺序各执行一次。

```bash
"$py" -B -u -m benchmarks.p1.joint "${cluster[@]}" --run rotate1 \
  --out "$P1_RAW/crossover/gateway" --pairs ref --rounds 4,5,6 \
  --strategies load-aware,token-aware,baseline --confirm "$study/confirmation.json" --count 96
"$py" -B -u -m benchmarks.p1.joint "${cluster[@]}" --run rotate2 \
  --out "$P1_RAW/crossover/gateway" --pairs ref --rounds 6,5,4 \
  --strategies token-aware,baseline,load-aware --confirm "$study/confirmation.json" --count 96
"$py" -B -m benchmarks.p1.fetch --hosts "$P1_HOSTS" --root "$P1_RAW/crossover" \
  gateway rotate{1,2}-ref-{4,5,6}
"$py" -B -m benchmarks.p1.report --root "$study"
"$py" -B -m benchmarks.p1.report --root "$study" --check
```

### 中断处理与审计

每套服务必须输出 `VERIFIED` 才回收数据。控制器的所有部署都要求新目录，不能覆盖计时窗口。网络波动或节点被其他任务占用时，保留已完成的独立部署。对于未完成的实验，用新的 `--run` 前缀，仅指定缺少的 `--pairs` 或 `--arms` 和 `--rounds`。将相应的完整运行名传给 `fetch`。不要把同一配置同一轮的多个结果拼在一起。若中断发生在首次扫描之前，保留 `pilot-dp2-1` 命名以便校准表定位。`fetch --verify` 可以仅比对远端和本地记录。
