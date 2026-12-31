# 复现 Agent KV 实验

[结果](README.md) · [设计与接口](architecture.md) · [基准源码](../../benchmarks/agent_kv) · [统计结果](summary.csv)

## 运行条件

使用[部署指南](../deployment.md)中的 Linux CUDA 引擎环境和 Mac 网关环境。

以下推理测试都使用 Qwen3-8B、BF16、TP1、eager、TRITON_ATTN、APC 和 RTX PRO 5000 72 GB。模型放在 GPU 机项目根目录的 `.cache/pressure-Qwen3-8B`，与[压力实验](../pressure/reproduce.md)共用权重。网关只需要模型对应的 tokenizer.json。下载后的权重和运行环境不随项目包提供。

单 Worker 显式分配 136 个物理页，每页 64 token、9 MiB，合计 1,224 MiB。引擎保留一个空页。CPU 层可使用 2,000,000,000 字节存 KV 数据。这个配置能稳定制造淘汰。显存富余或工具等待期没有其他活跃会话时，应先看热命中对照。不同 Worker 的缓存互相独立。

## 完整 HTTP 链路

Mac 终端进入项目根目录，指定安装同一份项目及模型的 GPU 主机。默认远端工作目录相对 SSH 主目录为 `distributed-infer`，可用 `--remote-dir` 改写。必要时用 `--ssh-config` 指明 SSH 配置路径。选择空闲 GPU。

```bash
export DI_TOKENIZER_FILE="$PWD/.cache/tokenizers/qwen3-0.6b/tokenizer.json"
./di agent-test --host gpu-a --gpu 1 --backend native \
    --repeats 1 --out .run/agent-demo
```

上面使用本地与 8B 版本哈希相同的分词器。程序在内存中生成本轮专用的签名密钥和 LiteLLM 访问令牌，经一条 SSH 连接启动带有临时注册目录的远端服务并转发回环端口。Mac 网关使用一个目标，沿用原生 LiteLLM。测试采集会话、签名指令、引擎命中和工具输出，在关闭时回收专用子进程。不要把该测试服务暴露到公网。

每次启动先预热，再对照普通 LRU、vLLM 软租约和有限保留，六种顺序循环。GPU 基线只跑一次普通前缀缓存。每个任务从网关提交四个 HTTP 请求，A 请求工具，等待期间 B 和 C 依次推理，最后 A 带结果返回。A 的两次输入为 7,916 和 7,960 token，B、C 各 6,005 token。更换租户命名空间使不同任务的首块不能互相复用，回合之间不清理服务端缓存。

正式实测在同一台四卡机器的同一张卡上顺序执行。归档命令在 Mac 运行，输出目录需尚不存在。

```bash
py=.venv-gateway/bin/python
for backend in native int8 gpu fused; do
    ./di agent-test --host gpu-a --gpu 1 --backend "$backend" \
        --repeats 24 --out ".run/ak-http-$backend" || break
    "$py" -B -m benchmarks.agent_kv.report --root .run/agent-report \
        --pack ".run/ak-http-$backend" || break
done
```

## 连续三次工具调用

在同一条 Mac → LiteLLM → SSH → Dynamo → vLLM 路径加上 `--chain`。每次模型生成的工具名与参数都要核对。第一次只给初始工单，下一条任务 ID 由模拟工具逐次返回，第三次返回最终结论。每次等待都插入两条竞争请求。正常任务包含 4 次前台生成和 6 次竞争生成，前台 prompt 依次为 7,673、7,722、7,771 和 7,815 token。错误的工具调用会终止会话，额外发一次无关请求携带取消释放。任务失败保留在分母中。

```bash
py=.venv-gateway/bin/python
for backend in native int8 gpu fused; do
    ./di agent-test --host gpu-a --gpu 1 --backend "$backend" --chain \
        --repeats 24 --out ".run/ak-chain-$backend" || break
    "$py" -B -m benchmarks.agent_kv.chain_report --root .run/agent-report/chain \
        --pack ".run/ak-chain-$backend" || break
done
"$py" -B -m benchmarks.agent_kv.chain_report --root .run/agent-report/chain
```

[链式测试代码](../../benchmarks/agent_kv/chain.py)保留每一步的工具参数、请求摘要、首字耗时和实际输出。每次续期都要在 Worker 侧看到 `cpu.retain` 和同一条活动租约，回答后要看到 `cpu.release` 对应的活动数归零。归档仅靠串行顺序关联请求及引擎事件，逐项核对请求摘要、动作和 token 计数。并发实验采用下方的请求 ID 关联。统计表中 `return_sum_ms` 按单个成功任务将三次恢复首字相加，再取分位数。完整任务配对变化仅使用输入完全相同且双方都成功的任务。另列出输入变化、输出变化和配对数。

### 输出校验失败后的冷重算

先完成上面的原生 BF16 和 INT8 对照，再在同一张卡上复跑全部 24 轮。执行器用上一步工具给出的合法 ID 集合核对调用，终轮只检查工单和格式。第二次生成用新的缓存命名空间，同一会话和完全相同的消息。无需重新运行之前的工具。重试最多一次。正常的 CPU 租约仍使用原来的方式，保留初次错误输出。未开启 `--cold-retry` 时行为与普通链式实验一致。

```bash
py=.venv-gateway/bin/python
./di agent-test --host gpu-a --gpu 1 --backend int8 --chain --cold-retry \
    --repeats 24 --out .run/ak-chain-cold
"$py" -B -m benchmarks.agent_kv.recovery_report --root .run/agent-report \
    --pack .run/ak-chain-cold
```

[重算审计](../../benchmarks/agent_kv/recovery_report.py)检查拒绝原因、输入哈希、额外调用、GPU 命中为零、CPU 读回为零、全量重算、指令到达和错误任务处理。恢复首字从原工具结果可用算到有效返回，包含前次错误生成耗时。失败任务在标准组中提前停止，比较耗时时需同时看完成率、两侧都成功的配对值和重试本身的开销。

## 隔离缓存行为的单卡对照

这一组直接调用 vLLM 的异步生成接口。没有 LiteLLM、SSH 回环请求时延和 Dynamo 前端。每个任务前重置 GPU 前缀和 CPU 连接器，在同一模型进程里交错运行不同保留方式。每次启动单独预热一次。每轮打乱场景顺序，同一场景和轮次用相同的 prompt token。每个存储后端在同一张独立单卡机顺序测试，前后两半颠倒顺序。请在 GPU 主机的项目根目录用 Bash 运行。

```bash
py=.venv-engine/bin/python
mkdir -p .run/agent-report
"$py" -B -m benchmarks.agent_kv.roundtrip --gpu 0 --out .run/agent-report/roundtrip.json
agent_batch() {
    "$py" -B -u -m benchmarks.agent_kv.runtime --backend "$1" --gpu 0 \
        --first "$2" --repeats "$3" --out ".run/ak-$1-$2" \
        --cases hot,room,pressure,wrong,expire,cancel,drift,deep,burst
}
for backend in native int8 fused; do agent_batch "$backend" 1 12 || break; done
agent_batch gpu 1 24
for backend in fused int8 native; do agent_batch "$backend" 13 12 || break; done
```

单卡机上的结果目录可以直接归档，也可以只取回每次的 `config.json`、`episodes.jsonl`、`events.jsonl`（GPU 基线无事件文件）。下列命令假定所有结果目录已经放到同一项目根目录下的 `.run` 内。若归档使用其他机器，只需改成该机的项目解释器。

```bash
"$py" -B -m benchmarks.agent_kv.report --root .run/agent-report --pack \
    .run/ak-native-1 .run/ak-native-13 .run/ak-int8-1 .run/ak-int8-13 \
    .run/ak-fused-1 .run/ak-fused-13 .run/ak-gpu-1
"$py" -B -m benchmarks.agent_kv.report --root .run/agent-report
```

## 九种固定场景

每个任务加载一段带唯一工单号的合成编译日志，要求模型调用只读的 `lookup_test` 并按指定格式回答。任务 A 的首轮输入有 8,096 个 token，正常追加后有 8,140 个 token，完整前缀为 8,064 个 token。模型真实生成函数名与参数，模拟工具仅在参数正确时返回预设的 PASS 或 FAIL。没有执行模型输出的命令。对错误调用会记录失败和固定错误观察值。除工具请求外，干扰推理均有明确输出上限。

| 场景 | 等待期间的请求和事件 | 主要检验 |
|---|---|---|
| hot | 无竞争请求，等待 50 ms | GPU 本地复用 |
| room | 一条 4,384 token 请求 | GPU 和 CPU 各负责多少 |
| pressure | 两条各 6,176 token 请求，各生成至多 16 个 token | 有效租约与写入限制 |
| burst | 同上，两条各只生成 1 个 token | 在途写回使可淘汰页变少 |
| deep | 四条各 6,176 token 请求 | 压缩容量也不足时是否仍有收益 |
| wrong | 给 A 保留，但实际返回的是 B，B 自己也生成了工具调用 | 保护错误会话的代价 |
| cancel | A 在 B 到来前取消，实际返回 B | 下一请求是否携带释放 |
| expire | TTL 为 100 ms，先等待 200 ms，再发两条干扰请求 | 过期后的真实淘汰 |
| drift | 同 pressure，但在返回时修改系统提示开头 | 不得错误命中旧前缀 |

### 放宽 GPU KV 容量

对照主实验的 `pressure`，把单个 Worker 的 GPU KV 提升到 **4,096 页，即 36 GiB**。模型、两个干扰请求、恢复输入、种子、CPU 配额和工具逻辑维持不变。此时三份前缀都能留在 GPU 上。使用前先确认显存足够容纳模型、36 GiB KV 和引擎开销。正式对照用同一张单卡 RTX PRO 5000 72 GB。

```bash
py=.venv-engine/bin/python
for backend in gpu native; do
    "$py" -B -u -m benchmarks.agent_kv.runtime --backend "$backend" --gpu 0 \
        --cases pressure --gpu-blocks 4096 --repeats 24 --out ".run/ak-wide-$backend" || break
    "$py" -B -m benchmarks.agent_kv.report --root .run/agent-report/headroom \
        --pack ".run/ak-wide-$backend" || break
done
"$py" -B -m benchmarks.agent_kv.headroom --root .run/agent-report
```

最后一步依赖上面直连组的 GPU 和原生 BF16 归档。按输入摘要、轮次和模式与 136 页的同组记录对齐，同时比较 4,096 页下仅 GPU 的结果。分别检查所有生成和最终答案的 token ID 摘要是否变化。带 CPU 层的组都有事件打点，因此额外开销包含观测成本。

### 在另一台主机复查精度问题

根据直连实验前 12 轮的结果，预先选出出现过错误的两条输入和相邻两条对照。在四卡机的第 1 号卡上，按相同轮次和相同场景重放，在另一台主机检查同一输入、相同恢复量时的答案。下面使用的报告目录已经包含主实验归档。可以把两份复核归档传回主实验汇总目录再运行最后一条命令。定向复查不并入总体错误率。

```bash
py=.venv-engine/bin/python
for backend in native int8; do
    "$py" -B -u -m benchmarks.agent_kv.runtime --backend "$backend" --gpu 1 \
        --cases pressure,burst --first 8 --repeats 2 --out ".run/ak-recheck-$backend" || break
    "$py" -B -m benchmarks.agent_kv.report --root .run/agent-report/recheck \
        --pack ".run/ak-recheck-$backend" || break
done
"$py" -B -m benchmarks.agent_kv.recheck --root .run/agent-report
```

## 多会话并发

同一张 GPU 直连 vLLM，KV 预算扩大到 544 个 GPU 页和 8,000,000,000 字节 CPU 数据区。先对四个会话 A–D 各提交一个 8,096 token 的请求，在工具等待期间运行两批各四个 6,176 token 请求 E–H 和 I–L。最后四条工具结果同时就绪，执行器构造历史后一起提交。每批内四个请求通过 `asyncio.gather` 并发，实测核对最晚提交时间早于最早完成时间。批次之间等待上一批完成。客户端有四个在途请求不保证四个前向计算同时执行。

- `expected` 保护 A–D，返回 A–D。
- `mixed` 保护 A–D，返回 A、B、E、F。C、D 在返回之前才取消。
- `cancel` 与上一组的请求相同。C、D 在 E–H 提交前就取消，下一批请求可以立即捎带释放。

GPU 主机用 Bash 执行。真实比较在运行完 HTTP 实验后的同一张卡上进行。每个输入轮次对三种保留方式轮换顺序。GPU 基线只有一种。一次复用该模型的多个会话共享同一 CPU 池和同一份保护额度。

```bash
py=.venv-engine/bin/python
for backend in native int8 gpu; do
    "$py" -B -u -m benchmarks.agent_kv.parallel --backend "$backend" --gpu 1 \
        --repeats 6 --out ".run/ak-parallel-$backend" || break
    "$py" -B -m benchmarks.agent_kv.parallel_report --root .run/agent-report/parallel \
        --pack ".run/ak-parallel-$backend" || break
done
"$py" -B -m benchmarks.agent_kv.parallel_report --root .run/agent-report/parallel
```

[并发实验](../../benchmarks/agent_kv/parallel.py)按引擎内部请求 ID 的摘要关联加载记录与首轮计算计数，不能假设提交与完成顺序一致。每一组都要核对 16 个请求、12 次工具调用、4 个返回结果、4 个或 0 个初始租约，以及最后一次完成时的活动租约数。未选中的工具调用会取消。若出现错误参数，执行器仅传回固定错误观察，失败仍计入任务数。每格有 6 个独立批次。24 个恢复请求共用这 6 次竞争过程。

## 统计口径和复算

- **恢复首字**从模拟工具结果可用到收到下一轮第一个非空输出。直连组包括重新渲染、分词与构造控制指令，HTTP 组包括消息组装、网关、SSH、引擎和 SSE。另报从实际提交到首输出的 `ttft_ms`。完整任务时长包含首轮模型调用、竞争请求或等待、工具返回和最终生成。
- **前缀核算**独立读取调度器的本地及外部命中与重算数。同一轮不允许把 CPU 和 GPU 保存的同一页重复计为命中。每条将三者相加对齐引擎输入，并用 CPU 加载完成回执、物理槽大小和实际传输字节交叉检查。原生租约被接受不意味着所有页在任务返回时仍然存在。
- **数值与任务**逐条检查工具 JSON、参数、工单号和结果。终端输出中的 `TRIAL` 仅显示引擎侧首字耗时。表格中的 `first_ms` 是完整恢复首字。GPU 端的 CUDA 事件时间只衡量指定流的传输，不等同于对请求延迟的净贡献。RSS 是该进程的累计峰值，包含模型运行时和其他内存。
- **比较**单次往返和链式测试以完整任务为样本单位。每一格 24 个任务的 P95 按 nearest-rank 取排序后的第 23 项。配对变化先在相同输入的轮次内求比，再取中位数。对固定负载的描述不代表总体置信区间或生产流量表现。重放顺序由种子决定，真实 GPU、网络和线程调度时间会变化。

只复核单副本算法与报告逻辑时，使用安装网关依赖的 Python 执行 `python -B -m unittest discover -s tests -p 'test_agent*.py'`。实测汇总见[任务总数](totals.csv)。

自行采集时，把各机器产生的 `.run/agent-report/` 子目录归并到同一个新目录，包括 `roundtrip.json`。不可把新数据混到已发布的 `docs/agent-kv`。以下汇总命令按完整复现的目录结构执行，不需要重新运行模型。

```bash
base=.run/agent-report
py=.venv-gateway/bin/python
"$py" -B -m benchmarks.agent_kv.report --root "$base"
"$py" -B -m benchmarks.agent_kv.chain_report --root "$base/chain"
"$py" -B -m benchmarks.agent_kv.recovery_report --root "$base"
"$py" -B -m benchmarks.agent_kv.parallel_report --root "$base/parallel"
"$py" -B -m benchmarks.agent_kv.recheck --root "$base"
"$py" -B -m benchmarks.agent_kv.headroom --root "$base"
"$py" -B -m benchmarks.agent_kv.explore --root "$base"
"$py" -B -m benchmarks.agent_kv.verify --root "$base" --write-totals
"$py" -B -m benchmarks.agent_kv.verify --root "$base"
```

主实验单独重放时，生成图表需要九个直连场景和 HTTP 单次工具实验的全部后端。调整 `report` 和 `explore` 的 `--rounds` 使之与原始记录一致。并发、重试和大显存面板按已完成的实验载入。综合校验针对完整发布矩阵。各个模块的 `--verify` 只比对已有文件。

有几次直连引擎正常退出后，Python 3.12 的 `multiprocessing.resource_tracker` 仍提示退出时需要回收 1 个信号量。保留该提示，未将其归因于 KV 管理器。结束时检查进程退出码、原始请求数、传输完成记录、后续引擎重启和显存释放。

各组原始事件只留在自己的运行目录。对照统计排除预热，核对成对的场景、回执顺序和传输量。
