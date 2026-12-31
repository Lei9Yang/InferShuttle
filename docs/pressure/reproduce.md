# 双机 Qwen3-8B 压力实验复现

[实验结论](README.md) · [代码](../../benchmarks/pressure)

## 固定环境

GPU 主机按[部署指南](../deployment.md)安装 `.venv-engine`，网关使用 `.venv-gateway`。两台主机均需可读的 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 本地权重目录。实验用 [Qwen 在 ModelScope 发布的同名模型](https://modelscope.cn/models/Qwen/Qwen3-8B)，按仓库清单核过 SHA-256。权重不随报告分发。代理计时只适用于锁定的 LiteLLM 1.115.1，在子进程内观察路由步骤，应用退出后恢复原运行方式。

| 参数 | 两机设置 |
|---|---|
| 背板 | A 机 DP2，两个 TP1 副本，本机 KVCR 开启。B 机 DP1，独立 TP1。两台都跑 Dynamo 1.8.0 + vLLM 0.35.0 |
| 精度与运行方式 | BF16、eager、TRITON_ATTN、APC、每副本 8 条序列、每步最多 8,192 token |
| KV 压力控制 | 每页 64 token，36 层 × 8 个 KV 头 × 128 维 × K/V 两份 × 2 字节 × 64 = 9 MiB。主实验每副本 136 页共 1,224 MiB，扩容实验 544 页共 4,896 MiB。上下文上限 8,384 |
| 路由 | LiteLLM 原生 simple-shuffle 权重 2∶1、Load-Aware V1、Token-Aware V2。沿用 [lab.toml](../../configs/lab.toml) 打分参数，每 400 ms 拉取一次 |
| 输入 | 纯文本 ChatML，temperature 0，独立会话，随机打乱 75% 短请求和 25% 长请求。每次发送携带等宽数字标记，以免不同组沿用上次的缓存 |
| 采样 | 同一轮三组共享顺序、相对到达时间和长度。每个间隔的标称时刻加固定随机扰动，幅度为间隔的 35%。下一条无需等待上一条返回 |

Web 服务和监控仅监听回环。实验读取公开的 lab.toml 和命令行参数，和日常配置分开。A 在 30101、30201 和 30401–30402，B 在 30102、30202。网关本机使用 26000–26002、30001–30002 和 30201–30202。需要空闲卡，端口或显存占用冲突时请先确认资源。

## 在两台 GPU 主机的项目根目录分别启动

第一个命令在 A 上运行，第二个命令在 B 上运行。默认模型目录为 `.cache/pressure-Qwen3-8B`，位置不同可追加 `--model /path/to/Qwen3-8B`。

```bash
.venv-engine/bin/python -B -u -m benchmarks.pressure.serve --name a --gpus 0,1
.venv-engine/bin/python -B -u -m benchmarks.pressure.serve --name b --gpus 0
```

等两边先后输出 READY。结束时在对应终端 Ctrl+C，或在各自输出的本次日志目录创建空文件 STOP。每个进程只管理本次拉起的子进程组，就绪后有三小时自动退出上限，可以用 `--lifetime` 指定秒数。

## Mac 负载发生器

将 `DI_TOKENIZER_FILE` 设为本机的 tokenizer.json。实验使用 SHA-256 为 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` 的分词器，Qwen3-0.6B 的本地文件也通过这一校验。SSH 使用别名，必要时分别追加 `--config-a` 和 `--config-b` 指定文件。进入 Mac 项目根目录，用 Bash 运行下列示例。输出目录必须尚不存在。

```bash
export DI_TOKENIZER_FILE="$PWD/.cache/tokenizers/qwen3-0.6b/tokenizer.json"
py=.venv-gateway/bin/python
hosts=(--host-a gpu-a --host-b gpu-b)
run_pressure() {
  "$py" -B -u -m benchmarks.pressure.replay "${hosts[@]}" --out ".run/$1" \
    --rate "$2" --units "$3" --requests "$4" --repeats "$5" --seed "$6"
}
run_pressure pilot 13 536 64 1 1273
run_pressure main 7 536 160 6 72871
run_pressure context 7 98 160 3 72871
run_pressure rate 3 536 160 3 72871
```

前四组结束后关闭这两个引擎。使用相同主机、模型、GPU 和命令，在两个 serve 命令末尾都加 `--blocks 544`。重新等待就绪，在同一个 Bash 终端回放扩容后的两个条件。

```bash
run_pressure wide 7 536 160 3 72871
run_pressure stress 18 536 160 6 72871
```

工作负载的数字标识在每组重新生成，首个完整 KV 页互不相同。随机种子决定长短顺序和计划时间，LiteLLM 的原生随机抽样、平分时的选择和异步执行顺序不固定。三个三轮对照组对齐主实验前三轮，扩容加压对齐主实验六轮。同一条记录中保存本组的 `nonce`，复原语料可以用 [workload](../../benchmarks/pressure/replay.py) 配合原始顺序。GPU 主机用 `sha256sum -c /path/to/weights.sha256` 在权重目录校验[文件清单](weights.sha256)。

## 从新采集的数据生成报告

只核对公开的五种负载与十五组对照，运行 `python3 -B -m benchmarks.pressure.suite --verify`。该模式从每轮首字 P95 和请求耗时计算配对变化。

完成上方六组采集后，在同一终端创建独立结果目录。从逐请求记录生成 CSV 与本地交互页，再运行原始数据一致性检查。

```bash
out=$(mktemp -d .run/pressure-result.XXXXXXXX)
for study in pilot main context rate wide stress; do
  "$py" -B -m benchmarks.pressure.report --root "$out" --study "$study" --source ".run/$study"
done
"$py" -B -m benchmarks.pressure.explore --root "$out"
"$py" -B -m benchmarks.pressure.suite --root "$out"
"$py" -B -m benchmarks.pressure.suite --root "$out" --verify
```

每个负载目录里，`runs.jsonl.gz` 保存原始请求回执、匿名副本采样、选路和计时，`summary.json` 为合并统计，`rounds.csv` 为逐轮指标，`paired.csv` 为同一轮中两种策略的百分比变化，`replicas.csv` 为逐副本压力，`traces.svg` 展示首轮。离线页面使用五组正式实验数据，预跑仅作压力校准。

每个副本的容量还可以用 `usage-grid.json` 做交叉检查。vLLM 0.35.0 的 `BlockPool.get_usage` 计算时扣去一个空页。脚本把每次观测到的比例还原成分数后，按副本求分母的最小公倍数。它是与观测相容的最小分母，只有与引擎启动时的容量相符才能确认，不能凭少量样本单独推断总容量。

两次配置下三个副本的启动日志分别是 8,704 和 34,816 个 token。去掉空页后，五组数据在每个副本上的实测分母分别与 135 或 543 一致。[跨组校验](../../benchmarks/pressure/suite.py)会对照每组的页数、模型、种子、长度和轮数，并核对不同到达率下归一化后的发送计划。它面向表中指定的五组配置。更换模型或负载时，可以单独复算 report，或为新的配置设置对应校验参数。

## 指标怎么算

- 先验证两个服务及每个副本的监控，再预热每种策略的长短 SSE。每组开始前要求两个新的连续采样都显示集群空闲。预热、启动、空闲检查不进计时。
- TTFT 从客户端实际发出到首个非空文本或推理增量，完整延迟到 SSE 结束。按 nearest-rank 计算 P95。汇总 P95 对合并后的请求重新取分位。吞吐用成功数或实际输出量除以各组从计划首发到最后完成的时长之和，包含排空尾部。
- 选路耗时从 LiteLLM `RustCore._run_steps` 进入到第一次 `_Driver.attempt` 开始，包含候选过滤、回调、事件循环等待以及开启的追踪，不含模型服务耗时。V1/V2 回调内部耗时另列。原生策略没有自定义回调。采集不读取请求正文或密钥。
- 对每个副本统计等待数大于零、KV 严格大于 0.90，以及同一副本两者同时成立的时间。按采样收到时间向前保持到下一次观测或该组结束，每段最多 0.8 秒。首个采样前与更长缺口不外推。比例为三副本时间总和之比，不能解读成三张卡同时满足条件的时间。采样持续时间有约一个轮询间隔的不确定性。
- 额外记录 V1/V2 每次真实打分时超过阈值的候选副本。一个决策中多个副本超限只算一次高压决策。阈值被触发也不代表一定改变了最终选择。
- 记录计划和实际发送时间、输出哈希、SSE 用量、失败、超时、回退、部署选择、采样和排空。报告校验每轮时序、模型、长度、路由数量、实测副本和选路日志。JSONL 里的时钟都是相对秒。每条只代表一个策略的一轮，压缩包不含提示文本、密钥或节点标识。
