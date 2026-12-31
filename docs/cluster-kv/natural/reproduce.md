# 复现 Dynamo 自主路由回放

[结果与边界](README.md) · [配对汇总](overview.csv) · [固定落点实验](../reproduce.md)

## 用公开表复算

在项目根目录执行 `python3 -B -m benchmarks.cluster_kv.natural_report`，可复算首页的 Linux 直连实验。[逐轮表](headroom/waves56-rounds.csv)仅保留每次恢复的时延、重算与命中数量、落点是否变化等必要字段。对比[跨配置汇总](overview.csv)中的 `headroom / waves56`，不要混入网关组。

要核验每个缓存事件或构建自己的交互报告，使用下文的 `--from-run` 和独立输出目录。

## 三种处理方式

同一个 Dynamo 服务以 `--router-mode kv` 运行，启用 vLLM 前缀缓存和 KVCR。模型请求只允许传递缓存命名空间 `nvext.cache_salt` 和可选的签名参数 `vllm_xargs`。预热、首次推理、后台请求和工具返回均不发送指定 worker、指定 DP rank 或会话亲和的请求头。网关场景使用一个 LiteLLM 部署，副本选择完全交给这一个集群的 Dynamo。

| 组别 | 执行器和控制面 | 工具返回 |
| --- | --- | --- |
| `native` | 直接调用模型接口，不开会话、不申请票据、没有租约 | 普通缓存和 Dynamo 原有提示 |
| `reserve` | 首轮和返回使用 SDK，等待期间申请原生 CPU 租约并限制竞争写入 | `allow_fetch=False`，不接受目录提供的跨卡补取 |
| `agent` | 与仅保护组相同 | 没有原生提示时可凭当前租约补充 `kv.fetch`。目标须不同于源副本 |

三组共用启用观测的 Worker 和同一套缓存管理器。`native` 测的是该部署中绕过 Agent 控制面的普通请求，只保留被动观测。不能当作另行部署未打补丁的上游镜像。仅保护组和完整组之间只有会话级补取许可不同。开启许可不保证命中，也不改变目标副本。

## 在空闲 GPU 上重跑

沿用[已有环境与安全检查](../reproduce.md)。Linux 项目需已有 `.venv-engine` 和 `.cache/pressure-Qwen3-8B`。Mac 需要 `.venv-gateway`、相同 tokenizer 和可用的 SSH 配置。可用 `DI_TOKENIZER_FILE` 指定本地 `tokenizer.json`，校验指纹后才会启动。代码版本应当一致。

下例使用同机持续空闲的两张卡。先检查计算进程和显存，按实际情况调整卡号。各次回放依次运行，输出目录必须是新目录。可追加 `--plan` 查看服务参数。示例的 `--settle 1` 指在已完成的后台流量之后额外等待一秒，工具间隔还包括那段流量本身。

```bash
# Linux 直连，沿用固定换卡实验的显存限制。
.venv-engine/bin/python -B -u -m benchmarks.cluster_kv.natural \
  --gpus 0,1 --out .run/unpinned/limited --gpu-blocks 136 \
  --cases quiet,serial3,waves6,busy --rounds 24 --settle 1

# Linux 直连，使用项目 8B 的显存配置，再加一组持续背景流量。
.venv-engine/bin/python -B -u -m benchmarks.cluster_kv.natural \
  --gpus 0,1 --out .run/unpinned/headroom --gpu-blocks 0 \
  --cases quiet,serial3,waves6,busy,waves56 --rounds 12 --settle 1

# Linux 直连，136 块，恢复当前安装的 vLLM 的 KVCR 额外探测。
.venv-engine/bin/python -B -u -m benchmarks.cluster_kv.natural \
  --gpus 0,1 --out .run/unpinned/probe --gpu-blocks 136 \
  --cases quiet,serial3,waves6,busy,lagged --rounds 12 --settle 1 --opportunistic-query

# Mac 发起，经真实 LiteLLM 和 SSH。替换 gpu-a 和远端目录。
.venv-gateway/bin/python -B -u -m benchmarks.cluster_kv.natural \
  --host gpu-a --remote-dir distributed-infer \
  --gpus 0,1 --out .run/unpinned/gateway --gpu-blocks 136 \
  --cases quiet,serial3,waves6,busy,lagged --rounds 12 --settle 1

# Mac 相同入口，自动分配 GPU KV，打开引擎额外探测。
.venv-gateway/bin/python -B -u -m benchmarks.cluster_kv.natural \
  --host gpu-a --remote-dir distributed-infer \
  --gpus 0,1 --out .run/unpinned/gateway-auto --gpu-blocks 0 \
  --cases quiet,serial3,waves6,busy,lagged,waves56 --rounds 12 --settle 1 \
  --opportunistic-query
```

`--gpu-blocks 136` 同时设置 `--max-num-batched-tokens 8192`。`--gpu-blocks 0` 沿用项目 8B 的 `gpu_memory_utilization=0.50` 和引擎批处理设置。本次自动分配的日志显示引擎同样使用 8,192 的批处理 token 上限。跨配置只看适用范围，不把差异全部归因于显存。默认对三组都关闭 `opportunistic_query`，使 KVCR 只查询提示中的块。若要允许额外探测，对整轮加 `--opportunistic-query` 并单独汇报。

## 复算新数据

`config.json`、`episodes.jsonl`、`events.jsonl` 和 `totals.json` 必须来自同一次完整回放。Mac 入口的引擎事件在远端服务退出时才收齐。建议在单独目录导出，保留之前的结果。

```bash
python3 -BS -m benchmarks.cluster_kv.natural_report .run/analysis/limited \
  --from-run .run/unpinned/limited
python3 -BS -m benchmarks.cluster_kv.natural_report .run/analysis
python3 -BS -m benchmarks.cluster_kv.natural_explore .run/analysis
```

其他组替换上面的 `limited` 即可。交互页会纳入同一分析目录下所有含有效回放的子目录。若需要显示引擎实际容量，在第一次导出前按[示例](limited/capacity.json)将两个副本在本次 `worker.log` 的 `GPU KV cache size` 和 `Maximum concurrency` 记录整理为目标子目录中的 `capacity.json`。该文件只含数值，工具会检查它与块大小、最大序列长度和显式预算的一致性。

## 计量和核验

- 同一场景同一轮的三个处理方式使用相同的消息和输出限制、隔离的缓存命名空间。前两条预热任务单独列账。六轮内遍历三组的六种执行顺序。每轮重新生成任务，校验工具名、参数、实际执行的任务和最终答案。
- `quiet` 无后台流量。`serial3` 依次完成 3 条长请求。`waves6` 分 3 批，每批同时发 2 条，等待本批完成。`busy` 先完成 2 批，等待后再让工具返回和最后 2 条从同一屏障出发。`lagged` 将相同场景下的工具完成时间推后 250 ms，让后台先发出。这段时间只计入整条任务。`return_delay_ms` 记录工具就绪相对最后两条后台请求中较晚一条开始的时间差。`waves56` 分 28 批，每批 2 条。后台任务均为新的冷前缀。后台请求数不是并行度。
- 不同批之间没有重叠。同一批内各路输入的提示长度唯一，以长度和批次关联客户端与预填充记录，再通过脱敏请求引用关联真实执行副本。若有 SDK 回执，还要求和副本记录一致。核对所有首轮及后台请求为冷启动，并拒绝不唯一关联、消息不一致、票据错配、会话亲和、计数器回退和残留租约。
- `ms` 是工具结果就绪后从发送流程开始到首个非空文本或工具增量的时间，包含申请票据、入口和补取开销。`http_ms` 只从 HTTP 发起时算。`control_ms` 是开会话、首轮申请与提交、工具返回时的申请与提交共五段执行器等待的总和。提交可能包含等待回执和重试，不是纯网络延迟。直接组没有控制调用，记为零。`task_ms` 从首次会话申请之前到最终提交，包括首次推理、干扰、等待和提交。`busy` 和 `lagged` 的终点是 Agent 最终提交，不等最慢的后台请求。`overlapping` 衡量客户端 HTTP 在途重叠，不能证明 GPU 同时执行。
- `stages.csv` 把整条任务拆为十段不重叠的时间。分批后台流量按本批最早开始到最迟结束计一次。最后一批若与返回在途重叠，不再单独计时。`outside_control_cost_ms` 只包含建立会话、首轮取票、首轮提交、最终提交这四段的额外用时。返回取票已计入恢复首字。配对表满足 `task_saved_ms = mean_saved_ms − outside_control_cost_ms − other_cost_ms`，其中最后一项包含模型请求、后台流量、工具间隔和其余客户端时间的变化。各段相加是时间核算，不能把所有观测差异都归因于 Agent KV。
- `pairs.csv` 以场景和任务编号配对，保留实际落点不同的任务。节省率为 `1 − 处理组均值 / 对照组均值`。正值表示耗时下降。至少 12 对时，按任务编号有放回重采样 5,000 次，分别给出首字和整条任务平均节省毫秒的描述性 95% 区间。该区间只反映本次回放的任务差异，不覆盖机间环境、线上流量或多次服务重启的方差。
- `pathways.csv` 将实际恢复分为 GPU、CPU 主缓存、两者混合、全部重算、原生跨卡读取、租约跨卡补取和无法单独归因的次级命中。`aligned_pages` 要求目标 GPU 零命中、次级提升页数等于读取页数、源端写出和目标接收计数与本次读取一致、无反向传输及其他请求提升。`aligned_lease` 还要求实际读取与租约提示的页数完全一致。`verified_pages` 和 `verified_lease` 采用更严格的口径，要求双端部分完成和失败的计数增量也都为零。仅见到 `kv.fetch` 或次级命中不足以认定跨卡。若启用额外探测，部分完成可能包括对尚未生成后缀的无效查询，需单独核查。
- `summary.csv` 保留每组尝试数和成功数。`episodes.csv` 和 `pathways.csv` 描述成功工具恢复，`requests.csv` 包含所有正式模型请求。`totals.json` 的传输计数还包括预热。归档不含会话密钥、票据正文、原始模型输入或物理页内容。
- `counter_errors` 计入方向两端的 `partial` 和 `failed` 事件，两端各记一次时会得到 2。早期回放只保留合并字段，缺少分项时保持空值。新采集器同时记录 `partial_events`、`failed_events`。若有独立抓取的单 Worker 结束时指标，`transport.json` 会与任务总数、双端传输总量及合并值核对。`transport_reconciled=false` 表示全组未满足零异常的严格口径，并不直接说明模型输出失败。
