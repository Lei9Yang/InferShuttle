# 两个入口共用同一对推理池

[部署手册](README.md) · [双池配置](../../configs/serve.fleet.toml) · [共享域](fleet.md) · [维护验收](sweep.md)

这条路径在同一台网关主机启动两个进程，分别监听 `14000`、`14001`。两者对外都提供 `qwen3-0.6b`，都能访问池 a 和 b。应用可直连任一入口，或[使用 HAProxy 提供一个地址](../../deploy/edge/README.md)。管理和逐入口验收始终直连每份网关。

## 1. 准备新测试域

- 先按[双机接入](quickstart.md#用项目启动-dynamo-与-vllm)准备两个独立服务和转发。两个上游都要提供 `Qwen/Qwen3-0.6B`。a 的模型与指标端口是 18001、18201，b 是 18002、18202。核实两边权重、模板和分词器一致。
- 准备**独占测试用** Redis 或 Valkey，在 Bash 中安全注入 `INFER_REDIS_URL`。例如可用专用回环实例的 `redis://127.0.0.1:端口/0`。确认命名空间 `pair-lab-v1` 未被使用。不要借用已有业务库，或在原服务突然丢失共享状态时重新建域。
- 在源码根目录、同一 Bash 终端逐段执行。先确认两个网关端口空闲。任何一步报错先停止，检查原因。下列密钥仅用于这次新部署。

```bash
./scripts/install.sh platform
: "${INFER_REDIS_URL:?请先导出专用测试库的连接地址}"
export INFER_API_KEY="$(openssl rand -hex 32)"
export INFER_ADMIN_KEY="$(openssl rand -hex 32)"
mkdir -p .run
pair_dir="$(mktemp -d .run/pair.XXXXXX)"
cp configs/serve.fleet.toml "$pair_dir/g0.toml"
```

如需修改上游地址、槽位、认证或调度方式，在复制第二份之前编辑 `g0.toml`。默认使用 Load-Aware。要用 Token-Aware，将 `[server].strategy` 改为 `"token-aware"`，在 `[[models]]` 中启用 `tokenizer_file` 并填写匹配模型的本地 ChatML 分词器绝对路径。没有分词器会退回 Load-Aware。分词器参与共享策略校验，已建域后再改请按[策略变更](quota.md#变更策略)迁移。

```bash
sed 's/^port = 14000$/port = 14001/' "$pair_dir/g0.toml" > "$pair_dir/g1.toml"
./di serve --config "$pair_dir/g0.toml" --check
./di serve --config "$pair_dir/g1.toml" --check
./di verify-pool --config "$pair_dir/g0.toml" --pool a --timeout 30
./di verify-pool --config "$pair_dir/g0.toml" --pool b --timeout 30
./di init-domain --config "$pair_dir/g0.toml" > "$pair_dir/domain.json"
cat "$pair_dir/domain.json"
```

`verify-pool` 会向每池发送一条短生成。首次建域应看到 `created=true` 和 `mode=shared_pools`。若已存在，先核实归属。两份配置都使用 `join`，只需在新域初始化一次。保留输出中的域标识和共享版本。

## 2. 启动并核对两个入口

```bash
revision="$(.venv-platform/bin/python -c 'import json, sys; print(json.load(sys.stdin)["revision"])' < "$pair_dir/domain.json")"
g0=http://127.0.0.1:14000
g1=http://127.0.0.1:14001
./di serve --config "$pair_dir/g0.toml" > "$pair_dir/g0.log" 2>&1 &
pid0=$!
./di serve --config "$pair_dir/g1.toml" > "$pair_dir/g1.log" 2>&1 &
pid1=$!
curl -fsS --retry 12 --retry-delay 1 --retry-connrefused "$g0/readyz"
curl -fsS --retry 12 --retry-delay 1 --retry-connrefused "$g1/readyz"
./di fleet-check --base-url "$g0" --base-url "$g1" --revision "$revision"
./di smoke --base-url "$g0/v1" --model qwen3-0.6b
./di smoke --base-url "$g1/v1" --model qwen3-0.6b
```

`fleet-check` 应返回 `status=pass`。两次 `smoke` 应分别返回 `ok=true` 和 `stream.done=true`。再从两个入口运行 `./di admin --base-url "$g0" status` 和 `./di admin --base-url "$g1" status`，核对 `fleet.domain_id` 与建域记录一致、`effective_strategy` 符合预期，检查每池的 `metrics_fresh`。模型能返回短回答不能证明维护时有足够容量。

## 3. 预览逐池维护

```bash
./di resilience fleet-sweep --isolated-test --fleet-revision "$revision" \
  --base-url "$g0/v1" --base-url "$g1/v1" --topology-id pair \
  --pools a,b --model qwen3-0.6b --source inference \
  --hardware test-fleet --config-id pair-load-aware-v1 \
  --rates 8,12,16,20,24 --seeds 1,2,3 --requests 96 --max-inflight 128 \
  --output "$pair_dir/maintenance"
```

默认只列计划，不发流量、不排空、不写目录。预期 15 轮、45 个阶段、4,320 次计划请求。硬件和配置标签请按实际情况填写。需要真正采集时，先读[批量采集与恢复边界](sweep.md#批量采集)。任何排空操作都会影响同域的全部入口。

仅当上面的采集命令加了 `--execute` 且跑完后，才有以下[离线复算](sweep.md#复算一组实验)所需的数据。带上原计划可以沿用验收条件。示例询问“当前证据是否支持在每秒 16 个请求时维护 B”，不会再次排空。若返回阻断或证据不足，继续核实原因并完成下面的收尾。

```bash
batch="$pair_dir/maintenance"
./di resilience sweep --plan "$batch/plan.json" \
  --check-rate 16 --check-pool b "$batch"/runs/*.json
```

如果这批网关仍在运行，继续做[维护预检](precheck.md)。这条命令会读取两个管理入口，仅在原批次的容量、时效与当前部署都通过核对时返回共享版本。

```bash
./di resilience precheck --batch "$batch" --base-url "$g0" --base-url "$g1" \
  --check-rate 16 --check-pool b --max-age-s 1800
```

两池槽位分别为 16、8，租户跨入口合计最多并发 24 条，示例未设每分钟请求或 token 上限。每份网关可在本地排队 64 条，最多等 3 秒。Redis 按共享余量决定是否准入，不设全局等待队列。另一入口占满共享槽位时仍可能立即返回 429。单入口本地排队与双入口共享准入的达标率可能不同。`--max-inflight 128` 是发流器上限。可分别查看[默认 Load-Aware 三档验收](precheck.md#两台主机的实际结果)与 [Token-Aware 五档容量测量](acceptance.md)。

## 4. 停止本次启动的进程

确认没有其他测试运行，若启用了实际演练，先核对各入口的 `fleet-status`，确认没有遗留排空。以下只排空本次启动的网关进程，等待在途请求结束。超时先保留进程和密钥，检查日志和 `admin status`。

```bash
stop_pair_gateway() {
  local origin="$1" pid="$2" rc=0
  jobs -pr | grep -Fxq "$pid" || return 1
  ./di admin --base-url "$origin" drain --wait 120 || return 1
  kill -TERM "$pid" || return 1
  wait "$pid" || rc=$?
  [[ "$rc" == 0 || "$rc" == 143 ]]
}
stop_pair_gateway "$g0" "$pid0" && stop_pair_gateway "$g1" "$pid1" &&
  unset INFER_ADMIN_KEY INFER_API_KEY pid0 pid1
```

测试记录留在 `$pair_dir`。停止网关不会关闭上游、转发或 Redis，也不会删除共享域。仅按原启动方式停止本次专用的服务，不要清空数据库。

没有 GPU 时可运行[双入口回环测试](../../tests/test_platform_pair.py)。在已安装平台依赖和 `valkey-server` 的环境中执行以下命令。它会在随机回环端口创建自己的临时存储和模拟上游，结束后自动清理。

```bash
DI_LIVE=1 INFERSHUTTLE_TEST_REDIS_SERVER="$(command -v valkey-server)" \
  .venv-platform/bin/python -B -m unittest -v tests.test_platform_pair
```
