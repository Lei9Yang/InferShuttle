#!/usr/bin/env bash
# Run only explicitly selected phases. Each launch refuses occupied cards.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
stage=${1:?choose check, search, holdout, rsag, serve, repeat, long, smoke, or profile}
dest=${2:?supply a fresh output directory, shared only by phases of this run}
py=${DI_PYTHON:-.venv-engine/bin/python}
export GLOO_SOCKET_IFNAME=lo DI_BENCH_FRESH_TUNE=1 DI_PYTHON="$py"
mkdir -p "$dest"

function run_idle_tp4() {
    "$py" -B -m benchmarks.ops.guard --gpus 0,1,2,3 --timeout 1400 "$@"
}
function run_decode_backend() {
    local arm=$1 round=$2 suffix=$3
    shift 3
    run_idle_tp4 "$py" -Bu -m benchmarks.service --role tp --gpus 0,1,2,3 \
        --arm "graph-$arm" --round "$round" --out "$dest/graph-$arm-$round$suffix" "$@"
}
case "$stage" in
    check)
        "$py" -B -m benchmarks.environment --out "$dest/env-tp.json"
        run_idle_tp4 "$py" -Bu -m benchmarks.ops.check --out "$dest/correct-r1"
        run_idle_tp4 "$py" -Bu -m benchmarks.ops.numerics --out "$dest/numeric-r1"
        "$py" -B -m benchmarks.ops.guard --gpus 0 --timeout 300 env CUDA_VISIBLE_DEVICES=0 \
            OMP_NUM_THREADS=1 "$py" -B -m benchmarks.ops.reference \
            --input "$dest/numeric-r1" --out "$dest/numeric-ref"
        ;;
    search)
        for config in 'shard 30101 17' 'tag 30102 19' 'group 30103 19' \
                      'ready 30104 19' 'match 30105 23'; do
            read -r name seed n <<<"$config"
            all=()
            if [[ "$name" == match ]]; then all+=(--all-batches); fi
            run_idle_tp4 "$py" -Bu -m benchmarks.ops.tp --stage "$name" --seed "$seed" \
                --trials "$n" --out "$dest/$name-r1" "${all[@]}"
        done
        ;;
    holdout)
        for round in 1 2 3 4 5; do
            run_idle_tp4 "$py" -Bu -m benchmarks.ops.tp --stage holdout --all-batches \
                --trials 41 --seed "$((31870+round))" --out "$dest/holdout-r$round"
        done
        ;;
    rsag)
        run_idle_tp4 "$py" -Bu -m benchmarks.ops.rsag --seed 34901 --out "$dest/rsag-verify"
        run_idle_tp4 "$py" -Bu -m benchmarks.ops.rsag --seed 34902 --trials 23 --out "$dest/rsag-grid"
        for round in 1 2 3; do
            run_idle_tp4 "$py" -Bu -m benchmarks.ops.rsag --choice 32,32,32 --trials 41 \
                --seed "$((34910+round))" --out "$dest/rsag-r$round"
        done
        ;;
    serve)
        for round in 1 2 3; do
            case "$round" in
                1) order=(push-auto flashinfer push-grid push);;
                2) order=(push push-grid flashinfer push-auto);;
                3) order=(push-grid push push-auto flashinfer);;
            esac
            for arm in "${order[@]}"; do
                run_decode_backend "$arm" "$round" ""
            done
        done
        ;;
    repeat)
        for arm in push flashinfer push-auto; do
            run_decode_backend "$arm" 1 "-repeat"
        done
        ;;
    long)
        for round in 11 12 13 14 15 16; do
            case "$round" in
                11|14|15) order=(push-auto flashinfer);;
                *) order=(flashinfer push-auto);;
            esac
            for arm in "${order[@]}"; do
                run_decode_backend "$arm" "$round" "" \
                    --clients 1,8 --lengths 1024 --limit 256 --minimum 32 --waves 18
            done
        done
        ;;
    profile)
        # Run separately from all performance measurements. These exports
        # contain process metadata and do not go into the results archive.
        set -o noclobber
        dir="$dest/private"
        mkdir -p "$dir"
        nsys=${NSYS:-nsys}
        ncu=${NCU:-ncu}
        sys_version=$("$nsys" --version | awk 'NR==1 { print $NF }')
        cu_version=$("$ncu" --version | awk '/^Version / { print $2 }')
        run_idle_tp4 "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --cuda-graph-trace=node -o "$dir/ready" ./di cluster --name a --gpus 0,1,2,3 \
            --tp 4 --allreduce push-auto --decode-graph --check >"$dir/cluster.log" 2>&1
        "$nsys" export --type sqlite --output "$dir/ready.sqlite" "$dir/ready.nsys-rep"
        "$py" -B -m benchmarks.ops.receipt tp --log "$dir/cluster.log" \
            --sqlite "$dir/ready.sqlite" --capture "$dir/ready.nsys-rep" \
            --nsys-version "$sys_version" --out "$dest/tp-dispatch.json"
        range_metrics=$("$py" -B -c 'from benchmarks.p1.extract import METRICS
print(",".join(x for x in METRICS if not x.startswith("launch__")))')
        run_idle_tp4 "$py" -Bu -m benchmarks.p1.range_tp --ready
        run_idle_tp4 "$ncu" --target-processes all --clock-control none --cache-control none \
            --replay-mode app-range --metrics "$range_metrics" --export "$dir/ready-ncu" \
            "$py" -B -m benchmarks.p1.range_tp --ready >"$dir/ncu.log" 2>&1
        rep="$dir/ready-ncu.ncu-rep"
        if [[ -e "${rep}z" ]]; then rep="${rep}z"; fi
        "$ncu" --import "$rep" --csv --page raw --print-units base >"$dir/ready-ncu.csv"
        "$py" -B -m benchmarks.ops.counters --csv "$dir/ready-ncu.csv" --capture "$rep" \
            --version "$cu_version" --out "$dest/tp-ncu.json"
        ;;
    smoke)
        set -o noclobber
        run_idle_tp4 ./di operators allreduce --gpus 0,1,2,3 --trials 9 >"$dest/direct.log"
        "$py" -B -m benchmarks.ops.receipt direct --log "$dest/direct.log" \
            --out "$dest/direct.json"
        for arm in adaptive selective fused tail; do
            out="$dest/pd-cli"
            options=(--transfer "$arm")
            case "$arm" in
                selective) out+="-selective";;
                fused|tail) out+="-current-$arm"; options+=(--ucx-split-batch-size 224);;
            esac
            "$py" -B -m benchmarks.ops.guard --gpus 0,1 --timeout 825 env NCCL_IB_DISABLE=1 \
                ./di pd --gpus 0,1 --tcp "${options[@]}" --check >"$out.log"
            "$py" -B -m benchmarks.ops.receipt pd --log "$out.log" --out "$out.json"
        done
        ;;
    *) echo "Unknown phase $stage" >&2; exit 2;;
esac
