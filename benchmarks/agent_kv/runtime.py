"""Run a single, exclusive vLLM engine with fixed GPU and host byte budgets."""

import argparse
import asyncio
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from agent_kv.config import CPU_BUDGET, transfer_config
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, check_tokenizer, profile
from infer.config import ROOT
from infer.engine import cluster_plan, ensure_idle, gpu_table


@contextmanager
def observe_prefill():
    """Read per-request V1 stats before the frontend collapses both hit counters."""
    from vllm.v1.engine.output_processor import RequestState

    saved = RequestState.observe_prefill
    observations = {}

    def observe(state, output):
        saved(state, output)
        s = output.prefill_stats
        if s is not None:
            observations[state.external_req_id] = dict(
                ref=hashlib.sha256(state.request_id.encode()).hexdigest()[:16],
                gpu=s.num_local_cached_tokens,
                cpu=s.num_external_cached_tokens,
                computed=s.num_computed_tokens,
            )

    RequestState.observe_prefill = observe
    try:
        yield observations
    finally:
        RequestState.observe_prefill = saved


class Runtime:
    def __init__(self, engine, tokenizer, observations, events):
        self.engine = engine
        self.tokenizer = tokenizer
        self.observations = observations
        self.events = events
        self.offset = 0

    def read_events(self):
        if not self.events.exists():
            return []
        with self.events.open("rb") as f:
            f.seek(self.offset)
            lines = f.read()
        if not lines:
            return []
        lines = lines[: lines.rfind(b"\n") + 1]
        self.offset += len(lines)
        return [json.loads(line) for line in lines.splitlines()]

    async def reset(self):
        # Connector resets can be rejected while a previous store is in flight.
        for _ in range(100):
            if await self.engine.reset_prefix_cache(reset_connector=True):
                return
            await asyncio.sleep(0.025)
        raise RuntimeError("Worker did not become idle")

    async def generate(self, turn, ids, limit=48):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            temperature=0.0,
            max_tokens=limit,
            output_kind=RequestOutputKind.DELTA,
            skip_special_tokens=False,
        )
        start = time.monotonic()
        first = None
        pieces = []
        tokens = []
        stream = self.engine.generate(
            {"prompt_token_ids": ids, "cache_salt": turn.cache_salt},
            params,
            request_id=turn.request_id,
            session_id=turn.session_id,
            kv_hints=turn.hints(),
        )
        async for response in stream:
            for delta in response.outputs:
                if first is None and delta.text:
                    first = time.monotonic()
                pieces.append(delta.text)
                tokens.extend(delta.token_ids)
        end = time.monotonic()
        if not first or not response.finished or list(response.prompt_token_ids or []) != ids:
            raise RuntimeError(
                f"Invalid output timing={first} ids={len(response.prompt_token_ids or [])} completion={len(tokens)}"
            )
        text = "".join(pieces).removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
        hits = self.observations.pop(turn.request_id)
        cached = hits["gpu"] + hits["cpu"]
        if cached != response.num_cached_tokens or cached + hits["computed"] != len(ids):
            raise RuntimeError("Prefill statistics do not reconcile")
        return text, dict(
            **hits,
            prompt=len(ids),
            output=len(tokens),
            text=text,
            prompt_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            output_hash=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            ttft_ms=(first - start) * 1000,
            elapsed_ms=(end - start) * 1000,
        )


def start_engine(args, events):
    from transformers import AutoTokenizer
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cfg = transfer_config(
        args.backend, cpu_bytes=args.cpu_bytes, events=events, reserve_fraction=args.fraction
    )
    options = AsyncEngineArgs(
        model=str(args.model),
        served_model_name=[MODEL],
        dtype="bfloat16",
        seed=1,
        gpu_memory_utilization=0.50,
        kv_cache_memory_bytes=args.gpu_blocks * BLOCK_BYTES,
        block_size=64,
        enable_prefix_caching=True,
        max_model_len=8448,
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        enforce_eager=True,
        attention_config={"backend": "TRITON_ATTN"},
        disable_log_stats=True,
        kv_transfer_config=KVTransferConfig(**cfg) if cfg else None,
    )
    ensure_idle([args.gpu], gpu_table())
    return AsyncLLM.from_engine_args(options), tokenizer


async def main(args, temp, run):

    events = temp / "events.jsonl"
    engine, tokenizer = start_engine(args, events)
    try:
        print("ENGINE_READY", args.backend, flush=True)
        with observe_prefill() as observations:
            runtime = Runtime(engine, tokenizer, observations, events)
            await run(args, runtime)
    finally:
        engine.shutdown(timeout=30)
        if events.exists():
            (args.out / "events.jsonl").write_bytes(events.read_bytes())


def cli(*, parallel=False):
    if parallel:
        from . import parallel as workload
    else:
        from . import trials as workload

    parser = argparse.ArgumentParser(description=workload.__doc__)
    parser.add_argument("--backend", choices=("native", "gpu", "fused", "int8"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / ".cache/pressure-Qwen3-8B")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--gpu-blocks", type=int, default=544 if parallel else 136)
    parser.add_argument("--cpu-bytes", type=int, default=CPU_BUDGET * (4 if parallel else 1))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--cases", default=workload.DEFAULT_CASES if parallel else "pressure")
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--fraction", type=float, default=0.60)
    parser.add_argument("--first", type=int, default=1)
    args = parser.parse_args()
    if (
        args.first < 1
        or args.repeats < 1
        or args.gpu_blocks < 133
        or args.cpu_bytes < BLOCK_BYTES
    ):
        raise ValueError("Invalid repetition or cache size")
    if version("vllm") != "0.35.0":
        raise RuntimeError("This benchmark inspects vLLM 0.35.0 prefill stats")
    os.umask(0o077)
    args.model = args.model.resolve()
    check_tokenizer(args.model / "tokenizer.json")
    table = gpu_table()
    ensure_idle([args.gpu], table)
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = profile()
    cfg["model"]["path"] = str(args.model)
    meta = dict(
        model=MODEL,
        gpu=table[args.gpu]["name"],
        backend=args.backend,
        vllm=version("vllm"),
        cpu_bytes=0 if args.backend == "gpu" else args.cpu_bytes,
        gpu_blocks=args.gpu_blocks,
        page_bytes=BLOCK_BYTES,
        cases=args.cases,
        repeats=args.repeats,
        seed=args.seed,
        first=args.first,
        reserve_fraction=args.fraction,
    )
    if parallel:
        meta["workload"] = workload.PROFILE
        workload.validate(meta)
    (args.out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="di-agent-", dir="/tmp") as tmp:
        temp = Path(tmp)
        _, (_, env) = cluster_plan(cfg, "b", [args.gpu], False, temp)
        os.environ.update(env)
        os.environ.update(
            HF_HUB_OFFLINE="1",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            TRITON_CACHE_DIR=str(ROOT / ".cache/triton/agent-kv"),
            TORCHINDUCTOR_CACHE_DIR=str(ROOT / ".cache/torchinductor/agent-kv"),
        )
        print("START", meta, flush=True)
        asyncio.run(main(args, temp, workload.run))


if __name__ == "__main__":
    cli()
