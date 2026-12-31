"""Paired measurements through the project's real KVStage CUDA codecs.

Offline teacher forcing isolates the effect of moving an already computed prefix.
The endpoint consumes one uncompressed query token before producing its scores.
HF cache materialization is kept outside latency experiments.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import random
from pathlib import Path

from benchmarks.p1.corpus import SEED, read_row
from infer.engine import ensure_idle, gpu_table
from infer.operators.staging import KVStage


class KVBridge:
    def __init__(self):
        import torch

        self.slab = torch.zeros((28, 34, 2, 64, 8, 128), dtype=torch.bfloat16, device="cuda")
        cache = {str(i): x for i, x in enumerate(self.slab.unbind())}
        self.paths = {"fused": KVStage(cache), "int8": KVStage(cache, True)}

    def close(self):
        for stage in self.paths.values():
            stage.module.close()

    def move(self, source, mode):
        import torch

        layers, kv, tokens, heads, head_dim = source.shape
        count = (tokens + 63) // 64
        if (layers, kv, heads, head_dim) != (28, 2, 8, 128) or count > 34:
            raise ValueError(source.shape)
        prefix = self.slab[:, :count]
        prefix.zero_()
        tiles = prefix.permute(0, 2, 1, 3, 4, 5)
        tiles.view(layers, kv, count, 64, heads, head_dim).copy_(
            torch.nn.functional.pad(source, (0, 0, 0, 0, 0, 64 * count - tokens)).view(
                layers, kv, count, 64, heads, head_dim
            )
        )
        pages = list(range(count))
        host = pages[::-1]
        stage = self.paths[mode]
        stage.move(pages, host, read_host=False)
        prefix.fill_(float("nan"))
        stage.move(pages, host, read_host=True)
        received = tiles.reshape(layers, kv, count * 64, heads, head_dim)[
            :, :, :tokens
        ].contiguous()
        if mode == "fused" and not torch.equal(source, received):
            raise ArithmeticError("Lossless transfer mismatch")
        if not torch.isfinite(received).all():
            raise ArithmeticError("Non-finite KV")
        return received


def pairs(tensor):
    return [
        (k.transpose(0, 1).unsqueeze(0).contiguous(), v.transpose(0, 1).unsqueeze(0).contiguous())
        for k, v in tensor.unbind()
    ]


def packed(cache):
    import torch

    return torch.stack(
        [torch.stack((k[0].transpose(0, 1), v[0].transpose(0, 1))) for k, v, *_ in cache]
    ).contiguous()


def mmlu(q):
    topic = q["subject"].replace("_", " ")
    options = "\n".join(f"{a}. {s}" for a, s in zip("ABCD", q["choices"], strict=True))
    return f"The following are multiple choice questions (with answers) about {topic}.\n\n{q['question']}\n{options}\nAnswer:"


def prepare_data(tok, root, smoke):
    choices = [tok.encode(" " + s, add_special_tokens=False) for s in "ABCD"]
    if not all(len(z) == 1 for z in choices):
        raise ValueError("Each label must be a single token")
    options = [x[0] for x in choices]
    text = tok.encode((root / "wiki.txt").read_text(), add_special_tokens=False)
    offsets = list(range(0, len(text) - 2176, 2176))
    picked = random.Random(SEED).sample(offsets, 32)
    for length in [256, 1024, 2048]:
        for start in picked[: 1 if smoke else None]:
            # Identical 128 target positions at all three context lengths.
            cut = start + 2048
            prefix = text[cut - length : cut]
            target = text[cut : cut + 128]
            yield (
                {"dataset": "wikitext", "i": start, "prefix": length - 1},
                prefix[:-1],
                [prefix[-1], *target[:-1]],
                target,
            )
    for n, q in enumerate(read_row(root / "mmlu.jsonl")):
        if smoke and n == 5:
            break
        tokens = tok.encode(mmlu(q), add_special_tokens=False)
        if len(tokens) < 2 or len(tokens) > 2177:
            raise ValueError(("MMLU length", q["i"], len(tokens)))
        yield (
            {
                "dataset": "mmlu",
                "i": q["i"],
                "prefix": len(tokens) - 1,
                "subject": q["subject"],
                "label": q["label"],
            },
            tokens[:-1],
            tokens[-1:],
            options,
        )


def evaluate(model, bridge, meta, ctx, query, target):
    import torch
    from transformers import DynamicCache

    def ids(t):
        return torch.tensor(t, device="cuda", dtype=torch.long).unsqueeze(0)

    original = model(input_ids=ids(ctx), use_cache=True, logits_to_keep=1).cache
    source = packed(original)
    if source.shape[2] != len(ctx):
        raise ArithmeticError("Truncated prefix")
    ref_logits = None
    ref_logp = None
    output = {}
    for mode in ("bf16", "fused", "int8"):
        transferred = source if mode == "bf16" else bridge.move(source, mode)
        cache = DynamicCache(ddp_cache_data=pairs(transferred), config=model.config)
        result = model(input_ids=ids(query), cache=cache, use_cache=True)
        logits = result.logits[0].float()
        logp = logits.log_softmax(-1)
        if mode == "bf16":
            ref_logits, ref_logp = logits, logp
        if logits.shape[0] != len(query) or not torch.isfinite(logits).all():
            raise ArithmeticError("Invalid logits")
        if mode == "fused" and not torch.equal(logits, ref_logits):
            raise ArithmeticError("Lossless logits mismatch")
        diff = logits - ref_logits
        kld = (ref_logp.exp() * (ref_logp - logp)).sum(-1)
        score = dict(
            max_abs_logit=diff.abs().amax().item(),
            rms_logit=diff.square().mean().sqrt().item(),
            top1_matches=(logits.argmax(-1) == ref_logits.argmax(-1)).sum().item(),
            kl_sum=kld.sum().item(),
            rms_kv=(transferred.float() - source.float()).square().mean().sqrt().item(),
        )
        if meta["dataset"] == "wikitext":
            ordered = -logp.gather(1, ids(target).T)[:, 0]
            score.update(
                nll_sum=ordered.double().sum().item(), nll=[round(x, 7) for x in ordered.tolist()]
            )
        else:
            selected = logits[0, target]
            score.update(choice_logits=selected.tolist(), prediction=selected.argmax().item())
        output[mode] = score
    return {**meta, "targets": len(query), "paths": output}


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from infer.config import load

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    path = Path(load()["model"]["path"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    args.out.mkdir(parents=True)
    jobs = list(prepare_data(tok, args.inputs, args.smoke))
    config = {
        "model": "Qwen/Qwen3-0.6B",
        "weight_sha256": None,
        "dtype": str(model.dtype),
        "transformers": importlib.metadata.version("transformers"),
        "torch": torch.__version__,
        "seed": SEED,
        "examples": len(jobs),
        "attention": "sdpa",
        "layout": [2, 64, 8, 128],
        "smoke": args.smoke,
    }
    with (path / "model.safetensors").open("rb") as f:
        config["weight_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (args.out / "meta.json").write_text(json.dumps(config, indent=2) + "\n")
    with (
        torch.inference_mode(),
        contextlib.closing(KVBridge()) as bridge,
        (args.out / "pairs.jsonl").open("x") as f,
    ):
        for index, job in enumerate(jobs, 1):
            item = evaluate(model, bridge, *job)
            print(json.dumps(item, allow_nan=False, separators=(",", ":")), file=f)
            if index % 40 == 0 or index == len(jobs):
                f.flush()
                print("QUALITY", index, len(jobs), flush=True)
    print("All BF16 logits exactly matched", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    ensure_idle([0], gpu_table())
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    run(args)


if __name__ == "__main__":
    main()
