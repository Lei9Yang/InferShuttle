"""A fixed list of public measurement records. No host config, worker logs or model files."""

import hashlib
import json
import re
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from benchmarks.p1.stats import require

from .serving import (
    BYTE_CHECKS,
    CONFIRM,
    CONFIRM_ROUNDS,
    INSPECT,
    INSPECT_ROUNDS,
    LONG,
    LONG_ROUNDS,
    PD,
    POOL_ROUNDS,
    TAIL,
    TAIL_ROUNDS,
    TP,
    TRACE,
    TRACE_ROUNDS,
)

RANK_FILES = [f"rank{i}.jsonl" for i in range(4)]
DIRECT = [f"direct{i}.jsonl" for i in range(4)]
EVIDENCE = ["config.json", "metrics.json", "evidence.json"]
REQUESTS = ["warmup.jsonl", "requests.jsonl", "blocks.jsonl"]
REPEATS = ("push-auto", "flashinfer", "push")
SWEEPS = ("shard", "tag", "group", "ready", "match")
FORBIDDEN = re.compile(
    rb"(?i)/users/|/home/|/tmp/|\.ssh/|private key|authorization|api[_-]?key|"
    rb"(?:^|[^0-9.])(?:10\.|172\.(?:1[6-9]|2[0-9]|3[01])\.|192\.168\.)"
    rb"(?:[0-9]{1,3}\.){1,2}[0-9]{1,3}(?![0-9.])"
)


def expected():
    files = {
        "env-tp.json",
        "tp-dispatch.json",
        "serial-cli.json",
        "tp-ncu.json",
        "pd-cli.json",
        "pd-cli-selective.json",
        "pd-cli-early-tail.json",
        "pd-cli-tail.json",
        "pd-cli-batch.json",
        "pd-cli-tail224.json",
        "pd-cli-current-fused.json",
        "pd-cli-current-tail.json",
        "direct.json",
    }

    def include(path, names):
        files.update(f"{path}/{name}" for name in names)

    include("correct-r1", ["meta.json", *RANK_FILES])
    for name in ("rsag-verify", "rsag-grid", "rsag-r1", "rsag-r2", "rsag-r3"):
        include(name, ["meta.json", *DIRECT, *(f"guard{i}.json" for i in range(4))])
        if name != "rsag-verify":
            include(name, ["tune.json", "tactics.jsonl", *RANK_FILES])
    include("numeric-r1", ["meta.json", "tune.json", *RANK_FILES])
    include("numeric-ref", ["reference.jsonl"])
    include("serial-numeric", ["meta.json", "tune.json", *RANK_FILES])
    for i in range(1, 6):
        include(f"serial-r{i}", ["meta.json", "tune.json", "tactics.jsonl", *RANK_FILES, *DIRECT])
    for name in [*(f"{s}-r1" for s in SWEEPS), *(f"holdout-r{i}" for i in range(1, 6))]:
        include(name, ["meta.json", "tune.json", *RANK_FILES, *DIRECT])
        if name.startswith(("match-", "holdout-")):
            include(name, ["tactics.jsonl"])
    for role in ("prefill", "decode"):
        include(role, [f"env-{role}.json"])
    for kind in ("window", "policy", "split", "fast", "engine", "ucx1024", "ucx224", "ucx112"):
        include("decode/peer-" + kind + "-r1", ["meta.json", "samples.jsonl"])
    for rnd in (1, 2, 3):
        include(f"graph-push-bf16-{rnd}", [*EVIDENCE, *REQUESTS])
    for rnd in (1, 2, 3, *LONG_ROUNDS):
        for arm in LONG if rnd in LONG_ROUNDS else TP:
            for suffix in ("", "-repeat") if rnd == 1 and arm in REPEATS else ("",):
                name = f"graph-{arm}-{rnd}{suffix}"
                include(name, [*EVIDENCE, *REQUESTS])
                if arm == "flashinfer":
                    include(name, ["tune.json"])
    for prefix, arms, rounds in (
        ("replay", PD, (1, 2, 3)),
        ("replay", CONFIRM, CONFIRM_ROUNDS),
        ("trace", TRACE, TRACE_ROUNDS),
        ("tail", TAIL, TAIL_ROUNDS),
        ("stock", ("fused",), POOL_ROUNDS),
        ("pool", ("fused", "tail"), POOL_ROUNDS),
        *((v.prefix, v.arms, (v.rnd,)) for v in BYTE_CHECKS.values()),
        *((prefix, ("fused",), INSPECT_ROUNDS) for prefix in INSPECT),
    ):
        for rnd in rounds:
            for arm in arms:
                for role in ("prefill", "decode"):
                    name = f"{role}/{prefix}-{arm}-{rnd}"
                    include(name, [*EVIDENCE, "snapshots.jsonl", "samples.jsonl"])
                    if role == "decode":
                        include(name, REQUESTS)
    return files


def validate(name, blob):
    require(0 < len(blob) < 10_000_000, "unexpected size " + name)
    require(not FORBIDDEN.search(blob), "possible private fields in " + name)
    if name.endswith(".jsonl"):
        for row in blob.splitlines():
            require(isinstance(json.loads(row), dict), "not a JSON record")
    else:
        require(isinstance(json.loads(blob), dict), "not a JSON object")


def pack(directory, target):
    """All bytes originate in the run directory. Never copy it recursively."""
    names = sorted(expected())
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        file = Path(tmp) / "measurements.zip"
        with zipfile.ZipFile(file, "x") as archive:
            for name in names:
                path = directory / name
                require(path.resolve().is_relative_to(directory.resolve()), "invalid input path")
                blob = path.read_bytes()
                validate(name, blob)
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        file.replace(target)


@contextmanager
def unpack(path):
    """Reject missing, duplicate, oversized and foreign records before parsing."""
    allowed = expected()
    with (
        tempfile.TemporaryDirectory(prefix="di-ops-report-") as temp,
        zipfile.ZipFile(path) as archive,
    ):
        root = Path(temp)
        require(sorted(archive.namelist()) == sorted(allowed), "unexpected archive members")
        require(sum(x.file_size for x in archive.infolist()) <= 150_000_000, "oversize archive")
        manifest = {}
        for name in sorted(allowed):
            require(archive.getinfo(name).file_size < 10_000_000, "oversize record")
            blob = archive.read(name)
            validate(name, blob)
            manifest[name] = hashlib.sha256(blob).hexdigest()
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
        yield root, manifest
