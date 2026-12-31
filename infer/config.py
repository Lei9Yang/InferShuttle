"""One contract for the Mac gateway and Linux serving profiles."""

import math
import os
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOOPBACK = "127.0.0.1"


def load(root=ROOT):
    """Load public defaults, then a shallow per-section private override."""
    config = tomllib.loads((root / "configs/lab.toml").read_text())
    override = root / "configs/local.toml"
    if override.is_file():
        for k, values in tomllib.loads(override.read_text()).items():
            if k == "clusters":
                for name, update in values.items():
                    config["clusters"][name].update(update)
            else:
                config[k].update(values)
    model = config["model"]
    if value := os.getenv("DI_MODEL_PATH") or model.get("path"):
        model["path"] = str((root / Path(value).expanduser()).resolve())
    else:
        model.pop("path", None)
    if not (0.0 < model["gpu_memory_utilization"] <= 1.0):
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if not (model["name"].strip() and model["alias"].strip()):
        raise ValueError("model.name and model.alias are required")
    if model["max_model_len"] < 256 or model["max_num_seqs"] < 1:
        raise ValueError("Invalid model length or concurrency")
    gateway = config["gateway"]
    if min(gateway["health_interval"], gateway["affinity_ttl"]) <= 0:
        raise ValueError("Health interval and session TTL must be positive")
    opts = config["scheduler"]
    if not all(math.isfinite(v) and v >= 0 for v in opts.values()):
        raise ValueError("Scheduler settings must be finite and nonnegative")
    if (
        min(opts["poll_seconds"], opts["timeout_seconds"], opts["reservation_ttl"]) <= 0
        or opts["stale_seconds"] <= max(opts["poll_seconds"], opts["timeout_seconds"])
        or opts["queue_weight"] < 1
        or opts["kv_threshold"] >= 1
    ):
        raise ValueError("Invalid scheduler interval, TTL, weight or KV threshold")
    token = config["token_aware"]
    if token["encoding"] not in ("fast", "async"):
        raise ValueError("Use fast or async tokenization")
    if not all(type(x) is int and x > 0 for k, x in token.items() if k != "encoding") or (
        token["default_output"] > token["output_cap"]
        or token["minimum_work"] > token["request_unit"]
    ):
        raise ValueError("Invalid token scheduling cost or output budget")
    ports = [gateway["port"], gateway["comparison_port"], gateway["token_port"]]
    ports.extend(config.get("pd", {}).values())
    for key, cluster in config["clusters"].items():
        if ssh_host := os.getenv(f"DI_SSH_HOST_{key.upper()}"):
            cluster["ssh_host"] = ssh_host
        if not re.fullmatch(r"[a-z][a-z0-9_]*", key) or cluster["weight"] <= 0:
            raise ValueError("Cluster names must be lowercase and weights positive")
        ports.extend(cluster[x] for x in ("port", "local_port", "metrics_port"))
        ports.extend(range(cluster["kvcr_port"], cluster["kvcr_port"] + 4))
    if any(not 1024 <= p <= 65535 for p in ports) or len(ports) != len(set(ports)):
        raise ValueError("Duplicate or invalid TCP ports in cluster configuration")
    return config


def tokenizer_path(config, root=ROOT):
    """Only the token-aware gateway requires the local tokenizer asset."""
    model = config["model"]
    value = os.getenv("DI_TOKENIZER_FILE") or model.get("tokenizer_file")
    if value:
        options = [root / Path(value).expanduser()]
    else:
        options = [root / ".cache" / "tokenizers" / model["alias"] / "tokenizer.json"]
        if model.get("path"):
            options.append(Path(model["path"]) / "tokenizer.json")
    for path in options:
        if path.is_file():
            return path.resolve()
    raise ValueError(
        "Missing tokenizer.json for this model. Set DI_TOKENIZER_FILE on the gateway."
    )


def target_names(cfg, csv):
    result = [t.strip() for t in csv.split(",")]
    if len(result) != len(set(result)) or any(t not in cfg["clusters"] for t in result):
        raise ValueError(f"Expected one or more distinct targets from {list(cfg['clusters'])}")
    return result


def parse_gpus(value):
    if not re.fullmatch(r"[0-9]+(,[0-9]+){0,3}", value):
        raise ValueError("Expected 1-4 GPU indices, e.g. 0,1")
    gpus = [int(part) for part in value.split(",")]
    if len(gpus) != len(set(gpus)):
        raise ValueError("Repeated GPU index")
    return gpus
