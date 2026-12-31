"""Build a LiteLLM proxy configuration; only one target is enabled by default."""

import json
import os
import secrets
import shutil
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .children import Services, check_ports
from .client import wait_ready
from .config import LOOPBACK, ROOT, tokenizer_path
from .tunnels import READY_TTL, TunnelFleet

BASE_PAIR = ("baseline", "load-aware")
STRATEGIES = (*BASE_PAIR, "token-aware")


def local_key(*, create=False, root=ROOT):
    path = root / ".run/gateway.key"
    if create and not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            out.write("sk-" + secrets.token_hex(32) + "\n")
    if not path.is_file():
        raise ValueError("Gateway key is missing. Start ./di gateway on this Mac.")
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("Expected a private .run/gateway.key with mode 0600")
    token = path.read_text().strip()
    if not token.startswith("sk-") or len(token) < 32:
        raise ValueError("Invalid .run/gateway.key. Expected a private generated LiteLLM key.")
    return token


def proxy_config(cfg, targets, *, checks=True, strategy="baseline", managed=False):
    if strategy not in STRATEGIES:
        raise ValueError("Unknown routing strategy")
    deployments = []
    for key in targets:
        node = cfg["clusters"][key]
        deployments.append(
            {
                "model_name": cfg["model"]["alias"],
                "model_info": {"id": f"cluster-{key}"},
                "litellm_params": {
                    "model": "openai/" + cfg["model"]["name"],
                    "api_base": f"http://{LOOPBACK}:{node['local_port']}/v1",
                    "api_key": f"os.environ/DI_API_KEY_{key.upper()}",
                    "weight": node["weight"],
                },
            }
        )
    return {
        "model_list": deployments,
        "router_settings": {
            "routing_strategy": "simple-shuffle",
            "optional_pre_call_checks": ["session_affinity"] if strategy == "baseline" else [],
            "deployment_affinity_ttl_seconds": cfg["gateway"]["affinity_ttl"],
            "num_retries": 0,
        },
        "general_settings": {
            "master_key": "os.environ/LITELLM_MASTER_KEY",
            "health_check_interval": cfg["gateway"]["health_interval"],
            "background_health_checks": checks,
            "enable_health_check_routing": checks,
            # An initial SSH outage must not blacklist a reverified link until
            # the next (normally 60 s) generation probe. Never probe more often.
            **({"health_check_staleness_threshold": READY_TTL} if managed and checks else {}),
        },
        "litellm_settings": {
            "telemetry": False,
            **(
                {"callbacks": ["infer.scheduler.hook.handler"]}
                if managed or strategy != "baseline"
                else {}
            ),
        },
    }


def proxy_command(
    cfg,
    targets,
    run_dir,
    master_key,
    *,
    checks=True,
    strategy="baseline",
    port=None,
    trace=False,
    tunnel_state=None,
):
    sibling = Path(sys.executable).parent / "litellm"
    binary = str(sibling) if sibling.is_file() else shutil.which("litellm")
    if not binary:
        raise ValueError("Missing LiteLLM Proxy. Run scripts/install.sh gateway first.")
    # JSON is valid YAML. Only env-var references, never keys, are written to disk.
    files = {
        "baseline": "litellm.yaml",
        "load-aware": "litellm-load.yaml",
        "token-aware": "litellm-token.yaml",
    }
    if strategy not in files:
        raise ValueError("Unknown routing strategy")
    path = run_dir / files[strategy]
    config = proxy_config(
        cfg, targets, checks=checks, strategy=strategy, managed=tunnel_state is not None
    )
    path.write_text(json.dumps(config, indent=2))
    env = os.environ.copy()
    if strategy != "baseline" or tunnel_state is not None:
        token = strategy == "token-aware"
        trace_name = "token-decisions.jsonl" if token else "decisions.jsonl"
        extra = {}
        if token:
            extra = {
                "tokenizer": str(tokenizer_path(cfg)),
                "token_settings": cfg["token_aware"],
                "context_length": cfg["model"]["max_model_len"],
                "max_seqs": cfg["model"]["max_num_seqs"],
            }
            env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["DI_ROUTER_CONFIG"] = json.dumps(
            {
                "alias": cfg["model"]["alias"],
                "strategy": strategy,
                "tunnels": str(tunnel_state) if tunnel_state is not None else None,
                "settings": cfg["scheduler"],
                "weights": {f"cluster-{k}": cfg["clusters"][k]["weight"] for k in targets},
                "affinity_ttl": cfg["gateway"]["affinity_ttl"],
                "snapshot": str(run_dir / "load.json"),
                "trace": str(run_dir / trace_name) if trace else None,
                **extra,
            }
        )
    for key in targets:
        env.setdefault(f"DI_API_KEY_{key.upper()}", "unused-local")
    env.update(
        LITELLM_MASTER_KEY=master_key,
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        LITELLM_TELEMETRY="False",
        LITELLM_MODE="PRODUCTION",
        LITELLM_DROP_PARAMS="False",
        LITELLM_LOG="WARNING",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
        XDG_CACHE_HOME=str(ROOT / ".cache" / "gateway"),
    )
    args = [
        binary,
        "--config",
        str(path),
        "--host",
        LOOPBACK,
        "--port",
        str(port or cfg["gateway"]["port"]),
        "--num_workers",
        "1",
    ]
    return args, env


def tunnel_command(name, cluster, *, metrics=False):
    host = cluster.get("ssh_host")
    if not host or host.startswith("-") or any(s.isspace() for s in host):
        raise ValueError(f"Set clusters.{name}.ssh_host in configs/local.toml")
    cmd = [
        "ssh",
        "-N",
        "-T",
        "-S",
        "none",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ConnectTimeout=12",
    ]
    if cluster.get("ssh_config"):
        cmd.extend(["-F", str(Path(cluster["ssh_config"]).expanduser())])
    cmd += ["-L", f"{LOOPBACK}:{cluster['local_port']}:{LOOPBACK}:{cluster['port']}"]
    if metrics:
        port = cluster["metrics_port"]
        cmd += ["-C", "-L", f"{LOOPBACK}:{port}:{LOOPBACK}:{port}"]
    cmd.append(host)
    return cmd


def _start_tunnels(services, cfg, targets, *, metrics, managed):
    ports = [cfg["clusters"][t]["local_port"] for t in targets]
    if metrics:
        ports.extend(cfg["clusters"][t]["metrics_port"] for t in targets)
    check_ports(ports)
    commands = {t: tunnel_command(t, cfg["clusters"][t], metrics=metrics) for t in targets}
    if managed:
        if not shutil.which("ssh"):
            raise ValueError("Install an OpenSSH client before managing forwards.")
        services.tunnels = TunnelFleet(cfg, commands, services.run, metrics=metrics)
        services.tunnels.start()
    else:
        for t, cmd in commands.items():
            services.add("ssh-" + t, cmd)


def serve_tunnels(cfg, targets, *, metrics=True):
    """Keep local forwards available for an independently managed API process."""
    with Services("tunnels") as services:
        _start_tunnels(services, cfg, targets, metrics=metrics, managed=True)
        services.wait()


@contextmanager
def backends(cfg, targets, *, tunnels, metrics, record=False, managed=False):
    """Keep both proxies on the same tunnels, samples and inference processes."""
    with ExitStack() as stack:
        services = stack.enter_context(Services("comparison" if record else "proxy"))
        if tunnels:
            _start_tunnels(
                services, cfg, targets, metrics=metrics, managed=managed and not record
            )
        if services.tunnels is not None:
            services.tunnels.wait_ready()
        else:
            for t in targets:
                port = cfg["clusters"][t]["local_port"]
                wait_ready(
                    services,
                    port,
                    cfg["model"]["name"],
                    35,
                    token=os.getenv(f"DI_API_KEY_{t.upper()}"),
                )
                print(f"  cluster-{t} verified on {port}", flush=True)
        collector = None
        if metrics:
            from .scheduler.telemetry import Collector

            collector = stack.enter_context(Collector(cfg, targets, services.run, record=record))
            if services.tunnels is None:
                state = collector.wait(services)
                counts = {k: len(v["ranks"]) for k, v in state.items()}
                print(f"  Live worker metrics: {counts}", flush=True)
            else:
                print("  Collecting worker metrics from available targets.", flush=True)
                # Stop retries before waiting for a possibly blocked metrics poll.
                stack.callback(services.tunnels.cancel)
        yield services, collector


def start_proxies(services, cfg, targets, ports, *, checks=True, trace=False):
    check_ports(ports.values())
    key = local_key(create=True)
    for strategy, port in ports.items():
        services.add(
            "litellm-" + strategy,
            *proxy_command(
                cfg,
                targets,
                services.run,
                key,
                checks=checks,
                strategy=strategy,
                port=port,
                trace=trace,
                tunnel_state=services.tunnels.path if services.tunnels is not None else None,
            ),
        )
    for port in ports.values():
        wait_ready(services, port, cfg["model"]["alias"], 120, token=key)
    return key
