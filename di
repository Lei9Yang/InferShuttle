#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if [[ -n "${DI_PYTHON:-}" ]]; then
    py="$DI_PYTHON"
elif [[ -x .venv-platform/bin/python && "${1:-}" =~ ^(serve|admin|init-domain|catalog|capacity|resilience|release-gate|drill|tunnels|smoke|verify-pool|fleet-check)$ ]]; then
    py=.venv-platform/bin/python
elif [[ -x .venv-engine/bin/python && "${1:-}" =~ ^(cluster|kv-test|pd|operators|agent-serve|agent-cluster|agent-cluster-test)$ ]]; then
    py=.venv-engine/bin/python
elif [[ -x .venv-gateway/bin/python ]]; then
    py=.venv-gateway/bin/python
elif [[ -x .venv-engine/bin/python ]]; then
    py=.venv-engine/bin/python
elif [[ -x .venv-platform/bin/python ]]; then
    py=.venv-platform/bin/python
else
    py=python3
fi
case "${1:-}" in
    agent-cluster|agent-cluster-test)
        exec "$py" -B -m agent_kv.cluster "$@"
        ;;
    agent-serve|agent-test)
        exec "$py" -B -m agent_kv "$@"
        ;;
    -h|--help)
        "$py" -B -m infer "$@"
        printf '\nAgent KV commands\n  agent-serve       Linux single-worker CPU KV service\n  agent-test        Mac gateway and tool-loop replay\n  agent-cluster     DP2-4 and distributed lease controller\n  agent-cluster-test    test cross-replica handoffs\n'
        ;;
    *)
        exec "$py" -B -m infer "$@"
        ;;
esac
