"""Render the shipped Grafana dashboard for file provisioning or a dashboard sidecar."""

import argparse
import json
import re
from pathlib import Path


def render(uid: str, configmap: str | None = None):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", uid):
        raise ValueError("Use a Prometheus data source UID of 1-40 letters, digits, _ or -")
    dashboard = json.loads(Path(__file__).with_name("grafana.json").read_text(encoding="utf-8"))
    dashboard.pop("__inputs")
    panels = dashboard["panels"]
    sources = [
        *dashboard["templating"]["list"],
        *panels,
        *(target for panel in panels for target in panel["targets"]),
    ]
    for item in sources:
        ds = item["datasource"]
        if ds != {"type": "prometheus", "uid": "${DS_PROMETHEUS}"}:
            raise ValueError("Unexpected data source in Grafana template")
        ds["uid"] = uid
    if configmap is None:
        return dashboard
    if len(configmap) > 63 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", configmap):
        raise ValueError("Use a Kubernetes DNS label as the ConfigMap name")
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": configmap, "labels": {"grafana_dashboard": "1"}},
        "data": {"infershuttle.json": json.dumps(dashboard, ensure_ascii=False)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prometheus-uid", required=True)
    parser.add_argument(
        "--configmap", help="render a ConfigMap with this name instead of plain JSON"
    )
    args = parser.parse_args()
    try:
        doc = render(args.prometheus_uid, args.configmap)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(doc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
