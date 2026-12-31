"""Preserve a healthy fixed replica count while Helm 4 hands a Deployment to the HPA."""

import argparse
import json
import re
import subprocess

MANAGER = "infershuttle-hpa-handoff"


def field_owned(obj, name):
    return any(
        entry.get("manager") == name
        and "f:replicas" in entry.get("fieldsV1", {}).get("f:spec", {})
        for entry in obj["metadata"].get("managedFields", [])
    )


def replica_patch(deployment, namespace, release, minimum):
    meta = deployment["metadata"]
    labels = meta.get("labels", {})
    if (
        meta.get("namespace") != namespace
        or meta.get("name") != release
        or labels.get("app.kubernetes.io/name") != "infershuttle"
        or labels.get("app.kubernetes.io/instance") != release
        or labels.get("app.kubernetes.io/managed-by") != "Helm"
        or meta.get("deletionTimestamp")
    ):
        raise ValueError("Expected an existing InferShuttle Helm Deployment")
    count = deployment["spec"]["replicas"]
    status = deployment["status"]
    if (
        minimum < 1
        or count < minimum
        or status.get("observedGeneration") != meta["generation"]
        or any(
            status.get(k) != count
            for k in ("updatedReplicas", "availableReplicas", "readyReplicas", "replicas")
        )
    ):
        raise ValueError("Finish the fixed-size rollout at or above the intended HPA minimum")
    # Never write a count read before a concurrent rollout, scale or recreation.
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {k: meta[k] for k in ("name", "namespace", "resourceVersion", "uid")},
        "spec": {"replicas": count},
    }


def prepare(context, namespace, release, minimum, *, apply=False):
    if not all(re.fullmatch("[a-z][a-z0-9-]*", arg) for arg in (namespace, release)):
        raise ValueError("Use a namespace and release in DNS label form")
    cluster = ["kubectl", "--context", context, "-n", namespace]

    def kubectl(*args, data=None):
        return json.loads(
            subprocess.check_output(
                [*cluster, *args, "-o", "json"],
                input=json.dumps(data) if data else None,
                text=True,
                timeout=30,
            )
        )

    obj = kubectl("get", "deployment", release, "--show-managed-fields")
    patch = replica_patch(obj, namespace, release, minimum)
    for item in kubectl("get", "hpa")["items"]:
        target = item["spec"]["scaleTargetRef"]
        if target["name"] == release and target["kind"] == "Deployment":
            raise ValueError("Deployment already targeted by an HPA")
    result = kubectl(
        "apply",
        "--server-side",
        "--show-managed-fields",
        f"--field-manager={MANAGER}",
        *([] if apply else ["--dry-run=server"]),
        "-f",
        "-",
        data=patch,
    )
    if (
        result["metadata"]["uid"] != obj["metadata"]["uid"]
        or result["spec"]["replicas"] != patch["spec"]["replicas"]
        or not field_owned(result, MANAGER)
    ):
        raise ValueError("Replica ownership not confirmed. Do not enable autoscaling")
    return result["spec"]["replicas"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--min-replicas", type=int, required=True)
    parser.add_argument("--apply", action="store_true", help="default is a server-side dry run")
    args = parser.parse_args()
    try:
        count = prepare(
            args.context, args.namespace, args.release, args.min_replicas, apply=args.apply
        )
    except (ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(f"{'Prepared' if args.apply else 'Dry run'}: {count} replicas, manager {MANAGER}")


if __name__ == "__main__":
    main()
