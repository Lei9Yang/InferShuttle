"""Conditional fleet writes with independent witnesses from every listed gateway."""

import asyncio
import re
import secrets
import time

from benchmarks.capacity import gateway_fingerprint

from .exercise import ExerciseError, MissingReceipt, _finish, healthy, owned_by, witness
from .fleet_report import identifier, manifest_for, tag
from .report import phase


def check(condition, message):
    if not condition:
        raise ExerciseError(message)


class Fleet:
    def __init__(self, controls, instances, revision, bundle):
        self.nodes = controls
        self.instances = instances
        self.bundle = bundle
        self.revision = revision
        self.model = controls[0].model
        self.pools = controls[0].pools
        self.local_revisions = {}
        self.contract = None
        self.domain = self.manifest = None
        check(
            None not in instances and len(set(instances)) == len(controls),
            "discovery must reach distinct gateway instances",
        )
        for node, stamp in zip(self.nodes, instances, strict=True):
            node.expected_instance = stamp

    def _registry(self, state):
        """Verify one authority without trusting the locally cached policy."""
        domain = state.get("domain_id")
        entries = state["pools"]
        check(identifier(domain), "fleet domain unavailable")
        check(set(entries) == set(self.pools), "unexpected shared pool list")
        check(
            all(p.get("compatible") is True for p in entries.values()),
            "incompatible shared pool versions",
        )
        manifest = manifest_for(entries, self.model)
        if self.domain is None:
            self.domain, self.manifest = domain, manifest
        check(
            domain == self.domain and manifest == self.manifest,
            "fleet domain or pool contract changed",
        )
        self.bundle.update(domain_id=domain, manifest=manifest)

    async def _observe(self, node):
        # A direct read refreshes the local cache. Verify that the process also
        # applied that version before counting it as an effective withdrawal.
        return await node._request("GET", "/admin/fleet"), await node.status()

    def _verify(self, i, shared, local, lost, owner, revision):
        self._registry(shared)
        check(shared["revision"] == revision, "fleet revision changed")
        check(
            local.get("shared_pools") is True
            and local.get("draining") is False
            and not local.get("reload_error")
            and set(local["pools"]) == set(self.pools),
            "gateway not operating on the requested fleet",
        )
        check(
            gateway_fingerprint(local.get("instance_id")) == self.instances[i],
            "gateway instance changed",
        )
        check(
            self.local_revisions.setdefault(i, local["revision"]) == local["revision"],
            "gateway configuration changed",
        )
        view = local["fleet"]
        check(
            not view["error"]
            and view["revision"] == revision
            and view["domain_id"] == self.domain,
            "fleet update not applied",
        )
        admission = local["admission"]
        check(admission["closed"] is False, "admission closed")
        active = admission["active"] + admission["queued"]
        slots = {}
        settings = {}
        for key, spec in self.manifest.items():
            entry, pool = shared["pools"][key], local["pools"][key]
            withdrawn = lost == key
            check(
                entry["draining"] is withdrawn
                and owned_by(entry["drain_owner"], owner if withdrawn else None)
                and pool["draining"] is False
                and pool.get("drain_owner") is None,
                "unexpected local or shared maintenance",
            )
            check(
                pool["model"] == self.model
                and pool["version"] == spec["version"]
                and pool["configured_slots"] == spec["slots"]
                and pool["configured_token_capacity"] == spec["token_capacity"],
                "local pool configuration disagrees with registry",
            )
            settings[key] = (pool["adapter"], pool["capabilities"])
            expected_slots = 0 if withdrawn else spec["slots"]
            check(
                healthy(pool)
                and pool["ready"] is (not withdrawn)
                and pool["slots"] == expected_slots
                and pool["blocked"] == ("pool_draining" if withdrawn else None),
                "effective gateway pool state does not match withdrawal",
            )
            if not withdrawn:
                slots[key] = pool["slots"]
            active += entry["in_flight"] + entry["tokens"] + pool["in_flight"]
        settings = (local["effective_strategy"][self.model], settings)
        if self.contract is None:
            self.contract = settings
        check(
            self.contract == settings and local["ready"] is True,
            "gateway not ready or serving policies differ",
        )
        return dict(
            gateway_fingerprint=self.instances[i],
            local_revision=tag(local["revision"]),
            domain_id=shared["domain_id"],
            fleet_revision=tag(shared["revision"]),
            effective_revision=tag(view["revision"]),
            manifest_id=tag(self.manifest),
            serving_slots=slots,
            drained=lost,
            owner_id=tag(owner) if lost else None,
            active=active,
        )

    async def observe(self, lost=None, owner=None, wait=False, *, readback=None):
        # Only an acknowledged POST may advance self.revision. The readback
        # override can account for an ambiguous response but authorizes no writes.
        revision = self.revision if readback is None else readback
        deadline = time.monotonic() + self.nodes[0].wait_s
        while True:
            snapshots = await asyncio.gather(*(self._observe(node) for node in self.nodes))
            records = {
                f"g{i}": self._verify(i, *pair, lost, owner, revision)
                for i, pair in enumerate(snapshots)
            }
            if not any(r["active"] for r in records.values()):
                return records
            check(wait and time.monotonic() < deadline, "fleet has active or queued work")
            await asyncio.sleep(0.05)

    async def _write(self, node, pool, action, revision, owner):
        result = await node._request(
            "POST",
            f"/admin/fleet/pools/{pool}/{action}",
            headers={"If-Match": f'"{revision}"', "X-Drain-Owner": owner},
        )
        self._registry(result)
        entry = result["pools"][pool]
        withdrawn = action == "drain"
        check(
            result["revision"] != revision
            and re.fullmatch("[a-f0-9]{32}", result["revision"])
            and entry["draining"] is withdrawn
            and owned_by(entry["drain_owner"], owner if withdrawn else None),
            "missing fleet change receipt",
        )
        return result["revision"]

    async def _drain(self, pool, owner, writer, stage):
        # Commit the receipt inside the shield, even when SIGTERM interrupts the caller.
        self.revision = await self._write(writer, pool, "drain", self.revision, owner)
        stage["drain_acknowledged"] = True

    async def _restore(self, pool, owner, writer, stage):
        """Require every original path and the exact drain receipt before opening a pool."""
        start = time.monotonic()
        readback = None
        try:
            if stage["drain_acknowledged"]:
                stage["recovery"] = "precheck_failed"
                await self.observe(pool, owner, wait=True)
                stage["recovery"] = "resume_unconfirmed"
                try:
                    self.revision = await self._write(
                        writer, pool, "resume", self.revision, owner
                    )
                    stage["recovery"] = "postcheck_failed"
                except MissingReceipt:
                    # Never send a second POST or adopt a revision observed by GET.
                    current = await writer._request("GET", "/admin/fleet")
                    readback = current["revision"]
                    check(readback != self.revision, "resume was not confirmed")
            else:
                # An unchanged, fully serving fleet means there is nothing to undo.
                # A changed revision cannot be attributed to this caller without a receipt.
                stage["recovery"] = "drain_unconfirmed"
            stage["restore"] = await self.observe(wait=True, readback=readback)
        except (ExerciseError, KeyError, TypeError, ValueError, AttributeError):
            raise ExerciseError(
                f"Restore of {pool} unconfirmed. Inspect /admin/fleet and /admin/status "
                "on each original gateway before manual recovery."
            ) from None
        stage.update(
            shared_drain_cleared=True, restored=True, restore_ms=(time.monotonic() - start) * 1000
        )
        if readback is not None:
            stage["recovery"] = "observed_without_receipt"
            raise ExerciseError(
                "Fleet is serving but the resume receipt was lost. "
                "Verify all gateways before a new run."
            )
        stage["recovery"] = "confirmed" if stage["drain_acknowledged"] else "unchanged"

    async def run(self, measure):
        for index, lost in enumerate((None, *self.pools)):
            before = await self.observe()
            name = phase(lost)
            stage = dict(phase=name, complete=False)
            self.bundle["stages"].append(stage)
            owner = secrets.token_hex(16) if lost else None
            writer = self.nodes[(index - 1) % len(self.nodes)]
            try:
                if lost:
                    stage.update(
                        restored=False, shared_drain_cleared=False, drain_acknowledged=False
                    )
                    start = time.monotonic()
                    await _finish(self._drain(lost, owner, writer, stage))
                    before = await witness(stage, self.observe(lost, owner, wait=True))
                    stage["drain_ms"] = (time.monotonic() - start) * 1000
                stage.update(before=before, serving_slots=before["g0"]["serving_slots"].copy())
                rows = await measure(name)
                self.bundle["rows"].extend(rows)
                stage["after"] = await witness(stage, self.observe(lost, owner, wait=True))
                # Do not initiate another write if the workload was redirected
                # or could not verify every listed peer.
                observed = set()
                for row in rows:
                    slot = row["gateway_index"]
                    if (stamp := row.get("gateway_fingerprint")) is not None:
                        check(stamp == self.instances[slot], "gateway response identity changed")
                        observed.add(slot)
                if len(observed) != len(self.nodes):
                    return
                check(
                    not any(r.get("status") in (400, 401, 403, 404, 422) for r in rows),
                    "data-plane credentials, model alias or request rejected",
                )
            finally:
                if lost and stage.get("recovery") != "precheck_failed":
                    await _finish(self._restore(lost, owner, writer, stage))
            stage["complete"] = True
