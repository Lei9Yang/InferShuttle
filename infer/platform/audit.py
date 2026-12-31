"""Bounded, payload-free events for the gateway's administrative write routes."""

from __future__ import annotations

import re
import secrets
from collections import Counter, deque
from collections.abc import Iterable
from datetime import UTC, datetime
from time import monotonic

_ACTIONS = {"local": ("drain", "resume", "reload"), "fleet": ("drain", "resume", "replace")}
_RESULTS = ("success", "rejected", "denied", "cancelled", "failed")
_POOL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_INSTANCE = re.compile(r"[0-9a-f]{32}")


def _result(status: int) -> str:
    if 200 <= status < 300:
        return "success"
    if status in (401, 403):
        return "denied"
    if status == 499:
        return "cancelled"
    if 400 <= status < 500:
        return "rejected"
    return "failed"


def _target(scope, operation, pool_id, pool_ids):
    if scope == "local" and (operation == "reload" or pool_id is None):
        return "gateway", None
    if (
        isinstance(pool_id, str)
        and _POOL.fullmatch(pool_id)
        and not pool_id.lower().startswith(("sk-", "bearer."))
        and not isinstance(pool_ids, str)
        and pool_id in pool_ids
    ):
        return "pool", pool_id
    return "unknown", None


class AuditTrail:
    """One local event per completed write, independent of inference trace sampling."""

    def __init__(self, counter):
        self._events = deque(maxlen=256)
        self._errors = deque(maxlen=64)
        self._totals = Counter()
        self._suppressed = 0
        self._writes = counter(
            "admin_writes",
            "Administrative writes including unauthenticated and suppressed attempts.",
            "scope",
            "operation",
            "result",
        )
        self._limited = counter("audit_suppressed", "Non-success details rate-limited.")
        for scope, operations in _ACTIONS.items():
            for operation in operations:
                for result in _RESULTS:
                    self._writes.labels(scope, operation, result)

    def record(
        self,
        *,
        scope: str,
        operation: str,
        status: int,
        instance_id: str,
        pool_id: str | None = None,
        pool_ids: Iterable[str] = (),
        operator=None,
    ) -> dict | None:
        if operation not in _ACTIONS.get(scope, ()):
            return None
        status = int(status) if isinstance(status, int) and 200 <= status < 600 else 500
        result = _result(status)
        self._writes.labels(scope, operation, result).inc()
        self._totals[result] += 1
        # No target lookup, identifier generation or history mutation before authorization.
        if result == "denied":
            return None
        if result != "success":
            now = monotonic()
            while self._errors and self._errors[0] <= now - 60:
                self._errors.popleft()
            if len(self._errors) == self._errors.maxlen:
                self._suppressed += 1
                self._limited.inc()
                return None
            self._errors.append(now)

        target, pool = _target(scope, operation, pool_id, pool_ids)
        event = {
            "audit_id": secrets.token_hex(16),
            "recorded_at": datetime.now(UTC).isoformat(),
            "instance_id": instance_id
            if isinstance(instance_id, str) and _INSTANCE.fullmatch(instance_id)
            else None,
            "scope": scope,
            "operation": operation,
            "target": target,
            "pool_id": pool,
            "status": status,
            "result": result,
        }
        if operator is not None:
            event.update(operator_id=operator.id, operator_role=operator.role)
        self._events.append(event)
        return event

    def recent(self, limit: int) -> list[dict]:
        """Only scalar fields are kept, so a shallow copy isolates each response."""
        if type(limit) is not int or limit <= 0:
            return []
        return [self._events[-1 - i].copy() for i in range(min(limit, len(self._events)))]

    def summary(self):
        return {
            "retained": len(self._events),
            "suppressed": self._suppressed,
            "results": {result: self._totals[result] for result in _RESULTS},
        }
