"""Named control-plane credentials and the restricted view of maintenance state."""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Operator

_READ = frozenset({"/metrics", "/admin/status", "/admin/fleet"})
_OWNER = re.compile(r"[A-Za-z0-9_-]{16,64}")
_REFERENCE = re.compile(r"ref:[0-9a-f]{32}")


def identify(operators: tuple[Operator, ...], key: str) -> Operator | None:
    # No user-supplied name or forwarding header is used for authorization or audit.
    for operator in operators:
        if hmac.compare_digest(key, operator.key):
            return operator
    return None


def permitted(operator: Operator, method: str, path: str, pool_id: str | None) -> bool:
    if operator.role == "admin":
        return True
    if operator.role not in {"viewer", "maintainer"}:
        return False
    if method in {"GET", "HEAD"}:
        return path in _READ
    if method != "POST" or operator.role != "maintainer" or pool_id not in operator.pools:
        return False
    return path in {
        f"/admin{scope}/pools/{pool_id}/{action}"
        for scope in ("", "/fleet")
        for action in ("drain", "resume")
    }


def owner_reference(value: str) -> str:
    """Compare management receipts across gateways without disclosing a usable owner."""
    if _REFERENCE.fullmatch(value):
        return value
    if not _OWNER.fullmatch(value):
        raise ValueError("invalid drain owner")
    label = hashlib.sha256(b"infershuttle:drain-owner:v1:" + value.encode("ascii"))
    # ':' cannot occur in a valid X-Drain-Owner.
    return "ref:" + label.hexdigest()[:32]


def visible_state(state: dict, operator: Operator | None) -> dict:
    if operator is None or operator.role == "admin":
        return state
    # Fleet snapshots can be shared with the coordinator. Never edit them in place.
    pools = {}
    for name, item in state["pools"].items():
        owner = item.get("drain_owner")
        pools[name] = {**item, "drain_owner": owner_reference(owner) if owner else None}
    return {**state, "pools": pools}
