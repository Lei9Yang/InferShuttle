"""Bounded CPU write admission. No change to request routing or GPU scheduling."""


def admit(keys, *, lookup, leased, available, quota, position):
    """Keep resident keys and only the earliest missing keys that fit.

    available = free slots + evictable slots (in-flight transfers excluded).
    Each existing offered block is protected by vLLM itself. Only count an
    evictable leased key outside this offer against the optional quota.
    Scan the offer and at most all live lease keys. Only sort missing keys
    on a partial admission. No scan of the rest of the CPU pool.
    """
    offered = set(keys)
    missing = []
    for k in dict.fromkeys(keys):
        row = lookup(k)
        if row is None:
            missing.append(k)
        elif row.ref_cnt == 0:
            available -= 1
    if available >= len(missing) + quota or not missing:
        return keys
    held = 0
    for key in leased:
        if held >= quota:
            break
        if key not in offered and (item := lookup(key)) is not None and item.ref_cnt == 0:
            held += 1
    limit = max(0, available - held)
    if len(missing) <= limit:
        return keys

    # The vLLM offer order can differ from logical prefix order.
    def order(key):
        pos = position(key)
        return pos if pos is not None else float("inf")

    missing.sort(key=order)
    skip = set(missing[limit:])
    return [key for key in keys if key not in skip]
