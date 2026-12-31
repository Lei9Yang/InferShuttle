"""Check the timing of stream interruptions against subsequent dispatches.

Each request trace is aligned only with dispatches from the same client,
deployment and window. Arrival proximity by itself does not identify a cause.
"""

from bisect import bisect_right
from itertools import pairwise

from .stats import RAW, blocks, require


def target(rows, arm, rnd, raw=RAW):
    matches = [
        x
        for x in rows
        if x["profile"] == "document"
        and x["level"] == 0.45
        and x["arm"] == arm
        and x["round"] == rnd
    ]
    require(len(matches) == 1, ("window", arm, rnd))
    row = matches[0]
    for h, b in blocks(raw / "services/decode" / row["run"]):
        if (h["profile"], h["rate"]) == ("document", row["rate"]):
            return b
    raise ValueError("Missing document window")


def align(rows):
    """Compare gap starts with arrival-window coverage during the active stream."""
    span_us = 25_000
    for r in rows:
        if not r["ok"]:
            continue
        other = sorted(x["offset_us"] for x in rows if x["offset_us"] > r["offset_us"])
        ts = [r["offset_us"] + x for x in r["content_events_us"]]
        start, end = max(pairwise(ts), key=lambda t: t[1] - t[0])
        j = bisect_right(other, start)
        prior = other[j - 1] if j else None
        # Clip and union [arrival, arrival+span] windows to avoid double counts.
        last = ts[0]
        covered = 0
        for t in other:
            lo = max(t, last)
            hi = min(t + span_us, ts[-1])
            if hi > lo:
                covered += hi - lo
                last = hi
        require(0 <= covered <= ts[-1] - ts[0], "arrival coverage")
        yield dict(
            seq=r["seq"],
            position=r["position"],
            offset_us=r["offset_us"],
            first_event_us=ts[0],
            last_event_us=ts[-1],
            output_tokens=r["output_tokens"],
            longest_from_us=start,
            longest_to_us=end,
            max_gap_ms=(end - start) / 1000,
            stalls_over100=sum(b - a > 100000 for a, b in pairwise(ts)),
            prior_other_arrival_us=prior,
            after_arrival_ms=(start - prior) / 1000 if prior is not None else None,
            within25=prior is not None and start - prior <= span_us,
            coverage_us=covered,
            stream_us=ts[-1] - ts[0],
        )


def alignment(runs, raw=RAW):
    out = []
    for r in runs:
        if r["profile"] != "document" or r["level"] != 0.45:
            continue
        rows = target(runs, r["arm"], r["round"], raw)
        tags = {k: r[k] for k in ("run", "arm", "profile", "rate", "round")}
        lines = list(align(rows))
        require(len(lines) == r["ok"], "stream ledger")
        out.extend({**tags, **item} for item in lines)
    return out
