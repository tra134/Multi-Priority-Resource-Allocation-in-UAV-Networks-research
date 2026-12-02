"""A2 slot-record logging helpers (spec 19.7c (d), (e), (g); A-67). Kept out of m4.py, which is pinned by sha256."""

from uavmec.control.llm_client import BudgetRefusal
from uavmec.control.m4 import failure_cause, is_infrastructure

# A-67: cause -> fallback_reason label (the cause itself is kept on the slot and used by reports)
_REASON = {
    "ok": "none",
    "infra_429": "rate_limit_429",
    "budget_cap": "quota_exhausted",
    "infra_timeout": "timeout_or_error",
    "infra_other": "timeout_or_error",
    "discard": "timeout_or_error",
    "invalid_json": "timeout_or_error",
}


def fallback_reason(cause) -> str:  # A-67
    """Label for one slot: None (no call) and 'ok' give 'none'; an unknown cause raises ValueError."""
    if cause is None:
        return "none"
    if isinstance(cause, str) and cause in _REASON:
        return _REASON[cause]
    raise ValueError(f"unknown cause {cause!r}")


def infra_fraction(entries):  # A-67
    """Infrastructure entries / entries with cached == False and error != 'budget_cap'; None when that is 0."""
    den = [e for e in entries if not e.get("cached", False) and e.get("error") != "budget_cap"]
    if not den:
        return None
    return sum(is_infrastructure(failure_cause(e)) for e in den) / len(den)


def not_measured(entries) -> bool:  # A-67
    """True iff the infrastructure fraction exists and is strictly above 0.5."""
    f = infra_fraction(entries)
    return f is not None and f > 0.5


class CallIndex:  # A-67
    """Counter shared by all runs: the global index of the HTTP requests actually sent."""

    def __init__(self):
        self.count = 0

    def next(self) -> int:
        i = self.count
        self.count += 1
        return i


class IndexedClient:  # A-67
    """Transparent wrapper: delegates complete() and every other attribute; records run_id and the global index."""

    def __init__(self, client, call_index, run_id):
        self._client = client
        self._call_index = call_index
        self.run_id = run_id
        self.records = []

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_client", "_call_index", "run_id", "records"):
            raise AttributeError(name)
        return getattr(self._client, name)

    def complete(self, *args, **kwargs):
        log = getattr(self._client, "log", None)
        n0 = len(log) if log is not None else 0
        refused = False
        try:
            result = self._client.complete(*args, **kwargs)
            refused = isinstance(result, BudgetRefusal)
            return result
        finally:
            if log is not None and not refused and len(log) > n0:
                refused = log[-1].get("error") == "budget_cap"
            gi = None if refused else self._call_index.next()
            self.records.append({"run_id": self.run_id, "global_call_index": gi})


def annotate_slots(slot_records, indexed_client, run_id):  # A-67
    """New slot dicts with run_id, fallback_reason and global_call_index (k-th fired slot gets k-th wrapper record).

    Inputs are not mutated. ValueError if the number of fired slots differs from the number of wrapper records.
    """
    fired = sum(1 for s in slot_records if s["fired"])
    records = indexed_client.records
    if fired != len(records):
        raise ValueError(f"{fired} calling slots but {len(records)} wrapper records")
    out, k = [], 0
    for s in slot_records:
        d = dict(s)
        d["run_id"] = run_id
        d["fallback_reason"] = fallback_reason(s.get("cause")) if s["fired"] else "none"
        if s["fired"]:
            d["global_call_index"] = records[k]["global_call_index"]
            k += 1
        else:
            d["global_call_index"] = None
        out.append(d)
    return out
