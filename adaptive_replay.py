"""Page 9 records and page 10 accounting. Times share one monotonic timeline."""

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path


@dataclass
class FrameRecord:
    frame_id: object
    pts_ms: float
    capture_ms: float
    source_gap: bool = False
    scene: str = ""
    snapshot: bool = False


@dataclass
class ActionRecord:
    action_id: object
    done_ms: float
    expected_state: str = ""
    due_ms: float | None = None

    def __post_init__(self):
        if self.due_ms is None:
            self.due_ms = self.done_ms + 80


@dataclass
class EventAnnotation:
    event_id: object
    event_class: str
    roi: str
    first_visible_ms: float
    last_visible_ms: float
    submit_deadline_ms: float
    decision_deadline_ms: float | None = None
    severity: str = "critical"


@dataclass
class SampleRecord:
    frame_id: object
    reason_bits: list = field(default_factory=list)
    action_ids: list = field(default_factory=list)
    score_by_roi: dict = field(default_factory=dict)
    motion: dict = field(default_factory=dict)
    gate_ms: float | None = None
    enqueue_ms: float | None = None
    submit_ms: float | None = None
    reply_ms: float | None = None
    drop_reason: str | None = None
    cooldown_ms: float | None = None
    model_busy: bool | None = None
    historical: bool = False


@dataclass
class ReviewRecord:
    frame_id: object
    visible_event_ids: list = field(default_factory=list)
    useful: bool | None = None
    waste_reason: str = ""
    reviewer: str = ""


def gate_stats(times):
    ordered = sorted(t for t in times if t is not None)

    def percentile(p):
        return ordered[math.ceil(p * len(ordered)) - 1] if ordered else None

    return dict(
        count=len(ordered),
        p50=percentile(0.5),
        p95=percentile(0.95),
        p99=percentile(0.99),
        max=percentile(1),
        over_5ms=sum(t >= 5 for t in ordered) if ordered else None,
    )


def load_bundle(path):
    data = Path(path).read_text(encoding="utf-8-sig")
    try:
        parsed = json.loads(data)
        if isinstance(parsed, dict) and "type" not in parsed:
            return parsed
        records = parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        records = [json.loads(line) for line in data.splitlines() if line.strip()]
    bundle = defaultdict(list)
    for entry in records:
        name = entry.pop("type")
        if name in ("frame", "action", "sample", "event"):
            name += "s"
        bundle[name].append(entry.get("data", entry))
    return bundle


def _ratio(a, b):
    return a / b if b else None


def _dict(record):
    return asdict(record) if is_dataclass(record) else record


MANDATORY = {"FIRST", "REBUILD", "ACTION_FEEDBACK", "HEARTBEAT", "GRID", "SNAPSHOT"}


def _bits(sample):
    bits = sample.get("reason_bits", [])
    return set(bits.split("|") if isinstance(bits, str) else bits)


def evaluate(bundle):
    def rows(key):
        return [_dict(x) for x in bundle.get(key, [])]

    frames = {f["frame_id"]: f for f in rows("frames")}
    review = {r["frame_id"]: r for r in rows("review") + rows("reviews")}
    events = rows("events")
    samples = rows("samples")
    last = {}
    received = {}
    gates = {}
    reasons = defaultdict(set)
    receipts = 0
    for s in samples:
        i = s["frame_id"]
        last[i] = s
        if s.get("gate_ms") is not None:
            gates.setdefault(i, s["gate_ms"])
        reasons[i].update(_bits(s))
        if s.get("submit_ms") is not None and not s.get("drop_reason"):
            receipts += 1
            if i not in received or s["submit_ms"] < received[i]["submit_ms"]:
                received[i] = s
    n = sum(not f.get("snapshot") for f in frames.values())
    m = len(received)
    visual = [i for i in received if reasons[i] and not reasons[i] & MANDATORY]

    def waste(ids):
        flags = [review.get(i, {}).get("useful") for i in ids]
        return flags.count(False) if None not in flags else None

    v = len(visual)
    f = waste(visual)
    all_waste = waste(received)
    misses = []
    late = []
    classes = defaultdict(Counter)
    for event in events:
        key = event["event_id"]
        kind = event.get("class", event.get("event_class", ""))
        classes[kind]["K"] += 1
        classes[kind].setdefault("H", 0)
        visible = [
            i
            for i, frame in frames.items()
            if event["first_visible_ms"] <= frame["capture_ms"] <= event["last_visible_ms"]
        ]
        sent = [i for i in visible if i in received]
        clear = [i for i in sent if key in review.get(i, {}).get("visible_event_ids", [])]
        hits = [i for i in clear if received[i]["submit_ms"] <= event["submit_deadline_ms"]]
        if hits:
            classes[kind]["H"] += 1
            deadline = event.get("decision_deadline_ms")
            replies = [
                received[i]["reply_ms"] for i in hits if received[i].get("reply_ms") is not None
            ]
            if deadline is not None and replies and min(replies) > deadline:
                late.append(key)
            continue
        why = (
            "not_captured"
            if not visible
            else "not_submitted"
            if not sent
            else "late"
            if clear
            else "unreviewed"
            if any(i not in review for i in sent)
            else "not_visible"
        )
        evidence = []
        for i in visible:
            row = last.get(i, {})
            evidence.append(
                dict(
                    frame_id=i,
                    capture_ms=frames[i]["capture_ms"],
                    source_gap=frames[i].get("source_gap", False),
                    **{
                        k: row.get(k)
                        for k in (
                            "score_by_roi",
                            "cooldown_ms",
                            "model_busy",
                            "drop_reason",
                            "submit_ms",
                        )
                    },
                )
            )
        misses.append(
            dict(
                event_id=key,
                event_class=kind,
                reason=why,
                frames=evidence,
                first_visible_ms=event["first_visible_ms"],
                last_visible_ms=event["last_visible_ms"],
                severity=event.get("severity"),
                deadline_ms=event["submit_deadline_ms"],
            )
        )
    missing = []
    for a in rows("actions"):
        due = a.get("due_ms") if a.get("due_ms") is not None else a["done_ms"] + 80
        if not any(
            a["action_id"] in s.get("action_ids", [])
            and i in frames
            and frames[i]["capture_ms"] >= due
            for i, s in received.items()
        ):
            missing.append(a["action_id"])
    k = len(events)
    h = k - len(misses)
    drops = Counter(s["drop_reason"] for s in samples if s.get("drop_reason"))
    last_fresh = None
    overdue = []
    timeline = sorted(
        ((s["submit_ms"], i) for i, s in received.items() if not s.get("historical")),
        key=lambda pair: pair[0],
    )
    for t, i in timeline:
        if last_fresh is not None and t > last_fresh + 2500:
            overdue.append(dict(due_ms=last_fresh + 2500, submit_ms=t, frame_id=i))
        last_fresh = t
    if last_fresh is not None and any(
        frame["capture_ms"] >= last_fresh + 2500 for frame in frames.values()
    ):
        overdue.append(dict(due_ms=last_fresh + 2500, submit_ms=None))
    return dict(
        N=n,
        M=m,
        reduction=1 - m / n if n else None,
        compression=_ratio(n, m),
        F=f,
        V=v,
        false_positive=_ratio(f, v) if f is not None else None,
        all_waste_fraction=_ratio(all_waste, m) if all_waste is not None else None,
        H=h,
        K=k,
        recall=_ratio(h, k),
        by_class=dict(classes),
        misses=misses,
        late_replies=late,
        gate_ms=gate_stats(gates.values()),
        duplicates=receipts - m,
        selected=sum(bool(b) for b in reasons.values()),
        enqueued=sum(s.get("enqueue_ms") is not None for s in samples),
        drops=dict(drops),
        rejected=drops["reject"] + drops["rejected"],
        overwritten=drops["overwrite"] + drops["overwritten"],
        historical=sum(bool(s.get("historical")) for s in received.values()),
        gate_coverage=_ratio(sum(i in gates for i in frames), len(frames)),
        snapshots=sum(bool(x.get("snapshot")) for x in frames.values()),
        missing_actions=missing,
        heartbeat_overdue=overdue,
        source_gaps=sum(bool(x.get("source_gap")) for x in frames.values()),
    )
