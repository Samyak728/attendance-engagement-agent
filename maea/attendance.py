"""Attendance from *sustained* presence, not single-frame detection."""
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .types import FrameObs


def sample_step(observations: List[FrameObs]) -> float:
    ts = np.array([o.t for o in observations])
    return float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0


def presence_runs(times: List[float], step: float, gap_tol: float):
    """Group sorted timestamps into continuous runs, bridging gaps <= gap_tol."""
    runs = []
    if not times:
        return runs
    s = p = times[0]
    for t in times[1:]:
        if t - p > gap_tol:
            runs.append((s, p + step))
            s = t
        p = t
    runs.append((s, p + step))
    return runs


def compute_attendance(observations: List[FrameObs], cfg: Config, session_start: float,
                       session_end: float, roster: Optional[dict] = None):
    """Returns (attendance DataFrame, info dict). Runs shorter than min_presence_s are discarded."""
    step = sample_step(observations)
    seen: Dict[int, List[float]] = defaultdict(list)
    for o in observations:
        for d in o.detections:
            if d.track_id is not None:
                seen[d.track_id].append(o.t)
    names = {}
    expected = []
    if roster:
        names = {int(k): v for k, v in roster.get("tracks", {}).items()}
        expected = roster.get("expected", [])
    duration = max(session_end - session_start, 1e-6)
    rows, rejected = [], 0
    for tid, times in sorted(seen.items()):
        runs = [r for r in presence_runs(sorted(times), step, cfg.gap_tolerance_s)
                if r[1] - r[0] >= cfg.min_presence_s]
        if not runs:
            rejected += 1
            continue
        present = sum(b - a for a, b in runs)
        first, last = runs[0][0], runs[-1][1]
        ratio = min(1.0, present / duration)
        if first - session_start > cfg.late_after_s:
            status = "Late"
        elif ratio < cfg.partial_ratio:
            status = "Partial"
        else:
            status = "Present"
        if status == "Late" and ratio < cfg.partial_ratio * 0.5:
            status = "Partial"
        rows.append(dict(
            track_id=tid, name=names.get(tid, f"Student {tid}"), status=status,
            first_seen_s=round(first, 1), last_seen_s=round(last, 1),
            present_s=round(present, 1), presence_ratio=round(ratio, 3),
            segments=len(runs), runs=runs,
        ))
    if not names:   # friendly sequential labels, in order of first appearance
        for i, r in enumerate(sorted(rows, key=lambda r: r["first_seen_s"]), 1):
            r["name"] = f"Student {i}"
    df = pd.DataFrame(rows)
    absent = []
    if expected:
        got = set(df["name"]) if len(df) else set()
        absent = [n for n in expected if n not in got]
        for n in absent:
            df = pd.concat([df, pd.DataFrame([dict(
                track_id=None, name=n, status="Absent", first_seen_s=None, last_seen_s=None,
                present_s=0.0, presence_ratio=0.0, segments=0, runs=[])])], ignore_index=True)
    info = dict(confirmed=len(rows), rejected_false_positives=rejected, absent=absent, step=step)
    return df, info


def headcount_series(att: pd.DataFrame, t0: float, t1: float, step: float = 10.0):
    ts = np.arange(t0, t1, step)
    counts = []
    for t in ts:
        c = 0
        for runs in att["runs"] if len(att) else []:
            if any(a <= t < b for a, b in runs):
                c += 1
        counts.append(c)
    return ts, np.array(counts)
