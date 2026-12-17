"""End-to-end orchestration: observations (+ audio) -> attendance, engagement, suggestions, files."""
import json
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .agent import Suggestion, generate_suggestions
from .attendance import compute_attendance, headcount_series, sample_step
from .audio import AudioActivity
from .config import Config
from .engagement import class_timeline, per_frame_table, student_summary, student_windows
from .tracker import track_all
from .types import FrameObs


class NoStudentsError(RuntimeError):
    """Raised when no person was present long enough to count as attending."""


@dataclass
class SessionResult:
    cfg: Config
    t0: float
    t1: float
    attendance: pd.DataFrame
    attendance_info: dict
    frames: pd.DataFrame
    student_windows: pd.DataFrame
    timeline: pd.DataFrame
    students: pd.DataFrame
    suggestions: List[Suggestion]
    audio: Optional[AudioActivity]
    backend: str = "n/a"

    def summary(self):
        att = self.attendance
        counts = att["status"].value_counts().to_dict() if len(att) else {}
        E = self.timeline["class_engagement"]
        return dict(
            duration_s=round(self.t1 - self.t0, 1),
            backend=self.backend,
            students_confirmed=int(self.attendance_info["confirmed"]),
            false_positive_tracks_rejected=int(self.attendance_info["rejected_false_positives"]),
            attendance=counts,
            avg_class_engagement=None if E.isna().all() else round(float(E.mean()), 3),
            engagement_level_share=self.timeline["level"].value_counts(normalize=True).round(3).to_dict(),
            audio_used=self.audio is not None,
            n_suggestions=len(self.suggestions),
        )


def analyze(observations: List[FrameObs], audio: Optional[AudioActivity], cfg: Config,
            roster: Optional[dict] = None, already_tracked: bool = False, backend: str = "n/a") -> SessionResult:
    if not observations:
        raise ValueError("No observations to analyse")
    if not already_tracked:
        track_all(observations, cfg)
    step = sample_step(observations)
    t0 = 0.0
    t1 = float(observations[-1].t + step)
    att, info = compute_attendance(observations, cfg, t0, t1, roster)
    if att.empty:
        raise NoStudentsError(
            f"No person was detected for at least {cfg.min_presence_s:.0f}s "
            f"({info['rejected_false_positives']} short-lived detections ignored). "
            "Check the camera angle/lighting, or try another --backend (mediapipe with --model works best).")
    confirmed = set(att["track_id"].dropna().astype(int)) if len(att) else set()
    # drop tracks that never reached sustained presence (false positives) from engagement too
    for o in observations:
        o.detections = [d for d in o.detections if d.track_id in confirmed]
    frames = per_frame_table(observations, cfg)
    sw = student_windows(frames, cfg, t0, t1, step) if len(frames) else pd.DataFrame()
    tl = class_timeline(sw, audio, cfg, t0, t1)
    students = student_summary(sw, frames, att, cfg) if len(sw) else pd.DataFrame()
    sug = generate_suggestions(tl, students, att, cfg, t1)
    return SessionResult(cfg, t0, t1, att, info, frames, sw, tl, students, sug, audio, backend)


def save_outputs(res: SessionResult, out_dir: str, make_report=True):
    os.makedirs(out_dir, exist_ok=True)
    att = res.attendance.drop(columns=["runs"], errors="ignore")
    att.to_csv(os.path.join(out_dir, "attendance.csv"), index=False)
    res.timeline.round(3).to_csv(os.path.join(out_dir, "engagement_timeline.csv"), index=False)
    res.student_windows.to_csv(os.path.join(out_dir, "student_windows.csv"), index=False)
    res.students.to_csv(os.path.join(out_dir, "student_analytics.csv"), index=False)
    with open(os.path.join(out_dir, "suggestions.json"), "w") as f:
        json.dump([s.to_dict() for s in res.suggestions], f, indent=2)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(res.summary(), f, indent=2, default=str)
    if make_report:
        from .report import build_report
        build_report(res, os.path.join(out_dir, "report.html"))
    return out_dir
