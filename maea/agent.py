"""Agent reasoning layer: turns engagement patterns into context-aware, *assistive* teaching suggestions.

Fully rule-based and transparent: every suggestion carries the evidence that triggered it.
The agent never enforces decisions - the instructor stays in charge.
"""
from dataclasses import dataclass, field, asdict
from typing import List

import numpy as np
import pandas as pd

from .config import Config


def fmt_t(sec):
    sec = int(round(sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


@dataclass
class Suggestion:
    start_s: float
    end_s: float
    category: str
    severity: str            # info | notice | important
    observation: str
    suggestion: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["time"] = f"{fmt_t(self.start_s)}-{fmt_t(self.end_s)}"
        return d


def _runs(mask):
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        if not m and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def generate_suggestions(timeline: pd.DataFrame, students: pd.DataFrame, att: pd.DataFrame,
                         cfg: Config, session_end: float) -> List[Suggestion]:
    out: List[Suggestion] = []
    tl = timeline.reset_index(drop=True)
    if tl.empty or tl["class_engagement"].isna().all():
        return out
    E = tl["class_engagement"].values
    mean_e = float(np.nanmean(E))
    has_audio = "speech_ratio" in tl.columns

    # 1. sudden attention drops
    last_drop = -2
    for i in range(2, len(tl)):
        base = np.nanmean(E[max(0, i - 3):i])
        if np.isfinite(E[i]) and base - E[i] >= cfg.drop_delta and E[i] < mean_e and i - last_drop > 1:
            last_drop = i
            w = tl.iloc[i]
            away = w["pct_looking_away"]
            extra = f" {away:.0%} of students were looking away." if pd.notna(away) else ""
            out.append(Suggestion(
                w.window_start, w.window_end, "attention_drop", "important",
                f"Engagement fell from {base:.2f} to {E[i]:.2f} around {fmt_t(w.window_start)}.{extra}",
                "Consider a quick recap question, a 2-minute think-pair-share, or a change of activity to re-anchor attention.",
                dict(previous=round(float(base), 3), current=round(float(E[i]), 3))))

    # 2. sustained low engagement
    rel_low = mean_e - cfg.relative_low_delta        # "low for this session" as well as absolutely low
    low = [(v < cfg.low_level or v < rel_low) if np.isfinite(v) else False for v in E]
    for a, b in _runs(low):
        if b - a + 1 >= cfg.sustained_low_windows:
            out.append(Suggestion(
                tl.window_start[a], tl.window_end[b], "sustained_low", "important",
                f"Engagement stayed low (below the session average or the low threshold) for {b - a + 1} consecutive windows ({fmt_t(tl.window_start[a])}-{fmt_t(tl.window_end[b])}).",
                "A short break, a switch of modality (demo, worked example, poll) or shorter segments may help.",
                dict(mean=round(float(np.nanmean(E[a:b + 1])), 3))))

    if has_audio:
        # 3. long monologue with weak engagement
        mono = ((tl.speech_ratio >= cfg.monologue_speech) & (tl.interaction_index <= cfg.monologue_interaction)
                & (tl.class_engagement < mean_e)).values
        for a, b in _runs(mono):
            if b - a + 1 >= 2:
                out.append(Suggestion(
                    tl.window_start[a], tl.window_end[b], "long_monologue", "notice",
                    f"Near-continuous speech with almost no turn-taking from {fmt_t(tl.window_start[a])} to {fmt_t(tl.window_end[b])}, while engagement was below the session average.",
                    "Break the explanation with a question to the class or a quick poll; invite student responses.",
                    dict(speech_ratio=round(float(tl.speech_ratio[a:b + 1].mean()), 2),
                         turns_per_min=round(float(tl.turns_per_min[a:b + 1].mean()), 1))))
        # 4. quiet and disengaged
        quiet = ((tl.speech_ratio <= cfg.silence_speech) & (tl.class_engagement < mean_e)).values
        for a, b in _runs(quiet):
            out.append(Suggestion(
                tl.window_start[a], tl.window_end[b], "quiet_disengaged", "notice",
                f"The room was mostly silent and engagement below average between {fmt_t(tl.window_start[a])} and {fmt_t(tl.window_end[b])}.",
                "If this was individual work, circulate and check in; if not, restart with a prompt or discussion question.",
                dict(speech_ratio=round(float(tl.speech_ratio[a:b + 1].mean()), 2))))

    # 5. restlessness
    rs = tl["restlessness"].fillna(0).values
    for i in np.where(rs >= 0.25)[0]:
        out.append(Suggestion(
            tl.window_start[i], tl.window_end[i], "restlessness", "info",
            f"Elevated movement/fidgeting at {fmt_t(tl.window_start[i])} (restless share {rs[i]:.0%}).",
            "A brief stretch or change of pace can release restlessness.", dict(restless_share=round(float(rs[i]), 2))))

    # 6. pacing: first half vs second half
    if len(tl) >= 6:
        h = len(tl) // 2
        f, s = np.nanmean(E[:h]), np.nanmean(E[h:])
        if f - s >= 0.10:
            out.append(Suggestion(
                tl.window_start[h], tl.window_end[len(tl) - 1], "pacing", "notice",
                f"Average engagement dropped from {f:.2f} in the first half to {s:.2f} in the second half.",
                "Place the hardest or most interactive content earlier, or split the session into shorter segments with active breaks.",
                dict(first_half=round(float(f), 3), second_half=round(float(s), 3))))

    # 7. positive peak
    if np.isfinite(E).any():
        i = int(np.nanargmax(E))
        if E[i] >= cfg.high_level:
            extra = ""
            if has_audio and tl.interaction_index[i] > 0.5:
                extra = " It coincided with high interaction (frequent turn-taking)."
            out.append(Suggestion(
                tl.window_start[i], tl.window_end[i], "engagement_peak", "info",
                f"Engagement peaked at {E[i]:.2f} around {fmt_t(tl.window_start[i])}.{extra}",
                "Whatever you did here worked - consider reusing this format in weaker segments.",
                dict(peak=round(float(E[i]), 3))))

    # 8. attendance patterns
    if len(att):
        pres = att[att.status != "Absent"]
        late = pres[pres.status == "Late"]
        if len(late) >= cfg.late_cluster:
            out.append(Suggestion(0, session_end, "late_arrivals", "notice",
                f"{len(late)} students arrived late.",
                "Consider a brief recap at the start or a low-stakes warm-up that latecomers can still join.", dict(count=len(late))))
        early = pres[(pres.last_seen_s < session_end - 0.15 * session_end) & (pres.status != "Late")]
        for _, r in early.iterrows():
            out.append(Suggestion(r.last_seen_s, session_end, "early_departure", "info",
                f"{r['name']} was last seen at {fmt_t(r.last_seen_s)} (left before the end).",
                "Check whether this was planned; a quick follow-up with the learner may be useful.", dict(track_id=int(r.track_id))))

    # 9. individuals who may benefit from a check-in (anonymous IDs unless a roster was provided)
    if len(students):
        weak = students[(students.avg_engagement < cfg.checkin_score) & (students.windows_scored >= 3)]
        if len(weak):
            names = ", ".join(weak["name"].tolist())
            out.append(Suggestion(0, session_end, "check_in", "notice",
                f"Learners with consistently low engagement: {names}.",
                "A gentle, private check-in may help. These signals are indicators, not judgements - there may be many valid reasons (seating, camera angle, note-taking).",
                dict(students=weak["name"].tolist())))

    out.sort(key=lambda s: (s.start_s, {"important": 0, "notice": 1, "info": 2}[s.severity]))
    return out
