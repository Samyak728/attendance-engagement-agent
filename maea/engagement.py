"""Multimodal engagement: head pose + movement + inactivity (per student) fused with audio (per class)."""
from collections import defaultdict
from typing import List, Optional

import numpy as np
import pandas as pd

from .audio import AudioActivity
from .config import Config
from .types import FrameObs


def _lin(v, dead, zero):
    """1 inside the dead zone, falling linearly to 0 at `zero`."""
    v = abs(v)
    if v <= dead:
        return 1.0
    return float(np.clip(1 - (v - dead) / (zero - dead), 0.0, 1.0))


def per_frame_table(observations: List[FrameObs], cfg: Config) -> pd.DataFrame:
    """One row per (track, frame) with attention, motion and 'still' flag."""
    rows = []
    prev = {}
    for o in observations:
        for d in o.detections:
            if d.track_id is None:
                continue
            cx, cy = d.center
            w = d.bbox[2]
            motion = np.nan
            dpose = np.nan
            if d.track_id in prev:
                pt, px, py, pyaw, ppitch = prev[d.track_id]
                dt = o.t - pt
                if 0 < dt <= 5:
                    motion = (((cx - px) ** 2 + (cy - py) ** 2) ** 0.5) / max(w, 1e-6) / dt
                    if d.yaw is not None and pyaw is not None:
                        dpose = abs(d.yaw - pyaw) + abs(d.pitch - ppitch)
            prev[d.track_id] = (o.t, cx, cy, d.yaw, d.pitch)
            rows.append(dict(t=o.t, track_id=d.track_id, yaw=d.yaw, pitch=d.pitch,
                             motion=motion, dpose=dpose))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["yaw"] = pd.to_numeric(df["yaw"])
    df["pitch"] = pd.to_numeric(df["pitch"])
    have_pose = df["yaw"].notna().any()
    if have_pose:
        by = df["yaw"].median()
        bp = df["pitch"].median()       # class-wide baseline = where "front of class" is for this camera
        df["attention"] = [
            _lin(y - by, cfg.yaw_dead_deg, cfg.yaw_zero_deg) * _lin(p - bp, cfg.pitch_dead_deg, cfg.pitch_zero_deg)
            if pd.notna(y) else np.nan for y, p in zip(df["yaw"], df["pitch"])]
    else:
        df["attention"] = np.nan
    pose_still = df["dpose"].isna() | (df["dpose"] < cfg.still_pose_thresh_deg)
    df["still"] = (df["motion"].fillna(0) < cfg.still_thresh) & pose_still
    df["restless"] = df["motion"].fillna(0) > cfg.restless_thresh
    df = df.sort_values(["track_id", "t"]).reset_index(drop=True)
    # running duration of continuous stillness per student (carries across windows)
    run = np.zeros(len(df))
    last_t, last_id, cur = None, None, 0.0
    for i, (tid, t, st) in enumerate(zip(df["track_id"], df["t"], df["still"])):
        if tid != last_id:
            cur, last_t = 0.0, None
        if st:
            cur += (t - last_t) if last_t is not None and (t - last_t) <= 10 else 0.0
        else:
            cur = 0.0
        run[i] = cur
        last_t, last_id = t, tid
    df["still_run_s"] = run
    return df


def student_windows(frames: pd.DataFrame, cfg: Config, t0: float, t1: float, step: float) -> pd.DataFrame:
    rows = []
    starts = np.arange(t0, t1, cfg.window_s)
    for ws in starts:
        we = min(ws + cfg.window_s, t1)
        win = frames[(frames.t >= ws) & (frames.t < we)]
        expected = max(1.0, (we - ws) / step)
        for tid, g in win.groupby("track_id"):
            cov = len(g) / expected
            if cov < cfg.min_window_coverage:
                continue
            g = g.sort_values("t")
            att = g["attention"].mean() if g["attention"].notna().any() else np.nan
            idle_s = float(g["still_run_s"].max())
            idle_pen = float(np.clip((idle_s - cfg.inactivity_onset_s) /
                                     (cfg.inactivity_full_s - cfg.inactivity_onset_s), 0, 1))
            restless_share = float(g["restless"].mean())
            mot = g["motion"].dropna()
            # activity: natural small movements are good, none at all or constant fidgeting is not
            activity = 1.0 - min(1.0, restless_share * 2) if len(mot) else 0.5
            comps, wts = [], []
            if not np.isnan(att):
                comps.append(att); wts.append(cfg.w_attention)
            comps += [activity, 1 - idle_pen]
            wts += [cfg.w_activity, cfg.w_inactivity]
            score = float(np.average(comps, weights=wts))
            rows.append(dict(window_start=ws, window_end=we, track_id=tid,
                             attention=None if np.isnan(att) else round(float(att), 3),
                             activity=round(activity, 3), inactivity_s=round(idle_s, 1),
                             restless_share=round(restless_share, 3),
                             score=round(score, 3), coverage=round(min(cov, 1.0), 2)))
    return pd.DataFrame(rows)


def level(score, cfg: Config):
    return "High" if score >= cfg.high_level else ("Low" if score < cfg.low_level else "Medium")


def class_timeline(sw: pd.DataFrame, audio: Optional[AudioActivity], cfg: Config,
                   t0: float, t1: float) -> pd.DataFrame:
    rows = []
    for ws in np.arange(t0, t1, cfg.window_s):
        we = min(ws + cfg.window_s, t1)
        g = sw[sw.window_start == ws] if len(sw) else sw
        n = len(g)
        visual = float(g["score"].mean()) if n else np.nan
        looking_away = float((g["attention"].dropna() < 0.5).mean()) if n and g["attention"].notna().any() else np.nan
        restless = float(g["restless_share"].mean()) if n else np.nan
        row = dict(window_start=ws, window_end=we, n_students=n, visual_engagement=visual,
                   pct_looking_away=looking_away, restlessness=restless)
        if audio is not None:
            st = audio.window_stats(ws, we)
            row.update(st)
            a_comp = 0.5 * min(1.0, st["speech_ratio"] / 0.6) + 0.5 * st["interaction_index"]
            row["audio_component"] = a_comp
            row["class_engagement"] = (1 - cfg.w_audio) * visual + cfg.w_audio * a_comp if n else np.nan
        else:
            row["class_engagement"] = visual
        rows.append(row)
    df = pd.DataFrame(rows)
    df["level"] = [level(v, cfg) if pd.notna(v) else "n/a" for v in df["class_engagement"]]
    return df


def student_summary(sw: pd.DataFrame, frames: pd.DataFrame, att: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for tid, g in sw.groupby("track_id"):
        f = frames[frames.track_id == tid]
        nm = att.loc[att.track_id == tid, "name"]
        rows.append(dict(
            track_id=tid, name=nm.iloc[0] if len(nm) else f"Student {tid}",
            avg_engagement=round(g["score"].mean(), 3),
            min_engagement=round(g["score"].min(), 3),
            avg_attention=None if g["attention"].isna().all() else round(g["attention"].mean(), 3),
            pct_time_looking_away=None if f["attention"].isna().all() else round(float((f["attention"] < 0.5).mean()), 3),
            longest_inactivity_s=float(g["inactivity_s"].max()),
            low_windows=int((g["score"] < cfg.low_level).sum()),
            windows_scored=len(g),
            level=level(g["score"].mean(), cfg),
        ))
    return pd.DataFrame(rows).sort_values("track_id") if rows else pd.DataFrame()
