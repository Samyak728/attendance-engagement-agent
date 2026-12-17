"""Lightweight offline multi-person tracker (IoU + seat-aware re-linking).

Students mostly stay in one seat, so a track that disappears (occlusion,
detector miss) is re-linked to a detection at the same place instead of being
counted as a new person. No face embeddings are ever computed or stored.
"""
from typing import Dict, List

from .config import Config
from .types import Detection, FrameObs


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class _Track:
    def __init__(self, tid, det, t):
        self.id = tid
        self.bbox = det.bbox
        self.last_seen = t


class Tracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracks: Dict[int, _Track] = {}
        self._next = 1

    def update(self, obs: FrameObs) -> FrameObs:
        """Assign track_id to every detection of the frame (in place) and return it."""
        cands = []
        for di, d in enumerate(obs.detections):
            for tid, tr in self.tracks.items():
                age = obs.t - tr.last_seen
                if age > self.cfg.reid_window_s:
                    continue
                ov = iou(d.bbox, tr.bbox)
                cx, cy = d.center
                tx, ty = tr.bbox[0] + tr.bbox[2] / 2, tr.bbox[1] + tr.bbox[3] / 2
                dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5 / max(tr.bbox[2], 1e-6)
                if ov >= self.cfg.iou_match:
                    cands.append((1.0 - ov, di, tid))
                elif dist <= self.cfg.reid_dist:
                    cands.append((1.0 + dist, di, tid))
        cands.sort()
        used_d, used_t = set(), set()
        for _, di, tid in cands:
            if di in used_d or tid in used_t:
                continue
            used_d.add(di)
            used_t.add(tid)
            det = obs.detections[di]
            det.track_id = tid
            self.tracks[tid].bbox = det.bbox
            self.tracks[tid].last_seen = obs.t
        for di, det in enumerate(obs.detections):
            if di in used_d:
                continue
            det.track_id = self._next
            self.tracks[self._next] = _Track(self._next, det, obs.t)
            self._next += 1
        return obs


def track_all(observations: List[FrameObs], cfg: Config) -> List[FrameObs]:
    tr = Tracker(cfg)
    for o in observations:
        tr.update(o)
    return observations
