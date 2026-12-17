"""Computer-vision front end: person/face detection + head pose, entirely offline.

Backends (auto-selected, best first):
  mediapipe : MediaPipe FaceLandmarker (.task model file) -> bbox + head pose (yaw/pitch)
  haar      : OpenCV Haar cascades (bundled with opencv-python) -> bbox + coarse pose (frontal/profile)
  hog       : OpenCV HOG people detector (needs no files) -> bbox only (attention is then neutral)
All coordinates are normalised to 0..1. Frames are processed in memory and never written to disk.
"""
import os
import time
from typing import Iterator, List, Optional, Tuple

import numpy as np

from .config import Config
from .types import Detection


def _cv2():
    import cv2
    return cv2


class HOGBackend:
    name = "hog"

    def __init__(self):
        cv2 = _cv2()
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame) -> List[Detection]:
        cv2 = _cv2()
        H, W = frame.shape[:2]
        scale = 640.0 / max(W, 1)
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        sh, sw = small.shape[:2]
        rects, _ = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        return [Detection((x / sw, y / sh, w / sw, h / sh)) for (x, y, w, h) in rects]


class HaarBackend:
    name = "haar"

    def __init__(self):
        cv2 = _cv2()
        base = cv2.data.haarcascades
        f = os.path.join(base, "haarcascade_frontalface_default.xml")
        p = os.path.join(base, "haarcascade_profileface.xml")
        if not os.path.exists(f):
            raise FileNotFoundError("Haar cascades not found in this OpenCV build")
        self.front = cv2.CascadeClassifier(f)
        self.profile = cv2.CascadeClassifier(p) if os.path.exists(p) else None

    def detect(self, frame) -> List[Detection]:
        cv2 = _cv2()
        H, W = frame.shape[:2]
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        mn = max(24, int(min(H, W) * 0.03))
        dets = []
        fronts = self.front.detectMultiScale(gray, 1.1, 5, minSize=(mn, mn))
        for (x, y, w, h) in fronts:
            dets.append(Detection((x / W, y / H, w / W, h / H), yaw=0.0, pitch=0.0))
        if self.profile is not None:
            for (x, y, w, h) in self.profile.detectMultiScale(gray, 1.1, 5, minSize=(mn, mn)):
                bb = (x / W, y / H, w / W, h / H)
                if not any(_overlap(bb, d.bbox) > 0.3 for d in dets):
                    dets.append(Detection(bb, yaw=60.0, pitch=0.0))   # profile => clearly turned away
        return dets


def _overlap(a, b):
    from .tracker import iou
    return iou(a, b)


class MediaPipeBackend:
    name = "mediapipe"

    def __init__(self, model_path: str, max_faces: int = 60):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision as mpv
        self.mp = mp
        opts = mpv.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=model_path),
            running_mode=mpv.RunningMode.IMAGE,
            num_faces=max_faces,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.4,
        )
        self.lm = mpv.FaceLandmarker.create_from_options(opts)

    def detect(self, frame) -> List[Detection]:
        cv2 = _cv2()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.lm.detect(img)
        out = []
        mats = res.facial_transformation_matrixes or []
        for i, lms in enumerate(res.face_landmarks):
            xs = [p.x for p in lms]
            ys = [p.y for p in lms]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            yaw = pitch = None
            if i < len(mats):
                R = np.asarray(mats[i])[:3, :3]
                s = np.linalg.norm(R[:, 2]) or 1.0
                R = R / s
                yaw = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
                pitch = float(np.degrees(np.arctan2(-R[1, 2], R[2, 2])))
            out.append(Detection((x0, y0, x1 - x0, y1 - y0), yaw, pitch))
        return out


def create_backend(name: str = "auto", model_path: Optional[str] = None):
    """Pick a detector. Returns the backend; check `.name` to see which one was used."""
    order = [name] if name != "auto" else ["mediapipe", "haar", "hog"]
    errors = []
    for n in order:
        try:
            if n == "mediapipe":
                if not model_path or not os.path.exists(model_path):
                    raise FileNotFoundError("face_landmarker.task model not provided (use --model)")
                return MediaPipeBackend(model_path)
            if n == "haar":
                return HaarBackend()
            if n == "hog":
                return HOGBackend()
            raise ValueError(f"unknown backend {n}")
        except Exception as e:  # fall through to next backend
            errors.append(f"{n}: {e}")
    raise RuntimeError("No vision backend available -> " + "; ".join(errors))


def iter_frames(source, sample_fps: float) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield (t_seconds, BGR frame) sampled at ~sample_fps from a video file or camera index."""
    cv2 = _cv2()
    live = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
    cap = cv2.VideoCapture(int(source) if live else source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    interval = 1.0 / sample_fps
    next_t = 0.0
    start = time.time()
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = (time.time() - start) if live else idx / fps
            idx += 1
            if t + 1e-9 >= next_t:
                next_t = t + interval
                yield t, frame
    finally:
        cap.release()


def draw_overlay(frame, detections: List[Detection]):
    cv2 = _cv2()
    H, W = frame.shape[:2]
    for d in detections:
        x, y, w, h = d.bbox
        p1, p2 = (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H))
        cv2.rectangle(frame, p1, p2, (80, 160, 255), 2)
        lab = f"#{d.track_id}" + (f" yaw {d.yaw:.0f}" if d.yaw is not None else "")
        cv2.putText(frame, lab, (p1[0], max(12, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 160, 255), 1)
    return frame
