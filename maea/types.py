from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Detection:
    """One person/face in one frame. bbox is (x, y, w, h) normalised to 0..1."""
    bbox: Tuple[float, float, float, float]
    yaw: Optional[float] = None      # degrees, None when the backend has no head pose
    pitch: Optional[float] = None
    track_id: Optional[int] = None

    @property
    def center(self):
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


@dataclass
class FrameObs:
    t: float                          # seconds since session start
    detections: List[Detection] = field(default_factory=list)
