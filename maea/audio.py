"""Audio signal processing: energy-based voice-activity detection (no ML model, fully offline)."""
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import binary_closing, binary_opening

from .config import Config


@dataclass
class AudioActivity:
    hop_s: float
    speech: np.ndarray          # bool per hop
    energy_db: np.ndarray
    cfg: Config

    @property
    def duration(self):
        return len(self.speech) * self.hop_s

    def window_stats(self, start, end):
        a = int(start / self.hop_s)
        b = max(a + 1, int(end / self.hop_s))
        seg = self.speech[a:b]
        if len(seg) == 0:
            return dict(speech_ratio=0.0, turns_per_min=0.0, interaction_index=0.0, longest_silence_s=0.0)
        ratio = float(seg.mean())
        # speech bursts separated by a real pause = turn-taking proxy (a droning lecture has few)
        pause = max(1, int(self.cfg.audio_pause_s / self.hop_s))
        closed = binary_closing(seg, structure=np.ones(pause, bool)) if seg.any() else seg
        starts = int(((~closed[:-1]) & closed[1:]).sum() + (1 if closed[0] else 0))
        minutes = max((b - a) * self.hop_s / 60.0, 1e-6)
        tpm = starts / minutes
        # longest silence
        longest, cur = 0, 0
        for v in seg:
            cur = 0 if v else cur + 1
            longest = max(longest, cur)
        return dict(
            speech_ratio=ratio,
            turns_per_min=float(tpm),
            interaction_index=float(min(1.0, tpm / self.cfg.turns_full_per_min)),
            longest_silence_s=float(longest * self.hop_s),
        )


def detect_speech(samples: np.ndarray, sr: int, cfg: Config) -> AudioActivity:
    x = samples.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    peak = np.max(np.abs(x)) or 1.0
    x = x / peak
    hop = max(1, int(sr * cfg.audio_hop_s))
    n = len(x) // hop
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    floor = np.percentile(db, 15)
    speech = db > floor + cfg.audio_margin_db
    k = max(1, int(cfg.audio_min_burst_s / cfg.audio_hop_s))
    speech = binary_opening(speech, structure=np.ones(k, bool))          # drop clicks
    speech = binary_closing(speech, structure=np.ones(max(1, k // 2), bool))  # bridge tiny gaps
    return AudioActivity(cfg.audio_hop_s, speech, db, cfg)


def load_wav(path: str, cfg: Config) -> AudioActivity:
    sr, data = wavfile.read(path)
    if data.dtype.kind == "i":
        data = data / np.iinfo(data.dtype).max
    return detect_speech(np.asarray(data, dtype=np.float64), sr, cfg)


def extract_audio(video_path: str, cfg: Config):
    """Pull the audio track out of a video with ffmpeg (if installed). Returns AudioActivity or None."""
    if not shutil.which("ffmpeg"):
        return None
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "a.wav")
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", out],
            capture_output=True,
        )
        if r.returncode != 0 or not os.path.exists(out):
            return None
        return load_wav(out, cfg)
