"""Central configuration. Every threshold used by the pipeline lives here."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # --- ingestion ---
    sample_fps: float = 2.0            # frames per second analysed from the video

    # --- tracking ---
    iou_match: float = 0.15            # min IoU to link a detection to a track
    reid_window_s: float = 120.0       # a lost track may be re-linked (same seat) within this time
    reid_dist: float = 1.2             # max centre distance (in box-widths) for re-linking

    # --- attendance ---
    min_presence_s: float = 6.0         # a run must last this long to count (kills 1-frame false positives)
    gap_tolerance_s: float = 8.0        # short dropouts (occlusion, blink of detector) are bridged
    late_after_s: float = 120.0         # first confirmed presence later than this => Late
    partial_ratio: float = 0.60         # present for less than this share of session => Partial

    # --- engagement (per student) ---
    window_s: float = 60.0              # analysis window
    min_window_coverage: float = 0.30   # student must be seen in >= 30 % of a window to be scored
    yaw_dead_deg: float = 12.0          # head turn tolerated without penalty
    yaw_zero_deg: float = 40.0          # head turn at which attention = 0
    pitch_dead_deg: float = 10.0
    pitch_zero_deg: float = 35.0
    still_thresh: float = 0.04          # motion (box-widths / s) below this counts as "still"
    still_pose_thresh_deg: float = 1.5  # head-pose change (deg/frame) below this counts as "still"
    inactivity_onset_s: float = 30.0    # stillness shorter than this is not penalised
    inactivity_full_s: float = 120.0    # stillness this long => full inactivity penalty
    restless_thresh: float = 1.2        # motion (box-widths / s) above this counts as restless
    w_attention: float = 0.70
    w_activity: float = 0.10
    w_inactivity: float = 0.20

    # --- audio ---
    audio_margin_db: float = 9.0        # speech = energy this far above the noise floor
    audio_hop_s: float = 0.1
    audio_min_burst_s: float = 0.3
    audio_pause_s: float = 0.8          # pause that splits two speech bursts (turn proxy)
    w_audio: float = 0.15               # weight of audio inside class engagement
    turns_full_per_min: float = 4.0     # turns/min that count as a fully interactive session

    # --- engagement levels ---
    high_level: float = 0.70
    low_level: float = 0.45

    # --- agent ---
    drop_delta: float = 0.15
    sustained_low_windows: int = 3
    monologue_speech: float = 0.80
    monologue_interaction: float = 0.30
    silence_speech: float = 0.10
    checkin_score: float = 0.60
    relative_low_delta: float = 0.10
    late_cluster: int = 2

    def to_dict(self):
        return asdict(self)
