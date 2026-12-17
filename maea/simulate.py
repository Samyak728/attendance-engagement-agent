"""Synthetic classroom session (no real footage needed) for demos, tests and threshold tuning.

Generates detections (without track ids - the tracker assigns them) plus a synthetic audio
signal, following a scripted 20-minute lesson:
    00:00-07:00  engaging lecture
    07:00-11:00  monologue / attention drift
    11:00-14:00  interactive Q&A
    14:00-20:00  silent individual work, some students idle
"""
import numpy as np

from .types import Detection, FrameObs

PHASES = [  # (start, end, base_attention, still_prob, name)
    (0, 420, 0.88, 0.00, "lecture"),
    (420, 660, 0.40, 0.00, "drift"),
    (660, 840, 0.92, 0.00, "qa"),
    (840, 1200, 0.55, 0.45, "seatwork"),
]


def _phase(t):
    for p in PHASES:
        if p[0] <= t < p[1]:
            return p
    return PHASES[-1]


def simulate_session(duration=1200.0, fps=2.0, n_students=12, seed=7):
    rng = np.random.default_rng(seed)
    step = 1.0 / fps
    cols = 4
    rows = int(np.ceil(n_students / cols))
    seats = []
    for i in range(n_students):
        r, c = divmod(i, cols)
        seats.append((0.12 + c * 0.22 + rng.normal(0, 0.01), 0.25 + r * 0.25 + rng.normal(0, 0.01)))
    w, h = 0.08, 0.12
    arrive = {i: 0.0 for i in range(n_students)}
    leave = {i: duration + 1 for i in range(n_students)}
    arrive[n_students - 1] = 200.0        # late
    arrive[n_students - 2] = 400.0        # late
    leave[3] = 960.0                      # leaves early
    trait = {i: float(np.clip(rng.normal(1.0, 0.08), 0.8, 1.1)) for i in range(n_students)}
    low_students = [5, 9]                 # persistently low-engagement learners
    for i in low_students:
        trait[i] = 0.45
    still_flag = {i: rng.random() < 0.5 for i in range(n_students)}
    state = {i: True for i in range(n_students)}          # looking at the front
    away = {i: (rng.choice([-1, 1]) * 42.0, -22.0 if rng.random() < 0.4 else 0.0) for i in range(n_students)}
    occlude = {2: (500.0, 506.0)}         # a student briefly hidden
    observations = []
    n = int(duration / step)
    for k in range(n):
        t = k * step
        _, _, base, still_prob, _ = _phase(t)
        dets = []
        for i, (sx, sy) in enumerate(seats):
            if not (arrive[i] <= t < leave[i]):
                continue
            if i in occlude and occlude[i][0] <= t < occlude[i][1]:
                continue
            if rng.random() < 0.03:       # detector miss
                continue
            target = min(0.98, base * trait[i])
            # sticky Markov switching toward the target attention level
            if rng.random() < 0.10:
                state[i] = rng.random() < target
            idle = still_prob > 0 and still_flag[i]
            if state[i]:
                yaw, pitch = rng.normal(0, 3 if not idle else 0.2), rng.normal(0, 3 if not idle else 0.2)
            else:
                yaw = away[i][0] + rng.normal(0, 6 if not idle else 0.2)
                pitch = away[i][1] + rng.normal(0, 4 if not idle else 0.2)
            jit = 0.0004 if idle else 0.0025
            if _phase(t)[4] == "drift" and rng.random() < 0.04:
                jit = 0.02                # fidgeting
            x = sx + rng.normal(0, jit)
            y = sy + rng.normal(0, jit)
            dets.append(Detection((x, y, w, h), float(yaw), float(pitch)))
        if abs(t - 300.0) < 1e-6 or abs(t - 300.5) < 1e-6:      # transient false positive (2 frames)
            dets.append(Detection((0.9, 0.9, w, h), 0.0, 0.0))
        observations.append(FrameObs(t, dets))
    audio, sr = simulate_audio(duration, rng)
    truth = dict(n_students=n_students, late=[n_students - 1, n_students - 2], early_leaver=3,
                 low_students=low_students, phases=PHASES, false_positive_at=300.0)
    return observations, audio, sr, truth


def _burst(rng, n, sr, amp):
    noise = rng.normal(0, 1, n)
    # crude band-limiting + syllable-rate envelope to look speech-like
    k = np.ones(4) / 4
    noise = np.convolve(noise, k, mode="same")
    env = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * rng.uniform(3, 5) * np.arange(n) / sr))
    return amp * noise * env


def simulate_audio(duration, rng, sr=8000):
    x = rng.normal(0, 0.004, int(duration * sr))
    def put(a, b, amp):
        a, b = int(a * sr), min(int(b * sr), len(x))
        if b > a:
            x[a:b] += _burst(rng, b - a, sr, amp)
    t = 0.0
    while t < duration:
        name = _phase(t)[4]
        if name in ("lecture", "drift"):
            seg = rng.uniform(5, 10)
            put(t, t + seg, 0.5)
            t += seg + rng.uniform(0.3, 0.6)        # short breath: bridged => not a turn
        elif name == "qa":
            seg = rng.uniform(1, 4)
            put(t, t + seg, 0.5 if rng.random() < 0.5 else 0.25)  # teacher / student answers
            t += seg + rng.uniform(1.2, 3.0)
        else:
            if rng.random() < 0.6:
                seg = rng.uniform(1, 2.5)
                put(t + 30, t + 30 + seg, 0.2)          # occasional whisper
            t += 60
    return x, sr
