# Multimodal Attendance & Engagement Agent (MAEA)

An offline, privacy-preserving classroom intelligence system. It combines **computer vision**, **audio signal processing** and **agent-based reasoning** to

1. mark attendance from *sustained* presence (not single-frame detection),
2. track engagement over the session by fusing head pose, movement, inactivity and audio activity,
3. give context-aware, *assistive* teaching suggestions,
4. produce per-student session analytics and a self-contained HTML report.

> **Links for mentor review**
> - GitHub: https://github.com/Samyak728/attendance-engagement-agent
> - Demo (screen recording / hosted `report.html`): `<add your demo URL>`

## Architecture

```
video/camera ──► vision.py (detector + head pose) ──► tracker.py (stable anonymous IDs)
                                                          │
audio/ffmpeg ──► audio.py (energy VAD, turn-taking)       ▼
        │                                    attendance.py   engagement.py
        └──────────────────────────────────►  (sustained     (attention + motion +
                                               presence)       inactivity per student,
                                                    │          fused with audio per class)
                                                    ▼                │
                                              agent.py  ◄────────────┘
                                   (rule-based suggestions + evidence)
                                                    │
                                   pipeline.py ► CSV / JSON / report.html
```

| Module | Role |
|---|---|
| `vision.py` | Backends: **MediaPipe FaceLandmarker** (head pose), **OpenCV Haar** (coarse pose), **HOG** (no model files, no pose). Auto-selects the best available. |
| `tracker.py` | IoU + seat-aware re-linking so occlusions don't create "new students". No face embeddings. |
| `attendance.py` | A student counts only after a continuous run ≥ `min_presence_s`; gaps are bridged; Present / Late / Partial / Absent (optional roster). |
| `audio.py` | Adaptive-noise-floor energy VAD → speech ratio, turn-taking proxy, longest silence. |
| `engagement.py` | Per-student score = 0.70·attention (yaw/pitch vs class baseline) + 0.10·activity + 0.20·(1 − inactivity penalty). Class score blends in audio (15 %). |
| `agent.py` | Transparent rules: attention drops, sustained low engagement, long monologue, quiet/disengaged, restlessness, pacing, peaks, late/early attendance, learners to check in on. Every suggestion lists its evidence. |
| `report.py` | Offline HTML report with charts. |
| `simulate.py` | Scripted 20-minute synthetic class (video-free) for demo, tests and threshold tuning. |

All thresholds are in `maea/config.py`.

## Quick start

```bash
pip install -r requirements.txt          # Python 3.8+
python -m maea demo                      # simulated class -> output/demo/report.html
python -m pytest -q                      # tests
```

### Real video or live camera
```bash
# best quality: head pose via MediaPipe (download face_landmarker.task once from the MediaPipe site)
python -m maea analyze --video class.mp4 --model face_landmarker.task --out output/session1
# no model file: falls back to Haar, then HOG
python -m maea analyze --video class.mp4
# live webcam with preview window (press q to stop)
python -m maea analyze --camera 0 --show --max-seconds 600
# optional separate audio and roster
python -m maea analyze --video class.mp4 --audio class.wav --roster roster.json
```
`roster.json`: `{"expected": ["Asha", "Ravi"], "tracks": {"1": "Asha", "2": "Ravi"}}` (track IDs are visible in the `--show` overlay). Audio is pulled from the video with `ffmpeg` when it is installed.

### Outputs (`--out`)
`attendance.csv`, `engagement_timeline.csv`, `student_windows.csv`, `student_analytics.csv`, `suggestions.json`, `summary.json`, `report.html`.

## Privacy & ethics
- Runs fully offline; no network calls, no cloud APIs.
- Frames are processed in memory and **never saved**; no face embeddings or identities are computed.
- Students are anonymous track IDs unless the instructor supplies a roster.
- Scores are behavioural indicators (head direction, movement, sound), not judgements. Suggestions are assistive; the instructor decides.

## Limitations (please read)
- The pipeline logic (tracking, attendance, audio, fusion, agent) is covered by tests on the simulated session. The vision backends were written against the OpenCV/MediaPipe APIs but **have not been validated on real classroom footage** - tune `Config` thresholds (especially `still_thresh`, `yaw_*`) on your own recordings.
- Head pose from far, small faces is noisy; frame the camera so faces are ≥ ~60 px wide.
- A single microphone cannot tell teacher from students; audio contributes speech activity and turn-taking, not speaker identity.
- Looking away is not always disengagement (note-taking, camera angle).

## Project structure
```
maea/  config.py types.py vision.py tracker.py audio.py attendance.py engagement.py agent.py
       pipeline.py report.py simulate.py cli.py
tests/ test_maea.py
```
