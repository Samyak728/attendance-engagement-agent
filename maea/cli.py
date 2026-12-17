"""Command line interface:  python -m maea demo | analyze"""
import argparse
import json
import os
import sys

from .config import Config
from .pipeline import analyze, save_outputs


def _roster(path):
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def cmd_demo(a):
    from .audio import detect_speech
    from .simulate import simulate_session
    cfg = Config()
    obs, audio, sr, _ = simulate_session(seed=a.seed)
    res = analyze(obs, detect_speech(audio, sr, cfg), cfg, backend="simulated session")
    save_outputs(res, a.out)
    _print(res, a.out)


def cmd_analyze(a):
    from . import vision
    from .audio import extract_audio, load_wav
    from .tracker import Tracker
    from .types import FrameObs
    cfg = Config(sample_fps=a.fps, window_s=a.window)
    backend = vision.create_backend(a.backend, a.model)
    print(f"[maea] vision backend: {backend.name}")
    if backend.name == "hog":
        print("[maea] note: HOG gives no head pose, so attention is neutral; use --model for MediaPipe head pose.")
    tracker, obs = Tracker(cfg), []
    cv2 = vision._cv2()
    for t, frame in vision.iter_frames(a.video if a.video is not None else str(a.camera), cfg.sample_fps):
        o = tracker.update(FrameObs(t, backend.detect(frame)))
        obs.append(o)
        if a.show:
            cv2.imshow("MAEA (q to stop)", vision.draw_overlay(frame, o.detections))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if a.max_seconds and t >= a.max_seconds:
            break
    if a.show:
        cv2.destroyAllWindows()
    audio = None
    if a.audio:
        audio = load_wav(a.audio, cfg)
    elif a.video and not a.no_audio:
        audio = extract_audio(a.video, cfg)
        if audio is None:
            print("[maea] no audio track / ffmpeg unavailable -> visual-only engagement")
    res = analyze(obs, audio, cfg, roster=_roster(a.roster), already_tracked=True, backend=backend.name)
    save_outputs(res, a.out)
    _print(res, a.out)


def _print(res, out):
    s = res.summary()
    print(json.dumps(s, indent=2, default=str))
    print("\nTeaching suggestions:")
    for g in res.suggestions:
        d = g.to_dict()
        print(f"  [{d['time']}] ({g.severity}) {g.observation}\n      -> {g.suggestion}")
    print(f"\nOutputs written to: {os.path.abspath(out)}  (open report.html)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="maea", description="Multimodal Attendance & Engagement Agent (offline)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run on a built-in simulated 20-minute class (no camera needed)")
    d.add_argument("--out", default="output/demo")
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_demo)
    a = sub.add_parser("analyze", help="analyse a recorded video or a live camera")
    src = a.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--camera", type=int)
    a.add_argument("--audio", help="separate wav file (otherwise extracted from the video with ffmpeg)")
    a.add_argument("--no-audio", action="store_true")
    a.add_argument("--backend", default="auto", choices=["auto", "mediapipe", "haar", "hog"])
    a.add_argument("--model", help="path to MediaPipe face_landmarker.task (enables head pose)")
    a.add_argument("--roster", help="roster.json: {\"expected\": [names], \"tracks\": {\"1\": \"Name\"}}")
    a.add_argument("--fps", type=float, default=2.0)
    a.add_argument("--window", type=float, default=60.0)
    a.add_argument("--max-seconds", type=float, default=0)
    a.add_argument("--show", action="store_true", help="live preview window")
    a.add_argument("--out", default="output/session")
    a.set_defaults(fn=cmd_analyze)
    args = p.parse_args(argv)
    from .pipeline import NoStudentsError
    try:
        args.fn(args)
    except NoStudentsError as e:
        print(f"[maea] {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
