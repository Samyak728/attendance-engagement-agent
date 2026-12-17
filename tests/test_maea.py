import json
import os

import numpy as np

from maea.agent import generate_suggestions
from maea.attendance import compute_attendance
from maea.audio import detect_speech
from maea.config import Config
from maea.pipeline import NoStudentsError, analyze, save_outputs
from maea.simulate import simulate_session
from maea.tracker import track_all
from maea.types import Detection, FrameObs

import pytest


@pytest.fixture(scope="module")
def session():
    cfg = Config()
    obs, audio, sr, truth = simulate_session(seed=7)
    res = analyze(obs, detect_speech(audio, sr, cfg), cfg)
    return res, truth


def test_tracker_keeps_identity():
    cfg = Config()
    obs = [FrameObs(i * 0.5, [Detection((0.1 + 0.001 * i, 0.2, 0.08, 0.12))]) for i in range(20)]
    track_all(obs, cfg)
    assert {o.detections[0].track_id for o in obs} == {1}


def test_tracker_relinks_after_occlusion():
    cfg = Config()
    obs = [FrameObs(0.0, [Detection((0.1, 0.2, 0.08, 0.12))]), FrameObs(30.0, [Detection((0.1, 0.2, 0.08, 0.12))])]
    track_all(obs, cfg)
    assert obs[0].detections[0].track_id == obs[1].detections[0].track_id


def test_single_frame_false_positive_not_counted():
    cfg = Config()
    obs = [FrameObs(i * 0.5, [Detection((0.1, 0.2, 0.08, 0.12))]) for i in range(40)]
    obs[10].detections.append(Detection((0.8, 0.8, 0.08, 0.12)))
    track_all(obs, cfg)
    att, info = compute_attendance(obs, cfg, 0, 20)
    assert len(att) == 1 and info["rejected_false_positives"] == 1


def test_attendance_matches_ground_truth(session):
    res, truth = session
    assert len(res.attendance) == truth["n_students"]
    assert (res.attendance.status == "Late").sum() == 2
    assert res.attendance_info["rejected_false_positives"] >= 1


def test_audio_vad_detects_phases(session):
    res, _ = session
    tl = res.timeline
    assert tl.speech_ratio.iloc[:7].mean() > 0.8          # lecture
    assert tl.speech_ratio.iloc[15:].mean() < 0.15        # silent work
    assert tl.interaction_index.iloc[11:14].mean() > tl.interaction_index.iloc[:7].mean()  # Q&A


def test_engagement_dip_and_recovery(session):
    res, _ = session
    E = res.timeline.class_engagement
    assert E.iloc[8:11].mean() < E.iloc[:6].mean() - 0.1
    assert E.iloc[11:14].mean() > E.iloc[8:11].mean() + 0.15


def test_agent_flags_expected_patterns(session):
    res, _ = session
    cats = {s.category for s in res.suggestions}
    assert {"attention_drop", "long_monologue", "engagement_peak", "check_in", "early_departure"} <= cats
    drop = [s for s in res.suggestions if s.category == "attention_drop"][0]
    assert 360 <= drop.start_s <= 480
    check = [s for s in res.suggestions if s.category == "check_in"][0]
    assert len(check.evidence["students"]) == 2


def test_no_students_raises():
    with pytest.raises(NoStudentsError):
        analyze([FrameObs(i * 0.5, []) for i in range(20)], None, Config())


def test_outputs_written(session, tmp_path):
    res, _ = session
    save_outputs(res, str(tmp_path))
    for f in ("attendance.csv", "engagement_timeline.csv", "student_analytics.csv",
              "suggestions.json", "summary.json", "report.html"):
        assert os.path.getsize(tmp_path / f) > 0
    assert json.load(open(tmp_path / "suggestions.json"))


def test_visual_only_mode():
    cfg = Config()
    obs, _, _, _ = simulate_session(seed=3, duration=300)
    res = analyze(obs, None, cfg)
    assert "speech_ratio" not in res.timeline.columns
