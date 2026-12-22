"""Suite de pruebas para Kinétika (geometría, filtro, biomecánica, renderizado y API)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from kinetika.biomechanics import analyze_pose_sequence, render_markdown_report
from kinetika.exercises import EXERCISES
from kinetika.filters import OneEuroFilter1D
from kinetika.geometry import angle_between_points, angle_from_vertical
from kinetika.renderer import render_annotated_video
from kinetika.sample_data import generate_demo_report, render_synthetic_test_video
from kinetika.server import get_demo, health, list_exercises


def test_angle_geometry():
    assert abs(angle_between_points([0, 1], [0, 0], [1, 0]) - 90.0) < 1e-6
    assert abs(angle_between_points([-1, 0], [0, 0], [1, 0]) - 180.0) < 1e-6
    assert abs(angle_from_vertical([0, 1], [0, 0]) - 0.0) < 1e-6
    assert abs(angle_from_vertical([0, 0], [1, 0]) - 90.0) < 1e-6


def test_one_euro_filter_smooths_jitter():
    flt = OneEuroFilter1D(min_cutoff=1.0, beta=0.01)
    rng = np.random.default_rng(7)
    noisy = [1.0 + rng.normal(0.0, 0.08) for _ in range(40)]
    filtered = [flt.filter(x, i * 0.033) for i, x in enumerate(noisy)]
    assert np.std(filtered[5:]) < np.std(noisy[5:])


def test_squat_ideal_vs_faulty():
    ideal = generate_demo_report("squat", faulty=False, reps=3, fps=25.0)
    faulty = generate_demo_report("squat", faulty=True, reps=3, fps=25.0)

    assert ideal["summary"]["total_reps"] == 3
    assert faulty["summary"]["total_reps"] == 3
    assert ideal["summary"]["form_score"] > faulty["summary"]["form_score"] + 20
    assert ideal["summary"]["depth_pct"] > faulty["summary"]["depth_pct"] + 20
    assert len(faulty["issues"]) >= 1
    assert any(i["code"] in ("squat_shallow", "squat_torso_lean") for i in faulty["issues"])


def test_bicep_curl_ideal_vs_faulty():
    ideal = generate_demo_report("bicep_curl", faulty=False, reps=3, fps=25.0)
    faulty = generate_demo_report("bicep_curl", faulty=True, reps=3, fps=25.0)
    assert ideal["summary"]["total_reps"] == 3
    assert ideal["summary"]["form_score"] > faulty["summary"]["form_score"]
    assert any(m["muscle_id"] == "biceps" for m in ideal["muscles"])


def test_all_demo_builders_and_markdown():
    for ex_id in ("squat", "deadlift", "bicep_curl", "pushup", "overhead_press", "lunge", "lateral_raise"):
        rep = generate_demo_report(ex_id, faulty=False, reps=2, fps=20.0)
        assert rep["exercise"]["id"] == ex_id
        assert rep["summary"]["total_reps"] >= 2
        assert len(rep["curves"]["ideal_primary"]) == 51
        md = render_markdown_report(rep)
        assert rep["exercise"]["name_es"] in md
        assert "Estimación biomecánica" in md


def test_auto_detection():
    squat = generate_demo_report("squat", faulty=False, reps=2, fps=20.0)
    poses = [np.array(f["landmarks"], dtype=np.float64) for f in squat["frames"]]
    ts = [f["t"] for f in squat["frames"]]
    auto_rep = analyze_pose_sequence(poses, ts, fps=20.0, exercise_id="auto")
    assert auto_rep["exercise"]["auto_detected"] is True
    assert auto_rep["exercise"]["id"] in ("squat", "lunge")

    curl = generate_demo_report("bicep_curl", faulty=False, reps=2, fps=20.0)
    c_poses = [np.array(f["landmarks"], dtype=np.float64) for f in curl["frames"]]
    c_ts = [f["t"] for f in curl["frames"]]
    c_auto = analyze_pose_sequence(c_poses, c_ts, fps=20.0, exercise_id="auto")
    assert c_auto["exercise"]["id"] == "bicep_curl"


def test_render_annotated_video_h264(tmp_path: Path):
    src_mp4, rep = render_synthetic_test_video(tmp_path / "src.mp4", exercise_id="squat", faulty=True, reps=2, fps=20.0)
    out_mp4 = tmp_path / "annotated.mp4"
    fidxs = list(range(len(rep["frames"])))
    render_annotated_video(src_mp4, out_mp4, rep, frame_indices=fidxs)
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 10_000


def test_api_handlers():
    import json
    assert health()["exercises"] == len(EXERCISES)
    assert len(list_exercises()) == len(EXERCISES)
    demo = get_demo("squat", faulty=True)
    assert demo["exercise"]["id"] == "squat"
    assert demo["summary"]["total_reps"] == 3
    json.dumps(demo)
    fat = get_demo("squat", fatigued=True)
    assert fat["fatigue"]["rir_estimate"] is not None
    json.dumps(fat)


def test_main_subject_isolation_filters_background():
    from kinetika.subject_tracker import build_subject_mask, select_primary_subject

    squat = generate_demo_report("squat", faulty=False, reps=2, fps=20.0)
    main_poses = [np.array(f["landmarks"], dtype=np.float64) for f in squat["frames"]]

    # Añadir una persona pequeña de fondo a la izquierda en todos los frames
    candidates = []
    for p in main_poses:
        bg = p.copy()
        bg[:, 0] = bg[:, 0] * 0.35 + 0.03
        bg[:, 1] = bg[:, 1] * 0.35 + 0.12
        candidates.append([bg, p])

    isolated, stats = select_primary_subject(candidates)
    assert stats["distractor_people_count"] >= 1
    assert stats["winner_persistence_pct"] >= 95.0
    # Confirmar que la pose elegida es la persona grande centrada (cadera x ~ 0.45..0.55)
    sample_pose = next(x for x in isolated if x is not None)
    assert 0.30 < sample_pose[24, 0] < 0.70

    # Comprobar máscara de aislamiento (centro del atleta = 1, esquina lejana = 0)
    mask = build_subject_mask(240, 320, sample_pose.tolist())
    assert mask[int(sample_pose[24, 1] * 240), int(sample_pose[24, 0] * 320)] > 0.7
    assert mask[10, 10] < 0.15


def test_fatigue_rir_estimation_fresh_vs_fatigued():
    fresh = generate_demo_report("squat", faulty=False, fatigued=False, reps=3, fps=25.0)
    fatigued = generate_demo_report("squat", faulty=False, fatigued=True, fps=25.0)

    ft_fresh = fresh["fatigue"]
    ft_fat = fatigued["fatigue"]
    assert fatigued["summary"]["total_reps"] == 4
    assert ft_fat["velocity_loss_pct"] > 25.0
    assert ft_fat["rir_estimate"] < ft_fresh["rir_estimate"]
    assert ft_fat["failure_probability_pct"] > ft_fresh["failure_probability_pct"] + 25
    assert len(ft_fat["per_rep_fatigue"]) == 4


def test_detailed_auto_detection_all_builders():
    expected = {
        "squat": ("squat", "lunge"),
        "deadlift": ("deadlift",),
        "bicep_curl": ("bicep_curl",),
        "pushup": ("pushup", "bench_press"),
        "overhead_press": ("overhead_press", "pullup"),
        "lateral_raise": ("lateral_raise",),
    }
    for ex_id, valid in expected.items():
        rep = generate_demo_report(ex_id, faulty=False, reps=2, fps=20.0)
        poses = [np.array(f["landmarks"], dtype=np.float64) for f in rep["frames"]]
        ts = [f["t"] for f in rep["frames"]]
        auto_rep = analyze_pose_sequence(poses, ts, fps=20.0, exercise_id="auto")
        assert auto_rep["exercise"]["id"] in valid, f"Expected {valid}, got {auto_rep['exercise']['id']} for {ex_id}"
        assert len(auto_rep["exercise"]["detection_reasons_es"]) >= 1
        assert len(auto_rep["exercise"]["candidates"]) >= 1
