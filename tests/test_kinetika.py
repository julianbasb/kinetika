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


def test_arm_occlusion_recovery_constant_length():
    import math
    from kinetika import landmarks as lm
    from kinetika.kinematics_refiner import calibrate_bone_lengths, refine_pose_sequence

    curl = generate_demo_report("bicep_curl", faulty=False, reps=2, fps=20.0)
    poses = [np.array(f["landmarks"], dtype=np.float64) for f in curl["frames"]]
    cal_before = calibrate_bone_lengths(poses)

    # Ocultar brazo izquierdo (codo y muñeca) detrás del cuerpo durante 8 frames con coordenadas erróneas
    gap_slice = range(15, 23)
    for i in gap_slice:
        poses[i][lm.LEFT_ELBOW] = [0.05, 0.05, 0.0, 0.05]
        poses[i][lm.LEFT_WRIST] = [0.95, 0.95, 0.0, 0.05]

    refined, recon, stats = refine_pose_sequence(poses, fps=20.0)
    assert stats["joints_angularly_interpolated"] >= 16
    assert stats["reconstructed_frames"] >= 8
    for i in gap_slice:
        assert lm.LEFT_ELBOW in recon[i]
        assert lm.LEFT_WRIST in recon[i]
        ua = math.hypot(
            refined[i][lm.LEFT_ELBOW, 0] - refined[i][lm.LEFT_SHOULDER, 0],
            refined[i][lm.LEFT_ELBOW, 1] - refined[i][lm.LEFT_SHOULDER, 1],
        )
        fa = math.hypot(
            refined[i][lm.LEFT_WRIST, 0] - refined[i][lm.LEFT_ELBOW, 0],
            refined[i][lm.LEFT_WRIST, 1] - refined[i][lm.LEFT_ELBOW, 1],
        )
        assert abs(ua - cal_before["upper_arm"]) < cal_before["upper_arm"] * 0.22
        assert abs(fa - cal_before["forearm"]) < cal_before["forearm"] * 0.22


def test_bilateral_mirroring_lateral_view():
    import math
    from kinetika import landmarks as lm
    from kinetika.kinematics_refiner import refine_pose_sequence

    squat = generate_demo_report("squat", faulty=False, reps=1, fps=20.0)
    poses = [np.array(f["landmarks"], dtype=np.float64) for f in squat["frames"]]
    for p in poses:
        p[lm.LEFT_ELBOW] = [0.1, 0.1, 0.0, 0.08]
        p[lm.LEFT_WRIST] = [0.9, 0.9, 0.0, 0.08]

    refined, recon, stats = refine_pose_sequence(poses, fps=20.0)
    assert stats["limbs_mirrored"] >= len(poses)
    for i, p in enumerate(refined):
        assert lm.LEFT_ELBOW in recon[i]
        ang_l = math.atan2(p[lm.LEFT_ELBOW, 1] - p[lm.LEFT_SHOULDER, 1], p[lm.LEFT_ELBOW, 0] - p[lm.LEFT_SHOULDER, 0])
        ang_r = math.atan2(p[lm.RIGHT_ELBOW, 1] - p[lm.RIGHT_SHOULDER, 1], p[lm.RIGHT_ELBOW, 0] - p[lm.RIGHT_SHOULDER, 0])
        assert abs(ang_l - ang_r) < 0.12


def test_world_3d_angle_fusion():
    from kinetika import landmarks as lm
    from kinetika.geometry import compute_frame_angles

    pose = np.zeros((33, 4), dtype=np.float64)
    pose[:, 3] = 0.95
    # En 2D la pierna izquierda parece recta (~180°), pero en world 3D está a 90°
    pose[lm.LEFT_HIP] = [0.5, 0.4, 0.0, 0.95]
    pose[lm.LEFT_KNEE] = [0.5, 0.6, 0.0, 0.95]
    pose[lm.LEFT_ANKLE] = [0.5, 0.8, 0.0, 0.95]
    pose[lm.LEFT_SHOULDER] = [0.5, 0.2, 0.0, 0.95]
    pose[lm.RIGHT_SHOULDER] = [0.55, 0.2, 0.0, 0.95]
    pose[lm.RIGHT_HIP] = [0.55, 0.4, 0.0, 0.95]
    pose[lm.RIGHT_KNEE] = [0.55, 0.6, 0.0, 0.95]
    pose[lm.RIGHT_ANKLE] = [0.55, 0.8, 0.0, 0.95]

    world = pose.copy()
    world[lm.LEFT_HIP] = [0.0, -0.4, 0.0, 0.95]
    world[lm.LEFT_KNEE] = [0.0, 0.0, 0.0, 0.95]
    world[lm.LEFT_ANKLE] = [0.0, 0.0, 0.4, 0.95]

    a_2d = compute_frame_angles(pose, world_pose=None)
    a_3d = compute_frame_angles(pose, world_pose=world)
    assert a_2d["knee_l"] > 170.0
    assert abs(a_3d["knee_l"] - (0.72 * 90.0 + 0.28 * 180.0)) < 1.5


def test_squat_hips_rise_early_and_best_rep_template():
    import json
    import math
    from kinetika import landmarks as lm

    squat = generate_demo_report("squat", faulty=False, reps=2, fps=20.0)
    poses = [np.array(f["landmarks"], dtype=np.float64) for f in squat["frames"]]
    ts = [f["t"] for f in squat["frames"]]
    r2 = squat["reps"][1]
    p_idx, e_idx = r2["peak_idx"], r2["end_idx"]
    early_end = p_idx + max(3, int((e_idx - p_idx) * 0.35))

    # Inclinar el torso +16° extra al inicio de la subida de la rep 2 ("Good Morning" squat)
    for i in range(p_idx + 1, early_end):
        u = (i - p_idx) / max(1, early_end - p_idx)
        extra_rad = math.radians(16.0 * math.sin(math.pi * u))
        for s_i, h_i in ((lm.LEFT_SHOULDER, lm.LEFT_HIP), (lm.RIGHT_SHOULDER, lm.RIGHT_HIP)):
            dx = poses[i][s_i, 0] - poses[i][h_i, 0]
            dy = poses[i][s_i, 1] - poses[i][h_i, 1]
            c, s = math.cos(extra_rad), math.sin(extra_rad)
            poses[i][s_i, 0] = poses[i][h_i, 0] + dx * c - dy * s
            poses[i][s_i, 1] = poses[i][h_i, 1] + dx * s + dy * c

    rep = analyze_pose_sequence(
        poses, ts, fps=20.0, exercise_id="squat",
        video_meta={"world_poses": [p.copy() for p in poses]},
    )
    assert rep["schema_version"] == "1.2"
    assert "world_poses" not in rep["meta"]
    assert rep["summary"]["best_rep_num"] == 1
    assert len(rep["curves"]["best_rep_primary"]) == 51
    assert rep["summary"]["consistency_pct"] is not None
    assert any(iss["code"] == "squat_hips_rise_early" for iss in rep["issues"])
    assert any("lin_vel_torso_s" in x for x in rep["fatigue"]["per_rep_fatigue"])
    json.dumps(rep)

