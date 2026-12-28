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


def test_cable_row_vs_bicep_curl_variants():
    from kinetika import landmarks as lm
    from kinetika.sample_data import _pose_cable_row

    def seq_from_builder(fn, reps=2, fps=20.0):
        poses, ts, t, dt = [], [], 0.0, 1.0 / fps
        for _ in range(6):
            poses.append(fn(0.0)); ts.append(t); t += dt
        for _ in range(reps):
            for k in range(int(2.2 * fps)):
                u = k / max(int(2.2 * fps) - 1, 1)
                s = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
                poses.append(fn(float(s))); ts.append(t); t += dt
            for _ in range(4):
                poses.append(fn(0.0)); ts.append(t); t += dt
        return poses, ts

    # 1. Remo en polea sentado ideal -> cable_row (no curl, sin penalizar torso erguido)
    p_seat, t_seat = seq_from_builder(lambda s: _pose_cable_row(s, faulty=False, seated=True))
    r_seat = analyze_pose_sequence(p_seat, t_seat, fps=20.0, exercise_id="auto")
    assert r_seat["exercise"]["id"] == "cable_row", r_seat["exercise"]
    assert r_seat["summary"]["form_score"] >= 85.0
    assert r_seat["summary"]["valid_reps"] >= 2
    assert all(i["code"] != "row_too_upright" for i in r_seat["issues"])

    # 2. Remo en polea sentado con balanceo y tirón corto -> sigue siendo cable_row
    p_fault, t_fault = seq_from_builder(lambda s: _pose_cable_row(s, faulty=True, seated=True))
    r_fault = analyze_pose_sequence(p_fault, t_fault, fps=20.0, exercise_id="auto")
    assert r_fault["exercise"]["id"] == "cable_row", r_fault["exercise"]
    assert any(i["code"] in ("crow_torso_swing", "crow_low_shoulder_ext", "crow_short_pull") for i in r_fault["issues"])

    # 3. Remo en polea de pie -> cable_row
    p_stand, t_stand = seq_from_builder(lambda s: _pose_cable_row(s, faulty=False, seated=False))
    r_stand = analyze_pose_sequence(p_stand, t_stand, fps=20.0, exercise_id="auto")
    assert r_stand["exercise"]["id"] == "cable_row", r_stand["exercise"]

    # 4. Remo en polea mirando al lado contrario (espejado en X) -> cable_row
    p_flip = [p.copy() for p in p_seat]
    for p in p_flip:
        p[:, 0] = 1.0 - p[:, 0]
    r_flip = analyze_pose_sequence(p_flip, t_seat, fps=20.0, exercise_id="auto")
    assert r_flip["exercise"]["id"] == "cable_row", r_flip["exercise"]

    # 5. Remo en polea oblicuo/frontal con profundidad en Z 3D -> cable_row
    p_2d_obl, w_obl = [], []
    for p in p_seat:
        # En cámara frontal/oblicua: x se comprime (15%), z conserva la profundidad del tirón
        w = p.copy()
        w[:, 2] = p[:, 0] - p[lm.RIGHT_HIP, 0]
        w[:, 0] = (p[:, 0] - p[lm.RIGHT_HIP, 0]) * 0.18
        p2 = p.copy()
        sh_cx = 0.50
        p2[lm.LEFT_SHOULDER, 0] = sh_cx - 0.08
        p2[lm.RIGHT_SHOULDER, 0] = sh_cx + 0.08
        p2[lm.LEFT_HIP, 0] = sh_cx - 0.06
        p2[lm.RIGHT_HIP, 0] = sh_cx + 0.06
        for j in (lm.LEFT_ELBOW, lm.LEFT_WRIST):
            p2[j, 0] = p2[lm.LEFT_SHOULDER, 0] + (p[j, 0] - p[lm.LEFT_SHOULDER, 0]) * 0.15
        for j in (lm.RIGHT_ELBOW, lm.RIGHT_WRIST):
            p2[j, 0] = p2[lm.RIGHT_SHOULDER, 0] + (p[j, 0] - p[lm.RIGHT_SHOULDER, 0]) * 0.15
        p_2d_obl.append(p2)
        w_obl.append(w)
    r_obl = analyze_pose_sequence(p_2d_obl, t_seat, fps=20.0, exercise_id="auto", video_meta={"world_poses": w_obl})
    assert r_obl["exercise"]["id"] == "cable_row", r_obl["exercise"]

    # 6. Remo con polea baja (brazos empiezan inclinados abajo ~40° en vez de horizontal) -> cable_row
    def low_cable_row(s):
        p = _pose_cable_row(s, faulty=False, seated=True)
        # Rotar húmero/antebrazo hacia abajo: 132° -> 195°
        import math
        sh = p[lm.RIGHT_SHOULDER]
        ang_u = math.radians(132.0 + 63.0 * s)
        ang_f = math.radians(118.0 - 20.0 * s)
        for s_i, e_i, w_i in ((lm.RIGHT_SHOULDER, lm.RIGHT_ELBOW, lm.RIGHT_WRIST), (lm.LEFT_SHOULDER, lm.LEFT_ELBOW, lm.LEFT_WRIST)):
            sp = p[s_i]
            p[e_i, 0] = sp[0] + math.sin(ang_u) * 0.145
            p[e_i, 1] = sp[1] - math.cos(ang_u) * 0.145
            p[w_i, 0] = p[e_i, 0] + math.sin(ang_f) * 0.138
            p[w_i, 1] = p[e_i, 1] - math.cos(ang_f) * 0.138
        return p
    p_low, t_low = seq_from_builder(low_cable_row)
    r_low = analyze_pose_sequence(p_low, t_low, fps=20.0, exercise_id="auto")
    assert r_low["exercise"]["id"] == "cable_row", r_low["exercise"]

    # 7. Curl de bíceps (estricto y con trampa) -> bicep_curl (no confundir con cable_row)
    for is_faulty in (False, True):
        curl = generate_demo_report("bicep_curl", faulty=is_faulty, reps=2, fps=20.0)
        cp = [np.array(f["landmarks"], dtype=np.float64) for f in curl["frames"]]
        ct = [f["t"] for f in curl["frames"]]
        rc = analyze_pose_sequence(cp, ct, fps=20.0, exercise_id="auto")
        assert rc["exercise"]["id"] == "bicep_curl", (is_faulty, rc["exercise"])

    # 8. Remo inclinado -> row (no cable_row ni bicep_curl)
    brow = generate_demo_report("row", faulty=False, reps=2, fps=20.0)
    bp = [np.array(f["landmarks"], dtype=np.float64) for f in brow["frames"]]
    bt = [f["t"] for f in brow["frames"]]
    rb = analyze_pose_sequence(bp, bt, fps=20.0, exercise_id="auto")
    assert rb["exercise"]["id"] == "row", rb["exercise"]


def test_hip_thrust_ideal_faulty_and_autodetect():
    import json

    ideal = generate_demo_report("hip_thrust", faulty=False, reps=3, fps=25.0)
    faulty = generate_demo_report("hip_thrust", faulty=True, reps=3, fps=25.0)
    assert ideal["exercise"]["id"] == "hip_thrust"
    assert ideal["summary"]["total_reps"] == 3
    assert ideal["summary"]["form_score"] >= 85.0
    assert ideal["summary"]["form_score"] > faulty["summary"]["form_score"] + 15
    assert any(m["muscle_id"] == "glutes" and m["role"] == "primary" for m in ideal["muscles"])
    assert any(i["code"] in ("ht_incomplete_lockout", "ht_shin_tilt") for i in faulty["issues"])
    md = render_markdown_report(ideal)
    assert "Hip thrust" in md
    json.dumps(ideal)

    # Auto-detección ideal, con errores y espejado hacia el otro lado
    for seq_rep in (ideal, faulty):
        poses = [np.array(f["landmarks"], dtype=np.float64) for f in seq_rep["frames"]]
        ts = [f["t"] for f in seq_rep["frames"]]
        auto = analyze_pose_sequence(poses, ts, fps=25.0, exercise_id="auto")
        assert auto["exercise"]["id"] == "hip_thrust", auto["exercise"]

    flipped = [np.array(f["landmarks"], dtype=np.float64) for f in ideal["frames"]]
    for p in flipped:
        p[:, 0] = 1.0 - p[:, 0]
    auto_flip = analyze_pose_sequence(flipped, [f["t"] for f in ideal["frames"]], fps=25.0, exercise_id="auto")
    assert auto_flip["exercise"]["id"] == "hip_thrust", auto_flip["exercise"]


def test_aspect_ratio_9_16_and_16_9():
    import math
    from kinetika import landmarks as lm
    from kinetika.geometry import compute_frame_angles
    from kinetika.kinematics_refiner import refine_pose_sequence

    for w, h in ((1080, 1920), (1280, 720)):
        aspect = w / h
        p = np.zeros((33, 4), dtype=np.float64)
        p[:, 3] = 0.96
        # Definir puntos en espacio isotrópico (altura = 1.0, ancho = aspect)
        def set_iso(idx, u, v):
            p[idx, 0] = u / aspect + 0.5
            p[idx, 1] = v + 0.5

        # Torso inclinado exactamente 45° respecto a la vertical
        set_iso(lm.LEFT_HIP, 0.0, 0.0)
        set_iso(lm.RIGHT_HIP, 0.0, 0.0)
        set_iso(lm.LEFT_SHOULDER, 0.2 * math.sin(math.radians(45)), -0.2 * math.cos(math.radians(45)))
        set_iso(lm.RIGHT_SHOULDER, 0.2 * math.sin(math.radians(45)), -0.2 * math.cos(math.radians(45)))
        # Rodilla doblada exactamente 90° (muslo horizontal, tibia vertical)
        set_iso(lm.LEFT_KNEE, 0.2, 0.0)
        set_iso(lm.RIGHT_KNEE, 0.2, 0.0)
        set_iso(lm.LEFT_ANKLE, 0.2, 0.2)
        set_iso(lm.RIGHT_ANKLE, 0.2, 0.2)
        set_iso(lm.LEFT_FOOT_INDEX, 0.28, 0.2)
        set_iso(lm.RIGHT_FOOT_INDEX, 0.28, 0.2)

        ang = compute_frame_angles(p, aspect=aspect, roll_deg=0.0)
        assert abs(ang["knee"] - 90.0) < 1.0, (w, h, ang["knee"])
        assert abs(ang["torso_tilt"] - 45.0) < 1.0, (w, h, ang["torso_tilt"])

        # Longitud calibrada de húmero horizontal == vertical en refine_pose_sequence
        seq = []
        for i in range(10):
            pf = p.copy()
            set_iso_f = lambda idx, u, v: pf.__setitem__(idx, [u / aspect + 0.5, v + 0.5, 0.0, 0.96])
            set_iso_f(lm.LEFT_ELBOW, 0.15 if i % 2 == 0 else 0.0, 0.0 if i % 2 == 0 else 0.15)
            set_iso_f(lm.RIGHT_ELBOW, 0.15 if i % 2 == 0 else 0.0, 0.0 if i % 2 == 0 else 0.15)
            pf[lm.LEFT_SHOULDER, :2] = [0.5, 0.5]
            pf[lm.RIGHT_SHOULDER, :2] = [0.5, 0.5]
            seq.append(pf)
        _, _, stats = refine_pose_sequence(seq, fps=20.0, aspect=aspect)
        assert abs(stats["aspect_used"] - aspect) < 1e-3
        assert abs(stats["calibrated_lengths"]["upper_arm"] - 0.15) < 0.015


def test_wall_line_roll_estimator():
    import cv2
    from kinetika.camera_calibration import estimate_roll_from_image_bgr

    for target_deg in (11.0, -8.0):
        img = np.full((240, 320, 3), 28, dtype=np.uint8)
        for x in (50, 110, 210, 270):
            cv2.rectangle(img, (x, 10), (x + 12, 230), (225, 225, 225), -1)
        M = cv2.getRotationMatrix2D((160, 120), -target_deg, 1.0)
        # En cv2 ángulo negativo rota en sentido horario (el suelo cae a la derecha: +target_deg)
        rot = cv2.warpAffine(img, M, (320, 240), borderValue=(28, 28, 28))
        roll_est, conf = estimate_roll_from_image_bgr([rot])
        assert conf >= 0.40, (target_deg, roll_est, conf)
        assert abs(roll_est - target_deg) <= 1.5, (target_deg, roll_est, conf)

    flat = np.full((180, 240, 3), 50, dtype=np.uint8)
    roll0, conf0 = estimate_roll_from_image_bgr([flat])
    assert roll0 == 0.0 and conf0 == 0.0


def test_feet_roll_and_leveled_angles():
    import json
    import math
    from kinetika import landmarks as lm
    from kinetika.camera_calibration import estimate_roll_from_feet, estimate_camera_context
    from kinetika.geometry import compute_frame_angles

    # Persona de pie vista frontal, rotada +10° en espacio isotrópico 9:16
    aspect = 1080 / 1920
    tilt_deg = 10.0
    rad = math.radians(tilt_deg)
    c, s = math.cos(rad), math.sin(rad)

    def make_upright_tilted(roll_r):
        p = np.zeros((33, 4), dtype=np.float64)
        p[:, 3] = 0.96
        iso_pts = {
            lm.LEFT_SHOULDER: (-0.11, -0.25),
            lm.RIGHT_SHOULDER: (0.11, -0.25),
            lm.LEFT_HIP: (-0.08, 0.0),
            lm.RIGHT_HIP: (0.08, 0.0),
            lm.LEFT_KNEE: (-0.08, 0.19),
            lm.RIGHT_KNEE: (0.08, 0.19),
            lm.LEFT_ANKLE: (-0.09, 0.37),
            lm.RIGHT_ANKLE: (0.09, 0.37),
            lm.LEFT_HEEL: (-0.11, 0.39),
            lm.RIGHT_HEEL: (0.07, 0.39),
            lm.LEFT_FOOT_INDEX: (-0.03, 0.39),
            lm.RIGHT_FOOT_INDEX: (0.15, 0.39),
            lm.LEFT_ELBOW: (-0.13, -0.09),
            lm.RIGHT_ELBOW: (0.13, -0.09),
            lm.LEFT_WRIST: (-0.13, 0.05),
            lm.RIGHT_WRIST: (0.13, 0.05),
            lm.NOSE: (0.0, -0.35),
        }
        cc, ss = math.cos(roll_r), math.sin(roll_r)
        for idx, (u0, v0) in iso_pts.items():
            # Rotar imagen +roll_deg (suelo cae hacia derecha): u = u0*c - v0*s, v = u0*s + v0*c
            u = u0 * cc - v0 * ss
            v = u0 * ss + v0 * cc
            p[idx, 0] = u / aspect + 0.5
            p[idx, 1] = v + 0.5
        return p

    seq = [make_upright_tilted(rad) for _ in range(18)]
    ts = [i * 0.05 for i in range(18)]
    feet_roll, conf, floor_v = estimate_roll_from_feet(seq, aspect=aspect)
    assert conf >= 0.45, (feet_roll, conf)
    assert abs(feet_roll - tilt_deg) <= 1.5, (feet_roll, conf)
    assert floor_v is not None

    ang_unleveled = compute_frame_angles(seq[0], aspect=aspect, roll_deg=0.0)
    ang_leveled = compute_frame_angles(seq[0], aspect=aspect, roll_deg=feet_roll)
    assert ang_unleveled["torso_tilt"] > 8.5
    assert ang_leveled["torso_tilt"] < 1.5

    # Manual override prevalece sobre detección automática
    cam_ctx = estimate_camera_context(seq, width=1080, height=1920, wall_roll_deg=10.5, wall_conf=0.8, manual_roll_deg=-4.0)
    assert cam_ctx["roll_source"] == "manual"
    assert cam_ctx["roll_deg"] == -4.0

    rep = analyze_pose_sequence(
        seq, ts, fps=20.0, exercise_id="squat",
        video_meta={"width": 1080, "height": 1920, "is_demo": False},
    )
    assert "camera" in rep["meta"]
    assert abs(rep["meta"]["camera"]["roll_deg"] - tilt_deg) <= 1.5
    json.dumps(rep)


def test_oblique_view_3d_torso_tilt_and_pitch():
    import math
    from kinetika import landmarks as lm
    from kinetika.camera_calibration import estimate_azimuth_and_pitch
    from kinetika.geometry import compute_frame_angles

    # Sentadilla en vista oblicua 45° con tronco inclinado 35° en el plano sagital
    yaw = math.radians(45.0)
    lean = math.radians(35.0)
    pitch_true = -10.0  # Cámara elevada mirando hacia abajo 10°
    phi = math.radians(-pitch_true)  # +10°

    def make_world(torso_lean_rad, knee_straight=False):
        wp = np.zeros((33, 4), dtype=np.float64)
        wp[:, 3] = 0.96
        # Persona en coords mundo (+Y abajo, +Z profundidad, hombros separados en X)
        hip_w = np.array([0.0, 0.0, 0.0])
        sh_w = np.array([0.0, -0.5 * math.cos(torso_lean_rad), -0.5 * math.sin(torso_lean_rad)])
        sh_half = np.array([0.19, 0.0, 0.0])
        hip_half = np.array([0.11, 0.0, 0.0])
        kn_off = np.array([0.0, 0.42, 0.0]) if knee_straight else np.array([0.0, 0.22, -0.35])
        an_off = np.array([0.0, 0.84, 0.0]) if knee_straight else np.array([0.0, 0.62, -0.18])
        pts = {
            lm.LEFT_SHOULDER: sh_w + sh_half,
            lm.RIGHT_SHOULDER: sh_w - sh_half,
            lm.LEFT_HIP: hip_w + hip_half,
            lm.RIGHT_HIP: hip_w - hip_half,
            lm.LEFT_KNEE: hip_w + hip_half + kn_off,
            lm.RIGHT_KNEE: hip_w - hip_half + kn_off,
            lm.LEFT_ANKLE: hip_w + hip_half + an_off,
            lm.RIGHT_ANKLE: hip_w - hip_half + an_off,
        }
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(phi), math.sin(phi)
        p2d = np.zeros((33, 4), dtype=np.float64)
        p2d[:, 3] = 0.96
        for idx, v in pts.items():
            # Rotar yaw alrededor de Y
            x1 = v[0] * cy + v[2] * sy
            z1 = -v[0] * sy + v[2] * cy
            y1 = v[1]
            # Rotar cámara elevada mirando abajo (Y_c = cos*y - sin*z, Z_c = sin*y + cos*z)
            yc = y1 * cp - z1 * sp
            zc = y1 * sp + z1 * cp
            wp[idx, :3] = [x1, yc, zc]
            p2d[idx, :3] = [x1 * 0.45 + 0.5, yc * 0.45 + 0.5, zc]
        return p2d, wp

    # Frames erguidos para estimar pitch de forma segura
    upright_pairs = [make_world(0.0, knee_straight=True) for _ in range(10)]
    az, pt, vp = estimate_azimuth_and_pitch(
        [x[0] for x in upright_pairs],
        [x[1] for x in upright_pairs],
        aspect=1.0,
        roll_deg=0.0,
    )
    assert vp == "oblicua", (az, pt, vp)
    assert 40.0 <= az <= 50.0, az
    assert abs(pt - pitch_true) <= 1.5, (pt, pitch_true)

    # Pose oblicua inclinada 35° usando el pitch nivelado
    p2d_s, wp_s = make_world(lean, knee_straight=False)
    ang = compute_frame_angles(p2d_s, world_pose=wp_s, aspect=1.0, roll_deg=0.0, pitch_deg=pt)
    assert abs(ang["torso_tilt"] - 35.0) <= 5.5, ang["torso_tilt"]

    # En vista puramente frontal (yaw=0), una inclinación hacia cámara NO debe confundirse con pitch
    yaw_save = yaw
    yaw = 0.0
    front_pairs = [make_world(math.radians(14.0), knee_straight=True) for _ in range(10)]
    yaw = yaw_save
    az_f, pt_f, vp_f = estimate_azimuth_and_pitch(
        [x[0] for x in front_pairs],
        [x[1] for x in front_pairs],
        aspect=1.0,
        roll_deg=0.0,
    )
    assert vp_f == "frontal", (az_f, pt_f, vp_f)
    assert pt_f == 0.0, pt_f


def test_subject_tracker_dedup_and_tracklet_stitching():
    from kinetika.subject_tracker import select_primary_subject

    ht = generate_demo_report("hip_thrust", faulty=False, reps=2, fps=20.0)
    main_poses = [np.array(f["landmarks"], dtype=np.float64) for f in ht["frames"]]
    n = len(main_poses)

    candidates = []
    for i, p in enumerate(main_poses):
        # Persona pequeña fija en el fondo arriba-derecha (área > 0.012)
        bg = p.copy()
        bg[:, 0] = bg[:, 0] * 0.36 + 0.62
        bg[:, 1] = bg[:, 1] * 0.42 + 0.04
        frame_cands = [bg]
        # Simular una breve oclusión de 22 frames (> max_gap=18) en mitad del vídeo
        if not (n // 2 - 11 <= i < n // 2 + 11):
            frame_cands.append(p)
            # En algunos frames añadir una caja duplicada casi solapada (como queries secundarias)
            if i % 15 == 0:
                dup = p.copy()
                dup[:, 0] += 0.015
                dup[:, 3] *= 0.7
                frame_cands.append(dup)
        candidates.append(frame_cands)

    isolated, stats = select_primary_subject(candidates)
    # Debe unir ambos fragmentos del sujeto principal tras la oclusión y descartar fondo y duplicados
    expected_present = n - 22
    actual_present = sum(1 for x in isolated if x is not None)
    assert actual_present == expected_present, (actual_present, expected_present, stats)
    assert stats["distractor_people_count"] == 1
    assert stats["winner_persistence_pct"] >= round((expected_present / n) * 100.0, 1) - 0.2


def test_vivagym_catalog_and_new_exercises():
    from kinetika.exercises import EXERCISE_GROUPS, get_exercise_catalog

    valid_muscles = {
        "quads", "glutes", "hamstrings", "calves", "core", "lower_back",
        "upper_back", "lats", "chest", "front_delt", "side_delt", "rear_delt",
        "biceps", "triceps", "forearms", "traps",
    }
    catalog = get_exercise_catalog()
    assert len(catalog) == 65
    assert len(EXERCISE_GROUPS) == 8
    groups_seen = {item["group_es"] for item in catalog}
    assert groups_seen == set(EXERCISE_GROUPS)

    for item in catalog:
        assert item["overlay_mode"] in ("upper", "lower", "ankle")
        assert len(item["muscles"]) >= 1
        for m in item["muscles"]:
            assert m["muscle_id"] in valid_muscles, (item["id"], m["muscle_id"])

    # Verificar análisis con ejercicios nuevos (prensa, press inclinado, extensión cuádriceps, gemelos, tríceps y plancha)
    sq = generate_demo_report("squat", faulty=False, reps=2, fps=20.0)
    poses = [np.array(f["landmarks"], dtype=np.float64) for f in sq["frames"]]
    ts = [f["t"] for f in sq["frames"]]
    for ex_id in ("incline_db_press", "leg_press", "leg_extension", "calf_raise_standing", "tricep_pushdown", "hip_abduction", "plank"):
        rep = analyze_pose_sequence(poses, ts, fps=20.0, exercise_id=ex_id)
        assert rep["exercise"]["id"] == ex_id
        assert rep["exercise"]["group_es"] in EXERCISE_GROUPS
        assert rep["exercise"]["overlay_mode"] in ("upper", "lower", "ankle")
        assert len(rep["curves"]["ideal_primary"]) == 51
        if ex_id == "plank":
            assert rep["exercise"]["isometric"] is True
            assert rep["summary"]["total_reps"] == 0
            assert 25.0 <= rep["summary"]["form_score"] <= 100.0






