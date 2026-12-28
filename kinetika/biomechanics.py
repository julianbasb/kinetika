"""Motor de análisis biomecánico: segmentación de repeticiones, métricas, comparación ideal y mapa muscular."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .exercises import (
    EXERCISES,
    ExerciseSpec,
    FaultCheckResult,
    auto_detect_exercise_detailed,
    ideal_primary_curve,
    ideal_secondary_curve,
)
from .fatigue import estimate_proximity_to_failure
from .geometry import compute_bilateral_symmetry, compute_frame_angles, compute_view_plane


def _smooth_signal(values: np.ndarray, fps: float) -> np.ndarray:
    if len(values) < 7:
        return values.copy()
    win = max(5, int(round(fps * 0.28)) | 1)  # ventana impar ~0.28 s
    win = min(win, len(values) if len(values) % 2 == 1 else len(values) - 1)
    if win < 5:
        return values.copy()
    return savgol_filter(values, window_length=win, polyorder=2)


def _segment_reps(
    signal: np.ndarray,
    timestamps: np.ndarray,
    spec: ExerciseSpec,
    fps: float,
) -> List[Tuple[int, int, int]]:
    """
    Detecta repeticiones como tríos (start_idx, peak_idx, end_idx).
    Para 'decreasing', peak_idx es el valle (ángulo mínimo, p.ej. fondo de sentadilla).
    Para 'increasing', peak_idx es el máximo (p.ej. brazo arriba en elevación lateral o press militar).
    """
    n = len(signal)
    if n < 10:
        return []

    sig = signal.copy()
    if spec.phase_direction == "increasing":
        work = sig  # queremos encontrar máximos
    else:
        work = -sig  # invertimos para buscar mínimos como picos

    if getattr(spec, "isometric", False):
        return []
    prominence = (
        max(0.12, spec.min_rom_for_rep * 0.55)
        if spec.min_rom_for_rep < 28.0
        else max(16.0, spec.min_rom_for_rep * 0.58)
    )
    min_dist = max(8, int(round(fps * 0.9)))
    peaks, _ = find_peaks(work, prominence=prominence, distance=min_dist)

    if len(peaks) == 0:
        # Fallback: comprobar si hay una única repetición clara aunque esté pegada al borde
        global_peak = int(np.argmax(work))
        left_min = float(np.min(work[: global_peak + 1])) if global_peak > 0 else float(work[0])
        right_min = float(np.min(work[global_peak:])) if global_peak < n - 1 else float(work[-1])
        rom = min(float(work[global_peak]) - left_min, float(work[global_peak]) - right_min)
        if rom >= spec.min_rom_for_rep:
            peaks = np.array([global_peak])
        else:
            return []

    # Localizar los extremos de inicio/fin (valles en 'work') entre picos
    reps: List[Tuple[int, int, int]] = []
    for i, pk in enumerate(peaks):
        search_left = 0 if i == 0 else int(peaks[i - 1])
        search_right = n - 1 if i == len(peaks) - 1 else int(peaks[i + 1])

        start_idx = int(search_left + int(np.argmin(work[search_left : pk + 1])))
        end_idx = int(pk + int(np.argmin(work[pk : search_right + 1])))

        rom_down = float(abs(sig[start_idx] - sig[pk]))
        rom_up = float(abs(sig[end_idx] - sig[pk]))
        dur = float(timestamps[end_idx] - timestamps[start_idx])
        if min(rom_down, rom_up) >= spec.min_rom_for_rep * 0.72 and max(rom_down, rom_up) >= spec.min_rom_for_rep and dur >= 0.75:
            reps.append((int(start_idx), int(pk), int(end_idx)))

    return reps


def _depth_percent(spec: ExerciseSpec, peak_angle: float, start_angle: float) -> float:
    """Porcentaje de profundidad o recorrido alcanzado respecto al ideal (0..115%)."""
    target_rom = abs(spec.peak_angle_ideal - spec.start_angle_ideal)
    if target_rom < 1e-5:
        return 0.0
    if spec.phase_direction == "decreasing":
        actual_rom = max(0.0, start_angle - peak_angle)
    else:
        actual_rom = max(0.0, peak_angle - start_angle)
    return float(np.clip((actual_rom / target_rom) * 100.0, 0.0, 118.0))


def _resample_curve(values: List[float], target_len: int = 51) -> List[float]:
    if not values:
        return [0.0] * target_len
    if len(values) == 1:
        return [round(float(values[0]), 2)] * target_len
    xs_old = np.linspace(0.0, 1.0, len(values))
    xs_new = np.linspace(0.0, 1.0, target_len)
    out = np.interp(xs_new, xs_old, np.asarray(values, dtype=np.float64))
    return [round(float(v), 2) for v in out]


def _classify_phase(frame_idx: int, reps: List[Tuple[int, int, int]], spec: ExerciseSpec) -> Tuple[str, Optional[int]]:
    """Asigna etiqueta de fase y número de repetición (1-indexed) a cada frame."""
    for rep_num, (s, p, e) in enumerate(reps, start=1):
        if s <= frame_idx <= e:
            span_down = max(p - s, 1)
            span_up = max(e - p, 1)
            if abs(frame_idx - p) <= max(1, int(round(min(span_down, span_up) * 0.14))):
                label = "Fondo / Pausa" if spec.phase_direction == "decreasing" else "Pico de contracción"
                return label, rep_num
            if frame_idx < p:
                return ("Excéntrica (bajada)" if spec.phase_direction == "decreasing" else "Concéntrica (subida)"), rep_num
            return ("Concéntrica (subida)" if spec.phase_direction == "decreasing" else "Excéntrica (bajada)"), rep_num
    return "Preparación", None


def _estimate_muscles(
    spec: ExerciseSpec,
    avg_depth_pct: float,
    all_faults: List[FaultCheckResult],
    form_score: float,
) -> List[Dict]:
    """
    Estimación biomecánica (NO electromiográfica/médica) del estímulo en músculos objetivo
    y sobrecarga compensatoria en base a rango de movimiento, profundidad y errores detectados.
    """
    depth_factor = float(np.clip(avg_depth_pct / 100.0, 0.25, 1.05))
    quality_factor = float(np.clip(0.55 + (form_score / 100.0) * 0.45, 0.45, 1.0))

    comp_map: Dict[str, float] = {}
    for f in all_faults:
        for mid, val in f.compensatory_muscles.items():
            comp_map[mid] = comp_map.get(mid, 0.0) + val

    MUSCLE_NAMES = {
        "quads": "Cuádriceps",
        "glutes": "Glúteo mayor",
        "hamstrings": "Isquiotibiales",
        "calves": "Gemelos / Sóleo",
        "core": "Core / Abdomen",
        "lower_back": "Zona lumbar / Erectores",
        "upper_back": "Espalda media / Romboides",
        "lats": "Dorsal ancho",
        "chest": "Pectoral mayor",
        "front_delt": "Deltoides anterior",
        "side_delt": "Deltoides lateral",
        "rear_delt": "Deltoides posterior",
        "biceps": "Bíceps braquial",
        "triceps": "Tríceps",
        "forearms": "Antebrazo",
        "traps": "Trapecio superior",
    }

    seen = set()
    items: List[Dict] = []
    for m in spec.muscles:
        seen.add(m.muscle_id)
        raw_act = m.base_weight * 100.0 * depth_factor * quality_factor
        comp_delta = comp_map.get(m.muscle_id, 0.0)
        # Si un estabilizador/sinergista recibe compensación, reflejarlo claramente
        if comp_delta > 0:
            raw_act = min(100.0, raw_act + comp_delta * 45.0)
            status = "overload" if comp_delta >= 0.30 else "active"
        elif comp_delta < 0:
            raw_act = max(15.0, raw_act + comp_delta * 40.0)
            status = "under"
        else:
            status = "optimal" if raw_act >= (68 if m.role == "primary" else 42) else "under"

        items.append({
            "muscle_id": m.muscle_id,
            "name_es": m.name_es,
            "role": m.role,
            "activation_pct": round(float(np.clip(raw_act, 0.0, 100.0)), 1),
            "status": status,
            "is_compensatory": comp_delta >= 0.20,
        })

    # Añadir músculos compensatorios que no estaban en la lista objetivo
    for mid, comp_val in comp_map.items():
        if mid in seen or comp_val <= 0.05:
            continue
        items.append({
            "muscle_id": mid,
            "name_es": MUSCLE_NAMES.get(mid, mid),
            "role": "compensatory",
            "activation_pct": round(float(np.clip(comp_val * 95.0, 10.0, 95.0)), 1),
            "status": "overload" if comp_val >= 0.28 else "active",
            "is_compensatory": True,
        })

    return items


def analyze_pose_sequence(
    landmarks_seq: List[np.ndarray],
    timestamps: List[float],
    fps: float,
    exercise_id: str = "auto",
    video_meta: Optional[Dict] = None,
) -> Dict:
    """
    Ejecuta el análisis biomecánico completo sobre una secuencia de poses (N, 33, 4).
    Aprovecha 'world_poses' (3D) y 'reconstructed_joints' si vienen en video_meta.
    """
    if not landmarks_seq:
        raise ValueError("No se detectaron poses válidas en el vídeo.")

    meta_in = video_meta or {}
    world_poses = meta_in.get("world_poses") or [None] * len(landmarks_seq)
    recon_list = meta_in.get("reconstructed_joints") or [[] for _ in landmarks_seq]

    # Respetar coords isotrópicas para demos sintéticas; para vídeos reales usar width / height
    is_demo = bool(meta_in.get("is_demo", False))
    has_dims = ("width" in meta_in and "height" in meta_in and not is_demo)
    width = int(meta_in.get("width", 1280))
    height = int(meta_in.get("height", 720))
    coords_iso = bool(meta_in.get("coords_isotropic", not has_dims))

    from .camera_calibration import estimate_camera_context, level_world_pose_3d
    cam_ctx = estimate_camera_context(
        landmarks_seq,
        world_poses=world_poses,
        width=width,
        height=height,
        wall_roll_deg=meta_in.get("wall_roll_deg"),
        wall_conf=float(meta_in.get("wall_conf", 0.0)),
        manual_roll_deg=meta_in.get("manual_roll_deg"),
        coords_isotropic=coords_iso,
    )
    asp = float(cam_ctx["aspect"])
    roll_deg = float(cam_ctx["roll_deg"])
    pitch_deg = float(cam_ctx["pitch_deg"])

    frames: List[Dict] = []
    for idx, (pose, ts) in enumerate(zip(landmarks_seq, timestamps)):
        wp = world_poses[idx] if idx < len(world_poses) else None
        wlp = level_world_pose_3d(wp, roll_deg=roll_deg, pitch_deg=pitch_deg) if wp is not None else None
        angles = compute_frame_angles(pose, world_pose=wp, aspect=asp, roll_deg=roll_deg, pitch_deg=pitch_deg)
        view = compute_view_plane(pose, aspect=asp, roll_deg=roll_deg, world_pose=wlp)
        sym = compute_bilateral_symmetry(angles, view)
        frames.append({
            "idx": idx,
            "t": round(float(ts), 4),
            "view_plane": view,
            "symmetry": round(sym, 1) if sym is not None else None,
            "angles": {k: round(float(v), 2) for k, v in angles.items()},
            "landmarks": [[round(float(v), 5) for v in row] for row in pose.tolist()],
            "reconstructed_joints": [int(j) for j in (recon_list[idx] if idx < len(recon_list) else [])],
            "phase": "Preparación",
            "rep": None,
            "fault_groups": [],
        })

    # Determinar ejercicio
    det_candidates: List[Dict] = []
    det_reasons: List[str] = []
    if exercise_id == "auto" or exercise_id not in EXERCISES:
        detected_id, det_conf, det_candidates, det_reasons = auto_detect_exercise_detailed(frames)
        spec = EXERCISES[detected_id]
        was_auto = True
    else:
        spec = EXERCISES[exercise_id]
        detected_id, det_conf = exercise_id, 1.0
        det_reasons = [f"Ejercicio seleccionado manualmente: {spec.name_es}."]
        was_auto = False

    # Señal principal suavizada para segmentar repeticiones
    ts_arr = np.asarray([f["t"] for f in frames], dtype=np.float64)
    raw_primary = np.asarray([f["angles"][spec.primary_angle] for f in frames], dtype=np.float64)
    raw_secondary = np.asarray([f["angles"][spec.secondary_angle] for f in frames], dtype=np.float64)
    smooth_primary = _smooth_signal(raw_primary, fps)

    rep_tuples = _segment_reps(smooth_primary, ts_arr, spec, fps)

    # Analizar cada repetición
    reps_out: List[Dict] = []
    all_faults: List[FaultCheckResult] = []
    resampled_primary_list: List[List[float]] = []
    resampled_secondary_list: List[List[float]] = []
    fault_frame_groups: Dict[int, set] = {}

    for rep_num, (s, p, e) in enumerate(rep_tuples, start=1):
        sub_frames = frames[s : e + 1]
        peak_angle = float(raw_primary[p])
        start_angle = float(max(raw_primary[s], raw_primary[e]) if spec.phase_direction == "decreasing" else min(raw_primary[s], raw_primary[e]))
        rom = abs(start_angle - peak_angle)
        depth_pct = _depth_percent(spec, peak_angle, start_angle)

        ecc_s = float(ts_arr[p] - ts_arr[s]) if spec.phase_direction == "decreasing" else float(ts_arr[e] - ts_arr[p])
        con_s = float(ts_arr[e] - ts_arr[p]) if spec.phase_direction == "decreasing" else float(ts_arr[p] - ts_arr[s])
        total_s = float(ts_arr[e] - ts_arr[s])

        sym_vals = [f["symmetry"] for f in sub_frames if f["symmetry"] is not None]
        rep_sym = float(np.mean(sym_vals)) if sym_vals else None

        rep_stats = {
            "rep": rep_num,
            "start_idx": s,
            "peak_idx": p,
            "end_idx": e,
            "peak_local_idx": p - s,
            "start_t": round(float(ts_arr[s]), 2),
            "peak_t": round(float(ts_arr[p]), 2),
            "end_t": round(float(ts_arr[e]), 2),
            "duration_s": round(total_s, 2),
            "eccentric_s": round(max(ecc_s, 0.1), 2),
            "concentric_s": round(max(con_s, 0.1), 2),
            "start_angle": round(start_angle, 1),
            "peak_angle": round(peak_angle, 1),
            "rom_deg": round(rom, 1),
            "depth_pct": round(depth_pct, 1),
            "symmetry_pct": round(rep_sym, 1) if rep_sym is not None else None,
        }

        rep_faults: List[FaultCheckResult] = []
        if spec.check_rep_fn is not None:
            rep_faults = spec.check_rep_fn(rep_stats, sub_frames)

        penalty = sum(fl.penalty for fl in rep_faults)
        rep_score = float(np.clip(100.0 - penalty, 18.0, 100.0))
        rep_stats["form_score"] = round(rep_score, 1)
        rep_stats["valid"] = rep_score >= 70.0 and depth_pct >= 72.0
        rep_stats["faults"] = [
            {
                "code": fl.code,
                "title_es": fl.title_es,
                "detail_es": fl.detail_es,
                "cue_es": fl.cue_es,
                "severity": fl.severity,
                "body_groups": fl.body_groups,
                "t": rep_stats["peak_t"],
                "rep": rep_num,
            }
            for fl in rep_faults
        ]

        # Marcar grupos del esqueleto con alerta durante la repetición
        bad_groups = set()
        for fl in rep_faults:
            for g in fl.body_groups:
                bad_groups.add(g)
        if bad_groups:
            win_lo = max(s, p - max(2, int((p - s) * 0.45)))
            win_hi = min(e, p + max(2, int((e - p) * 0.45)))
            for fi in range(win_lo, win_hi + 1):
                fault_frame_groups.setdefault(fi, set()).update(bad_groups)

        # Curvas normalizadas a 0..100% de la repetición para comparar contra el ideal
        resampled_primary_list.append(_resample_curve([float(v) for v in raw_primary[s : e + 1]], 51))
        resampled_secondary_list.append(_resample_curve([float(v) for v in raw_secondary[s : e + 1]], 51))

        reps_out.append(rep_stats)
        all_faults.extend(rep_faults)

    # Asignar fase, rep y grupos con error a cada frame
    for i, f in enumerate(frames):
        phase, rep_num = _classify_phase(i, rep_tuples, spec)
        f["phase"] = phase
        f["rep"] = rep_num
        f["fault_groups"] = sorted(fault_frame_groups.get(i, set()))

    # Métricas globales
    view_counts = {"frontal": 0, "oblicua": 0, "lateral": 0}
    for f in frames:
        vp = f.get("view_plane", "lateral")
        view_counts[vp] = view_counts.get(vp, 0) + 1
    dominant_view = max(view_counts, key=view_counts.get)

    all_syms = [] if cam_ctx["view_plane"] == "lateral" else [f["symmetry"] for f in frames if f["symmetry"] is not None]
    avg_symmetry = round(float(np.mean(all_syms)), 1) if all_syms else None

    is_iso = bool(getattr(spec, "isometric", False))
    if reps_out:
        avg_form = round(float(np.mean([r["form_score"] for r in reps_out])), 1)
        avg_depth = round(float(np.mean([r["depth_pct"] for r in reps_out])), 1)
        avg_rom = round(float(np.mean([r["rom_deg"] for r in reps_out])), 1)
        avg_ecc = round(float(np.mean([r["eccentric_s"] for r in reps_out])), 2)
        avg_con = round(float(np.mean([r["concentric_s"] for r in reps_out])), 2)
        valid_reps = sum(1 for r in reps_out if r["valid"])
        actual_curve_mean = [
            round(float(np.mean([c[idx] for c in resampled_primary_list])), 2)
            for idx in range(51)
        ]
        actual_sec_mean = [
            round(float(np.mean([c[idx] for c in resampled_secondary_list])), 2)
            for idx in range(51)
        ]
    elif is_iso:
        plank_vals = [float(f["angles"].get("plank", 175.0)) for f in frames]
        avg_dev = float(np.mean([abs(178.0 - v) for v in plank_vals])) if plank_vals else 0.0
        avg_form = round(float(np.clip(100.0 - max(0.0, avg_dev - 5.0) * 2.5, 25.0, 100.0)), 1)
        avg_depth = 100.0
        avg_rom = round(float(max(raw_primary) - min(raw_primary)), 1) if len(raw_primary) else 0.0
        avg_ecc, avg_con = 0.0, 0.0
        valid_reps = 0
        actual_curve_mean = _resample_curve([float(v) for v in raw_primary], 51)
        actual_sec_mean = _resample_curve([float(v) for v in raw_secondary], 51)
    else:
        # Si es un clip muy corto o una sola postura estática
        peak_val = float(np.min(raw_primary) if spec.phase_direction == "decreasing" else np.max(raw_primary))
        start_val = float(np.max(raw_primary) if spec.phase_direction == "decreasing" else np.min(raw_primary))
        avg_depth = round(_depth_percent(spec, peak_val, start_val), 1)
        avg_rom = round(abs(start_val - peak_val), 1)
        avg_form = round(float(np.clip(50.0 + avg_depth * 0.35, 35.0, 88.0)), 1)
        avg_ecc, avg_con = 0.0, 0.0
        valid_reps = 0
        actual_curve_mean = _resample_curve([float(v) for v in raw_primary], 51)
        actual_sec_mean = _resample_curve([float(v) for v in raw_secondary], 51)

    ideal_prim = ideal_primary_curve(spec, 51)
    ideal_sec = ideal_secondary_curve(spec, 51)

    # Error medio cuadrático respecto a la curva ideal (RMSE en grados)
    rmse_primary = float(np.sqrt(np.mean((np.asarray(actual_curve_mean) - np.asarray(ideal_prim)) ** 2)))
    curve_match_pct = round(float(np.clip(100.0 - rmse_primary * 1.45, 0.0, 100.0)), 1)

    muscles = _estimate_muscles(spec, avg_depth, all_faults, avg_form)

    # Agregar incidencias únicas ordenadas por severidad y frecuencia
    grouped_faults: Dict[str, Dict] = {}
    for rep in reps_out:
        for fl in rep["faults"]:
            code = fl["code"]
            if code not in grouped_faults:
                grouped_faults[code] = {
                    **fl,
                    "count": 1,
                    "reps": [rep["rep"]],
                    "timestamps": [fl["t"]],
                }
            else:
                grouped_faults[code]["count"] += 1
                grouped_faults[code]["reps"].append(rep["rep"])
                grouped_faults[code]["timestamps"].append(fl["t"])

    issues = sorted(
        grouped_faults.values(),
        key=lambda x: (0 if x["severity"] == "error" else 1, -x["count"]),
    )

    if avg_form >= 85:
        verdict_label = "Forma excelente"
        verdict_tone = "good"
    elif avg_form >= 70:
        verdict_label = "Forma aceptable (con ajustes)"
        verdict_tone = "warning"
    else:
        verdict_label = "Forma a corregir"
        verdict_tone = "error"

    summary_note = (
        "Estimación biomecánica basada en geometría articular 2D/3D a partir del vídeo. "
        "Los porcentajes musculares indican reclutamiento estimado, no medición electromiográfica (EMG) clínica."
    )

    fatigue = estimate_proximity_to_failure(reps_out, frames, spec)

    # Plantilla personal "VS tu mejor repetición" (inspirado en powerpath-lift-analysis)
    best_rep_num: Optional[int] = None
    best_rep_curve: List[float] = []
    consistency_pct: Optional[float] = None
    if reps_out and len(resampled_primary_list) == len(reps_out):
        best_idx = max(
            range(len(reps_out)),
            key=lambda i: (reps_out[i]["form_score"], reps_out[i]["depth_pct"]),
        )
        best_rep_num = int(reps_out[best_idx]["rep"])
        best_rep_curve = resampled_primary_list[best_idx]
        if len(reps_out) >= 2:
            rmses_vs_best = [
                float(np.sqrt(np.mean((np.asarray(c) - np.asarray(best_rep_curve)) ** 2)))
                for i, c in enumerate(resampled_primary_list)
                if i != best_idx
            ]
            consistency_pct = round(float(np.clip(100.0 - float(np.mean(rmses_vs_best)) * 1.6, 0.0, 100.0)), 1)
        else:
            consistency_pct = 100.0

    return {
        "schema_version": "1.2",
        "meta": {
            "fps": round(float(fps), 2),
            "frame_count": len(frames),
            "duration_s": round(float(ts_arr[-1] - ts_arr[0]) if len(ts_arr) > 1 else 0.0, 2),
            "view_plane": cam_ctx["view_plane"],
            "source": meta_in.get("source", "video"),
            "width": width,
            "height": height,
            "filename": meta_in.get("filename", "video.mp4"),
            "is_demo": is_demo,
            "isolation": meta_in.get("isolation"),
            "refinement": meta_in.get("refinement"),
            "camera": cam_ctx,
            "detection_rate": meta_in.get("detection_rate"),
        },
        "exercise": {
            "id": spec.id,
            "name_es": spec.name_es,
            "group_es": getattr(spec, "group_es", "General"),
            "category": spec.category,
            "recommended_view": spec.recommended_view,
            "overlay_mode": getattr(spec, "overlay_mode", "upper"),
            "isometric": bool(getattr(spec, "isometric", False)),
            "auto_detected": was_auto,
            "confidence": det_conf,
            "candidates": det_candidates,
            "detection_reasons_es": det_reasons,
            "primary_angle": spec.primary_angle,
            "secondary_angle": spec.secondary_angle,
            "primary_label_es": spec.primary_label_es,
            "secondary_label_es": spec.secondary_label_es,
            "ideal_peak_angle": spec.peak_angle_ideal,
            "ideal_start_angle": spec.start_angle_ideal,
            "description_es": spec.description_es,
        },
        "summary": {
            "form_score": avg_form,
            "verdict_label": verdict_label,
            "verdict_tone": verdict_tone,
            "total_reps": len(reps_out),
            "valid_reps": valid_reps,
            "depth_pct": avg_depth,
            "rom_deg": avg_rom,
            "symmetry_pct": avg_symmetry,
            "avg_eccentric_s": avg_ecc,
            "avg_concentric_s": avg_con,
            "curve_match_pct": curve_match_pct,
            "rmse_deg": round(rmse_primary, 1),
            "best_rep_num": best_rep_num,
            "consistency_pct": consistency_pct,
            "rir_estimate": fatigue["rir_estimate"],
            "rir_range_label": fatigue["rir_range_label"],
            "disclaimer_es": summary_note,
        },
        "fatigue": fatigue,
        "curves": {
            "phase_pct": [round(i * 2.0, 1) for i in range(51)],
            "ideal_primary": ideal_prim,
            "actual_primary": actual_curve_mean,
            "best_rep_primary": best_rep_curve,
            "ideal_secondary": ideal_sec,
            "actual_secondary": actual_sec_mean,
            "per_rep_primary": resampled_primary_list,
        },
        "muscles": muscles,
        "reps": reps_out,
        "issues": issues,
        "frames": frames,
    }


def render_markdown_report(report: Dict) -> str:
    """Genera un informe legible en Markdown (español) con el análisis del ejercicio."""
    ex = report["exercise"]
    sm = report["summary"]
    meta = report["meta"]
    ft = report.get("fatigue") or {}
    iso = meta.get("isolation") or {}
    sym_label = f"{sm['symmetry_pct']}%" if sm["symmetry_pct"] is not None else "No concluyente (vista lateral)"

    lines = [
        f"# Informe Biomecánico — {ex['name_es']}",
        "",
        f"- **Archivo:** `{meta['filename']}` ({meta['duration_s']} s, {meta['fps']} fps, vista `{meta['view_plane']}`)",
        f"- **Ejercicio:** {ex['name_es']} ({ex['category']})" + (f" — auto-detectado ({ex['confidence']*100:.0f}%)" if ex["auto_detected"] else ""),
        f"- **Veredicto:** **{sm['verdict_label']}** ({sm['form_score']}/100)",
        "",
    ]

    if iso:
        lines += [
            f"- **Aislamiento de persona principal:** {iso.get('distractor_people_count', 0)} persona(s) de fondo descartada(s) · persistencia {iso.get('winner_persistence_pct', 100)}% (confianza {iso.get('isolation_confidence', 0.9)*100:.0f}%)",
            "",
        ]

    if ex.get("detection_reasons_es"):
        lines += ["## Detección del ejercicio", ""]
        for rsn in ex["detection_reasons_es"]:
            lines.append(f"- {rsn}")
        lines.append("")

    lines += [
        "## Métricas clave",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Puntuación de forma | **{sm['form_score']} / 100** |",
        f"| Repeticiones válidas / totales | **{sm['valid_reps']} / {sm['total_reps']}** |",
        f"| Profundidad / recorrido medio | **{sm['depth_pct']}%** ({sm['rom_deg']}° ROM) |",
        f"| Coincidencia con curva ideal | **{sm['curve_match_pct']}%** (RMSE {sm['rmse_deg']}°) |",
        f"| Ritmo medio (Exc / Conc) | **{sm['avg_eccentric_s']} s / {sm['avg_concentric_s']} s** |",
        f"| Simetría Izq / Der | **{sym_label}** |",
        f"| Cercanía al fallo (RIR est.) | **{ft.get('rir_range_label', 'N/A')}** (confianza {ft.get('confidence', 'baja')}) |",
        "",
    ]

    if ft:
        lines += [
            "## Estimación de cercanía al fallo (RIR)",
            "",
            ft.get("explanation_es", ""),
            "",
            f"> {ft.get('disclaimer_es', '')}",
            "",
        ]

    if report["reps"]:
        lines += [
            "## Desglose por repetición",
            "",
            "| Rep | Inicio–Fin | Prof. | ROM | Ángulo pico | Ritmo (Exc/Conc) | Forma |",
            "|---:|---|---:|---:|---:|---|---:|",
        ]
        for r in report["reps"]:
            lines.append(
                f"| #{r['rep']} | {r['start_t']}–{r['end_t']} s | {r['depth_pct']}% | {r['rom_deg']}° | "
                f"{r['peak_angle']}° | {r['eccentric_s']}s / {r['concentric_s']}s | {r['form_score']}/100 |"
            )
        lines.append("")

    lines += ["## Músculos estimados", "", "| Músculo | Rol | Activación est. | Estado |", "|---|---|---:|---|"]
    role_map = {"primary": "Principal", "secondary": "Secundario", "stabilizer": "Estabilizador", "compensatory": "Compensación"}
    status_map = {"optimal": "Óptimo", "active": "Activo", "under": "Sub-trabajado", "overload": "Sobrecarga est."}
    for m in report["muscles"]:
        lines.append(
            f"| {m['name_es']} | {role_map.get(m['role'], m['role'])} | {m['activation_pct']}% | {status_map.get(m['status'], m['status'])} |"
        )
    lines.append("")

    if report["issues"]:
        lines += ["## Correcciones recomendadas", ""]
        for iss in report["issues"]:
            badge = "⚠️" if iss["severity"] == "warning" else "🔴"
            lines.append(f"- {badge} **{iss['title_es']}** (reps {iss['reps']}): {iss['detail_es']} *Corrección:* {iss['cue_es']}")
        lines.append("")
    else:
        lines += ["## Correcciones recomendadas", "", "- ✅ Sin desviaciones técnicas relevantes detectadas.", ""]

    lines += [f"> {sm['disclaimer_es']}", ""]
    return "\n".join(lines)
