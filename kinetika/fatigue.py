"""Estimación biomecánica de cercanía al fallo muscular (RIR — Repeticiones en Recámara)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .exercises import ExerciseSpec


def _rir_from_loss(
    vel_loss_pct: float,
    slowdown_pct: float,
    depth_drop_pct: float,
    form_drop_pts: float,
    sticking_point: bool,
    failed_last: bool,
) -> float:
    """
    Estima el RIR (repeticiones en recámara) combinando señales tipo VBT
    (pérdida de velocidad concéntrica, enlentecimiento, caída de profundidad/ROM,
    degradación técnica y punto de estancamiento).
    """
    if failed_last:
        return 0.0

    # Pérdida de velocidad concéntrica (proxy principal estilo González-Badillo / Sánchez-Medina)
    if vel_loss_pct >= 42:
        rir_v = 0.5
    elif vel_loss_pct >= 32:
        rir_v = 1.2
    elif vel_loss_pct >= 22:
        rir_v = 2.0
    elif vel_loss_pct >= 14:
        rir_v = 3.0
    elif vel_loss_pct >= 8:
        rir_v = 4.0
    else:
        rir_v = 5.0

    # Ajuste secundario por caída de profundidad y degradación de técnica
    penalty = 0.0
    if slowdown_pct >= 45:
        penalty += 0.8
    elif slowdown_pct >= 25:
        penalty += 0.4

    if depth_drop_pct >= 18:
        penalty += 0.8
    elif depth_drop_pct >= 10:
        penalty += 0.4

    if form_drop_pts >= 22:
        penalty += 0.7
    elif form_drop_pts >= 12:
        penalty += 0.35

    if sticking_point:
        penalty += 0.6

    return float(np.clip(rir_v - penalty, 0.0, 6.0))


def _format_rir_range(rir: float) -> Tuple[str, str]:
    """Convierte el valor numérico en rango legible y zona de intensidad."""
    if rir <= 0.5:
        return "0–1 reps (al límite)", "failure"
    if rir <= 1.5:
        return "~1–2 reps del fallo", "near_failure"
    if rir <= 2.7:
        return "~2–3 reps del fallo", "near_failure"
    if rir <= 3.8:
        return "~3–4 reps del fallo", "moderate"
    return "≥ 4–5 reps en recámara", "fresh"


def _has_sticking_point(
    angles: List[float],
    timestamps: List[float],
    phase_direction: str,
) -> bool:
    """Detecta si durante la fase concéntrica hubo un estancamiento brusco (velocity dip / grind)."""
    if len(angles) < 12:
        return False
    arr = np.asarray(angles, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    # Suavizar brevemente para ignorar micro-ruido de MediaPipe
    k = 5
    if len(arr) >= k:
        kernel = np.ones(k) / k
        pad = k // 2
        padded = np.pad(arr, (pad, pad), mode="edge")
        arr = np.convolve(padded, kernel, mode="valid")

    dt = np.diff(ts)
    dt[dt < 1e-4] = 1e-4
    vel = np.diff(arr) / dt
    sign = 1.0 if phase_direction == "decreasing" else -1.0
    con_vel = vel * sign

    # Evaluar únicamente entre el 28% y el 78% del recorrido angular concéntrico (evita pausas de fondo y bloqueo)
    ang_start, ang_end = float(arr[0]), float(arr[-1])
    span = abs(ang_end - ang_start)
    if span < 20.0:
        return False
    mid_ang = 0.5 * (arr[:-1] + arr[1:])
    prog = np.abs(mid_ang - ang_start) / span
    mask = (prog >= 0.28) & (prog <= 0.78)
    mid = con_vel[mask]
    peak_v = float(np.percentile(con_vel[mask], 90)) if np.any(mask) else float(np.percentile(con_vel, 90))
    if peak_v < 24.0 or len(mid) < 4:
        return False
    # Exigir caída sostenida (≥ 2 muestras consecutivas lentas), no un solo pico de ruido
    low = mid < peak_v * 0.20
    return bool(np.any(low[:-1] & low[1:]))


def estimate_proximity_to_failure(
    reps: List[Dict],
    frames: List[Dict],
    spec: ExerciseSpec,
) -> Dict:
    """
    Calcula métricas de fatiga serie a serie y una estimación de RIR
    (repeticiones que quedan hasta el fallo muscular en la última repetición visible).
    """
    disclaimer = (
        "Estimación basada en pérdida de velocidad concéntrica (proxy VBT), caída de profundidad y degradación técnica "
        "en el vídeo. No mide carga externa (%1RM), esfuerzo percibido real ni dolor; úsala como orientación."
    )

    if not reps:
        return {
            "rir_estimate": None,
            "rir_range_label": "Sin repeticiones suficientes",
            "zone": "unknown",
            "confidence": "baja",
            "failure_probability_pct": 0,
            "velocity_loss_pct": 0.0,
            "concentric_slowdown_pct": 0.0,
            "depth_drop_pct": 0.0,
            "form_drop_pts": 0.0,
            "sticking_point_detected": False,
            "sticking_point_rep": None,
            "failed_last_rep": False,
            "per_rep_fatigue": [],
            "explanation_es": "Se necesitan al menos 2 repeticiones completas para estimar la pérdida de velocidad y la cercanía al fallo.",
            "disclaimer_es": disclaimer,
        }

    # Calcular velocidad concéntrica combinando velocidad angular (°/s) y vertical normalizada (troncos/s)
    raw_stats: List[Dict] = []
    for r in reps:
        p_idx, e_idx = r["peak_idx"], r["end_idx"]
        con_s = max(float(r["concentric_s"]), 0.15)
        ang_vel = float(r["rom_deg"]) / con_s

        if spec.phase_direction == "decreasing":
            seg_frames = frames[p_idx : e_idx + 1]
        else:
            seg_frames = frames[r["start_idx"] : p_idx + 1]

        seg_angles = [f["angles"][spec.primary_angle] for f in seg_frames]
        seg_ts = [f["t"] for f in seg_frames]
        sticking = _has_sticking_point(seg_angles, seg_ts, spec.phase_direction)

        # Velocidad lineal normalizada por largo de tronco (invariante al zoom de cámara)
        torso_l = max(float(np.median([f["angles"]["torso_len"] for f in seg_frames])), 0.08)
        if len(seg_frames) >= 2:
            vt = getattr(spec, "vel_track", "wrist_y")
            if vt == "hip_y":
                lin_disp = abs(float(seg_frames[-1]["angles"]["mid_hip_y"]) - float(seg_frames[0]["angles"]["mid_hip_y"])) / torso_l
            elif vt == "sh_y":
                lin_disp = abs(float(seg_frames[-1]["angles"]["mid_sh_y"]) - float(seg_frames[0]["angles"]["mid_sh_y"])) / torso_l
            elif vt == "knee_y":
                lin_disp = abs(float(seg_frames[-1]["angles"].get("knee_y", 0.5)) - float(seg_frames[0]["angles"].get("knee_y", 0.5))) / torso_l
            elif vt == "ankle_y":
                lin_disp = abs(float(seg_frames[-1]["angles"].get("ankle_y", 0.8)) - float(seg_frames[0]["angles"].get("ankle_y", 0.8))) / torso_l
            elif vt == "wrist_xy":
                dx = float(seg_frames[-1]["angles"]["wrist_x"]) - float(seg_frames[0]["angles"]["wrist_x"])
                dy = float(seg_frames[-1]["angles"]["wrist_y"]) - float(seg_frames[0]["angles"]["wrist_y"])
                lin_disp = float(np.hypot(dx, dy)) / torso_l
            else:
                lin_disp = abs(float(seg_frames[-1]["angles"]["wrist_y"]) - float(seg_frames[0]["angles"]["wrist_y"])) / torso_l
        else:
            lin_disp = 0.0
        lin_vel = lin_disp / con_s

        end_ang = float(frames[e_idx]["angles"][spec.primary_angle])
        start_ang = float(frames[r["start_idx"]]["angles"][spec.primary_angle])
        if spec.phase_direction == "decreasing":
            incomplete_lockout = (end_ang < spec.start_angle_ideal - 28.0) and (end_ang < start_ang - 18.0)
        else:
            incomplete_lockout = (end_ang > spec.start_angle_ideal + 28.0) and (end_ang > start_ang + 18.0)

        raw_stats.append({
            "rep": int(r["rep"]),
            "con_vel_deg_s": ang_vel,
            "lin_vel_torso_s": lin_vel,
            "concentric_s": float(r["concentric_s"]),
            "depth_pct": float(r["depth_pct"]),
            "form_score": float(r["form_score"]),
            "sticking_point": sticking,
            "incomplete_lockout": incomplete_lockout,
        })

    # Referencia de frescura: mejor velocidad angular y lineal de las primeras repeticiones (máx 2)
    ref_slice = raw_stats[: min(2, len(raw_stats))]
    best_vel = max(x["con_vel_deg_s"] for x in ref_slice) or 1e-4
    best_lin = max(x["lin_vel_torso_s"] for x in ref_slice) or 1e-4
    fastest_con_s = min(x["concentric_s"] for x in ref_slice) or 0.15
    best_depth = max(x["depth_pct"] for x in ref_slice)
    best_form = max(x["form_score"] for x in ref_slice)

    per_rep_fatigue: List[Dict] = []
    for idx, x in enumerate(raw_stats):
        ang_loss = max(0.0, (1.0 - x["con_vel_deg_s"] / best_vel) * 100.0)
        lin_loss = max(0.0, (1.0 - x["lin_vel_torso_s"] / best_lin) * 100.0)
        vel_loss = ang_loss * 0.6 + lin_loss * 0.4 if best_lin > 0.12 else ang_loss
        slowdown = max(0.0, (x["concentric_s"] / fastest_con_s - 1.0) * 100.0)
        depth_drop = max(0.0, best_depth - x["depth_pct"])
        form_drop = max(0.0, best_form - x["form_score"])
        failed = x["incomplete_lockout"] and idx == len(raw_stats) - 1

        rir_rep = _rir_from_loss(vel_loss, slowdown, depth_drop, form_drop, x["sticking_point"], failed)
        grind = float(np.clip(vel_loss * 1.45 + depth_drop * 1.1 + form_drop * 0.8 + (18.0 if x["sticking_point"] else 0.0), 0.0, 100.0))

        per_rep_fatigue.append({
            "rep": int(x["rep"]),
            "con_vel_deg_s": round(x["con_vel_deg_s"], 1),
            "lin_vel_torso_s": round(x["lin_vel_torso_s"], 2),
            "velocity_loss_pct": round(vel_loss, 1),
            "concentric_s": round(x["concentric_s"], 2),
            "slowdown_pct": round(slowdown, 1),
            "depth_pct": round(x["depth_pct"], 1),
            "form_score": round(x["form_score"], 1),
            "sticking_point": bool(x["sticking_point"]),
            "grind_score": round(grind, 1),
            "estimated_rir": round(rir_rep, 1),
        })

    last = per_rep_fatigue[-1]
    last_raw = raw_stats[-1]
    vel_loss_last = float(last["velocity_loss_pct"])
    slowdown_last = float(last["slowdown_pct"])
    depth_drop_last = round(max(0.0, best_depth - last_raw["depth_pct"]), 1)
    form_drop_last = round(max(0.0, best_form - last_raw["form_score"]), 1)
    sticking_reps = [p["rep"] for p in per_rep_fatigue if p["sticking_point"]]
    failed_last = bool(last_raw["incomplete_lockout"])

    if len(reps) == 1:
        # Con una sola repetición no hay caída comparativa; evaluamos únicamente forma y profundidad
        single_rir = 1.5 if last_raw["sticking_point"] or last_raw["depth_pct"] < 72 else 3.5
        rir_est = round(single_rir, 1)
        range_label, zone = _format_rir_range(rir_est)
        confidence = "baja"
        explanation = (
            "Solo se detectó 1 repetición en el vídeo: no es posible medir la pérdida de velocidad respecto "
            "a repeticiones previas, así que la estimación de cercanía al fallo tiene confianza baja."
        )
    else:
        rir_est = round(float(last["estimated_rir"]), 1)
        # Si ya en la última rep apenas hubo profundidad o la forma colapsó desde el principio, reflejar esfuerzo alto
        if rir_est > 2.5 and last_raw["form_score"] < 62 and last_raw["depth_pct"] < 68:
            rir_est = 2.0
        range_label, zone = _format_rir_range(rir_est)
        confidence = "alta" if len(reps) >= 4 else "media"

        reasons = []
        if vel_loss_last >= 28:
            reasons.append(f"la velocidad concéntrica cayó un {vel_loss_last:.0f}% respecto a la mejor repetición")
        elif vel_loss_last >= 14:
            reasons.append(f"la velocidad concéntrica bajó un {vel_loss_last:.0f}% (fatiga moderada)")
        else:
            reasons.append(f"la velocidad apenas descendió ({vel_loss_last:.0f}%), señal de reserva energética")

        if depth_drop_last >= 10:
            reasons.append(f"la profundidad se redujo {depth_drop_last:.0f} puntos porcentuales")
        if form_drop_last >= 12:
            reasons.append(f"la técnica perdió {form_drop_last:.0f} puntos de calidad al final")
        if sticking_reps:
            reasons.append(f"se detectó punto de estancamiento (grind) en rep(s) {sticking_reps}")
        if failed_last:
            reasons.append("la última repetición no llegó a completar el bloqueo final")

        explanation = (
            f"En la última repetición (#{last['rep']}), {', '.join(reasons)}. "
            f"Esto sugiere que quedaban aproximadamente {range_label.lower()}."
        )

    fail_prob = int(np.clip(round((1.0 - rir_est / 5.0) * 100.0), 8, 96))

    return {
        "rir_estimate": rir_est,
        "rir_range_label": range_label,
        "zone": zone,
        "confidence": confidence,
        "failure_probability_pct": fail_prob,
        "velocity_loss_pct": round(vel_loss_last, 1),
        "concentric_slowdown_pct": round(slowdown_last, 1),
        "depth_drop_pct": depth_drop_last,
        "form_drop_pts": form_drop_last,
        "sticking_point_detected": bool(sticking_reps),
        "sticking_point_rep": int(sticking_reps[-1]) if sticking_reps else None,
        "failed_last_rep": failed_last,
        "per_rep_fatigue": per_rep_fatigue,
        "explanation_es": explanation,
        "disclaimer_es": disclaimer,
    }
