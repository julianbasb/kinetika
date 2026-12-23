"""Cálculos geométricos y trigonométricos para ángulos articulares y postura."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import landmarks as lm


def _vec(p: Sequence[float], use_3d: bool = False) -> np.ndarray:
    if use_3d and len(p) >= 3:
        return np.array([float(p[0]), float(p[1]), float(p[2])], dtype=np.float64)
    return np.array([float(p[0]), float(p[1])], dtype=np.float64)


def angle_between_points(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    use_3d: bool = False,
) -> float:
    """Ángulo en grados en el vértice B formado por los segmentos BA y BC (0..180°)."""
    va = _vec(a, use_3d=use_3d) - _vec(b, use_3d=use_3d)
    vc = _vec(c, use_3d=use_3d) - _vec(b, use_3d=use_3d)
    na = float(np.linalg.norm(va))
    nc = float(np.linalg.norm(vc))
    if na < 1e-8 or nc < 1e-8:
        return 0.0
    cos_theta = float(np.clip(np.dot(va, vc) / (na * nc), -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


def angle_from_vertical(p_bottom: Sequence[float], p_top: Sequence[float]) -> float:
    """Inclinación respecto a la vertical (eje Y hacia arriba en coordenadas de imagen donde Y crece hacia abajo)."""
    dx = float(p_top[0] - p_bottom[0])
    dy = float(p_bottom[1] - p_top[1])  # Invertimos Y porque en vídeo 0 es arriba
    norm = math.hypot(dx, dy)
    if norm < 1e-8:
        return 0.0
    cos_theta = max(-1.0, min(1.0, dy / norm))
    return math.degrees(math.acos(cos_theta))


def angle_from_horizontal(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Ángulo respecto a la horizontal (0° = completamente plano/paralelo al suelo, 90° = vertical)."""
    dx = abs(float(p2[0] - p1[0]))
    dy = abs(float(p2[1] - p1[1]))
    return math.degrees(math.atan2(dy, max(dx, 1e-8)))


def signed_angle_from_vertical(p_bottom: Sequence[float], p_top: Sequence[float]) -> float:
    """Ángulo con signo respecto a la vertical (+ derecha, - izquierda)."""
    dx = float(p_top[0] - p_bottom[0])
    dy = float(p_bottom[1] - p_top[1])
    return math.degrees(math.atan2(dx, dy))


def midpoint(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Punto medio entre dos landmarks."""
    a_arr = np.asarray(a[:4], dtype=np.float64)
    b_arr = np.asarray(b[:4], dtype=np.float64)
    return (a_arr + b_arr) * 0.5


def distance_2d(a: Sequence[float], b: Sequence[float]) -> float:
    """Distancia euclídea 2D."""
    return math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))


def dominant_side(pose: np.ndarray) -> str:
    """Determina si el lado izquierdo o derecho tiene mejor visibilidad (útil en vistas laterales)."""
    left_idxs = [lm.LEFT_SHOULDER, lm.LEFT_ELBOW, lm.LEFT_WRIST, lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE]
    right_idxs = [lm.RIGHT_SHOULDER, lm.RIGHT_ELBOW, lm.RIGHT_WRIST, lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE]
    left_vis = float(np.mean(pose[left_idxs, 3]))
    right_vis = float(np.mean(pose[right_idxs, 3]))
    return "left" if left_vis >= right_vis else "right"


def compute_view_plane(pose: np.ndarray) -> str:
    """Estima si la cámara está de frente ('frontal') o de perfil ('lateral')."""
    sh_dx = abs(float(pose[lm.LEFT_SHOULDER, 0] - pose[lm.RIGHT_SHOULDER, 0]))
    torso_len = max(
        distance_2d(
            midpoint(pose[lm.LEFT_SHOULDER], pose[lm.RIGHT_SHOULDER]),
            midpoint(pose[lm.LEFT_HIP], pose[lm.RIGHT_HIP]),
        ),
        1e-5,
    )
    ratio = sh_dx / torso_len
    return "frontal" if ratio >= 0.42 else "lateral"


def compute_frame_angles(pose: np.ndarray, world_pose: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Calcula el conjunto completo de ángulos biomecánicos para un frame (33, 4).
    Cuando se dispone de 'world_pose' (coordenadas métricas 3D de MediaPipe), usa ángulos 3D
    para rodilla, cadera, codo y hombro evitando distorsiones de perspectiva en vistas 45°/oblicuas.
    """
    ls, rs = pose[lm.LEFT_SHOULDER], pose[lm.RIGHT_SHOULDER]
    le, re = pose[lm.LEFT_ELBOW], pose[lm.RIGHT_ELBOW]
    lw, rw = pose[lm.LEFT_WRIST], pose[lm.RIGHT_WRIST]
    lh, rh = pose[lm.LEFT_HIP], pose[lm.RIGHT_HIP]
    lk, rk = pose[lm.LEFT_KNEE], pose[lm.RIGHT_KNEE]
    la, ra = pose[lm.LEFT_ANKLE], pose[lm.RIGHT_ANKLE]
    lf, rf = pose[lm.LEFT_FOOT_INDEX], pose[lm.RIGHT_FOOT_INDEX]

    mid_sh = midpoint(ls, rs)
    mid_hip = midpoint(lh, rh)
    mid_ear = midpoint(pose[lm.LEFT_EAR], pose[lm.RIGHT_EAR])

    def smart_angle(i_a: int, i_b: int, i_c: int) -> float:
        a2d = angle_between_points(pose[i_a], pose[i_b], pose[i_c], use_3d=False)
        if world_pose is None or world_pose.shape[0] < 33:
            return a2d
        min_v = min(float(pose[i_a, 3]), float(pose[i_b, 3]), float(pose[i_c, 3]))
        if min_v < 0.52:
            return a2d
        a3d = angle_between_points(world_pose[i_a], world_pose[i_b], world_pose[i_c], use_3d=True)
        # Mezcla suave ponderada por confianza (en vistas oblicuas domina el 3D)
        w3d = 0.72 if min_v >= 0.72 else 0.45
        return a3d * w3d + a2d * (1.0 - w3d)

    knee_l = smart_angle(lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE)
    knee_r = smart_angle(lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE)
    hip_l = smart_angle(lm.LEFT_SHOULDER, lm.LEFT_HIP, lm.LEFT_KNEE)
    hip_r = smart_angle(lm.RIGHT_SHOULDER, lm.RIGHT_HIP, lm.RIGHT_KNEE)
    elbow_l = smart_angle(lm.LEFT_SHOULDER, lm.LEFT_ELBOW, lm.LEFT_WRIST)
    elbow_r = smart_angle(lm.RIGHT_SHOULDER, lm.RIGHT_ELBOW, lm.RIGHT_WRIST)
    shoulder_l = smart_angle(lm.LEFT_HIP, lm.LEFT_SHOULDER, lm.LEFT_ELBOW)
    shoulder_r = smart_angle(lm.RIGHT_HIP, lm.RIGHT_SHOULDER, lm.RIGHT_ELBOW)
    ankle_l = angle_between_points(lk, la, lf)
    ankle_r = angle_between_points(rk, ra, rf)

    # Alineación cuerpo-plancha (hombro-cadera-tobillo) útil para flexiones/plancha
    plank_l = angle_between_points(ls, lh, la)
    plank_r = angle_between_points(rs, rh, ra)

    # Inclinación del tronco respecto a la vertical (0° = erguido, 90° = paralelo al suelo)
    torso_tilt = angle_from_vertical(mid_hip, mid_sh)
    # Inclinación del cuello / cabeza respecto al tronco
    neck_tilt = angle_between_points(mid_hip, mid_sh, mid_ear)
    # Inclinación de antebrazo respecto a la vertical (0° = vertical perfecto en press banca / militar)
    forearm_tilt_l = angle_from_vertical(le, lw)
    forearm_tilt_r = angle_from_vertical(re, rw)
    # Inclinación del brazo (húmero) respecto a la vertical (para curl: debe estar cerca de 0-15°)
    upper_arm_tilt_l = angle_from_vertical(le, ls)
    upper_arm_tilt_r = angle_from_vertical(re, rs)
    # Ángulo del fémur respecto a la horizontal (0° = sentadilla paralela exacta)
    femur_angle_l = angle_from_horizontal(lh, lk)
    femur_angle_r = angle_from_horizontal(rh, rk)
    # Ángulo de inclinación tibial (espinilla respecto a vertical)
    shin_tilt_l = angle_from_vertical(la, lk)
    shin_tilt_r = angle_from_vertical(ra, rk)

    # Estimación de valgo / alineación frontal de rodilla (ratio distancia rodillas / tobillos)
    ankle_width = max(abs(float(la[0] - ra[0])), 1e-4)
    knee_width = abs(float(lk[0] - rk[0]))
    knee_to_ankle_ratio = knee_width / ankle_width

    # Diferencia horizontal vertical de caderas respecto a rodillas (profundidad de sentadilla: >0 = bajo paralelo)
    hip_below_knee = float(mid_hip[1] - 0.5 * (lk[1] + rk[1]))
    torso_len = max(distance_2d(mid_sh, mid_hip), 1e-4)
    hip_depth_norm = hip_below_knee / torso_len

    # Simetría de visibilidad ponderada para promedios
    vis_l = float(np.mean(pose[[lm.LEFT_SHOULDER, lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE], 3]))
    vis_r = float(np.mean(pose[[lm.RIGHT_SHOULDER, lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE], 3]))
    use_left_only = vis_l > vis_r + 0.25 and compute_view_plane(pose) == "lateral"
    use_right_only = vis_r > vis_l + 0.25 and compute_view_plane(pose) == "lateral"

    def avg_lr(v_l: float, v_r: float) -> float:
        if use_left_only:
            return v_l
        if use_right_only:
            return v_r
        return 0.5 * (v_l + v_r)

    vis_arm_l = float(np.mean([ls[3], le[3], lw[3]]))
    vis_arm_r = float(np.mean([rs[3], re[3], rw[3]]))
    el_z_l = el_z_r = wr_z_l = wr_z_r = 0.0
    if world_pose is not None and world_pose.shape[0] >= 33:
        w_mid_sh = 0.5 * (world_pose[lm.LEFT_SHOULDER, :3] + world_pose[lm.RIGHT_SHOULDER, :3])
        w_mid_hip = 0.5 * (world_pose[lm.LEFT_HIP, :3] + world_pose[lm.RIGHT_HIP, :3])
        w_torso = max(float(np.linalg.norm(w_mid_sh - w_mid_hip)), 1e-4)
        el_z_l = float(world_pose[lm.LEFT_ELBOW, 2] - world_pose[lm.LEFT_SHOULDER, 2]) / w_torso
        el_z_r = float(world_pose[lm.RIGHT_ELBOW, 2] - world_pose[lm.RIGHT_SHOULDER, 2]) / w_torso
        wr_z_l = float(world_pose[lm.LEFT_WRIST, 2] - world_pose[lm.LEFT_SHOULDER, 2]) / w_torso
        wr_z_r = float(world_pose[lm.RIGHT_WRIST, 2] - world_pose[lm.RIGHT_SHOULDER, 2]) / w_torso

    return {
        "knee_l": knee_l,
        "knee_r": knee_r,
        "knee": avg_lr(knee_l, knee_r),
        "hip_l": hip_l,
        "hip_r": hip_r,
        "hip": avg_lr(hip_l, hip_r),
        "elbow_l": elbow_l,
        "elbow_r": elbow_r,
        "elbow": avg_lr(elbow_l, elbow_r),
        "shoulder_l": shoulder_l,
        "shoulder_r": shoulder_r,
        "shoulder": avg_lr(shoulder_l, shoulder_r),
        "ankle_l": ankle_l,
        "ankle_r": ankle_r,
        "ankle": avg_lr(ankle_l, ankle_r),
        "plank": avg_lr(plank_l, plank_r),
        "torso_tilt": torso_tilt,
        "neck_angle": neck_tilt,
        "forearm_tilt": avg_lr(forearm_tilt_l, forearm_tilt_r),
        "forearm_tilt_l": forearm_tilt_l,
        "forearm_tilt_r": forearm_tilt_r,
        "upper_arm_tilt": avg_lr(upper_arm_tilt_l, upper_arm_tilt_r),
        "femur_angle": avg_lr(femur_angle_l, femur_angle_r),
        "shin_tilt": avg_lr(shin_tilt_l, shin_tilt_r),
        "knee_to_ankle_ratio": knee_to_ankle_ratio,
        "hip_depth_norm": hip_depth_norm,
        # Coordenadas normalizadas útiles para métricas de desplazamiento
        "mid_hip_x": float(mid_hip[0]),
        "mid_hip_y": float(mid_hip[1]),
        "mid_sh_x": float(mid_sh[0]),
        "mid_sh_y": float(mid_sh[1]),
        "wrist_y": avg_lr(float(lw[1]), float(rw[1])),
        "wrist_x": avg_lr(float(lw[0]), float(rw[0])),
        "knee_y": avg_lr(float(lk[1]), float(rk[1])),
        "ankle_y": avg_lr(float(la[1]), float(ra[1])),
        "wrist_above_shoulder": avg_lr(float(ls[1] - lw[1]), float(rs[1] - rw[1])) / torso_len,
        "wrist_above_hip": avg_lr(float(lh[1] - lw[1]), float(rh[1] - rw[1])) / torso_len,
        "el_rel_sh_x_l": float(le[0] - ls[0]) / torso_len,
        "el_rel_sh_y_l": float(le[1] - ls[1]) / torso_len,
        "el_rel_sh_x_r": float(re[0] - rs[0]) / torso_len,
        "el_rel_sh_y_r": float(re[1] - rs[1]) / torso_len,
        "wr_rel_sh_x_l": float(lw[0] - ls[0]) / torso_len,
        "wr_rel_sh_y_l": float(lw[1] - ls[1]) / torso_len,
        "wr_rel_sh_x_r": float(rw[0] - rs[0]) / torso_len,
        "wr_rel_sh_y_r": float(rw[1] - rs[1]) / torso_len,
        "el_rel_sh_z_l": el_z_l,
        "el_rel_sh_z_r": el_z_r,
        "wr_rel_sh_z_l": wr_z_l,
        "wr_rel_sh_z_r": wr_z_r,
        "vis_arm_l": vis_arm_l,
        "vis_arm_r": vis_arm_r,
        "torso_len": torso_len,
        "symmetry_knee": max(0.0, 100.0 - abs(knee_l - knee_r) * 2.2),
        "symmetry_elbow": max(0.0, 100.0 - abs(elbow_l - elbow_r) * 2.2),
        "symmetry_hip": max(0.0, 100.0 - abs(hip_l - hip_r) * 2.2),
        "symmetry_shoulder": max(0.0, 100.0 - abs(shoulder_l - shoulder_r) * 2.2),
    }


def compute_bilateral_symmetry(angles: Dict[str, float], view_plane: str) -> Optional[float]:
    """Calcula la simetría bilateral Izq/Der (0-100). En plano estrictamente lateral puede ser poco observable."""
    if view_plane == "lateral":
        return None
    scores = [
        angles["symmetry_knee"],
        angles["symmetry_elbow"],
        angles["symmetry_hip"],
        angles["symmetry_shoulder"],
    ]
    return float(np.mean(scores))
