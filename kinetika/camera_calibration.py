"""Calibración automática de perspectiva de cámara, proporción (aspect ratio) y nivelado del suelo."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import landmarks as lm


def _wrap_deg_90(angle_deg: float) -> float:
    """Envuelve un ángulo al rango (-90°, 90°]."""
    a = (angle_deg + 90.0) % 180.0 - 90.0
    if a <= -90.0:
        a += 180.0
    return a


def to_isotropic_xy(pt: Sequence[float], aspect: float = 1.0) -> Tuple[float, float]:
    """Convierte coords normalizadas [0..1] a espacio isotrópico (altura = 1.0, ancho = aspect)."""
    return (float(pt[0]) - 0.5) * aspect, float(pt[1]) - 0.5


def from_isotropic_xy(u: float, v: float, aspect: float = 1.0) -> Tuple[float, float]:
    """Inversa de to_isotropic_xy."""
    a = max(aspect, 1e-4)
    return u / a + 0.5, v + 0.5


def level_point_2d(pt: Sequence[float], aspect: float = 1.0, roll_deg: float = 0.0) -> Tuple[float, float]:
    """
    Convierte un punto normalizado [0..1] a espacio isotrópico nivelado por gravedad.
    roll_deg > 0 significa que el suelo horizontal cae hacia la derecha en la imagen.
    """
    u, v = to_isotropic_xy(pt, aspect)
    if abs(roll_deg) < 1e-4:
        return u, v
    rad = math.radians(roll_deg)
    c, s = math.cos(rad), math.sin(rad)
    return u * c + v * s, -u * s + v * c


def level_pose_2d(pose: np.ndarray, aspect: float = 1.0, roll_deg: float = 0.0) -> np.ndarray:
    """Devuelve una copia de la pose (33, 4) con x,y en espacio isotrópico nivelado (sin alterar z ni vis)."""
    out = pose.copy().astype(np.float64)
    u = (out[:, 0] - 0.5) * aspect
    v = out[:, 1] - 0.5
    if abs(roll_deg) >= 1e-4:
        rad = math.radians(roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        out[:, 0] = u * c + v * s
        out[:, 1] = -u * s + v * c
    else:
        out[:, 0] = u
        out[:, 1] = v
    return out


def level_world_pose_3d(
    world_pose: Optional[np.ndarray],
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> Optional[np.ndarray]:
    """
    Nivela world_pose (33, 4) en metros rotando roll (Z) y opcionalmente pitch (X)
    para alinear el eje vertical con la gravedad real del gimnasio.
    """
    if world_pose is None or world_pose.shape[0] < 33:
        return None
    out = world_pose.copy().astype(np.float64)
    if abs(roll_deg) >= 1e-4:
        rad = math.radians(roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        x = out[:, 0].copy()
        y = out[:, 1].copy()
        out[:, 0] = x * c + y * s
        out[:, 1] = -x * s + y * c
    if abs(pitch_deg) >= 1e-4:
        rad_p = math.radians(pitch_deg)
        cp, sp = math.cos(rad_p), math.sin(rad_p)
        y = out[:, 1].copy()
        z = out[:, 2].copy()
        out[:, 1] = y * cp - z * sp
        out[:, 2] = y * sp + z * cp
    return out


def estimate_roll_from_image_bgr(frames_bgr: List[np.ndarray], max_angle_deg: float = 22.0) -> Tuple[float, float]:
    """
    Estima el ángulo de inclinación (roll) de la cámara usando el tensor de estructura
    (Scharr en bloques 16×16) sobre bordes estructurales casi verticales del entorno
    (racks, columnas, marcos, espejos). Reduce drásticamente el sesgo por escalonado (aliasing)
    y los bordes verticales casi no sufren fuga horizontal por perspectiva oblicua.

    Devuelve: (roll_deg, confidence 0..1)
    """
    if not frames_bgr:
        return 0.0, 0.0

    bins_per_deg = 2
    n_bins = int(round(max_angle_deg * 2 * bins_per_deg)) + 1
    hist = np.zeros(n_bins, dtype=np.float64)
    n_patches = 0
    patch = 16
    stride = 8

    for frame in frames_bgr:
        if frame is None or frame.size == 0:
            continue
        h, w = frame.shape[:2]
        if w < 24 or h < 24:
            continue
        scale = min(1.0, 280.0 / max(w, h, 1))
        small = cv2.resize(frame, (max(24, int(w * scale)), max(24, int(h * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(gray, (3, 3), 0.0).astype(np.float64)
        gx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        gy = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        sh, sw = gray.shape

        # Energía local por bloques con umbral adaptativo para funcionar también en gimnasios oscuros
        jxx_map = cv2.boxFilter(gx * gx, -1, (patch, patch), normalize=False)
        jyy_map = cv2.boxFilter(gy * gy, -1, (patch, patch), normalize=False)
        jxy_map = cv2.boxFilter(gx * gy, -1, (patch, patch), normalize=False)

        ys = np.arange(patch // 2 + 1, sh - patch // 2 - 1, stride)
        xs = np.arange(patch // 2 + 1, sw - patch // 2 - 1, stride)
        if ys.size == 0 or xs.size == 0:
            continue
        gy_idx, gx_idx = np.meshgrid(ys, xs, indexing="ij")
        jxx = jxx_map[gy_idx, gx_idx].ravel()
        jyy = jyy_map[gy_idx, gx_idx].ravel()
        jxy = jxy_map[gy_idx, gx_idx].ravel()
        tr = jxx + jyy
        nz_tr = tr[tr > 1e4]
        if nz_tr.size < 4:
            continue
        tr_thresh = max(1.8e5, float(np.percentile(nz_tr, 45)))
        coh = np.hypot(jxx - jyy, 2.0 * jxy) / np.maximum(tr, 1e-6)
        # Ángulo perpendicular al borde vertical; invariante al signo del gradiente
        angs = np.degrees(0.5 * np.arctan2(2.0 * jxy, jxx - jyy))
        mask = (tr >= tr_thresh) & (coh >= 0.72) & (np.abs(angs) <= max_angle_deg)
        if not np.any(mask):
            continue
        va = angs[mask]
        vw = np.sqrt(tr[mask]) * coh[mask]
        idxs = np.clip(np.round((va + max_angle_deg) * bins_per_deg).astype(int), 0, n_bins - 1)
        np.add.at(hist, idxs, vw)
        n_patches += int(va.size)

    total_w = float(np.sum(hist))
    if n_patches < 6 or total_w <= 1e-6:
        return 0.0, 0.0

    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    smooth = np.convolve(np.pad(hist, (2, 2), mode="edge"), kernel, mode="valid")
    peak_i = int(np.argmax(smooth))
    peak_v = float(smooth[peak_i])
    mean_v = float(np.sum(smooth)) / n_bins
    ratio = peak_v / max(mean_v, 1e-6)

    lo = max(0, peak_i - 3)
    hi = min(n_bins, peak_i + 4)
    conc = float(np.sum(hist[lo:hi])) / total_w
    if ratio < 4.0 or conc < 0.28:
        return 0.0, 0.0

    delta = 0.0
    if 0 < peak_i < n_bins - 1:
        y0, y1, y2 = float(smooth[peak_i - 1]), float(smooth[peak_i]), float(smooth[peak_i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-6:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    roll_deg = (peak_i + delta) / bins_per_deg - max_angle_deg
    conf = (
        0.45 * min(1.0, conc / 0.65)
        + 0.35 * min(1.0, max(0.0, ratio - 3.0) / 10.0)
        + 0.20 * min(1.0, n_patches / 30.0)
    )
    conf = float(np.clip(conf, 0.30, 0.96))
    return round(float(roll_deg), 2), round(conf, 2)


def estimate_roll_from_feet(
    poses: List[np.ndarray],
    aspect: float = 1.0,
    max_angle_deg: float = 22.0,
) -> Tuple[float, float, Optional[float]]:
    """
    Estima la inclinación del suelo a partir de pies apoyados (talón -> punta y tobillo <-> tobillo)
    en espacio isotrópico. Ignora tramos donde los tobillos se mueven rápido.

    Devuelve: (feet_roll_deg, confidence 0..1, floor_v_iso)
    """
    if len(poses) < 2:
        return 0.0, 0.0, None

    # Velocidad de tobillos para quedarnos solo con fotogramas de pies apoyados
    speeds = [0.0]
    for i in range(1, len(poses)):
        dl = math.hypot((poses[i][lm.LEFT_ANKLE, 0] - poses[i - 1][lm.LEFT_ANKLE, 0]) * aspect, poses[i][lm.LEFT_ANKLE, 1] - poses[i - 1][lm.LEFT_ANKLE, 1])
        dr = math.hypot((poses[i][lm.RIGHT_ANKLE, 0] - poses[i - 1][lm.RIGHT_ANKLE, 0]) * aspect, poses[i][lm.RIGHT_ANKLE, 1] - poses[i - 1][lm.RIGHT_ANKLE, 1])
        speeds.append(0.5 * (dl + dr))
    max_spd = max(0.012, float(np.percentile(speeds, 65)))

    angles: List[float] = []
    floor_ys: List[float] = []
    for i, p in enumerate(poses):
        if speeds[i] > max_spd:
            continue
        # Excluir poses claramente tumbadas/horizontales (press banca, flexiones)
        mid_sh = to_isotropic_xy(0.5 * (p[lm.LEFT_SHOULDER, :2] + p[lm.RIGHT_SHOULDER, :2]), aspect)
        mid_hip = to_isotropic_xy(0.5 * (p[lm.LEFT_HIP, :2] + p[lm.RIGHT_HIP, :2]), aspect)
        torso_len = math.hypot(mid_sh[0] - mid_hip[0], mid_sh[1] - mid_hip[1])
        if torso_len < 0.05:
            continue
        torso_ang = math.degrees(math.acos(max(-1.0, min(1.0, (mid_hip[1] - mid_sh[1]) / torso_len))))
        if torso_ang > 50.0:
            continue

        # Vectores horizontales de apoyo
        # 1) Tobillo izq <-> der (excelente en vista frontal cuando ambos pies están plantados)
        if float(p[lm.LEFT_ANKLE, 3]) >= 0.55 and float(p[lm.RIGHT_ANKLE, 3]) >= 0.55:
            al = to_isotropic_xy(p[lm.LEFT_ANKLE, :2], aspect)
            ar = to_isotropic_xy(p[lm.RIGHT_ANKLE, :2], aspect)
            dx, dy = ar[0] - al[0], ar[1] - al[1]
            if math.hypot(dx, dy) >= torso_len * 0.25:
                ang = _wrap_deg_90(math.degrees(math.atan2(dy, dx)))
                if abs(ang) <= max_angle_deg:
                    angles.append(ang)
                    floor_ys.append(max(al[1], ar[1]))

        # 2) Talón -> punta (excelente en vista lateral cuando el pie está plano)
        for h_i, t_i in ((lm.LEFT_HEEL, lm.LEFT_FOOT_INDEX), (lm.RIGHT_HEEL, lm.RIGHT_FOOT_INDEX)):
            if float(p[h_i, 3]) >= 0.55 and float(p[t_i, 3]) >= 0.55:
                hp = to_isotropic_xy(p[h_i, :2], aspect)
                tp = to_isotropic_xy(p[t_i, :2], aspect)
                dx, dy = tp[0] - hp[0], tp[1] - hp[1]
                if math.hypot(dx, dy) >= torso_len * 0.14:
                    ang = _wrap_deg_90(math.degrees(math.atan2(dy, dx)))
                    if abs(ang) <= max_angle_deg:
                        angles.append(ang)
                        floor_ys.append(max(hp[1], tp[1]))

    if len(angles) < 6:
        return 0.0, 0.0, None

    med = float(np.median(angles))
    mad = float(np.median(np.abs(np.asarray(angles) - med)))
    # Menor dispersión -> mayor confianza en que los pies están planos y firmes
    conf = float(np.clip((1.0 - mad / 9.0) * min(1.0, len(angles) / 24.0), 0.15, 0.85))
    floor_y = float(np.percentile(floor_ys, 85)) if floor_ys else None
    return round(med, 2), round(conf, 2), floor_y


def estimate_azimuth_and_pitch(
    poses: List[np.ndarray],
    world_poses: List[Optional[np.ndarray]],
    aspect: float = 1.0,
    roll_deg: float = 0.0,
) -> Tuple[float, float, str]:
    """
    Estima orientación horizontal (azimuth: 0° frontal, 90° lateral) y elevación/pitch
    de la cámara (pitch > 0: cámara mirando desde abajo hacia arriba; < 0: desde arriba hacia abajo).
    """
    azs: List[float] = []
    pitches: List[float] = []
    has_w = False

    for p, wp in zip(poses, world_poses):
        lp = level_pose_2d(p, aspect=aspect, roll_deg=roll_deg)
        wlp = level_world_pose_3d(wp, roll_deg=roll_deg, pitch_deg=0.0) if wp is not None else None

        if wlp is not None and min(float(p[lm.LEFT_SHOULDER, 3]), float(p[lm.RIGHT_SHOULDER, 3])) >= 0.45:
            has_w = True
            sh_v = wlp[lm.LEFT_SHOULDER, :3] - wlp[lm.RIGHT_SHOULDER, :3]
            az = math.degrees(math.atan2(abs(float(sh_v[2])), max(abs(float(sh_v[0])), 1e-5)))
            azs.append(az)

            # Solo estimar pitch en posturas de pie erguidas y vistas no frontales (evita confundir flexión de cadera hacia cámara con pitch)
            knee_ok = min(float(p[lm.LEFT_HIP, 3]), float(p[lm.LEFT_KNEE, 3]), float(p[lm.LEFT_ANKLE, 3])) >= 0.55
            if knee_ok and az >= 30.0:
                mid_sh = 0.5 * (lp[lm.LEFT_SHOULDER, :2] + lp[lm.RIGHT_SHOULDER, :2])
                mid_hip = 0.5 * (lp[lm.LEFT_HIP, :2] + lp[lm.RIGHT_HIP, :2])
                t_len = math.hypot(float(mid_sh[0] - mid_hip[0]), float(mid_sh[1] - mid_hip[1]))
                if t_len > 0.05:
                    t_ang = math.degrees(math.acos(max(-1.0, min(1.0, float(mid_hip[1] - mid_sh[1]) / t_len))))
                    # Rodilla recta en 2D/3D (sentado o inclinado NO entra)
                    v1 = wlp[lm.LEFT_HIP, :3] - wlp[lm.LEFT_KNEE, :3]
                    v2 = wlp[lm.LEFT_ANKLE, :3] - wlp[lm.LEFT_KNEE, :3]
                    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if n1 > 1e-5 and n2 > 1e-5:
                        k_ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))))
                        if k_ang >= 158.0 and t_ang <= 16.0:
                            w_mid_sh = 0.5 * (wlp[lm.LEFT_SHOULDER, :3] + wlp[lm.RIGHT_SHOULDER, :3])
                            w_mid_hip = 0.5 * (wlp[lm.LEFT_HIP, :3] + wlp[lm.RIGHT_HIP, :3])
                            dz = float(w_mid_sh[2] - w_mid_hip[2])
                            dy_up = float(w_mid_hip[1] - w_mid_sh[1])
                            if dy_up > 0.08:
                                pt = math.degrees(math.atan2(dz, dy_up))
                                if abs(pt) <= 22.0:
                                    pitches.append(pt)
        else:
            # Respaldo 2D: relación anchura de hombros / longitud de torso
            mid_sh = 0.5 * (lp[lm.LEFT_SHOULDER, :2] + lp[lm.RIGHT_SHOULDER, :2])
            mid_hip = 0.5 * (lp[lm.LEFT_HIP, :2] + lp[lm.RIGHT_HIP, :2])
            t_len = max(math.hypot(float(mid_sh[0] - mid_hip[0]), float(mid_sh[1] - mid_hip[1])), 1e-5)
            sh_w = abs(float(lp[lm.LEFT_SHOULDER, 0] - lp[lm.RIGHT_SHOULDER, 0]))
            # En frontal real sh_w/t_len ~ 0.65..0.75; en lateral ~ 0.0..0.15
            cos_az = max(0.0, min(1.0, (sh_w / t_len) / 0.68))
            azs.append(math.degrees(math.acos(cos_az)))

    az_med = float(np.median(azs)) if azs else 45.0
    if az_med < 28.0:
        view_plane = "frontal"
    elif az_med > 62.0:
        view_plane = "lateral"
    else:
        view_plane = "oblicua"

    pitch_med = float(np.median(pitches)) if (has_w and len(pitches) >= 5) else 0.0
    pitch_med = max(-18.0, min(18.0, pitch_med))
    return round(az_med, 1), round(pitch_med, 1), view_plane


def estimate_camera_context(
    poses: List[np.ndarray],
    world_poses: Optional[List[Optional[np.ndarray]]] = None,
    width: int = 1280,
    height: int = 720,
    wall_roll_deg: Optional[float] = None,
    wall_conf: float = 0.0,
    manual_roll_deg: Optional[float] = None,
    coords_isotropic: bool = False,
) -> Dict:
    """
    Combina relación de aspecto, bordes verticales del gimnasio, apoyo de pies
    y orientación 3D del atleta para devolver la calibración de cámara y suelo.
    """
    aspect = 1.0 if coords_isotropic else float(max(width, 1)) / float(max(height, 1))
    wps = world_poses if world_poses is not None else [None] * len(poses)

    feet_roll, feet_conf, floor_v_iso = estimate_roll_from_feet(poses, aspect=aspect)
    wr = 0.0 if wall_roll_deg is None else float(wall_roll_deg)
    wc = float(wall_conf) if wall_roll_deg is not None else 0.0

    # En ejercicios predominantemente horizontales (hip thrust en máquina, press de banca, flexiones),
    # ignorar bordes de máquinas/fondos salvo que la confianza sea muy alta.
    torso_tilts: List[float] = []
    for p in poses:
        m_sh = to_isotropic_xy(0.5 * (p[lm.LEFT_SHOULDER, :2] + p[lm.RIGHT_SHOULDER, :2]), aspect)
        m_hip = to_isotropic_xy(0.5 * (p[lm.LEFT_HIP, :2] + p[lm.RIGHT_HIP, :2]), aspect)
        tl = math.hypot(m_sh[0] - m_hip[0], m_sh[1] - m_hip[1])
        if tl > 0.05:
            torso_tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, (m_hip[1] - m_sh[1]) / tl)))))
    is_horizontal = len(torso_tilts) >= 4 and float(np.median(torso_tilts)) > 52.0

    # Fusión robusta: prioriza bordes verticales (inmunes a fuga horizontal), refuerza con pies
    if manual_roll_deg is not None:
        roll_deg = float(manual_roll_deg)
        roll_source = "manual"
        roll_conf = 1.0
    elif is_horizontal and wc < 0.72:
        roll_deg = 0.0
        roll_source = "ninguna"
        roll_conf = 0.0
    elif wc >= 0.40 and feet_conf >= 0.35 and abs(wr - feet_roll) <= 8.0:
        total_w = wc * 0.72 + feet_conf * 0.28
        roll_deg = (wr * wc * 0.72 + feet_roll * feet_conf * 0.28) / max(total_w, 1e-4)
        roll_source = "auto_pared_pies"
        roll_conf = min(0.98, 0.55 * wc + 0.45 * feet_conf + 0.12)
    elif wc >= 0.42:
        roll_deg = wr
        roll_source = "auto_paredes"
        roll_conf = wc
    elif feet_conf >= 0.40:
        roll_deg = feet_roll
        roll_source = "auto_pies"
        roll_conf = feet_conf
    else:
        roll_deg = 0.0
        roll_source = "ninguna"
        roll_conf = 0.0

    roll_deg = round(max(-22.0, min(22.0, roll_deg)), 2)
    az_deg, pitch_deg, view_plane = estimate_azimuth_and_pitch(poses, wps, aspect=aspect, roll_deg=roll_deg)

    # Convertir floor_y_norm a coords de pantalla [0..1] para dibujar la línea de suelo
    floor_y_norm = None
    if floor_v_iso is not None:
        floor_y_norm = round(max(0.1, min(0.98, floor_v_iso + 0.5)), 4)

    return {
        "aspect": round(aspect, 4),
        "roll_deg": roll_deg,
        "roll_source": roll_source,
        "roll_confidence": round(roll_conf, 2),
        "wall_roll_deg": round(wr, 2) if wall_roll_deg is not None else None,
        "wall_conf": round(wc, 2),
        "feet_roll_deg": feet_roll,
        "feet_conf": feet_conf,
        "pitch_deg": pitch_deg,
        "azimuth_deg": az_deg,
        "view_plane": view_plane,
        "floor_y_norm": floor_y_norm,
        "manual_roll_deg": round(float(manual_roll_deg), 2) if manual_roll_deg is not None else None,
    }
