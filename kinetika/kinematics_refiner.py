"""Refinamiento cinemático: calibración de longitudes óseas, recuperación de oclusiones y espejado bilateral."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter

from . import landmarks as lm

# Cadenas jerárquicas (padre -> hijo, grupo anatómico, lado)
BONE_CHAINS: List[Tuple[int, int, str, str]] = [
    (lm.LEFT_SHOULDER, lm.LEFT_ELBOW, "upper_arm", "left"),
    (lm.RIGHT_SHOULDER, lm.RIGHT_ELBOW, "upper_arm", "right"),
    (lm.LEFT_ELBOW, lm.LEFT_WRIST, "forearm", "left"),
    (lm.RIGHT_ELBOW, lm.RIGHT_WRIST, "forearm", "right"),
    (lm.LEFT_HIP, lm.LEFT_KNEE, "thigh", "left"),
    (lm.RIGHT_HIP, lm.RIGHT_KNEE, "thigh", "right"),
    (lm.LEFT_KNEE, lm.LEFT_ANKLE, "shin", "left"),
    (lm.RIGHT_KNEE, lm.RIGHT_ANKLE, "shin", "right"),
]

# Pares simétricos (grupo, izq_padre, izq_hijo, der_padre, der_hijo)
MIRROR_PAIRS: List[Tuple[str, int, int, int, int]] = [
    ("upper_arm", lm.LEFT_SHOULDER, lm.LEFT_ELBOW, lm.RIGHT_SHOULDER, lm.RIGHT_ELBOW),
    ("forearm", lm.LEFT_ELBOW, lm.LEFT_WRIST, lm.RIGHT_ELBOW, lm.RIGHT_WRIST),
    ("thigh", lm.LEFT_HIP, lm.LEFT_KNEE, lm.RIGHT_HIP, lm.RIGHT_KNEE),
    ("shin", lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.RIGHT_KNEE, lm.RIGHT_ANKLE),
]

HIGH_VIS = 0.58
LOW_VIS = 0.44


def _len2d(a: np.ndarray, b: np.ndarray) -> float:
    return math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))


def _angle2d(parent: np.ndarray, child: np.ndarray) -> float:
    return math.atan2(float(child[1] - parent[1]), float(child[0] - parent[0]))


def _unwrap_angles(angs: List[float]) -> np.ndarray:
    return np.unwrap(np.asarray(angs, dtype=np.float64))


def calibrate_bone_lengths(poses: List[np.ndarray]) -> Dict[str, float]:
    """
    Estima la longitud anatómica constante de cada segmento del atleta (upper_arm,
    forearm, thigh, shin, torso) usando fotogramas de alta visibilidad y simetría bilateral.
    Se usa el percentil 72 para compensar el acortamiento por perspectiva (foreshortening).
    """
    buckets: Dict[str, List[float]] = {
        "upper_arm": [],
        "forearm": [],
        "thigh": [],
        "shin": [],
        "torso": [],
    }
    for p in poses:
        for parent, child, group, _ in BONE_CHAINS:
            if float(p[parent, 3]) >= HIGH_VIS and float(p[child, 3]) >= HIGH_VIS:
                d = _len2d(p[parent], p[child])
                if 0.025 < d < 0.65:
                    buckets[group].append(d)
        # Tronco (lado derecho/izquierdo)
        for s_i, h_i in ((lm.LEFT_SHOULDER, lm.LEFT_HIP), (lm.RIGHT_SHOULDER, lm.RIGHT_HIP)):
            if float(p[s_i, 3]) >= HIGH_VIS and float(p[h_i, 3]) >= HIGH_VIS:
                d = _len2d(p[s_i], p[h_i])
                if 0.08 < d < 0.70:
                    buckets["torso"].append(d)

    calibrated: Dict[str, float] = {}
    torso_est = float(np.percentile(buckets["torso"], 72)) if len(buckets["torso"]) >= 4 else 0.25
    calibrated["torso"] = round(torso_est, 4)

    # Ratios antropométricos de respaldo (Winter / Drillis-Contini) por si un brazo nunca se vio claro
    defaults = {
        "upper_arm": torso_est * 0.56,
        "forearm": torso_est * 0.50,
        "thigh": torso_est * 0.85,
        "shin": torso_est * 0.82,
    }
    for key, fallback in defaults.items():
        vals = buckets[key]
        if len(vals) >= 4:
            est = float(np.percentile(vals, 72))
            # Acotar frente al tronco para descartar aberraciones sistemáticas
            est = float(np.clip(est, fallback * 0.62, fallback * 1.42))
            calibrated[key] = round(est, 4)
        else:
            calibrated[key] = round(fallback, 4)

    return calibrated


def _reject_joint_outliers(
    poses: List[np.ndarray],
    torso_len: float,
    fps: float,
) -> int:
    """Marca como baja visibilidad saltos imposibles (teletransportes) de muñeca/codo/rodilla/tobillo."""
    if len(poses) < 3:
        return 0
    max_step = max(0.08, torso_len * 0.65) * (30.0 / max(fps, 10.0))
    rejected = 0
    joints = [
        lm.LEFT_ELBOW, lm.RIGHT_ELBOW, lm.LEFT_WRIST, lm.RIGHT_WRIST,
        lm.LEFT_KNEE, lm.RIGHT_KNEE, lm.LEFT_ANKLE, lm.RIGHT_ANKLE,
    ]
    for i in range(1, len(poses) - 1):
        prev_p, cur_p, next_p = poses[i - 1], poses[i], poses[i + 1]
        for j in joints:
            if float(cur_p[j, 3]) > 0.85:
                continue
            d_prev = _len2d(prev_p[j], cur_p[j])
            d_next = _len2d(cur_p[j], next_p[j])
            d_bridge = _len2d(prev_p[j], next_p[j])
            # Pico aislado: lejos de ambos vecinos mientras los vecinos están cerca entre sí
            if d_prev > max_step and d_next > max_step and d_bridge < max_step * 1.25:
                cur_p[j, 3] = min(float(cur_p[j, 3]), 0.15)
                rejected += 1
    return rejected


def _angular_interpolate_chain(
    poses: List[np.ndarray],
    parent: int,
    child: int,
    bone_len: float,
    reconstructed: List[set],
    max_gap_frames: int,
) -> int:
    """
    Si el hijo (p.ej. codo o muñeca) deja de verse brevemente detrás del cuerpo,
    interpola el ÁNGULO del segmento (no X/Y en línea recta) manteniendo la longitud
    del brazo/pierna exactamente constante a lo largo de un arco anatómico natural.
    """
    n = len(poses)
    good = [i for i in range(n) if float(poses[i][child, 3]) >= LOW_VIS and float(poses[i][parent, 3]) >= 0.3]
    if not good:
        return 0

    fixed = 0
    # Rellenar gaps internos con interpolación angular (unwrap evita saltos ±π)
    for k in range(len(good) - 1):
        i0, i1 = good[k], good[k + 1]
        gap = i1 - i0 - 1
        if 1 <= gap <= max_gap_frames:
            a0 = _angle2d(poses[i0][parent], poses[i0][child])
            a1 = _angle2d(poses[i1][parent], poses[i1][child])
            # Diferencia angular más corta (-pi..pi)
            diff = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
            l0 = float(np.clip(_len2d(poses[i0][parent], poses[i0][child]), bone_len * 0.72, bone_len * 1.15))
            l1 = float(np.clip(_len2d(poses[i1][parent], poses[i1][child]), bone_len * 0.72, bone_len * 1.15))
            for step in range(1, gap + 1):
                alpha = step / (gap + 1)
                idx = i0 + step
                ang = a0 + diff * alpha
                # Usar longitud calibrada constante (mezclada ligeramente con los extremos válidos)
                rad = bone_len * 0.65 + (l0 * (1.0 - alpha) + l1 * alpha) * 0.35
                px, py = float(poses[idx][parent, 0]), float(poses[idx][parent, 1])
                poses[idx][child, 0] = px + math.cos(ang) * rad
                poses[idx][child, 1] = py + math.sin(ang) * rad
                poses[idx][child, 2] = poses[i0][child, 2] * (1.0 - alpha) + poses[i1][child, 2] * alpha
                poses[idx][child, 3] = max(float(poses[idx][child, 3]), 0.50)
                reconstructed[idx].add(child)
                fixed += 1

    # Rellenar breves bordes (hasta 5 frames) manteniendo el último ángulo válido respecto al padre
    edge_cap = min(6, max_gap_frames // 2)
    first = good[0]
    if 1 <= first <= edge_cap:
        ang = _angle2d(poses[first][parent], poses[first][child])
        for idx in range(0, first):
            poses[idx][child, 0] = float(poses[idx][parent, 0]) + math.cos(ang) * bone_len
            poses[idx][child, 1] = float(poses[idx][parent, 1]) + math.sin(ang) * bone_len
            poses[idx][child, 2] = poses[first][child, 2]
            poses[idx][child, 3] = max(float(poses[idx][child, 3]), 0.48)
            reconstructed[idx].add(child)
            fixed += 1
    last = good[-1]
    if 1 <= (n - 1 - last) <= edge_cap:
        ang = _angle2d(poses[last][parent], poses[last][child])
        for idx in range(last + 1, n):
            poses[idx][child, 0] = float(poses[idx][parent, 0]) + math.cos(ang) * bone_len
            poses[idx][child, 1] = float(poses[idx][parent, 1]) + math.sin(ang) * bone_len
            poses[idx][child, 2] = poses[last][child, 2]
            poses[idx][child, 3] = max(float(poses[idx][child, 3]), 0.48)
            reconstructed[idx].add(child)
            fixed += 1

    return fixed


def _apply_bilateral_mirroring(
    poses: List[np.ndarray],
    bone_lengths: Dict[str, float],
    reconstructed: List[set],
) -> int:
    """
    En vistas laterales/oblicuas donde un brazo o pierna queda oculto detrás del cuerpo
    mientras el otro lado se ve nítidamente, transfiere el vector relativo del miembro
    visible manteniendo la longitud calibrada constante.
    """
    mirrored = 0
    for i, p in enumerate(poses):
        # Solo aplicar espejado cuando la cámara es lateral/casi lateral (hombros relativamente próximos en X)
        sh_dx = abs(float(p[lm.LEFT_SHOULDER, 0] - p[lm.RIGHT_SHOULDER, 0]))
        if sh_dx > bone_lengths["torso"] * 0.52:
            continue
        for group, lp, lc, rp, rc in MIRROR_PAIRS:
            blen = bone_lengths[group]
            vl, vr = float(p[lc, 3]), float(p[rc, 3])
            if vl < LOW_VIS and vr >= HIGH_VIS and float(p[lp, 3]) >= 0.35:
                ang = _angle2d(p[rp], p[rc])
                p[lc, 0] = float(p[lp, 0]) + math.cos(ang) * blen
                p[lc, 1] = float(p[lp, 1]) + math.sin(ang) * blen
                p[lc, 2] = -float(p[rc, 2])
                p[lc, 3] = 0.49
                reconstructed[i].add(lc)
                mirrored += 1
            elif vr < LOW_VIS and vl >= HIGH_VIS and float(p[rp, 3]) >= 0.35:
                ang = _angle2d(p[lp], p[lc])
                p[rc, 0] = float(p[rp, 0]) + math.cos(ang) * blen
                p[rc, 1] = float(p[rp, 1]) + math.sin(ang) * blen
                p[rc, 2] = -float(p[lc, 2])
                p[rc, 3] = 0.49
                reconstructed[i].add(rc)
                mirrored += 1
    return mirrored


def _enforce_bone_lengths(
    poses: List[np.ndarray],
    bone_lengths: Dict[str, float],
    reconstructed: List[set],
    tolerance: float = 0.16,
) -> int:
    """
    Proyección cinemática padre -> hijo: evita que un brazo o pierna se encoja o estire
    de forma antinatural cuando MediaPipe duda durante un movimiento rápido u oclusión.
    Solo restringe fuertemente cuando la longitud se desvía > 'tolerance' o la visibilidad es media/baja.
    """
    projected = 0
    for i, p in enumerate(poses):
        for parent, child, group, _ in BONE_CHAINS:
            target_len = bone_lengths[group]
            cur_len = _len2d(p[parent], p[child])
            if cur_len < 1e-5:
                continue
            lo = target_len * (1.0 - tolerance)
            hi = target_len * (1.0 + tolerance)
            vis_c = float(p[child, 3])
            # En proyecciones oblicuas se permite acortamiento hasta ~0.62*L si la confianza es muy alta
            if vis_c >= 0.80:
                lo = target_len * 0.62
                hi = target_len * 1.18
            if cur_len < lo or cur_len > hi:
                clamped_len = lo if cur_len < lo else hi
                # Mezclar suavemente hacia target_len para evitar saltos bruscos
                blend = 0.85 if vis_c < 0.65 else 0.65
                final_len = cur_len * (1.0 - blend) + clamped_len * blend
                ang = _angle2d(p[parent], p[child])
                p[child, 0] = float(p[parent, 0]) + math.cos(ang) * final_len
                p[child, 1] = float(p[parent, 1]) + math.sin(ang) * final_len
                if vis_c < 0.62:
                    reconstructed[i].add(child)
                projected += 1
    return projected


def _zero_phase_smooth(poses: List[np.ndarray], fps: float) -> None:
    """Suavizado bidireccional Savitzky-Golay (fase cero, sin retraso temporal)."""
    n = len(poses)
    if n < 7:
        return
    win = max(5, int(round(fps * 0.24)) | 1)
    win = min(win, n if n % 2 == 1 else n - 1)
    if win < 5:
        return
    stack = np.stack(poses, axis=0)  # (N, 33, 4)
    for j in range(33):
        for c in range(3):
            stack[:, j, c] = savgol_filter(stack[:, j, c], window_length=win, polyorder=2)
    for i in range(n):
        poses[i][:, :3] = stack[i, :, :3]


def refine_pose_sequence(
    poses: List[np.ndarray],
    fps: float = 25.0,
    aspect: float = 1.0,
) -> Tuple[List[np.ndarray], List[List[int]], Dict]:
    """
    Aplica el pipeline completo de mejora cinemática a una secuencia de poses (N, 33, 4)
    en espacio isotrópico (x escalado por width/height) para que un brazo horizontal y uno
    vertical tengan exactamente la misma longitud real:
      1. Calibración robusta de longitudes óseas por atleta (brazo, antebrazo, muslo, pantorrilla, tronco)
      2. Rechazo de saltos/outliers imposibles
      3. Interpolación ANGULAR por segmento en oclusiones cortas (mantiene longitud fija)
      4. Espejado bilateral del lado visible al brazo/pierna oculto en vistas laterales
      5. Proyección de longitud ósea constante en cadenas padre -> hijo
      6. Suavizado bidireccional sin lag (Savitzky-Golay)

    Devuelve: (poses_refinadas, reconstructed_joints_por_frame, estadisticas)
    """
    if not poses:
        return [], [], {}

    asp = max(float(aspect), 1e-4)
    work = [p.copy().astype(np.float64) for p in poses]
    if abs(asp - 1.0) >= 1e-4:
        for p in work:
            p[:, 0] *= asp
    reconstructed: List[set] = [set() for _ in range(len(work))]

    bone_lengths = calibrate_bone_lengths(work)
    outliers = _reject_joint_outliers(work, bone_lengths["torso"], fps)
    max_gap = max(8, int(round(fps * 0.75)))  # hasta ~0.75 s detrás del cuerpo

    # 1. Interpolación angular primero en oclusiones cortas (conserva el arco propio de cada brazo)
    interpolated = 0
    for parent, child, group, _ in BONE_CHAINS:
        interpolated += _angular_interpolate_chain(
            work, parent, child, bone_lengths[group], reconstructed, max_gap_frames=max_gap
        )

    # 2. Espejado bilateral para oclusiones largas o totales del lado lejano en vistas laterales
    mirrored = _apply_bilateral_mirroring(work, bone_lengths, reconstructed)

    # 3. Proyección de longitud ósea constante padre -> hijo
    projected = _enforce_bone_lengths(work, bone_lengths, reconstructed)

    # 4. Suavizado bidireccional sin retraso
    _zero_phase_smooth(work, fps)

    # 5. Re-proyección ligera final para garantizar que el suavizado no distorsione longitudes
    _enforce_bone_lengths(work, bone_lengths, reconstructed, tolerance=0.14)

    # Devolver coordenadas al espacio normalizado [0..1] de imagen
    if abs(asp - 1.0) >= 1e-4:
        for p in work:
            p[:, 0] /= asp

    stats = {
        "calibrated_lengths": bone_lengths,
        "aspect_used": round(asp, 4),
        "outliers_rejected": outliers,
        "limbs_mirrored": mirrored,
        "joints_angularly_interpolated": interpolated,
        "bone_projections": projected,
        "reconstructed_frames": sum(1 for s in reconstructed if s),
    }
    return work, [sorted(s) for s in reconstructed], stats
