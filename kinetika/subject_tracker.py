"""Aislamiento y seguimiento de la persona principal entre múltiples personas en el vídeo."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import landmarks as lm

CORE_JOINTS = [
    lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER,
    lm.LEFT_HIP, lm.RIGHT_HIP,
    lm.LEFT_KNEE, lm.RIGHT_KNEE,
    lm.LEFT_ANKLE, lm.RIGHT_ANKLE,
    lm.LEFT_ELBOW, lm.RIGHT_ELBOW,
    lm.LEFT_WRIST, lm.RIGHT_WRIST,
]


def _pose_metrics(pose: np.ndarray) -> Dict[str, float]:
    """Calcula área aparente, centroide, visibilidad y tamaño corporal de un candidato (33, 4)."""
    vis_mask = pose[CORE_JOINTS, 3] >= 0.25
    pts = pose[CORE_JOINTS, :2][vis_mask]
    if len(pts) < 4:
        return {"area": 0.0, "cx": 0.5, "cy": 0.5, "vis": 0.0, "span": 0.0, "valid": 0.0}

    min_x, min_y = np.clip(pts.min(axis=0), 0.0, 1.0)
    max_x, max_y = np.clip(pts.max(axis=0), 0.0, 1.0)
    w = max(0.0, float(max_x - min_x))
    h = max(0.0, float(max_y - min_y))
    area = w * h

    hip_l, hip_r = pose[lm.LEFT_HIP], pose[lm.RIGHT_HIP]
    cx = float(0.5 * (hip_l[0] + hip_r[0]))
    cy = float(0.5 * (hip_l[1] + hip_r[1]))
    vis = float(np.mean(pose[CORE_JOINTS, 3]))
    # Proximidad al centro (0..1; 1 = perfectamente centrado)
    dist_center = math.hypot(cx - 0.5, cy - 0.5)
    centrality = max(0.0, 1.0 - dist_center / 0.72)

    return {
        "area": area,
        "w": w,
        "h": h,
        "cx": cx,
        "cy": cy,
        "vis": vis,
        "centrality": centrality,
        "valid": 1.0,
    }


def _pose_bbox(pose: np.ndarray) -> Tuple[float, float, float, float]:
    pts = pose[CORE_JOINTS, :2]
    min_x, min_y = np.clip(pts.min(axis=0), 0.0, 1.0)
    max_x, max_y = np.clip(pts.max(axis=0), 0.0, 1.0)
    return float(min_x), float(min_y), float(max_x), float(max_y)


def _iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 1e-6 else 0.0


@dataclass
class _Tracklet:
    track_id: int
    observations: Dict[int, np.ndarray] = field(default_factory=dict)  # frame_idx -> pose
    last_frame: int = -1
    last_center: Tuple[float, float] = (0.5, 0.5)
    last_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def select_primary_subject(
    candidates_per_frame: List[List[np.ndarray]],
    max_center_dist: float = 0.24,
    max_gap_frames: int = 18,
) -> Tuple[List[Optional[np.ndarray]], Dict]:
    """
    Construye trayectorias (tracklets) para todas las personas detectadas en el vídeo
    y aísla ÚNICAMENTE a la persona principal usando:
      1. Tamaño aparente en plano (evita personas pequeñas al fondo)
      2. Proximidad al centro del encuadre
      3. Energía de movimiento articular (diferencia al atleta activo de alguien quieto/póster)
      4. Persistencia temporal y completitud de articulaciones

    Devuelve la secuencia aislada (uno por frame o None) y estadísticas del aislamiento.
    """
    n_frames = len(candidates_per_frame)
    if n_frames == 0:
        return [], {"tracks_found": 0, "distractors_filtered": 0, "isolation_confidence": 0.0}

    tracklets: List[_Tracklet] = []
    next_id = 0
    total_candidates = 0
    max_people_in_frame = 0

    for fi, cands in enumerate(candidates_per_frame):
        max_people_in_frame = max(max_people_in_frame, len(cands))
        total_candidates += len(cands)
        if not cands:
            continue

        used_tracks = set()
        # Ordenar candidatos priorizando tamaño y visibilidad, y deduplicar cajas solapadas
        raw_scored = sorted(
            [(pose, _pose_metrics(pose), _pose_bbox(pose)) for pose in cands],
            key=lambda x: x[1]["area"] * (0.5 + x[1]["vis"]),
            reverse=True,
        )
        scored_cands = []
        for item in raw_scored:
            if item[1]["valid"] < 0.5 or item[1]["area"] < 0.012:
                continue
            if any(_iou(item[2], prev[2]) > 0.55 for prev in scored_cands):
                continue
            scored_cands.append(item)

        for pose, m, bbox in scored_cands:
            best_t: Optional[_Tracklet] = None
            best_affinity = -1.0
            for tr in tracklets:
                if tr.track_id in used_tracks:
                    continue
                gap = fi - tr.last_frame
                if gap <= 0 or gap > max_gap_frames:
                    continue
                dist = math.hypot(m["cx"] - tr.last_center[0], m["cy"] - tr.last_center[1])
                if dist > max_center_dist * (1.0 + gap * 0.08):
                    continue
                overlap = _iou(bbox, tr.last_bbox)
                stab_bonus = min(0.35, len(tr.observations) / 45.0)
                affinity = overlap * 1.4 + max(0.0, 1.0 - dist / max_center_dist) + stab_bonus
                if affinity > best_affinity:
                    best_affinity = affinity
                    best_t = tr

            if best_t is None:
                tr = _Tracklet(track_id=next_id)
                next_id += 1
                tracklets.append(tr)
                best_t = tr

            best_t.observations[fi] = pose
            best_t.last_frame = fi
            best_t.last_center = (m["cx"], m["cy"])
            best_t.last_bbox = bbox
            used_tracks.add(best_t.track_id)

    if not tracklets:
        return [None] * n_frames, {
            "tracks_found": 0,
            "distractors_filtered": 0,
            "max_people_in_frame": max_people_in_frame,
            "isolation_confidence": 0.0,
        }

    # Puntuar cada trayectoria para elegir exclusivamente a la persona principal
    scored_tracks: List[Tuple[float, _Tracklet, Dict[str, float]]] = []
    max_area_global = max(
        float(np.median([_pose_metrics(p)["area"] for p in tr.observations.values()]))
        for tr in tracklets
    ) or 1e-4

    # Energía de movimiento articular (desplazamiento medio frame a frame de muñecas/codos/cadera/rodillas)
    def _motion_energy(tr: _Tracklet) -> float:
        idxs = sorted(tr.observations.keys())
        if len(idxs) < 2:
            return 0.0
        move_joints = [lm.LEFT_HIP, lm.RIGHT_HIP, lm.LEFT_KNEE, lm.RIGHT_KNEE, lm.LEFT_WRIST, lm.RIGHT_WRIST, lm.LEFT_ELBOW, lm.RIGHT_ELBOW]
        diffs = []
        for a, b in zip(idxs[:-1], idxs[1:]):
            pa = tr.observations[a][move_joints, :2]
            pb = tr.observations[b][move_joints, :2]
            diffs.append(float(np.mean(np.linalg.norm(pb - pa, axis=1))))
        # Usamos p90 / varianza combinada para premiar a quien hace repeticiones y no a quien tiembla
        return float(np.sum(diffs) / max(len(idxs), 1))

    energies = [_motion_energy(tr) for tr in tracklets]
    max_energy = max(energies) or 1e-4

    for tr, en in zip(tracklets, energies):
        mets = [_pose_metrics(p) for p in tr.observations.values()]
        med_area = float(np.median([m["area"] for m in mets]))
        med_cent = float(np.median([m["centrality"] for m in mets]))
        med_vis = float(np.median([m["vis"] for m in mets]))
        persistence = len(tr.observations) / max(n_frames, 1)

        area_norm = min(1.0, med_area / max_area_global)
        energy_norm = min(1.0, en / max_energy)

        score = (
            area_norm * 0.36
            + med_cent * 0.22
            + persistence * 0.20
            + energy_norm * 0.14
            + med_vis * 0.08
        )
        scored_tracks.append((score, tr, {
            "score": round(score, 3),
            "area_pct": round(med_area * 100.0, 1),
            "persistence_pct": round(persistence * 100.0, 1),
            "centrality": round(med_cent, 2),
            "motion": round(energy_norm, 2),
        }))

    scored_tracks.sort(key=lambda x: x[0], reverse=True)
    best_score, winner, win_stats = scored_tracks[0]

    # Unir fragmentos (tracklets) del mismo sujeto principal separados por oclusiones o paneos breves
    stitched_obs: Dict[int, np.ndarray] = dict(winner.observations)
    merged_ids = {winner.track_id}
    winner_area = max(win_stats["area_pct"] / 100.0, 1e-4)
    stitched_more = True
    while stitched_more:
        stitched_more = False
        cur_keys = sorted(stitched_obs.keys())
        for _, cand_tr, cand_st in scored_tracks[1:]:
            if cand_tr.track_id in merged_ids:
                continue
            cand_area = cand_st["area_pct"] / 100.0
            area_ratio = cand_area / winner_area
            if area_ratio < 0.45 or area_ratio > 2.2:
                continue
            c_keys = sorted(cand_tr.observations.keys())
            overlap_cnt = sum(1 for k in c_keys if k in stitched_obs)
            if overlap_cnt > min(3, int(len(c_keys) * 0.15)):
                continue
            min_gap = 10**9
            pair_a = None
            pair_b = None
            for ck in (c_keys[0], c_keys[-1]):
                for wk in cur_keys:
                    g = abs(ck - wk)
                    if g < min_gap:
                        min_gap = g
                        pair_a = cand_tr.observations[ck]
                        pair_b = stitched_obs[wk]
            if pair_a is None or pair_b is None or min_gap > max(48, max_gap_frames * 3):
                continue
            ma, mb = _pose_metrics(pair_a), _pose_metrics(pair_b)
            dist = math.hypot(ma["cx"] - mb["cx"], ma["cy"] - mb["cy"])
            ov = _iou(_pose_bbox(pair_a), _pose_bbox(pair_b))
            if dist <= 0.30 or ov >= 0.22:
                for k, p in cand_tr.observations.items():
                    if k not in stitched_obs:
                        stitched_obs[k] = p
                merged_ids.add(cand_tr.track_id)
                stitched_more = True

    remaining = [(sc, tr, st) for sc, tr, st in scored_tracks if tr.track_id not in merged_ids]
    second_score = remaining[0][0] if remaining else 0.0
    margin = max(0.0, best_score - second_score)
    conf = min(0.99, 0.55 + margin * 0.9) if remaining else 0.98

    isolated: List[Optional[np.ndarray]] = [stitched_obs.get(i) for i in range(n_frames)]
    distractors = sum(len(tr.observations) for _, tr, _ in remaining)
    final_persistence = round((len(stitched_obs) / max(n_frames, 1)) * 100.0, 1)

    stats = {
        "tracks_found": 1 + len(remaining),
        "max_people_in_frame": max_people_in_frame,
        "distractors_filtered_frames": distractors,
        "distractor_people_count": len(remaining),
        "winner_persistence_pct": final_persistence,
        "winner_area_pct": win_stats["area_pct"],
        "isolation_confidence": round(conf, 2),
    }
    return isolated, stats


def build_subject_mask(
    height: int,
    width: int,
    pose: List[List[float]],
    raw_seg_mask: Optional[np.ndarray] = None,
    min_vis: float = 0.22,
) -> np.ndarray:
    """
    Genera una máscara suave [0..1] (H, W) que envuelve ÚNICAMENTE a la persona principal.
    Si existe una máscara de segmentación de MediaPipe, la intersecta con la cápsula
    anatómica del esqueleto ganador para excluir a otras personas de fondo.
    """
    corridor = np.zeros((height, width), dtype=np.uint8)
    scale = max(0.6, min(2.0, min(width, height) / 720.0))

    # Estimar ancho corporal a partir de la longitud del tronco o distancia entre hombros
    def pt(idx: int) -> Tuple[int, int]:
        return int(round(pose[idx][0] * width)), int(round(pose[idx][1] * height))

    sh_l, sh_r = pose[lm.LEFT_SHOULDER], pose[lm.RIGHT_SHOULDER]
    hip_l, hip_r = pose[lm.LEFT_HIP], pose[lm.RIGHT_HIP]
    mid_sh = (0.5 * (sh_l[0] + sh_r[0]) * width, 0.5 * (sh_l[1] + sh_r[1]) * height)
    mid_hip = (0.5 * (hip_l[0] + hip_r[0]) * width, 0.5 * (hip_l[1] + hip_r[1]) * height)
    torso_px = max(48.0, math.hypot(mid_sh[0] - mid_hip[0], mid_sh[1] - mid_hip[1]))

    # Dibujar cápsulas anchas alrededor de cada segmento del esqueleto ganador
    for seg in lm.SKELETON_SEGMENTS:
        v1 = pose[seg.start][3] if len(pose[seg.start]) >= 4 else 1.0
        v2 = pose[seg.end][3] if len(pose[seg.end]) >= 4 else 1.0
        if v1 < min_vis or v2 < min_vis:
            continue
        thick = max(24, int(round(torso_px * (0.42 if seg.group == "tronco" else 0.30 if seg.group in ("muslo", "pantorrilla") else 0.24))))
        cv2.line(corridor, pt(seg.start), pt(seg.end), 255, thick, cv2.LINE_AA)

    # Rellenar el polígono del torso y cabeza para no dejar huecos
    torso_pts = np.array([pt(lm.LEFT_SHOULDER), pt(lm.RIGHT_SHOULDER), pt(lm.RIGHT_HIP), pt(lm.LEFT_HIP)], dtype=np.int32)
    cv2.fillConvexPoly(corridor, torso_pts, 255)
    if (pose[lm.NOSE][3] if len(pose[lm.NOSE]) >= 4 else 1.0) >= min_vis:
        nose = pt(lm.NOSE)
        head_r = max(22, int(round(torso_px * 0.28)))
        cv2.circle(corridor, nose, head_r, 255, -1, cv2.LINE_AA)

    # Expandir ligeramente para no recortar ropa/hombros
    ksize = max(15, int(round(25 * scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    corridor = cv2.dilate(corridor, kernel, iterations=1)

    if raw_seg_mask is not None and raw_seg_mask.size > 0:
        seg = raw_seg_mask.astype(np.float32)
        if seg.shape[0] != height or seg.shape[1] != width:
            seg = cv2.resize(seg, (width, height), interpolation=cv2.INTER_LINEAR)
        seg = np.clip(seg, 0.0, 1.0)
        # Mantener solo los píxeles de persona que pertenecen al corredor del sujeto principal
        corridor_f = cv2.GaussianBlur(corridor.astype(np.float32) / 255.0, (ksize, ksize), 0)
        combined = seg * corridor_f
    else:
        combined = cv2.GaussianBlur(corridor.astype(np.float32) / 255.0, (ksize * 2 - 1, ksize * 2 - 1), 0)

    return np.clip(combined, 0.0, 1.0)
