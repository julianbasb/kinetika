"""Estimador de pose sobre vídeo usando MediaPipe Pose Landmarker (Tasks API) con aislamiento y refinamiento cinemático."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .filters import PoseSmoother
from .kinematics_refiner import refine_pose_sequence
from .subject_tracker import select_primary_subject

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODEL_URLS: Dict[str, str] = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}


def resolve_model_path(model_name: str = "full", download: bool = True) -> Path:
    """Devuelve la ruta local al archivo .task de MediaPipe, descargándolo si hace falta."""
    key = model_name if model_name in MODEL_URLS else "full"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / f"pose_landmarker_{key}.task"
    if target.exists() and target.stat().st_size > 100_000:
        return target
    if not download:
        raise FileNotFoundError(f"No se encontró el modelo de pose en {target}")
    logger.info("Descargando modelo MediaPipe '%s'...", key)
    urllib.request.urlretrieve(MODEL_URLS[key], target)
    return target


def _interpolate_missing(
    raw_seq: List[Optional[np.ndarray]],
    max_gap: int = 8,
) -> List[Optional[np.ndarray]]:
    """Rellena pequeñas oclusiones completas (1..max_gap frames) mediante interpolación lineal."""
    out = [p.copy() if p is not None else None for p in raw_seq]
    valid_indices = [i for i, p in enumerate(out) if p is not None]
    if len(valid_indices) < 2:
        return out

    for k in range(len(valid_indices) - 1):
        i0, i1 = valid_indices[k], valid_indices[k + 1]
        gap = i1 - i0 - 1
        if 1 <= gap <= max_gap:
            p0 = out[i0]
            p1 = out[i1]
            assert p0 is not None and p1 is not None
            for step in range(1, gap + 1):
                alpha = step / (gap + 1)
                interp = p0 * (1.0 - alpha) + p1 * alpha
                interp[:, 3] *= 0.85
                out[i0 + step] = interp
    return out


def extract_poses_from_video(
    video_path: str | Path,
    model_name: str = "full",
    max_fps: float = 30.0,
    max_frames: Optional[int] = None,
    min_detection_confidence: float = 0.36,
    min_presence_confidence: float = 0.36,
    min_tracking_confidence: float = 0.36,
    smooth: bool = True,
    max_poses: int = 5,
    enable_segmentation: bool = True,
) -> Tuple[List[np.ndarray], List[float], List[int], Dict, Dict[int, np.ndarray]]:
    """
    Lee un vídeo, detecta hasta 'max_poses' personas, extrae landmarks 2D + world 3D,
    aísla únicamente a la persona principal y aplica refinamiento cinemático con longitudes
    óseas calibradas (recuperando brazos/piernas ocultos detrás del cuerpo).
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el vídeo: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo: {path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 1e-3 or np.isnan(src_fps):
        src_fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    step = max(1, int(round(src_fps / max_fps))) if max_fps > 0 else 1
    eff_fps = src_fps / step

    model_path = resolve_model_path(model_name=model_name)
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=max(1, max_poses),
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
        output_segmentation_masks=enable_segmentation,
    )

    candidates_per_frame: List[List[np.ndarray]] = []
    world_cands_per_frame: List[List[np.ndarray]] = []
    all_ts: List[float] = []
    all_orig_idx: List[int] = []
    seg_masks: Dict[int, np.ndarray] = {}
    roll_sample_bgr: List[np.ndarray] = []
    frame_idx = 0
    sampled = 0
    last_ts_ms = -1
    roll_stride = max(1, (reported_frames // max(step, 1)) // 6) if reported_frames > 0 else 12

    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                if max_frames is not None and sampled >= max_frames:
                    break
                if len(roll_sample_bgr) < 6 and (sampled % roll_stride == 0):
                    sw = min(280, frame_bgr.shape[1])
                    sh = max(16, int(round(frame_bgr.shape[0] * (sw / max(frame_bgr.shape[1], 1)))))
                    roll_sample_bgr.append(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA))
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_s = frame_idx / src_fps
                ts_ms = int(round(ts_s * 1000.0))
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_img, ts_ms)
                frame_cands: List[np.ndarray] = []
                frame_wcands: List[np.ndarray] = []
                if result.pose_landmarks:
                    for pi, lms in enumerate(result.pose_landmarks):
                        arr = np.array(
                            [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)] for lm in lms],
                            dtype=np.float64,
                        )
                        frame_cands.append(arr)
                        if result.pose_world_landmarks and pi < len(result.pose_world_landmarks):
                            wlms = result.pose_world_landmarks[pi]
                            warr = np.array(
                                [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)] for lm in wlms],
                                dtype=np.float64,
                            )
                            frame_wcands.append(warr)
                        else:
                            frame_wcands.append(None)

                if enable_segmentation and result.segmentation_masks:
                    try:
                        m = result.segmentation_masks[0].numpy_view()
                        if m.ndim == 3:
                            m = m[:, :, 0]
                        mw = min(320, m.shape[1])
                        mh = max(1, int(round(m.shape[0] * (mw / m.shape[1]))))
                        seg_masks[frame_idx] = cv2.resize(m.astype(np.float32), (mw, mh), interpolation=cv2.INTER_LINEAR)
                    except Exception:
                        pass

                candidates_per_frame.append(frame_cands)
                world_cands_per_frame.append(frame_wcands)
                all_ts.append(ts_s)
                all_orig_idx.append(frame_idx)
                sampled += 1
            frame_idx += 1

    cap.release()

    from .camera_calibration import estimate_roll_from_image_bgr
    wall_roll_deg, wall_conf = estimate_roll_from_image_bgr(roll_sample_bgr)

    isolated_seq, iso_stats = select_primary_subject(candidates_per_frame)
    # Emparejar pose_world_landmarks correspondiente al sujeto ganador en cada frame
    isolated_world: List[Optional[np.ndarray]] = []
    for fi, chosen in enumerate(isolated_seq):
        if chosen is None:
            isolated_world.append(None)
            continue
        matched_w = None
        for ci, cand in enumerate(candidates_per_frame[fi]):
            if cand is chosen and ci < len(world_cands_per_frame[fi]):
                matched_w = world_cands_per_frame[fi][ci]
                break
        isolated_world.append(matched_w)

    detected_raw = sum(1 for p in isolated_seq if p is not None)
    filled_seq = _interpolate_missing(isolated_seq, max_gap=10)
    filled_world = _interpolate_missing(isolated_world, max_gap=10)

    smoother = PoseSmoother(min_cutoff=1.8, beta=0.055, d_cutoff=1.0)
    poses: List[np.ndarray] = []
    world_poses: List[Optional[np.ndarray]] = []
    timestamps: List[float] = []
    frame_indices: List[int] = []

    for pose, wpose, ts, fidx in zip(filled_seq, filled_world, all_ts, all_orig_idx):
        if pose is None:
            continue
        if smooth:
            pose = smoother.smooth(pose, ts)
        poses.append(pose)
        world_poses.append(wpose)
        timestamps.append(ts)
        frame_indices.append(fidx)

    # Refinamiento cinemático en espacio isotrópico (corrige proporción ancho/alto)
    aspect = float(max(width, 1)) / float(max(height, 1))
    reconstructed_joints: List[List[int]] = [[] for _ in poses]
    ref_stats: Dict = {}
    if poses:
        poses, reconstructed_joints, ref_stats = refine_pose_sequence(poses, fps=eff_fps, aspect=aspect)

    video_meta = {
        "filename": path.name,
        "width": width,
        "height": height,
        "src_fps": round(src_fps, 2),
        "fps": round(eff_fps, 2),
        "reported_frames": reported_frames,
        "sampled_frames": sampled,
        "detected_frames": detected_raw,
        "tracked_frames": len(poses),
        "detection_rate": round((detected_raw / sampled) * 100.0, 1) if sampled > 0 else 0.0,
        "model": model_name,
        "source": "mediapipe_video",
        "is_demo": False,
        "isolation": iso_stats,
        "refinement": ref_stats,
        "wall_roll_deg": wall_roll_deg,
        "wall_conf": wall_conf,
        "world_poses": world_poses,
        "reconstructed_joints": reconstructed_joints,
    }
    return poses, timestamps, frame_indices, video_meta, seg_masks
