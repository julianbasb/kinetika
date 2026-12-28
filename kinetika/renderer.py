"""Renderizador de vídeo con aislamiento de la persona principal, esqueleto de palitos, estelas, ángulos y RIR."""

from __future__ import annotations

import math
import shutil
import subprocess
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import landmarks as lm
from .subject_tracker import build_subject_mask

# Paleta BGR para OpenCV (alto contraste sobre entornos de gimnasio)
COLOR_LEFT = (248, 189, 56)     # #38bdf8 cyan
COLOR_RIGHT = (60, 146, 251)    # #fb923c naranja
COLOR_CENTER = (240, 244, 248)  # #f8f4f0 blanco suave
COLOR_GOOD = (94, 197, 34)      # #22c55e esmeralda
COLOR_WARN = (11, 158, 245)     # #f59e0b ámbar
COLOR_ERR = (68, 68, 239)       # #ef4444 rojo alerta
COLOR_BG_CHIP = (24, 22, 20)
COLOR_TEXT = (245, 247, 250)
COLOR_MUTED = (176, 182, 190)


def _pt_px(pose: List[List[float]], idx: int, w: int, h: int) -> Tuple[int, int]:
    return int(round(pose[idx][0] * w)), int(round(pose[idx][1] * h))


def _vis(pose: List[List[float]], idx: int) -> float:
    return float(pose[idx][3]) if len(pose[idx]) >= 4 else 1.0


def _draw_rounded_chip(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_scale: float = 0.5,
    text_color: Tuple[int, int, int] = COLOR_TEXT,
    bg_color: Tuple[int, int, int] = COLOR_BG_CHIP,
    border_color: Optional[Tuple[int, int, int]] = None,
    alpha: float = 0.80,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 8, 5
    x, y = pos
    x1 = max(2, x - pad_x)
    y1 = max(2, y - th - pad_y)
    x2 = min(img.shape[1] - 2, x + tw + pad_x)
    y2 = min(img.shape[0] - 2, y + baseline + pad_y)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)
    if border_color is not None:
        cv2.rectangle(img, (x1, y1), (x2, y2), border_color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x1 + pad_x, y2 - baseline - pad_y + 1), font, font_scale, text_color, thickness, cv2.LINE_AA)


def _draw_angle_arc(
    img: np.ndarray,
    a: Tuple[int, int],
    b: Tuple[int, int],
    c: Tuple[int, int],
    angle_deg: float,
    radius: int,
    color: Tuple[int, int, int],
    label: str,
) -> None:
    va = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    vc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    if np.linalg.norm(va) < 1e-3 or np.linalg.norm(vc) < 1e-3:
        return
    ang_a = math.degrees(math.atan2(va[1], va[0]))
    ang_c = math.degrees(math.atan2(vc[1], vc[0]))
    diff = (ang_c - ang_a + 180.0) % 360.0 - 180.0
    cv2.ellipse(img, b, (radius, radius), 0, ang_a, ang_a + diff, color, 2, cv2.LINE_AA)
    mid_rad = math.radians(ang_a + diff * 0.5)
    lx = int(round(b[0] + math.cos(mid_rad) * (radius + 36)))
    ly = int(round(b[1] + math.sin(mid_rad) * (radius + 28)))
    label_txt = f"{label} {angle_deg:.0f}°"
    (tw, _), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    _draw_rounded_chip(img, label_txt, (lx - tw // 2, ly), font_scale=0.45, text_color=COLOR_TEXT, border_color=color)


def _isolate_background(
    canvas: np.ndarray,
    pose: List[List[float]],
    raw_seg_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Desenfoca, desatura y atenúa el fondo para aislar visualmente a la persona principal."""
    h, w = canvas.shape[:2]
    mask = build_subject_mask(h, w, pose, raw_seg_mask=raw_seg_mask)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    desat = cv2.addWeighted(canvas, 0.25, gray_bgr, 0.75, 0)
    bg_blur = cv2.GaussianBlur(desat, (31, 31), 0)
    bg_dark = (bg_blur.astype(np.float32) * 0.36).astype(np.uint8)
    alpha = mask[:, :, np.newaxis]
    out = canvas.astype(np.float32) * alpha + bg_dark.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_pose_frame(
    frame_bgr: np.ndarray,
    frame_data: Dict,
    report: Dict,
    trails: Dict[int, deque],
    raw_seg_mask: Optional[np.ndarray] = None,
    isolate_subject: bool = True,
    show_trails: bool = True,
    show_angles: bool = True,
    show_hud: bool = True,
    bg_dim: float = 0.16,
    min_vis: float = 0.25,
) -> np.ndarray:
    """Dibuja aislamiento del sujeto principal, esqueleto de palitos, estelas, ángulos y HUD."""
    pose = frame_data["landmarks"]
    fault_groups = set(frame_data.get("fault_groups", []))
    h, w = frame_bgr.shape[:2]
    scale = max(0.65, min(1.5, min(w, h) / 720.0))

    if isolate_subject:
        canvas = _isolate_background(frame_bgr, pose, raw_seg_mask=raw_seg_mask)
    else:
        canvas = frame_bgr.copy()
        if bg_dim > 0.01:
            dark = np.zeros_like(canvas)
            cv2.addWeighted(dark, float(np.clip(bg_dim, 0.0, 0.85)), canvas, 1.0 - float(np.clip(bg_dim, 0.0, 0.85)), 0, canvas)

    # Actualizar y dibujar estelas de trayectoria (muñeca, codo, rodilla, tobillo)
    if show_trails:
        trail_indices = lm.TRAIL_JOINTS["pierna"] + lm.TRAIL_JOINTS["brazo"]
        for idx in trail_indices:
            if _vis(pose, idx) >= min_vis:
                trails.setdefault(idx, deque(maxlen=22)).append(_pt_px(pose, idx, w, h))
            dq = trails.get(idx)
            if dq and len(dq) >= 2:
                is_left = idx in (lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.LEFT_WRIST, lm.LEFT_ELBOW)
                base_col = COLOR_LEFT if is_left else COLOR_RIGHT
                pts = list(dq)
                for k in range(1, len(pts)):
                    frac = k / len(pts)
                    col = tuple(int(c * (0.35 + 0.65 * frac)) for c in base_col)
                    thick = max(1, int(round((1.5 + 2.5 * frac) * scale)))
                    cv2.line(canvas, pts[k - 1], pts[k], col, thick, cv2.LINE_AA)

    # Huesos del esqueleto de palitos (segmentos reconstruidos por oclusión van discontinuos)
    recon_set = set(frame_data.get("reconstructed_joints", []))
    base_thick = max(3, int(round(5.0 * scale)))
    for seg in lm.SKELETON_SEGMENTS:
        if _vis(pose, seg.start) < min_vis or _vis(pose, seg.end) < min_vis:
            continue
        p1 = _pt_px(pose, seg.start, w, h)
        p2 = _pt_px(pose, seg.end, w, h)
        thick = max(2, int(round(base_thick * seg.thickness)))

        if seg.group in fault_groups:
            color = COLOR_ERR
        elif seg.side == "left":
            color = COLOR_LEFT
        elif seg.side == "right":
            color = COLOR_RIGHT
        else:
            color = COLOR_CENTER

        is_est = seg.start in recon_set or seg.end in recon_set
        if is_est:
            dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            steps = max(2, int(dist // max(8, int(10 * scale))))
            for k in range(0, steps, 2):
                t0, t1 = k / steps, min(1.0, (k + 1) / steps)
                a = (int(p1[0] + (p2[0] - p1[0]) * t0), int(p1[1] + (p2[1] - p1[1]) * t0))
                b = (int(p1[0] + (p2[0] - p1[0]) * t1), int(p1[1] + (p2[1] - p1[1]) * t1))
                cv2.line(canvas, a, b, (12, 14, 18), thick + 2, cv2.LINE_AA)
                cv2.line(canvas, a, b, color, max(2, thick - 1), cv2.LINE_AA)
        else:
            cv2.line(canvas, p1, p2, (12, 14, 18), thick + 4, cv2.LINE_AA)
            cv2.line(canvas, p1, p2, color, thick, cv2.LINE_AA)

    # Cabeza y cuello
    if _vis(pose, lm.LEFT_SHOULDER) >= min_vis and _vis(pose, lm.RIGHT_SHOULDER) >= min_vis and _vis(pose, lm.NOSE) >= min_vis:
        ls = _pt_px(pose, lm.LEFT_SHOULDER, w, h)
        rs = _pt_px(pose, lm.RIGHT_SHOULDER, w, h)
        mid_sh = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)
        nose = _pt_px(pose, lm.NOSE, w, h)
        cv2.line(canvas, mid_sh, nose, (12, 14, 18), base_thick + 2, cv2.LINE_AA)
        cv2.line(canvas, mid_sh, nose, COLOR_CENTER, max(2, base_thick - 1), cv2.LINE_AA)
        head_r = max(10, int(round(math.hypot(nose[0] - mid_sh[0], nose[1] - mid_sh[1]) * 0.42)))
        head_r = min(head_r, int(round(48 * scale)))
        cv2.circle(canvas, nose, head_r, (12, 14, 18), 4, cv2.LINE_AA)
        cv2.circle(canvas, nose, head_r, COLOR_CENTER, 2, cv2.LINE_AA)

    # Articulaciones
    for j in lm.KEY_JOINTS:
        if _vis(pose, j) < min_vis:
            continue
        p = _pt_px(pose, j, w, h)
        is_left = j in (
            lm.LEFT_SHOULDER, lm.LEFT_ELBOW, lm.LEFT_WRIST,
            lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.LEFT_HEEL, lm.LEFT_FOOT_INDEX,
        )
        col = COLOR_LEFT if is_left else COLOR_RIGHT
        rad = max(3, int(round(4.0 * scale))) if j in (lm.LEFT_HEEL, lm.RIGHT_HEEL, lm.LEFT_FOOT_INDEX, lm.RIGHT_FOOT_INDEX) else max(5, int(round(7.0 * scale)))
        cv2.circle(canvas, p, rad + 2, (12, 14, 18), -1, cv2.LINE_AA)
        cv2.circle(canvas, p, rad, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, p, max(2, rad // 2), (245, 248, 252), -1, cv2.LINE_AA)

    # Arcos y etiquetas de ángulos
    if show_angles:
        angles = frame_data["angles"]
        vis_l = sum(_vis(pose, i) for i in (lm.LEFT_HIP, lm.LEFT_KNEE, lm.LEFT_ANKLE, lm.LEFT_SHOULDER, lm.LEFT_ELBOW))
        vis_r = sum(_vis(pose, i) for i in (lm.RIGHT_HIP, lm.RIGHT_KNEE, lm.RIGHT_ANKLE, lm.RIGHT_SHOULDER, lm.RIGHT_ELBOW))
        use_l = vis_l >= vis_r

        hip_i = lm.LEFT_HIP if use_l else lm.RIGHT_HIP
        knee_i = lm.LEFT_KNEE if use_l else lm.RIGHT_KNEE
        ankle_i = lm.LEFT_ANKLE if use_l else lm.RIGHT_ANKLE
        sh_i = lm.LEFT_SHOULDER if use_l else lm.RIGHT_SHOULDER
        el_i = lm.LEFT_ELBOW if use_l else lm.RIGHT_ELBOW
        wr_i = lm.LEFT_WRIST if use_l else lm.RIGHT_WRIST

        arc_r = max(20, int(round(28 * scale)))
        ex_id = report["exercise"]["id"]
        mode = report["exercise"].get("overlay_mode") or ("lower" if ex_id in ("squat", "lunge", "deadlift", "hip_thrust") else "upper")

        if mode == "ankle":
            toe_i = lm.LEFT_FOOT_INDEX if use_l else lm.RIGHT_FOOT_INDEX
            if _vis(pose, knee_i) >= min_vis and _vis(pose, ankle_i) >= min_vis and _vis(pose, toe_i) >= min_vis:
                a_col = COLOR_ERR if "pie" in fault_groups else COLOR_GOOD
                _draw_angle_arc(canvas, _pt_px(pose, knee_i, w, h), _pt_px(pose, ankle_i, w, h), _pt_px(pose, toe_i, w, h), angles.get("ankle", 90.0), arc_r, a_col, "Tob")
            if _vis(pose, hip_i) >= min_vis and _vis(pose, knee_i) >= min_vis and _vis(pose, ankle_i) >= min_vis:
                k_col = COLOR_ERR if "pantorrilla" in fault_groups else COLOR_LEFT
                _draw_angle_arc(canvas, _pt_px(pose, hip_i, w, h), _pt_px(pose, knee_i, w, h), _pt_px(pose, ankle_i, w, h), angles["knee"], arc_r, k_col, "Rod")
        elif mode == "lower":
            if _vis(pose, hip_i) >= min_vis and _vis(pose, knee_i) >= min_vis and _vis(pose, ankle_i) >= min_vis:
                k_col = COLOR_ERR if "pantorrilla" in fault_groups else COLOR_GOOD
                _draw_angle_arc(canvas, _pt_px(pose, hip_i, w, h), _pt_px(pose, knee_i, w, h), _pt_px(pose, ankle_i, w, h), angles["knee"], arc_r, k_col, "Rod")
            if _vis(pose, sh_i) >= min_vis and _vis(pose, hip_i) >= min_vis and _vis(pose, knee_i) >= min_vis:
                h_col = COLOR_ERR if "tronco" in fault_groups else COLOR_WARN if angles["torso_tilt"] > 42 else COLOR_LEFT
                _draw_angle_arc(canvas, _pt_px(pose, sh_i, w, h), _pt_px(pose, hip_i, w, h), _pt_px(pose, knee_i, w, h), angles["hip"], arc_r, h_col, "Cad")
        else:
            if _vis(pose, sh_i) >= min_vis and _vis(pose, el_i) >= min_vis and _vis(pose, wr_i) >= min_vis:
                e_col = COLOR_ERR if "antebrazo" in fault_groups else COLOR_GOOD
                _draw_angle_arc(canvas, _pt_px(pose, sh_i, w, h), _pt_px(pose, el_i, w, h), _pt_px(pose, wr_i, w, h), angles["elbow"], arc_r, e_col, "Codo")
            if _vis(pose, hip_i) >= min_vis and _vis(pose, sh_i) >= min_vis and _vis(pose, el_i) >= min_vis:
                s_col = COLOR_ERR if "brazo" in fault_groups else COLOR_RIGHT
                _draw_angle_arc(canvas, _pt_px(pose, hip_i, w, h), _pt_px(pose, sh_i, w, h), _pt_px(pose, el_i, w, h), angles["shoulder"], arc_r, s_col, "Hom")

    # HUD
    if show_hud:
        ex = report["exercise"]
        sm = report["summary"]
        ft = report.get("fatigue") or {}
        rep_txt = f"Rep {frame_data['rep']}/{sm['total_reps']}" if frame_data.get("rep") else f"Reps: {sm['total_reps']}"
        tone_col = COLOR_GOOD if sm["verdict_tone"] == "good" else COLOR_WARN if sm["verdict_tone"] == "warning" else COLOR_ERR

        panel_w = int(round(320 * scale))
        panel_h = int(round(112 * scale))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (16, 16), (16 + panel_w, 16 + panel_h), (14, 16, 22), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(canvas, (16, 16), (16 + panel_w, 16 + panel_h), (64, 72, 84), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (16, 16), (20, 16 + panel_h), tone_col, -1)

        cv2.putText(canvas, f"KINETIKA  |  {ex['name_es']}", (32, int(round(16 + 26 * scale))), cv2.FONT_HERSHEY_SIMPLEX, 0.56 * scale, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{frame_data['phase']}", (32, int(round(16 + 50 * scale))), cv2.FONT_HERSHEY_SIMPLEX, 0.46 * scale, COLOR_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{rep_txt}  |  Forma: {sm['form_score']:.0f}/100", (32, int(round(16 + 74 * scale))), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, tone_col, 1, cv2.LINE_AA)
        rir_lbl = (
            ft.get("rir_range_label", "RIR N/A")
            .replace("–", "-")
            .replace("≥", ">=")
            .replace("í", "i")
            .replace("á", "a")
            .replace("é", "e")
            .replace("ó", "o")
            .replace("ú", "u")
        )
        cv2.putText(canvas, f"Fallo est.: {rir_lbl}", (32, int(round(16 + 98 * scale))), cv2.FONT_HERSHEY_SIMPLEX, 0.44 * scale, COLOR_LEFT, 1, cv2.LINE_AA)

        # Barra de profundidad en el borde derecho
        bar_w = max(12, int(round(14 * scale)))
        bar_h = int(round(h * 0.45))
        bx = w - 34 - bar_w
        by = (h - bar_h) // 2
        overlay = canvas.copy()
        cv2.rectangle(overlay, (bx, by), (bx + bar_w, by + bar_h), (14, 16, 22), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + bar_h), (80, 88, 100), 1)

        prim_val = frame_data["angles"].get(ex["primary_angle"], ex["ideal_start_angle"])
        span = ex["ideal_peak_angle"] - ex["ideal_start_angle"]
        prog = 0.0 if abs(span) < 1e-4 else float(np.clip((prim_val - ex["ideal_start_angle"]) / span, 0.0, 1.0))
        fill_h = int(round(bar_h * prog))
        fill_col = COLOR_GOOD if prog >= 0.85 else COLOR_WARN if prog >= 0.55 else COLOR_LEFT
        cv2.rectangle(canvas, (bx + 2, by + bar_h - fill_h), (bx + bar_w - 2, by + bar_h - 2), fill_col, -1)
        ptxt = f"{int(round(prog * 100))}%"
        (ptw, _), _ = cv2.getTextSize(ptxt, cv2.FONT_HERSHEY_SIMPLEX, 0.42 * scale, 1)
        _draw_rounded_chip(canvas, ptxt, (bx + bar_w // 2 - ptw // 2, by + bar_h + 24), font_scale=0.42 * scale, border_color=fill_col)

        _draw_rounded_chip(canvas, "IZQ", (16, h - 18), font_scale=0.42 * scale, text_color=COLOR_LEFT, border_color=COLOR_LEFT)
        _draw_rounded_chip(canvas, "DER", (64, h - 18), font_scale=0.42 * scale, text_color=COLOR_RIGHT, border_color=COLOR_RIGHT)
        if isolate_subject:
            _draw_rounded_chip(canvas, "SUJETO AISLADO", (118, h - 18), font_scale=0.40 * scale, text_color=COLOR_GOOD, border_color=COLOR_GOOD)
        if fault_groups:
            _draw_rounded_chip(canvas, "ALERTA FORMA", (252 if isolate_subject else 118, h - 18), font_scale=0.40 * scale, text_color=COLOR_ERR, border_color=COLOR_ERR)

    return canvas


def transcode_to_h264(input_path: Path, output_path: Path) -> Path:
    """Re-codifica a H.264 (yuv420p + faststart) para reproducción universal en navegadores."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copyfile(input_path, output_path)
        return output_path

    cmd = [
        ffmpeg, "-y", "-i", str(input_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Error al convertir vídeo a H.264: {res.stderr[-400:]}")
    return output_path


def render_annotated_video(
    input_video: str | Path,
    output_video: str | Path,
    report: Dict,
    frame_indices: List[int],
    seg_masks: Optional[Dict[int, np.ndarray]] = None,
    isolate_subject: bool = True,
    show_trails: bool = True,
    show_angles: bool = True,
    show_hud: bool = True,
    bg_dim: float = 0.16,
) -> Path:
    """Renderiza el vídeo completo con aislamiento del sujeto principal y esqueleto de palitos."""
    in_path = Path(input_video)
    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".raw.mp4")

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo de entrada: {in_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    even_w = w if w % 2 == 0 else w - 1
    even_h = h if h % 2 == 0 else h - 1
    out_fps = float(report["meta"].get("fps", 30.0) or 30.0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, out_fps, (even_w, even_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("No se pudo inicializar el escritor de vídeo.")

    idx_to_frame = {fidx: fd for fidx, fd in zip(frame_indices, report["frames"])}
    trails: Dict[int, deque] = {}
    cur_idx = 0
    written = 0

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if cur_idx in idx_to_frame:
            fd = idx_to_frame[cur_idx]
            if frame_bgr.shape[1] != even_w or frame_bgr.shape[0] != even_h:
                frame_bgr = cv2.resize(frame_bgr, (even_w, even_h))
            raw_mask = seg_masks.get(cur_idx) if seg_masks else None
            annotated = draw_pose_frame(
                frame_bgr,
                fd,
                report,
                trails=trails,
                raw_seg_mask=raw_mask,
                isolate_subject=isolate_subject,
                show_trails=show_trails,
                show_angles=show_angles,
                show_hud=show_hud,
                bg_dim=bg_dim,
            )
            writer.write(annotated)
            written += 1
        cur_idx += 1

    cap.release()
    writer.release()

    if written == 0:
        raise RuntimeError("No se escribió ningún frame en el vídeo anotado.")

    transcode_to_h264(tmp_path, out_path)
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)
    return out_path
