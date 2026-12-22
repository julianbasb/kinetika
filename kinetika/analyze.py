"""CLI de Kinétika: aísla a la persona principal, detecta ejercicio, estima pose y RIR al fallo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .biomechanics import analyze_pose_sequence, render_markdown_report
from .exercises import EXERCISES
from .pose_estimator import extract_poses_from_video
from .renderer import render_annotated_video


def run_analysis(
    input_video: str | Path,
    output_dir: str | Path,
    exercise: str = "auto",
    model: str = "full",
    max_fps: float = 30.0,
    show_trails: bool = True,
    show_angles: bool = True,
    isolate_subject: bool = True,
    bg_dim: float = 0.16,
) -> dict:
    in_path = Path(input_video)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    poses, timestamps, frame_indices, video_meta, seg_masks = extract_poses_from_video(
        in_path,
        model_name=model,
        max_fps=max_fps,
        max_poses=5,
        enable_segmentation=isolate_subject,
    )
    if len(poses) < 3:
        raise RuntimeError(
            f"No se detectó suficientemente a la persona principal en '{in_path.name}' "
            f"(solo {len(poses)} frames con pose). Asegúrate de que el cuerpo entero sea visible y haya buena luz."
        )

    report = analyze_pose_sequence(
        poses,
        timestamps,
        fps=video_meta["fps"],
        exercise_id=exercise,
        video_meta=video_meta,
    )

    out_video = out_dir / "annotated.mp4"
    render_annotated_video(
        in_path,
        out_video,
        report,
        frame_indices=frame_indices,
        seg_masks=seg_masks if isolate_subject else None,
        isolate_subject=isolate_subject,
        show_trails=show_trails,
        show_angles=show_angles,
        show_hud=True,
        bg_dim=bg_dim,
    )

    report["meta"]["annotated_video"] = out_video.name
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = out_dir / "summary.md"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    return {
        "report": report,
        "video_path": str(out_video),
        "report_path": str(report_path),
        "summary_path": str(md_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kinetika.analyze",
        description="Estimación de pose con aislamiento del sujeto principal y cálculo estimado de RIR.",
    )
    parser.add_argument("video", help="Ruta al vídeo (.mp4, .mov, .webm, .avi)")
    parser.add_argument(
        "--exercise",
        default="auto",
        choices=["auto"] + sorted(EXERCISES.keys()),
        help="Ejercicio a evaluar (por defecto: auto)",
    )
    parser.add_argument(
        "--model",
        default="full",
        choices=["lite", "full", "heavy"],
        help="Modelo MediaPipe Pose Landmarker (por defecto: full)",
    )
    parser.add_argument("--out", default="outputs/latest", help="Carpeta de salida")
    parser.add_argument("--max-fps", type=float, default=30.0, help="FPS máximo de muestreo")
    parser.add_argument("--no-trails", action="store_true", help="Desactivar estelas de movimiento")
    parser.add_argument("--no-angles", action="store_true", help="Desactivar etiquetas de ángulos")
    parser.add_argument("--no-isolate", action="store_true", help="No desenfocar/aislar el fondo")
    parser.add_argument("--bg-dim", type=float, default=0.16, help="Oscurecimiento de fondo (0..0.85)")

    args = parser.parse_args(argv)
    try:
        res = run_analysis(
            input_video=args.video,
            output_dir=args.out,
            exercise=args.exercise,
            model=args.model,
            max_fps=args.max_fps,
            show_trails=not args.no_trails,
            show_angles=not args.no_angles,
            isolate_subject=not args.no_isolate,
            bg_dim=args.bg_dim,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    rep = res["report"]
    sm = rep["summary"]
    ex = rep["exercise"]
    ft = rep["fatigue"]
    iso = rep["meta"].get("isolation") or {}
    print(f"Ejercicio: {ex['name_es']} (conf {ex['confidence']*100:.0f}%) | Forma: {sm['form_score']}/100 ({sm['verdict_label']})")
    print(f"Reps válidas: {sm['valid_reps']}/{sm['total_reps']} | Prof.: {sm['depth_pct']}% | RIR est.: {ft['rir_range_label']} (conf. {ft['confidence']})")
    if iso:
        print(f"Aislamiento: {iso.get('distractor_people_count', 0)} persona(s) de fondo descartada(s) | Persistencia sujeto: {iso.get('winner_persistence_pct', 100)}%")
    ref = rep["meta"].get("refinement") or {}
    if ref:
        print(
            f"Refinamiento: {ref.get('reconstructed_frames', 0)} fr. reconstruidos | "
            f"interp. angular: {ref.get('joints_angularly_interpolated', 0)} | "
            f"espejado: {ref.get('limbs_mirrored', 0)} | outliers: {ref.get('outliers_rejected', 0)}"
        )
    print(f"Vídeo anotado: {res['video_path']}")
    print(f"Informe JSON:  {res['report_path']}")
    print(f"Resumen MD:    {res['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
