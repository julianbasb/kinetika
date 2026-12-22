"""Servidor local FastAPI para Kinétika Studio."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .analyze import run_analysis
from .biomechanics import render_markdown_report
from .exercises import EXERCISES, get_exercise_catalog
from .sample_data import generate_demo_report

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
OUTPUTS_DIR = ROOT_DIR / "outputs"
UPLOADS_DIR = ROOT_DIR / "uploads"
ALLOWED_EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Kinétika Studio API", version="1.0.0")


def _safe_job_id(raw: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{4,48}", raw):
        raise HTTPException(status_code=400, detail="Identificador de análisis inválido.")
    return raw


@app.get("/api/health")
def health() -> Dict:
    return {"status": "ok", "service": "kinetika", "exercises": len(EXERCISES)}


@app.get("/api/exercises")
def list_exercises() -> List[Dict]:
    return get_exercise_catalog()


@app.get("/api/demo/{exercise_id}")
def get_demo(exercise_id: str, faulty: bool = False, fatigued: bool = False) -> Dict:
    if exercise_id not in EXERCISES:
        raise HTTPException(status_code=404, detail=f"Ejercicio no encontrado: {exercise_id}")
    report = generate_demo_report(exercise_id=exercise_id, faulty=faulty, fatigued=fatigued, reps=3, fps=25.0)
    return report


@app.get("/api/analyses")
def list_analyses() -> List[Dict]:
    items = []
    for p in sorted(OUTPUTS_DIR.glob("*/report.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            job_id = p.parent.name
            items.append({
                "job_id": job_id,
                "filename": data["meta"].get("filename"),
                "exercise_name": data["exercise"].get("name_es"),
                "form_score": data["summary"].get("form_score"),
                "total_reps": data["summary"].get("total_reps"),
                "video_url": f"/api/analyses/{job_id}/video",
                "original_url": f"/api/analyses/{job_id}/original" if (p.parent / "original.mp4").exists() else None,
            })
        except Exception:
            continue
    return items


@app.get("/api/analyses/{job_id}/report")
def get_analysis_report(job_id: str) -> JSONResponse:
    jid = _safe_job_id(job_id)
    report_path = OUTPUTS_DIR / jid / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Informe no encontrado.")
    return JSONResponse(json.loads(report_path.read_text(encoding="utf-8")))


@app.get("/api/analyses/{job_id}/video")
def get_analysis_video(job_id: str) -> FileResponse:
    jid = _safe_job_id(job_id)
    vid = OUTPUTS_DIR / jid / "annotated.mp4"
    if not vid.exists():
        raise HTTPException(status_code=404, detail="Vídeo anotado no encontrado.")
    return FileResponse(vid, media_type="video/mp4", filename=f"kinetika_{jid}.mp4")


@app.get("/api/analyses/{job_id}/original")
def get_original_video(job_id: str) -> FileResponse:
    jid = _safe_job_id(job_id)
    vid = OUTPUTS_DIR / jid / "original.mp4"
    if not vid.exists():
        raise HTTPException(status_code=404, detail="Vídeo original no disponible.")
    return FileResponse(vid, media_type="video/mp4")


@app.get("/api/analyses/{job_id}/summary")
def get_analysis_summary(job_id: str) -> PlainTextResponse:
    jid = _safe_job_id(job_id)
    report_path = OUTPUTS_DIR / jid / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Informe no encontrado.")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    return PlainTextResponse(render_markdown_report(data), media_type="text/markdown; charset=utf-8")


@app.post("/api/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    exercise: str = Form("auto"),
    model: str = Form("full"),
    show_trails: bool = Form(True),
    show_angles: bool = Form(True),
    isolate_subject: bool = Form(True),
    bg_dim: float = Form(0.16),
) -> Dict:
    raw_name = Path(file.filename or "video.mp4").name
    ext = Path(raw_name).suffix.lower() or ".mp4"
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado ({ext}). Usa MP4, MOV, WebM, AVI o MKV.",
        )

    if exercise != "auto" and exercise not in EXERCISES:
        raise HTTPException(status_code=400, detail=f"Ejercicio no válido: {exercise}")

    model_key = model if model in ("lite", "full", "heavy") else "full"
    job_id = uuid.uuid4().hex[:10]
    in_path = UPLOADS_DIR / f"{job_id}{ext}"
    out_dir = OUTPUTS_DIR / job_id

    written = 0
    try:
        with in_path.open("wb") as dst:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="El vídeo supera el límite de 250 MB.")
                dst.write(chunk)

        result = run_analysis(
            input_video=in_path,
            output_dir=out_dir,
            exercise=exercise,
            model=model_key,
            show_trails=show_trails,
            show_angles=show_angles,
            isolate_subject=isolate_subject,
            bg_dim=max(0.0, min(0.85, bg_dim)),
        )
        # Guardar copia original si es mp4/mov para permitir conmutar capas dinámicamente en el navegador
        orig_target = out_dir / "original.mp4"
        if ext == ".mp4":
            shutil.copyfile(in_path, orig_target)
        else:
            from .renderer import transcode_to_h264
            try:
                transcode_to_h264(in_path, orig_target)
            except Exception:
                pass

        report = result["report"]
        report["meta"]["filename"] = raw_name
        report["meta"]["job_id"] = job_id
        report["meta"]["video_url"] = f"/api/analyses/{job_id}/video"
        report["meta"]["original_url"] = f"/api/analyses/{job_id}/original" if orig_target.exists() else None
        report["meta"]["summary_url"] = f"/api/analyses/{job_id}/summary"
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        in_path.unlink(missing_ok=True)


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
