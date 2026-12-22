# Kinétika — Estimación de pose y análisis biomecánico de gimnasio

Sistema completo para analizar vídeos de ejercicios de gimnasio: detecta automáticamente las 33 articulaciones corporales con **MediaPipe Pose Landmarker**, dibuja un **esqueleto de palitos** diferenciado (brazos, antebrazos, muslos, pantorrillas, pies, tronco y cabeza), traza **estelas de movimiento**, mide ángulos articulares y compara la ejecución frente a una **referencia técnica ideal**.

## Demo en vivo (GitHub Pages)

**[Abrir Kinétika en el navegador → https://julianbasb.github.io/kinetika/](https://julianbasb.github.io/kinetika/)**

Funciona 100% en tu navegador (desde [`docs/`](docs/)): tu vídeo nunca sale de tu dispositivo, aísla a la persona principal, auto-detecta el ejercicio y estima el RIR aproximado al fallo.

## Estructura del proyecto

```
kinetika/
├── kinetika/
│   ├── landmarks.py       # Topología MediaPipe (33 puntos) y segmentos anatómicos
│   ├── filters.py         # Filtro One-Euro para suavizado de baja latencia
│   ├── geometry.py        # Ángulos 2D/3D, inclinación de tronco/antebrazo, simetría
│   ├── exercises.py       # 10 ejercicios, reglas técnicas, curvas ideales y auto-detección
│   ├── biomechanics.py    # Segmentación de reps, profundidad, ritmo, comparación ideal y músculos
│   ├── pose_estimator.py  # Extractor MediaPipe Tasks API (Full / Heavy) + interpolación
│   ├── renderer.py        # Overlay de esqueleto, estelas, arcos de ángulos, HUD y export H.264
│   ├── sample_data.py     # Simulación cinemática y generador de vídeo de prueba
│   ├── analyze.py         # CLI para procesar un vídeo directamente
│   └── server.py          # Backend FastAPI para la aplicación web Kinétika Studio
├── web/                   # Interfaz web interactiva (Vanilla HTML/CSS/JS)
├── models/                # Modelos MediaPipe .task (full y heavy pre-descargados)
└── tests/                 # Suite de tests con pytest
```

## Ejercicios soportados

Sentadilla, Press de banca, Peso muerto, Curl de bíceps, Press militar, Zancada, Flexiones, Remo, Elevaciones laterales y Dominadas / Jalón (más modo `auto` de detección automática).

## Uso rápido por línea de comandos (CLI)

```bash
cd /home/antigravity/kinetika
python3 -m kinetika.analyze ruta/al/video.mp4 --exercise auto --model full --out outputs/mi_serie
```

Salidas generadas en `outputs/mi_serie/`:
- `annotated.mp4` — vídeo H.264 con el esqueleto de palitos, estelas, ángulos y barra de profundidad.
- `report.json` — datos cuadro a cuadro, repeticiones, curvas ideal vs. real, errores y mapa muscular estimado.
- `summary.md` — informe técnico legible en español.

## Aplicación web local (Kinétika Studio)

```bash
cd /home/antigravity/kinetika
uvicorn kinetika.server:app --host 0.0.0.0 --port 8080
```

## Pruebas automáticas

```bash
cd /home/antigravity/kinetika
pytest -v
```

> **Nota científica:** La activación muscular mostrada es una *estimación biomecánica* basada en geometría articular, rango de movimiento y desviaciones detectadas — no sustituye una medición electromiográfica (EMG) ni valoración médica.
