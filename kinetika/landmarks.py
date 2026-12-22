"""Constantes anatómicas y topología de esqueleto compatible con MediaPipe Pose (33 puntos)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Índices estándar de MediaPipe Pose Landmarker (33 puntos)
NOSE = 0
LEFT_EYE_INNER = 1
LEFT_EYE = 2
LEFT_EYE_OUTER = 3
RIGHT_EYE_INNER = 4
RIGHT_EYE = 5
RIGHT_EYE_OUTER = 6
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

LANDMARK_NAMES_ES: Dict[int, str] = {
    NOSE: "Nariz",
    LEFT_EAR: "Oreja izq.",
    RIGHT_EAR: "Oreja der.",
    LEFT_SHOULDER: "Hombro izq.",
    RIGHT_SHOULDER: "Hombro der.",
    LEFT_ELBOW: "Codo izq.",
    RIGHT_ELBOW: "Codo der.",
    LEFT_WRIST: "Muñeca izq.",
    RIGHT_WRIST: "Muñeca der.",
    LEFT_INDEX: "Mano izq.",
    RIGHT_INDEX: "Mano der.",
    LEFT_HIP: "Cadera izq.",
    RIGHT_HIP: "Cadera der.",
    LEFT_KNEE: "Rodilla izq.",
    RIGHT_KNEE: "Rodilla der.",
    LEFT_ANKLE: "Tobillo izq.",
    RIGHT_ANKLE: "Tobillo der.",
    LEFT_HEEL: "Talón izq.",
    RIGHT_HEEL: "Talón der.",
    LEFT_FOOT_INDEX: "Puntera izq.",
    RIGHT_FOOT_INDEX: "Puntera der.",
}

# Puntos principales del cuerpo que mostramos como articulaciones destacadas
KEY_JOINTS: List[int] = [
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    LEFT_KNEE, RIGHT_KNEE,
    LEFT_ANKLE, RIGHT_ANKLE,
    LEFT_HEEL, RIGHT_HEEL,
    LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX,
]


@dataclass(frozen=True)
class BoneSegment:
    """Segmento anatómico del esqueleto de palitos."""
    start: int
    end: int
    side: str        # "left", "right", "center"
    group: str       # "brazo", "antebrazo", "mano", "tronco", "muslo", "pantorrilla", "pie", "cabeza"
    label_es: str
    thickness: float  # Factor relativo de grosor


# Separación explícita de brazo, antebrazo, muslo, pantorrilla, pie, tronco y cabeza
SKELETON_SEGMENTS: List[BoneSegment] = [
    # Tronco y cintura escapular/pélvica
    BoneSegment(LEFT_SHOULDER, RIGHT_SHOULDER, "center", "tronco", "Hombros", 1.15),
    BoneSegment(LEFT_HIP, RIGHT_HIP, "center", "tronco", "Pelvis", 1.15),
    BoneSegment(LEFT_SHOULDER, LEFT_HIP, "left", "tronco", "Costado izq.", 1.0),
    BoneSegment(RIGHT_SHOULDER, RIGHT_HIP, "right", "tronco", "Costado der.", 1.0),

    # Brazo izquierdo (húmero) y antebrazo izquierdo (radio/cúbito)
    BoneSegment(LEFT_SHOULDER, LEFT_ELBOW, "left", "brazo", "Brazo izq.", 1.25),
    BoneSegment(LEFT_ELBOW, LEFT_WRIST, "left", "antebrazo", "Antebrazo izq.", 1.05),
    BoneSegment(LEFT_WRIST, LEFT_INDEX, "left", "mano", "Mano izq.", 0.7),

    # Brazo derecho y antebrazo derecho
    BoneSegment(RIGHT_SHOULDER, RIGHT_ELBOW, "right", "brazo", "Brazo der.", 1.25),
    BoneSegment(RIGHT_ELBOW, RIGHT_WRIST, "right", "antebrazo", "Antebrazo der.", 1.05),
    BoneSegment(RIGHT_WRIST, RIGHT_INDEX, "right", "mano", "Mano der.", 0.7),

    # Pierna izquierda: muslo, pantorrilla y pie
    BoneSegment(LEFT_HIP, LEFT_KNEE, "left", "muslo", "Muslo izq.", 1.35),
    BoneSegment(LEFT_KNEE, LEFT_ANKLE, "left", "pantorrilla", "Pantorrilla izq.", 1.1),
    BoneSegment(LEFT_ANKLE, LEFT_HEEL, "left", "pie", "Talón izq.", 0.85),
    BoneSegment(LEFT_HEEL, LEFT_FOOT_INDEX, "left", "pie", "Planta izq.", 0.85),
    BoneSegment(LEFT_ANKLE, LEFT_FOOT_INDEX, "left", "pie", "Empeine izq.", 0.75),

    # Pierna derecha: muslo, pantorrilla y pie
    BoneSegment(RIGHT_HIP, RIGHT_KNEE, "right", "muslo", "Muslo der.", 1.35),
    BoneSegment(RIGHT_KNEE, RIGHT_ANKLE, "right", "pantorrilla", "Pantorrilla der.", 1.1),
    BoneSegment(RIGHT_ANKLE, RIGHT_HEEL, "right", "pie", "Talón der.", 0.85),
    BoneSegment(RIGHT_HEEL, RIGHT_FOOT_INDEX, "right", "pie", "Planta der.", 0.85),
    BoneSegment(RIGHT_ANKLE, RIGHT_FOOT_INDEX, "right", "pie", "Empeine der.", 0.75),
]

# Mapeo de articulaciones para la estela de trayectoria (mostrar dónde mueve brazo/pierna)
TRAIL_JOINTS: Dict[str, List[int]] = {
    "pierna": [LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE],
    "brazo": [LEFT_WRIST, RIGHT_WRIST, LEFT_ELBOW, RIGHT_ELBOW],
    "cadera": [LEFT_HIP, RIGHT_HIP],
}

# Pares bilaterales para cálculo de simetría
BILATERAL_PAIRS: List[Tuple[int, int, str]] = [
    (LEFT_SHOULDER, RIGHT_SHOULDER, "hombros"),
    (LEFT_ELBOW, RIGHT_ELBOW, "codos"),
    (LEFT_WRIST, RIGHT_WRIST, "muñecas"),
    (LEFT_HIP, RIGHT_HIP, "caderas"),
    (LEFT_KNEE, RIGHT_KNEE, "rodillas"),
    (LEFT_ANKLE, RIGHT_ANKLE, "tobillos"),
]
