"""Biblioteca biomecánica de 10 ejercicios de gimnasio, curvas ideales y auto-detección."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class MuscleTarget:
    muscle_id: str      # Coincide con las regiones del SVG anatómico
    name_es: str
    role: str           # "primary" | "secondary" | "stabilizer"
    base_weight: float  # 0..1


@dataclass
class FaultCheckResult:
    code: str
    title_es: str
    detail_es: str
    cue_es: str
    severity: str       # "warning" | "error"
    penalty: float      # Puntos restados (0..35)
    body_groups: List[str] = field(default_factory=list)  # segmentos a resaltar en rojo/ámbar
    compensatory_muscles: Dict[str, float] = field(default_factory=dict)  # muscle_id -> sobrecarga 0..1


@dataclass
class ExerciseSpec:
    id: str
    name_es: str
    category: str
    recommended_view: str
    primary_angle: str
    secondary_angle: str
    primary_label_es: str
    secondary_label_es: str
    phase_direction: str              # "decreasing" o "increasing"
    start_angle_ideal: float
    peak_angle_ideal: float           # En el punto de máxima flexión/extensión (fondo/pico)
    peak_tolerance_full: float        # Margen para considerar 100% profundidad/recorrido
    min_rom_for_rep: float            # Rango mínimo en grados para contabilizar repetición
    ideal_eccentric_s: Tuple[float, float]
    ideal_concentric_s: Tuple[float, float]
    key_joints_overlay: List[str]     # Ángulos a dibujar sobre el vídeo
    description_es: str
    muscles: List[MuscleTarget]
    ideal_secondary_at_peak: float
    ideal_secondary_at_start: float
    check_rep_fn: Optional[Callable[[Dict, List[Dict]], List[FaultCheckResult]]] = None


def _smooth_bell(p: float) -> float:
    """Curva suave 0 -> 1 -> 0 con ligera pausa en el fondo/pico (0.45..0.55)."""
    p = max(0.0, min(1.0, p))
    if p < 0.48:
        t = p / 0.48
        return 0.5 * (1.0 - math.cos(math.pi * t))
    if p <= 0.56:
        return 1.0
    t = (p - 0.56) / 0.44
    return 0.5 * (1.0 + math.cos(math.pi * t))


def ideal_primary_curve(spec: ExerciseSpec, num_points: int = 51) -> List[float]:
    return [
        round(
            spec.start_angle_ideal
            + (spec.peak_angle_ideal - spec.start_angle_ideal) * _smooth_bell(i / (num_points - 1)),
            2,
        )
        for i in range(num_points)
    ]


def ideal_secondary_curve(spec: ExerciseSpec, num_points: int = 51) -> List[float]:
    return [
        round(
            spec.ideal_secondary_at_start
            + (spec.ideal_secondary_at_peak - spec.ideal_secondary_at_start) * _smooth_bell(i / (num_points - 1)),
            2,
        )
        for i in range(num_points)
    ]


# ---------------- Reglas biomecánicas por ejercicio ----------------

def _check_squat(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_knee = rep_stats["peak_angle"]
    max_torso = max(f["angles"]["torso_tilt"] for f in frames)
    peak_frame = frames[rep_stats["peak_local_idx"]]
    view = peak_frame["view_plane"]
    hip_depth = peak_frame["angles"]["hip_depth_norm"]

    # Profundidad
    if min_knee > 110:
        faults.append(FaultCheckResult(
            code="squat_shallow",
            title_es="Profundidad insuficiente",
            detail_es=f"La rodilla solo cerró hasta {min_knee:.0f}° (objetivo ≤ 95° para alcanzar la paralela).",
            cue_es="Baja más la cadera manteniendo el pecho alto hasta que el muslo quede paralelo al suelo.",
            severity="error",
            penalty=24,
            body_groups=["muslo", "pantorrilla"],
        ))
    elif min_knee > 98 and hip_depth < -0.08:
        faults.append(FaultCheckResult(
            code="squat_borderline",
            title_es="Cerca de la paralela",
            detail_es=f"Ángulo mínimo de rodilla en {min_knee:.0f}°; le faltan unos centímetros para romper la paralela.",
            cue_es="Trabaja movilidad de tobillo o abre ligeramente las puntas para bajar 3–5 cm más.",
            severity="warning",
            penalty=10,
            body_groups=["muslo"],
        ))

    # Inclinación del tronco
    if max_torso > 48:
        faults.append(FaultCheckResult(
            code="squat_torso_lean",
            title_es="Excesiva inclinación del tronco",
            detail_es=f"El torso se inclinó hasta {max_torso:.0f}° respecto a la vertical (límite recomendado ~42°).",
            cue_es="Activa el core, empuja las rodillas hacia delante/afuera y lidera la subida con el pecho.",
            severity="error",
            penalty=20,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.45},
        ))
    elif max_torso > 40:
        faults.append(FaultCheckResult(
            code="squat_torso_warn",
            title_es="Torso ligeramente adelantado",
            detail_es=f"Inclinación máxima de tronco: {max_torso:.0f}°.",
            cue_es="Mantén la mirada neutra al frente y el abdomen firme antes de iniciar el descenso.",
            severity="warning",
            penalty=8,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.22},
        ))

    # Valgo de rodilla (solo fiable en vista frontal)
    if view == "frontal":
        min_ratio = min(f["angles"]["knee_to_ankle_ratio"] for f in frames)
        if min_ratio < 0.78:
            faults.append(FaultCheckResult(
                code="squat_valgus",
                title_es="Valgo de rodilla (se cierran hacia dentro)",
                detail_es=f"La anchura entre rodillas bajó al {min_ratio*100:.0f}% de la anchura de tobillos.",
                cue_es="Empuja activamente las rodillas hacia fuera alineadas con el segundo dedo del pie.",
                severity="error",
                penalty=20,
                body_groups=["muslo", "pantorrilla"],
                compensatory_muscles={"glutes": -0.2},
            ))

    # Ritmo excéntrico demasiado rápido
    if rep_stats["eccentric_s"] < 0.85:
        faults.append(FaultCheckResult(
            code="squat_fast_drop",
            title_es="Descenso demasiado rápido",
            detail_es=f"Bajada de {rep_stats['eccentric_s']:.2f} s; controla la excéntrica entre 1.5 y 3.0 s.",
            cue_es="Baja de forma controlada para aumentar la tensión muscular y proteger las rodillas.",
            severity="warning",
            penalty=8,
            body_groups=[],
        ))

    # Subida prematura de cadera (estilo "Good Morning" al iniciar la concéntrica)
    pk_i = rep_stats["peak_local_idx"]
    asc_frames = frames[pk_i:]
    if len(asc_frames) >= 5:
        early_end = max(2, int(len(asc_frames) * 0.42))
        torso_at_bottom = asc_frames[0]["angles"]["torso_tilt"]
        torso_early_max = max(f["angles"]["torso_tilt"] for f in asc_frames[:early_end])
        if torso_early_max - torso_at_bottom >= 9.5:
            faults.append(FaultCheckResult(
                code="squat_hips_rise_early",
                title_es="La cadera sube antes que los hombros",
                detail_es=f"Al iniciar la subida, el tronco se inclinó {torso_early_max - torso_at_bottom:.0f}° extra antes de extenderse.",
                cue_es="Empuja el suelo manteniendo pecho y cadera subiendo al mismo ritmo en el primer tercio.",
                severity="error",
                penalty=14,
                body_groups=["tronco", "muslo"],
                compensatory_muscles={"lower_back": 0.35},
            ))

    # Desplazamiento horizontal excesivo de muñecas/barra respecto al pie en vista lateral
    if view == "lateral" and len(frames) >= 5:
        xs = [f["angles"]["wrist_x"] for f in frames]
        torso_l = max(float(np.median([f["angles"]["torso_len"] for f in frames])), 0.08)
        drift_ratio = (max(xs) - min(xs)) / torso_l
        if drift_ratio > 0.34:
            faults.append(FaultCheckResult(
                code="squat_bar_drift",
                title_es="Trayectoria horizontal inestable",
                detail_es=f"Las muñecas/barra se desplazaron {drift_ratio*100:.0f}% del largo del tronco en horizontal.",
                cue_es="Mantén el peso centrado sobre la mitad del pie buscando una línea vertical recta.",
                severity="warning",
                penalty=8,
                body_groups=["brazo", "tronco"],
            ))

    return faults


def _check_bench(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_elbow = rep_stats["peak_angle"]
    max_forearm = max(f["angles"]["forearm_tilt"] for f in frames)
    end_elbow = max(frames[-1]["angles"]["elbow"], frames[0]["angles"]["elbow"])

    if min_elbow > 105:
        faults.append(FaultCheckResult(
            code="bench_shallow",
            title_es="Recorrido incompleto",
            detail_es=f"El codo bajó hasta {min_elbow:.0f}° (ideal 75°–90° para máximo estiramiento pectoral).",
            cue_es="Desciende la barra con control hasta rozar suavemente la línea media del pecho.",
            severity="error",
            penalty=22,
            body_groups=["brazo", "antebrazo"],
        ))
    if max_forearm > 22:
        faults.append(FaultCheckResult(
            code="bench_forearm_tilt",
            title_es="Antebrazos no verticales",
            detail_es=f"Desviación máxima del antebrazo: {max_forearm:.0f}° respecto a la vertical.",
            cue_es="Ajusta la anchura de agarre para que muñecas y codos queden apilados en vertical abajo.",
            severity="warning",
            penalty=12,
            body_groups=["antebrazo"],
            compensatory_muscles={"front_delt": 0.25, "triceps": 0.15},
        ))
    if end_elbow < 155:
        faults.append(FaultCheckResult(
            code="bench_no_lockout",
            title_es="Extensión final corta",
            detail_es=f"Los codos terminaron en {end_elbow:.0f}° (objetivo ≥ 160°).",
            cue_es="Completa el empuje manteniendo las escápulas retraídas contra el banco.",
            severity="warning",
            penalty=8,
            body_groups=["brazo"],
        ))
    return faults


def _check_deadlift(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_hip = rep_stats["peak_angle"]
    max_torso = max(f["angles"]["torso_tilt"] for f in frames)
    end_hip = frames[-1]["angles"]["hip"]

    if min_hip > 110:
        faults.append(FaultCheckResult(
            code="dl_shallow_hinge",
            title_es="Bisagra de cadera corta",
            detail_es=f"La cadera apenas flexionó hasta {min_hip:.0f}° (ideal 60°–95°).",
            cue_es="Lleva la cadera hacia atrás manteniendo la barra pegada a los muslos y espinillas.",
            severity="error",
            penalty=20,
            body_groups=["tronco", "muslo"],
        ))
    if max_torso > 78:
        faults.append(FaultCheckResult(
            code="dl_excess_lean",
            title_es="Tronco casi horizontal",
            detail_es=f"El tronco llegó a {max_torso:.0f}° de inclinación.",
            cue_es="Comprueba que la espalda permanezca neutra y no redondees la zona lumbar al iniciar.",
            severity="warning",
            penalty=12,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.4},
        ))
    if end_hip < 160:
        faults.append(FaultCheckResult(
            code="dl_incomplete_lockout",
            title_es="Bloqueo de cadera incompleto",
            detail_es=f"La cadera quedó en {end_hip:.0f}° al final (objetivo 170°–180°).",
            cue_es="Aprieta los glúteos arriba para extender la cadera por completo sin hiperextender la espalda.",
            severity="warning",
            penalty=10,
            body_groups=["tronco", "muslo"],
        ))
    pk_i = rep_stats["peak_local_idx"]
    asc_frames = frames[pk_i:]
    if len(asc_frames) >= 5:
        early_end = max(2, int(len(asc_frames) * 0.42))
        torso_at_bottom = asc_frames[0]["angles"]["torso_tilt"]
        torso_early_max = max(f["angles"]["torso_tilt"] for f in asc_frames[:early_end])
        if torso_early_max - torso_at_bottom >= 9.0:
            faults.append(FaultCheckResult(
                code="dl_hips_rise_early",
                title_es="Caderas suben antes que la espalda",
                detail_es=f"El tronco se inclinó {torso_early_max - torso_at_bottom:.0f}° extra al despegar.",
                cue_es="Empuja el suelo con las piernas manteniendo el pecho firme para no tirar primero con la lumbar.",
                severity="error",
                penalty=14,
                body_groups=["tronco"],
                compensatory_muscles={"lower_back": 0.35},
            ))
    return faults


def _check_bicep_curl(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_elbow = rep_stats["peak_angle"]
    start_elbow = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
    max_upper_arm = max(f["angles"]["upper_arm_tilt"] for f in frames)
    max_torso_swing = max(f["angles"]["torso_tilt"] for f in frames) - min(f["angles"]["torso_tilt"] for f in frames)

    if min_elbow > 62:
        faults.append(FaultCheckResult(
            code="curl_short_top",
            title_es="Flexión incompleta arriba",
            detail_es=f"El codo solo se cerró hasta {min_elbow:.0f}° (objetivo ≤ 50°).",
            cue_es="Lleva la mancuerna más arriba apretando el bíceps 1 segundo en el pico.",
            severity="warning",
            penalty=14,
            body_groups=["antebrazo"],
        ))
    if start_elbow < 145:
        faults.append(FaultCheckResult(
            code="curl_short_bottom",
            title_es="No extiendes el brazo abajo",
            detail_es=f"Extensión máxima en {start_elbow:.0f}° (ideal ≥ 155°).",
            cue_es="Baja completamente para trabajar el bíceps en máximo estiramiento.",
            severity="warning",
            penalty=10,
            body_groups=["antebrazo"],
        ))
    if max_upper_arm > 28:
        faults.append(FaultCheckResult(
            code="curl_elbow_drift",
            title_es="Codos adelantados / brazo inestable",
            detail_es=f"El húmero se desplazó {max_upper_arm:.0f}° respecto a la vertical.",
            cue_es="Fija los codos pegados al costado para evitar que el hombro robe trabajo al bíceps.",
            severity="error",
            penalty=18,
            body_groups=["brazo"],
            compensatory_muscles={"front_delt": 0.35},
        ))
    if max_torso_swing > 14:
        faults.append(FaultCheckResult(
            code="curl_swing",
            title_es="Balanceo de tronco (inercia)",
            detail_es=f"El torso osciló {max_torso_swing:.0f}° durante la repetición.",
            cue_es="Reduce ligeramente el peso o apoya la espalda y aprieta abdomen y glúteos.",
            severity="error",
            penalty=22,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.38, "front_delt": 0.2},
        ))
    return faults


def _check_ohp(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    max_elbow = rep_stats["peak_angle"]
    max_torso = max(f["angles"]["torso_tilt"] for f in frames)
    min_elbow = min(f["angles"]["elbow"] for f in frames)

    if max_elbow < 160:
        faults.append(FaultCheckResult(
            code="ohp_short_lockout",
            title_es="Bloqueo superior incompleto",
            detail_es=f"Extensión máxima de codo: {max_elbow:.0f}° (objetivo ≥ 165°).",
            cue_es="Empuja la carga verticalmente hasta alinear muñecas, hombros y cadera.",
            severity="error",
            penalty=18,
            body_groups=["brazo", "antebrazo"],
        ))
    if min_elbow > 95:
        faults.append(FaultCheckResult(
            code="ohp_shallow_bottom",
            title_es="Descenso corto",
            detail_es=f"Los codos solo bajaron a {min_elbow:.0f}° (ideal ~70°–85°).",
            cue_es="Baja las manos hasta la altura de la barbilla/clavícula antes de volver a empujar.",
            severity="warning",
            penalty=12,
            body_groups=["antebrazo"],
        ))
    if max_torso > 18:
        faults.append(FaultCheckResult(
            code="ohp_hyperextend",
            title_es="Excesiva inclinación lumbar",
            detail_es=f"El tronco se inclinó {max_torso:.0f}° (riesgo de arqueo lumbar).",
            cue_es="Contrae glúteos y abdomen para evitar convertir el press militar en inclinado.",
            severity="error",
            penalty=20,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.42},
        ))
    return faults


def _check_lunge(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_knee = rep_stats["peak_angle"]
    max_torso = max(f["angles"]["torso_tilt"] for f in frames)

    if min_knee > 108:
        faults.append(FaultCheckResult(
            code="lunge_shallow",
            title_es="Zancada poco profunda",
            detail_es=f"La rodilla delantera solo flexionó hasta {min_knee:.0f}° (ideal ~90°).",
            cue_es="Desciende verticalmente hasta acercar la rodilla trasera al suelo sin golpearla.",
            severity="error",
            penalty=20,
            body_groups=["muslo", "pantorrilla"],
        ))
    if max_torso > 26:
        faults.append(FaultCheckResult(
            code="lunge_lean",
            title_es="Tronco inclinado hacia delante",
            detail_es=f"Inclinación máxima del torso: {max_torso:.0f}°.",
            cue_es="Mantén el pecho erguido y el peso repartido entre ambos pies.",
            severity="warning",
            penalty=12,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.25},
        ))
    return faults


def _check_pushup(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_elbow = rep_stats["peak_angle"]
    min_plank = min(f["angles"]["plank"] for f in frames)

    if min_elbow > 108:
        faults.append(FaultCheckResult(
            code="pushup_shallow",
            title_es="Flexión corta",
            detail_es=f"El codo solo llegó a {min_elbow:.0f}° (objetivo ≤ 90°).",
            cue_es="Baja el pecho hasta quedar a pocos centímetros del suelo antes de empujar.",
            severity="error",
            penalty=22,
            body_groups=["brazo", "antebrazo"],
        ))
    if min_plank < 156:
        faults.append(FaultCheckResult(
            code="pushup_hip_sag",
            title_es="Cadera caída o elevada",
            detail_es=f"Alineación cuerpo-plancha mínima de {min_plank:.0f}° (ideal 170°–180°).",
            cue_es="Aprieta abdomen y glúteos para formar una línea recta de cabeza a talones.",
            severity="error",
            penalty=20,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.35},
        ))
    return faults


def _check_row(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_elbow = rep_stats["peak_angle"]
    torso_vals = [f["angles"]["torso_tilt"] for f in frames]
    torso_swing = max(torso_vals) - min(torso_vals)
    avg_torso = float(np.mean(torso_vals))

    if min_elbow > 98:
        faults.append(FaultCheckResult(
            code="row_short_pull",
            title_es="Tirón incompleto",
            detail_es=f"El codo solo cerró hasta {min_elbow:.0f}° (ideal ≤ 80°).",
            cue_es="Lleva los codos atrás y junta las escápulas al final del recorrido.",
            severity="warning",
            penalty=14,
            body_groups=["brazo"],
        ))
    if avg_torso < 28:
        faults.append(FaultCheckResult(
            code="row_too_upright",
            title_es="Torso demasiado erguido",
            detail_es=f"Inclinación media del torso: {avg_torso:.0f}° (ideal 40°–70°).",
            cue_es="Inclina más la cadera atrás para enfatizar el dorsal y evitar que tire el trapecio.",
            severity="warning",
            penalty=12,
            body_groups=["tronco"],
            compensatory_muscles={"traps": 0.35},
        ))
    if torso_swing > 16:
        faults.append(FaultCheckResult(
            code="row_swing",
            title_es="Impulso con la espalda",
            detail_es=f"El torso se balanceó {torso_swing:.0f}° durante el tirón.",
            cue_es="Mantén el ángulo del tronco estable durante toda la serie.",
            severity="error",
            penalty=20,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.4},
        ))
    return faults


def _check_lateral_raise(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    peak_sh = rep_stats["peak_angle"]
    swing = max(f["angles"]["torso_tilt"] for f in frames) - min(f["angles"]["torso_tilt"] for f in frames)

    if peak_sh < 70:
        faults.append(FaultCheckResult(
            code="lat_short",
            title_es="Elevación corta",
            detail_es=f"Abducción máxima de hombro: {peak_sh:.0f}° (ideal 85°–95°).",
            cue_es="Sube las manos hasta la línea de los hombros manteniendo los codos ligeramente flexionados.",
            severity="warning",
            penalty=14,
            body_groups=["brazo"],
        ))
    elif peak_sh > 115:
        faults.append(FaultCheckResult(
            code="lat_too_high",
            title_es="Elevación excesiva",
            detail_es=f"Subiste hasta {peak_sh:.0f}°, transfiriendo carga al trapecio superior.",
            cue_es="Frena en la horizontal de los hombros para mantener la tensión en el deltoides lateral.",
            severity="warning",
            penalty=10,
            body_groups=["brazo"],
            compensatory_muscles={"traps": 0.35},
        ))
    if swing > 12:
        faults.append(FaultCheckResult(
            code="lat_swing",
            title_es="Impulso con la cadera/tronco",
            detail_es=f"Balanceo de tronco: {swing:.0f}°.",
            cue_es="Baja el peso y ejecuta la subida sin balancearte.",
            severity="error",
            penalty=18,
            body_groups=["tronco"],
            compensatory_muscles={"traps": 0.25, "lower_back": 0.2},
        ))
    return faults


def _check_pullup(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_elbow = rep_stats["peak_angle"]
    max_elbow = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])

    if min_elbow > 82:
        faults.append(FaultCheckResult(
            code="pull_short_top",
            title_es="Subida incompleta",
            detail_es=f"Flexión mínima de codo: {min_elbow:.0f}° (ideal ≤ 65°).",
            cue_es="Tira hasta acercar el pecho/barbilla a la barra llevando los codos hacia las costillas.",
            severity="error",
            penalty=20,
            body_groups=["brazo", "antebrazo"],
        ))
    if max_elbow < 145:
        faults.append(FaultCheckResult(
            code="pull_short_bottom",
            title_es="Extensión incompleta abajo",
            detail_es=f"No bajaste del todo (máx. {max_elbow:.0f}°).",
            cue_es="Controla el descenso hasta extender casi completamente los brazos.",
            severity="warning",
            penalty=12,
            body_groups=["antebrazo"],
        ))
    return faults


def _check_cable_row(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    min_elbow = rep_stats["peak_angle"]
    start_elbow = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
    min_sh = min(f["angles"]["shoulder"] for f in frames)
    torso_vals = [f["angles"]["torso_tilt"] for f in frames]
    torso_swing = max(torso_vals) - min(torso_vals)

    if min_elbow > 98:
        faults.append(FaultCheckResult(
            code="crow_short_pull",
            title_es="Tirón incompleto",
            detail_es=f"El codo solo cerró hasta {min_elbow:.0f}° (objetivo ≤ 82°).",
            cue_es="Lleva el agarre hacia el abdomen/costillas juntando las escápulas al final.",
            severity="warning",
            penalty=16,
            body_groups=["brazo"],
        ))
    if start_elbow < 146:
        faults.append(FaultCheckResult(
            code="crow_short_stretch",
            title_es="Extensión frontal corta",
            detail_es=f"Los codos solo se extendieron hasta {start_elbow:.0f}° al soltar.",
            cue_es="Deja avanzar ligeramente los brazos al frente para estirar el dorsal sin redondear la lumbar.",
            severity="warning",
            penalty=10,
            body_groups=["antebrazo"],
        ))
    if min_sh > 46:
        faults.append(FaultCheckResult(
            code="crow_low_shoulder_ext",
            title_es="Codos poco retrasados",
            detail_es=f"El hombro solo cerró hasta {min_sh:.0f}°; tira más del bíceps que de la espalda.",
            cue_es="Inicia el movimiento llevando los codos hacia atrás, no flexionando solo las manos.",
            severity="warning",
            penalty=14,
            body_groups=["brazo"],
            compensatory_muscles={"biceps": 0.35},
        ))
    if torso_swing > 20:
        faults.append(FaultCheckResult(
            code="crow_torso_swing",
            title_es="Balanceo excesivo de espalda",
            detail_es=f"El torso osciló {torso_swing:.0f}° durante el tirón horizontal.",
            cue_es="Mantén el pecho alto y la cadera firme; baja el peso si necesitas impulsarte atrás.",
            severity="error",
            penalty=18,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.40},
        ))
    return faults


def _check_hip_thrust(rep_stats: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    faults: List[FaultCheckResult] = []
    peak_hip = rep_stats["peak_angle"]
    bottom_hip = min(frames[0]["angles"]["hip"], frames[-1]["angles"]["hip"])
    peak_f = frames[rep_stats["peak_local_idx"]]
    shin_at_peak = float(peak_f["angles"].get("shin_tilt", 0.0))
    max_torso = max(f["angles"]["torso_tilt"] for f in frames)

    if peak_hip < 162:
        faults.append(FaultCheckResult(
            code="ht_incomplete_lockout",
            title_es="Bloqueo de cadera incompleto",
            detail_es=f"La cadera solo abrió hasta {peak_hip:.0f}° arriba (objetivo ≥ 170°).",
            cue_es="Empuja con los talones y contrae glúteos al máximo arriba hasta alinear hombros, cadera y rodillas.",
            severity="error",
            penalty=22,
            body_groups=["tronco", "muslo"],
            compensatory_muscles={"glutes": -0.22},
        ))
    if bottom_hip > 125:
        faults.append(FaultCheckResult(
            code="ht_shallow_rom",
            title_es="Descenso corto",
            detail_es=f"La cadera solo cerró hasta {bottom_hip:.0f}° abajo (ideal ~90°–110°).",
            cue_es="Controla la bajada un poco más para aumentar el estiramiento del glúteo antes de volver a subir.",
            severity="warning",
            penalty=12,
            body_groups=["muslo"],
        ))
    if shin_at_peak > 26:
        faults.append(FaultCheckResult(
            code="ht_shin_tilt",
            title_es="Espinillas inclinadas en el bloqueo",
            detail_es=f"Inclinación tibial de {shin_at_peak:.0f}° arriba (ideal vertical ≤ 18°).",
            cue_es="Ajusta la distancia de los pies para que queden debajo de las rodillas (90°) en la parte alta.",
            severity="warning",
            penalty=10,
            body_groups=["pantorrilla"],
            compensatory_muscles={"hamstrings": 0.25},
        ))
    if max_torso > 102:
        faults.append(FaultCheckResult(
            code="ht_hyperextend",
            title_es="Posible hiperextensión lumbar",
            detail_es=f"La cadera subió por encima de la línea de los hombros (tronco {max_torso:.0f}°).",
            cue_es="Haz retroversión pélvica arriba y evita arquear la zona lumbar.",
            severity="warning",
            penalty=12,
            body_groups=["tronco"],
            compensatory_muscles={"lower_back": 0.35},
        ))
    if rep_stats["eccentric_s"] < 0.70:
        faults.append(FaultCheckResult(
            code="ht_fast_drop",
            title_es="Descenso demasiado rápido",
            detail_es=f"Bajada de {rep_stats['eccentric_s']}s; controla el descenso para evitar rebote.",
            cue_es="Baja la cadera de forma controlada durante 1,2–2,5 segundos.",
            severity="warning",
            penalty=8,
            body_groups=[],
        ))
    return faults


EXERCISES: Dict[str, ExerciseSpec] = {
    "squat": ExerciseSpec(
        id="squat",
        name_es="Sentadilla",
        category="Pierna / Compuesto",
        recommended_view="lateral o 45°",
        primary_angle="knee",
        secondary_angle="torso_tilt",
        primary_label_es="Ángulo de rodilla",
        secondary_label_es="Inclinación del tronco",
        phase_direction="decreasing",
        start_angle_ideal=172.0,
        peak_angle_ideal=86.0,
        peak_tolerance_full=10.0,
        min_rom_for_rep=32.0,
        ideal_eccentric_s=(1.5, 3.0),
        ideal_concentric_s=(0.8, 1.8),
        key_joints_overlay=["knee", "hip", "torso_tilt"],
        description_es="Evalúa profundidad (paralela), alineación de rodillas, inclinación del tronco y control excéntrico.",
        muscles=[
            MuscleTarget("quads", "Cuádriceps", "primary", 1.0),
            MuscleTarget("glutes", "Glúteo mayor", "primary", 0.90),
            MuscleTarget("hamstrings", "Isquiotibiales", "secondary", 0.55),
            MuscleTarget("core", "Core / Abdomen", "stabilizer", 0.50),
            MuscleTarget("lower_back", "Erectores espinales", "stabilizer", 0.45),
            MuscleTarget("calves", "Gemelos / Sóleo", "secondary", 0.35),
        ],
        ideal_secondary_at_start=8.0,
        ideal_secondary_at_peak=32.0,
        check_rep_fn=_check_squat,
    ),
    "bench_press": ExerciseSpec(
        id="bench_press",
        name_es="Press de banca",
        category="Empuje / Torso",
        recommended_view="lateral o 45°",
        primary_angle="elbow",
        secondary_angle="forearm_tilt",
        primary_label_es="Ángulo de codo",
        secondary_label_es="Verticalidad de antebrazo",
        phase_direction="decreasing",
        start_angle_ideal=168.0,
        peak_angle_ideal=82.0,
        peak_tolerance_full=10.0,
        min_rom_for_rep=34.0,
        ideal_eccentric_s=(1.4, 2.8),
        ideal_concentric_s=(0.7, 1.6),
        key_joints_overlay=["elbow", "shoulder", "forearm_tilt"],
        description_es="Evalúa recorrido hasta el pecho, verticalidad de los antebrazos y extensión completa.",
        muscles=[
            MuscleTarget("chest", "Pectoral mayor", "primary", 1.0),
            MuscleTarget("front_delt", "Deltoides anterior", "secondary", 0.72),
            MuscleTarget("triceps", "Tríceps", "secondary", 0.76),
            MuscleTarget("core", "Estabilización core", "stabilizer", 0.30),
        ],
        ideal_secondary_at_start=5.0,
        ideal_secondary_at_peak=6.0,
        check_rep_fn=_check_bench,
    ),
    "deadlift": ExerciseSpec(
        id="deadlift",
        name_es="Peso muerto",
        category="Cadena posterior / Compuesto",
        recommended_view="lateral",
        primary_angle="hip",
        secondary_angle="torso_tilt",
        primary_label_es="Ángulo de cadera",
        secondary_label_es="Inclinación de espalda",
        phase_direction="decreasing",
        start_angle_ideal=174.0,
        peak_angle_ideal=74.0,
        peak_tolerance_full=12.0,
        min_rom_for_rep=34.0,
        ideal_eccentric_s=(1.2, 2.8),
        ideal_concentric_s=(0.9, 2.0),
        key_joints_overlay=["hip", "knee", "torso_tilt"],
        description_es="Evalúa bisagra de cadera, ángulo del tronco/espalda y bloqueo completo de cadera.",
        muscles=[
            MuscleTarget("hamstrings", "Isquiotibiales", "primary", 0.95),
            MuscleTarget("glutes", "Glúteo mayor", "primary", 1.0),
            MuscleTarget("lower_back", "Erectores espinales", "primary", 0.85),
            MuscleTarget("lats", "Dorsal ancho", "stabilizer", 0.55),
            MuscleTarget("traps", "Trapecio", "secondary", 0.50),
            MuscleTarget("forearms", "Antebrazo / Agarre", "stabilizer", 0.45),
            MuscleTarget("quads", "Cuádriceps", "secondary", 0.40),
        ],
        ideal_secondary_at_start=6.0,
        ideal_secondary_at_peak=58.0,
        check_rep_fn=_check_deadlift,
    ),
    "bicep_curl": ExerciseSpec(
        id="bicep_curl",
        name_es="Curl de bíceps",
        category="Brazo / Aislamiento",
        recommended_view="lateral",
        primary_angle="elbow",
        secondary_angle="upper_arm_tilt",
        primary_label_es="Flexión de codo",
        secondary_label_es="Estabilidad del brazo",
        phase_direction="decreasing",
        start_angle_ideal=166.0,
        peak_angle_ideal=42.0,
        peak_tolerance_full=12.0,
        min_rom_for_rep=45.0,
        ideal_eccentric_s=(1.5, 3.0),
        ideal_concentric_s=(0.8, 1.8),
        key_joints_overlay=["elbow", "shoulder", "torso_tilt"],
        description_es="Controla recorrido completo, codos fijos al costado y ausencia de balanceo lumbar.",
        muscles=[
            MuscleTarget("biceps", "Bíceps braquial", "primary", 1.0),
            MuscleTarget("forearms", "Antebrazo / Braquiorradial", "secondary", 0.65),
            MuscleTarget("front_delt", "Deltoides anterior", "stabilizer", 0.28),
            MuscleTarget("core", "Core (estabilidad)", "stabilizer", 0.25),
        ],
        ideal_secondary_at_start=6.0,
        ideal_secondary_at_peak=10.0,
        check_rep_fn=_check_bicep_curl,
    ),
    "overhead_press": ExerciseSpec(
        id="overhead_press",
        name_es="Press militar",
        category="Hombro / Empuje vertical",
        recommended_view="lateral o 45°",
        primary_angle="elbow",
        secondary_angle="torso_tilt",
        primary_label_es="Extensión de codo",
        secondary_label_es="Control lumbar (tronco)",
        phase_direction="increasing",
        start_angle_ideal=78.0,
        peak_angle_ideal=172.0,
        peak_tolerance_full=10.0,
        min_rom_for_rep=36.0,
        ideal_eccentric_s=(1.2, 2.5),
        ideal_concentric_s=(0.8, 1.6),
        key_joints_overlay=["elbow", "shoulder", "torso_tilt"],
        description_es="Vigila el bloqueo sobre la cabeza, profundidad de inicio y control de arqueo lumbar.",
        muscles=[
            MuscleTarget("front_delt", "Deltoides anterior", "primary", 1.0),
            MuscleTarget("side_delt", "Deltoides lateral", "secondary", 0.72),
            MuscleTarget("triceps", "Tríceps", "primary", 0.85),
            MuscleTarget("traps", "Trapecio superior", "secondary", 0.55),
            MuscleTarget("core", "Core", "stabilizer", 0.50),
        ],
        ideal_secondary_at_start=6.0,
        ideal_secondary_at_peak=7.0,
        check_rep_fn=_check_ohp,
    ),
    "lunge": ExerciseSpec(
        id="lunge",
        name_es="Zancada",
        category="Pierna / Unilateral",
        recommended_view="lateral",
        primary_angle="knee",
        secondary_angle="torso_tilt",
        primary_label_es="Ángulo rodilla delantera",
        secondary_label_es="Verticalidad del tronco",
        phase_direction="decreasing",
        start_angle_ideal=172.0,
        peak_angle_ideal=90.0,
        peak_tolerance_full=10.0,
        min_rom_for_rep=32.0,
        ideal_eccentric_s=(1.3, 2.6),
        ideal_concentric_s=(0.8, 1.7),
        key_joints_overlay=["knee", "hip", "torso_tilt"],
        description_es="Mide profundidad de la rodilla delantera, estabilidad y verticalidad del tronco.",
        muscles=[
            MuscleTarget("quads", "Cuádriceps", "primary", 0.96),
            MuscleTarget("glutes", "Glúteo mayor", "primary", 0.94),
            MuscleTarget("hamstrings", "Isquiotibiales", "secondary", 0.58),
            MuscleTarget("calves", "Gemelos", "stabilizer", 0.38),
            MuscleTarget("core", "Core / Equilibrio", "stabilizer", 0.45),
        ],
        ideal_secondary_at_start=6.0,
        ideal_secondary_at_peak=14.0,
        check_rep_fn=_check_lunge,
    ),
    "pushup": ExerciseSpec(
        id="pushup",
        name_es="Flexiones",
        category="Empuje / Peso corporal",
        recommended_view="lateral",
        primary_angle="elbow",
        secondary_angle="plank",
        primary_label_es="Ángulo de codo",
        secondary_label_es="Alineación en plancha",
        phase_direction="decreasing",
        start_angle_ideal=170.0,
        peak_angle_ideal=86.0,
        peak_tolerance_full=12.0,
        min_rom_for_rep=34.0,
        ideal_eccentric_s=(1.2, 2.4),
        ideal_concentric_s=(0.7, 1.5),
        key_joints_overlay=["elbow", "plank", "shoulder"],
        description_es="Analiza profundidad del pecho y alineación recta hombro–cadera–tobillo.",
        muscles=[
            MuscleTarget("chest", "Pectoral mayor", "primary", 1.0),
            MuscleTarget("triceps", "Tríceps", "secondary", 0.80),
            MuscleTarget("front_delt", "Deltoides anterior", "secondary", 0.68),
            MuscleTarget("core", "Core / Abdomen", "stabilizer", 0.68),
        ],
        ideal_secondary_at_start=176.0,
        ideal_secondary_at_peak=174.0,
        check_rep_fn=_check_pushup,
    ),
    "row": ExerciseSpec(
        id="row",
        name_es="Remo",
        category="Tirón horizontal / Espalda",
        recommended_view="lateral",
        primary_angle="elbow",
        secondary_angle="torso_tilt",
        primary_label_es="Ángulo de codo",
        secondary_label_es="Estabilidad del tronco",
        phase_direction="decreasing",
        start_angle_ideal=168.0,
        peak_angle_ideal=74.0,
        peak_tolerance_full=12.0,
        min_rom_for_rep=35.0,
        ideal_eccentric_s=(1.3, 2.6),
        ideal_concentric_s=(0.7, 1.5),
        key_joints_overlay=["elbow", "torso_tilt", "hip"],
        description_es="Evalúa recorrido de tirón, retracción/codo atrás y estabilidad de la bisagra lumbar.",
        muscles=[
            MuscleTarget("lats", "Dorsal ancho", "primary", 1.0),
            MuscleTarget("upper_back", "Romboides / Espalda media", "primary", 0.90),
            MuscleTarget("rear_delt", "Deltoides posterior", "secondary", 0.68),
            MuscleTarget("biceps", "Bíceps", "secondary", 0.62),
            MuscleTarget("lower_back", "Erectores espinales", "stabilizer", 0.55),
        ],
        ideal_secondary_at_start=50.0,
        ideal_secondary_at_peak=48.0,
        check_rep_fn=_check_row,
    ),
    "cable_row": ExerciseSpec(
        id="cable_row",
        name_es="Remo en polea / máquina",
        category="Tirón horizontal / Máquina",
        recommended_view="lateral o 45°",
        primary_angle="elbow",
        secondary_angle="shoulder",
        primary_label_es="Flexión de codo",
        secondary_label_es="Extensión de hombro",
        phase_direction="decreasing",
        start_angle_ideal=168.0,
        peak_angle_ideal=74.0,
        peak_tolerance_full=12.0,
        min_rom_for_rep=34.0,
        ideal_eccentric_s=(1.3, 2.6),
        ideal_concentric_s=(0.7, 1.5),
        key_joints_overlay=["elbow", "shoulder", "torso_tilt"],
        description_es="Evalúa recorrido horizontal del tirón, retracción del codo atrás, extensión frontal y control del balanceo.",
        muscles=[
            MuscleTarget("lats", "Dorsal ancho", "primary", 1.0),
            MuscleTarget("upper_back", "Romboides / Espalda media", "primary", 0.92),
            MuscleTarget("rear_delt", "Deltoides posterior", "secondary", 0.72),
            MuscleTarget("biceps", "Bíceps", "secondary", 0.60),
            MuscleTarget("forearms", "Antebrazo / Agarre", "stabilizer", 0.45),
            MuscleTarget("core", "Core (estabilidad)", "stabilizer", 0.35),
        ],
        ideal_secondary_at_start=78.0,
        ideal_secondary_at_peak=16.0,
        check_rep_fn=_check_cable_row,
    ),
    "lateral_raise": ExerciseSpec(
        id="lateral_raise",
        name_es="Elevaciones laterales",
        category="Hombro / Aislamiento",
        recommended_view="frontal",
        primary_angle="shoulder",
        secondary_angle="torso_tilt",
        primary_label_es="Abducción de hombro",
        secondary_label_es="Balanceo de tronco",
        phase_direction="increasing",
        start_angle_ideal=14.0,
        peak_angle_ideal=90.0,
        peak_tolerance_full=12.0,
        min_rom_for_rep=32.0,
        ideal_eccentric_s=(1.4, 2.8),
        ideal_concentric_s=(0.8, 1.6),
        key_joints_overlay=["shoulder", "elbow", "torso_tilt"],
        description_es="Comprueba altura de elevación (90°), control excéntrico y ausencia de balanceo.",
        muscles=[
            MuscleTarget("side_delt", "Deltoides lateral", "primary", 1.0),
            MuscleTarget("traps", "Trapecio superior", "secondary", 0.45),
            MuscleTarget("front_delt", "Deltoides anterior", "stabilizer", 0.30),
        ],
        ideal_secondary_at_start=5.0,
        ideal_secondary_at_peak=6.0,
        check_rep_fn=_check_lateral_raise,
    ),
    "pullup": ExerciseSpec(
        id="pullup",
        name_es="Dominadas / Jalón",
        category="Tirón vertical / Espalda",
        recommended_view="frontal o posterior",
        primary_angle="elbow",
        secondary_angle="shoulder",
        primary_label_es="Flexión de codo",
        secondary_label_es="Ángulo de hombro",
        phase_direction="decreasing",
        start_angle_ideal=168.0,
        peak_angle_ideal=60.0,
        peak_tolerance_full=12.0,
        min_rom_for_rep=40.0,
        ideal_eccentric_s=(1.4, 2.8),
        ideal_concentric_s=(0.8, 1.8),
        key_joints_overlay=["elbow", "shoulder", "torso_tilt"],
        description_es="Mide extensión completa abajo y altura del tirón hasta barbilla/pecho.",
        muscles=[
            MuscleTarget("lats", "Dorsal ancho", "primary", 1.0),
            MuscleTarget("upper_back", "Espalda media / Romboides", "secondary", 0.78),
            MuscleTarget("biceps", "Bíceps", "secondary", 0.76),
            MuscleTarget("forearms", "Antebrazo", "stabilizer", 0.55),
            MuscleTarget("core", "Core", "stabilizer", 0.40),
        ],
        ideal_secondary_at_start=165.0,
        ideal_secondary_at_peak=58.0,
        check_rep_fn=_check_pullup,
    ),
    "hip_thrust": ExerciseSpec(
        id="hip_thrust",
        name_es="Hip thrust",
        category="Glúteo / Empuje de cadera",
        recommended_view="lateral",
        primary_angle="hip",
        secondary_angle="torso_tilt",
        primary_label_es="Extensión de cadera",
        secondary_label_es="Inclinación del tronco",
        phase_direction="increasing",
        start_angle_ideal=94.0,
        peak_angle_ideal=178.0,
        peak_tolerance_full=10.0,
        min_rom_for_rep=26.0,
        ideal_eccentric_s=(1.2, 2.5),
        ideal_concentric_s=(0.7, 1.5),
        key_joints_overlay=["hip", "knee", "torso_tilt"],
        description_es="Evalúa extensión/bloqueo de cadera arriba, descenso controlado, verticalidad de espinillas y control lumbar (válido también para puente de glúteo).",
        muscles=[
            MuscleTarget("glutes", "Glúteo mayor", "primary", 1.0),
            MuscleTarget("hamstrings", "Isquiotibiales", "secondary", 0.68),
            MuscleTarget("quads", "Cuádriceps", "secondary", 0.42),
            MuscleTarget("core", "Core / Abdomen", "stabilizer", 0.50),
            MuscleTarget("lower_back", "Erectores espinales", "stabilizer", 0.40),
        ],
        ideal_secondary_at_start=46.0,
        ideal_secondary_at_peak=90.0,
        check_rep_fn=_check_hip_thrust,
    ),
}


def _smooth_vec(vals: List[float], win: int = 5) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 3 or win < 3:
        return arr
    k = np.ones(win, dtype=np.float64) / float(win)
    pad = win // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, k, mode="valid")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 4 or len(a) != len(b):
        return 0.0
    da = a - float(np.mean(a))
    db = b - float(np.mean(b))
    na = float(np.linalg.norm(da))
    nb = float(np.linalg.norm(db))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(da, db) / (na * nb), -1.0, 1.0))


def extract_exercise_features(frames: List[Dict]) -> Dict[str, float]:
    """
    Extrae un vector cinemático invariante al zoom, al lado de cámara y a la velocidad:
      - Rangos articulares (p95 - p5) y posturas medianas (tronco, rodillas sentadas/de pie)
      - Trayectoria relativa de codo y muñeca respecto al hombro (2D + Z 3D si existe)
      - Ratio horizontal/vertical del trazo de la muñeca
      - Ratio de desplazamiento codo/muñeca (clave para separar remo vs curl de bíceps)
      - Correlación temporal codo–hombro (positiva en remos/jalones, negativa/nula en curl)
    """
    def series(key: str, default: float = 0.0) -> np.ndarray:
        return _smooth_vec([float(f["angles"].get(key, default)) for f in frames])

    def rng_s(arr: np.ndarray) -> float:
        return float(np.percentile(arr, 95) - np.percentile(arr, 5))

    knee_s = series("knee", 170.0)
    hip_s = series("hip", 170.0)
    elbow_s = series("elbow", 160.0)
    sh_s = series("shoulder", 15.0)
    torso_s = series("torso_tilt", 10.0)
    ua_s = series("upper_arm_tilt", 15.0)
    fa_s = series("forearm_tilt", 20.0)
    wr_above_sh_s = series("wrist_above_shoulder", 0.0)
    wr_above_hip_s = series("wrist_above_hip", 0.0)
    mid_hip_y_s = series("mid_hip_y", 0.5)
    mid_sh_y_s = series("mid_sh_y", 0.25)
    torso_len = max(float(np.median([f["angles"].get("torso_len", 0.25) for f in frames])), 0.08)

    # Elegir un único brazo dominante (mayor visibilidad mediana) para no cancelar signos dx
    vl = float(np.median([f["angles"].get("vis_arm_l", 0.5) for f in frames]))
    vr = float(np.median([f["angles"].get("vis_arm_r", 0.5) for f in frames]))
    sd = "l" if vl >= vr else "r"
    el_x_s = series(f"el_rel_sh_x_{sd}", 0.0)
    el_y_s = series(f"el_rel_sh_y_{sd}", 0.0)
    el_z_s = series(f"el_rel_sh_z_{sd}", 0.0)
    wr_x_s = series(f"wr_rel_sh_x_{sd}", 0.0)
    wr_y_s = series(f"wr_rel_sh_y_{sd}", 0.0)
    wr_z_s = series(f"wr_rel_sh_z_{sd}", 0.0)

    el_x_r, el_y_r, el_z_r = rng_s(el_x_s), rng_s(el_y_s), rng_s(el_z_s)
    wr_x_r, wr_y_r, wr_z_r = rng_s(wr_x_s), rng_s(wr_y_s), rng_s(wr_z_s)
    has_3d = 1.0 if (el_z_r > 0.04 or wr_z_r > 0.04) else 0.0

    # Si hay offsets 2D/3D disponibles, usar magnitud real del plano horizontal (sqrt(dx²+dz²))
    has_arm_rel = any("el_rel_sh_x_l" in f["angles"] for f in frames)
    if has_arm_rel:
        wr_horiz_r = float(np.hypot(wr_x_r, wr_z_r))
        el_rel_sh_r = float(np.sqrt(el_x_r ** 2 + el_y_r ** 2 + el_z_r ** 2))
        wr_rel_sh_r = float(np.sqrt(wr_x_r ** 2 + wr_y_r ** 2 + wr_z_r ** 2))
        el_to_wr_ratio = el_rel_sh_r / max(wr_rel_sh_r, 0.08)
        wr_hv_ratio = wr_horiz_r / max(wr_y_r, 0.06)
        wr_rel_sh_y_r = wr_y_r
    else:
        el_to_wr_ratio = 0.0
        wr_hv_ratio = 1.0
        wr_rel_sh_y_r = rng_s(series("wrist_y", 0.5)) / torso_len

    knee_r = rng_s(knee_s)
    hip_r = rng_s(hip_s)
    elbow_r = rng_s(elbow_s)
    sh_r = rng_s(sh_s)
    is_frontal = 1.0 if (sum(1 for f in frames if f.get("view_plane") == "frontal") / max(len(frames), 1)) >= 0.55 else 0.0

    return {
        "knee_r": knee_r,
        "hip_r": hip_r,
        "elbow_r": elbow_r,
        "sh_r": sh_r,
        "torso_med": float(np.median(torso_s)),
        "torso_max": float(np.percentile(torso_s, 92)),
        "knee_med": float(np.median(knee_s)),
        "knee_sym_gap": float(np.percentile([abs(f["angles"]["knee_l"] - f["angles"]["knee_r"]) for f in frames], 80)),
        "ua_med": float(np.median(ua_s)),
        "ua_max": float(np.percentile(ua_s, 90)),
        "fa_med": float(np.median(fa_s)),
        "wr_above_sh_max": float(np.percentile(wr_above_sh_s, 92)),
        "wr_above_hip_min": float(np.percentile(wr_above_hip_s, 10)) if any("wrist_above_hip" in f["angles"] for f in frames) else -0.2,
        "wr_rel_sh_y_r": wr_rel_sh_y_r,
        "wr_hv_ratio": min(wr_hv_ratio, 4.5),
        "el_to_wr_ratio": min(el_to_wr_ratio, 1.5),
        "corr_elbow_sh": _pearson(elbow_s, sh_s) if (elbow_r >= 12.0 and sh_r >= 8.0) else 0.0,
        "hip_y_norm_r": rng_s(mid_hip_y_s) / torso_len,
        "sh_y_norm_r": rng_s(mid_sh_y_s) / torso_len,
        "knee_hip_ratio": min(knee_r / max(hip_r, 1.0), 3.0),
        "use_hv": 1.0 if ((is_frontal < 0.5 or has_3d > 0.5) and has_arm_rel) else 0.0,
        "has_arm_rel": 1.0 if has_arm_rel else 0.0,
    }


# Prototipos biomecánicos: {ex_id: {feature: (mu, sigma, weight)}}
# Distancia ponderada media con z-score truncado (sin saltos bruscos de if/else)
_EXERCISE_PROTOTYPES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "cable_row": {
        "torso_med": (12.0, 16.0, 1.2),
        "knee_r": (8.0, 16.0, 1.4),
        "elbow_r": (84.0, 28.0, 1.5),
        "sh_r": (56.0, 22.0, 1.9),
        "ua_max": (74.0, 24.0, 1.8),
        "ua_med": (46.0, 20.0, 1.3),
        "fa_med": (72.0, 22.0, 1.1),
        "el_to_wr_ratio": (0.68, 0.22, 2.3),
        "corr_elbow_sh": (0.85, 0.30, 2.7),
        "wr_above_sh_max": (0.04, 0.36, 1.9),
        "wr_rel_sh_y_r": (0.24, 0.24, 1.3),
        "wr_hv_ratio": (2.20, 1.05, 1.8),
        "hip_y_norm_r": (0.05, 0.14, 0.9),
        "knee_med": (118.0, 46.0, 0.5),
    },
    "row": {
        "torso_med": (52.0, 15.0, 2.6),
        "knee_r": (10.0, 16.0, 1.4),
        "elbow_r": (82.0, 28.0, 1.5),
        "sh_r": (48.0, 22.0, 1.5),
        "el_to_wr_ratio": (0.62, 0.24, 1.6),
        "corr_elbow_sh": (0.78, 0.38, 1.7),
        "hip_y_norm_r": (0.06, 0.15, 1.1),
        "sh_y_norm_r": (0.08, 0.16, 1.3),
        "wr_above_sh_max": (-0.28, 0.45, 1.3),
    },
    "bicep_curl": {
        "torso_med": (8.0, 15.0, 1.4),
        "knee_r": (6.0, 14.0, 1.3),
        "elbow_r": (108.0, 28.0, 1.8),
        "sh_r": (13.0, 13.0, 2.0),
        "ua_max": (18.0, 16.0, 1.9),
        "ua_med": (10.0, 12.0, 1.7),
        "el_to_wr_ratio": (0.18, 0.16, 2.4),
        "corr_elbow_sh": (-0.45, 0.45, 2.6),
        "wr_above_sh_max": (0.12, 0.34, 1.6),
        "wr_rel_sh_y_r": (1.12, 0.32, 1.7),
        "wr_hv_ratio": (0.48, 0.38, 1.8),
        "wr_above_hip_min": (-0.28, 0.26, 1.4),
    },
    "lateral_raise": {
        "torso_med": (6.0, 14.0, 1.3),
        "knee_r": (6.0, 14.0, 1.2),
        "sh_r": (76.0, 22.0, 2.8),
        "elbow_r": (10.0, 14.0, 2.6),
        "wr_above_sh_max": (0.10, 0.32, 1.2),
    },
    "overhead_press": {
        "torso_med": (8.0, 15.0, 1.3),
        "knee_r": (8.0, 16.0, 1.2),
        "elbow_r": (88.0, 26.0, 1.5),
        "sh_r": (72.0, 26.0, 1.5),
        "wr_above_sh_max": (1.02, 0.30, 2.5),
        "hip_y_norm_r": (0.05, 0.13, 2.0),
        "corr_elbow_sh": (0.80, 0.36, 1.3),
        "fa_med": (14.0, 18.0, 1.3),
    },
    "pullup": {
        "torso_med": (10.0, 16.0, 1.0),
        "elbow_r": (92.0, 28.0, 1.5),
        "sh_r": (82.0, 28.0, 1.5),
        "wr_above_sh_max": (1.08, 0.30, 2.4),
        "hip_y_norm_r": (0.65, 0.28, 2.3),
        "corr_elbow_sh": (0.82, 0.36, 1.3),
    },
    "pushup": {
        "torso_med": (78.0, 15.0, 2.5),
        "elbow_r": (72.0, 26.0, 1.6),
        "hip_r": (14.0, 26.0, 0.9),
        "knee_med": (168.0, 22.0, 2.0),
        "hip_y_norm_r": (0.48, 0.24, 1.9),
        "sh_y_norm_r": (0.72, 0.28, 1.6),
        "knee_r": (8.0, 16.0, 1.2),
    },
    "bench_press": {
        "torso_med": (84.0, 14.0, 2.6),
        "elbow_r": (78.0, 26.0, 1.6),
        "hip_r": (10.0, 16.0, 1.5),
        "hip_y_norm_r": (0.04, 0.12, 2.2),
        "sh_y_norm_r": (0.06, 0.14, 1.7),
        "knee_r": (10.0, 18.0, 1.0),
    },
    "squat": {
        "torso_med": (24.0, 18.0, 1.4),
        "knee_r": (82.0, 24.0, 2.7),
        "hip_r": (72.0, 26.0, 1.8),
        "knee_sym_gap": (2.5, 5.5, 2.2),
        "hip_y_norm_r": (0.72, 0.30, 1.5),
        "knee_hip_ratio": (1.10, 0.38, 1.2),
    },
    "lunge": {
        "torso_med": (14.0, 16.0, 1.2),
        "knee_r": (68.0, 24.0, 2.2),
        "hip_r": (46.0, 22.0, 1.4),
        "knee_sym_gap": (20.0, 10.5, 2.4),
        "hip_y_norm_r": (0.62, 0.30, 1.2),
    },
    "deadlift": {
        "torso_med": (36.0, 18.0, 1.5),
        "torso_max": (62.0, 16.0, 2.0),
        "hip_r": (82.0, 26.0, 2.5),
        "knee_r": (34.0, 20.0, 1.8),
        "knee_med": (158.0, 26.0, 1.6),
        "sh_y_norm_r": (0.72, 0.30, 1.7),
        "elbow_r": (8.0, 16.0, 2.1),
        "knee_hip_ratio": (0.42, 0.24, 1.8),
    },
    "hip_thrust": {
        "torso_med": (62.0, 20.0, 1.8),
        "torso_max": (78.0, 18.0, 1.5),
        "hip_r": (60.0, 28.0, 2.3),
        "knee_r": (16.0, 18.0, 1.6),
        "knee_med": (92.0, 22.0, 2.5),
        "elbow_r": (18.0, 26.0, 1.0),
        "hip_y_norm_r": (0.55, 0.28, 1.5),
        "sh_y_norm_r": (0.14, 0.24, 1.1),
    },
}


def _build_reasons_es(ex_id: str, ft: Dict[str, float]) -> List[str]:
    if ex_id == "cable_row":
        rs = [
            f"Codos y hombros se cierran sincronizados (r={ft['corr_elbow_sh']:.2f}, hombro {ft['sh_r']:.0f}°)",
            f"Codo con amplio recorrido respecto al hombro ({ft['el_to_wr_ratio']*100:.0f}% del de la muñeca)",
        ]
        if ft["use_hv"] > 0.5 and ft["wr_hv_ratio"] >= 1.15:
            rs.append(f"Trayectoria horizontal dominante de muñecas ({ft['wr_hv_ratio']:.1f}× frente a vertical)")
        posture = "sentada" if ft["knee_med"] < 142 else "erguida"
        rs.append(f"Postura {posture} con tronco estable (~{ft['torso_med']:.0f}°)")
        return rs
    if ex_id == "hip_thrust":
        return [
            f"Gran extensión de cadera ({ft['hip_r']:.0f}°) con rodillas flexionadas (~{ft['knee_med']:.0f}°)",
            f"Hombros estables en apoyo mientras la cadera sube/baja ({ft['hip_y_norm_r']*100:.0f}% del tronco)",
        ]
    if ex_id == "row":
        return [
            f"Torso inclinado estable (~{ft['torso_med']:.0f}°) con tirón de codos ({ft['elbow_r']:.0f}°)",
            f"Hombros activos ({ft['sh_r']:.0f}°) acompañando el tirón (r={ft['corr_elbow_sh']:.2f})",
        ]
    if ex_id == "bicep_curl":
        rs = [
            f"Flexión aislada de codo ({ft['elbow_r']:.0f}°) con húmero estable (rango hombro {ft['sh_r']:.0f}°)",
            f"Arco vertical de muñeca con codo fijo (ratio codo/muñeca {ft['el_to_wr_ratio']*100:.0f}%)",
        ]
        if ft["corr_elbow_sh"] <= 0.25:
            rs.append(f"El brazo no se retrae al cerrar el codo (r={ft['corr_elbow_sh']:.2f})")
        return rs
    if ex_id == "lateral_raise":
        return [f"Abducción amplia de hombro ({ft['sh_r']:.0f}°) con codo estable ({ft['elbow_r']:.0f}°)"]
    if ex_id == "overhead_press":
        return [
            f"Manos sobre la cabeza ({ft['elbow_r']:.0f}° de codo) con cadera estable",
            f"Antebrazos próximos a la vertical (~{ft['fa_med']:.0f}°)",
        ]
    if ex_id == "pullup":
        return [
            f"Manos elevadas sobre la cabeza con flexión de codos ({ft['elbow_r']:.0f}°)",
            f"Desplazamiento vertical del tronco/cadera ({ft['hip_y_norm_r']*100:.0f}% del largo de tronco)",
        ]
    if ex_id == "pushup":
        return [
            f"Tronco horizontal (~{ft['torso_med']:.0f}°) con flexión de codos ({ft['elbow_r']:.0f}°)",
            "Cadera y hombros se desplazan verticalmente en bloque",
        ]
    if ex_id == "bench_press":
        return [
            f"Tronco horizontal estable (~{ft['torso_med']:.0f}°) con empuje de codos ({ft['elbow_r']:.0f}°)",
            "Cadera fija en apoyo mientras las muñecas suben y bajan",
        ]
    if ex_id == "lunge":
        return [f"Asimetría bilateral sostenida entre rodillas ({ft['knee_sym_gap']:.0f}°) típica de zancada"]
    if ex_id == "deadlift":
        return [
            f"Bisagra de cadera dominante ({ft['hip_r']:.0f}° frente a {ft['knee_r']:.0f}° de rodilla)",
            f"Inclinación pronunciada de tronco (máx. {ft['torso_max']:.0f}°)",
        ]
    return [
        f"Flexión simétrica de rodilla ({ft['knee_r']:.0f}°) y cadera ({ft['hip_r']:.0f}°)",
        f"Descenso vertical claro de la cadera ({ft['hip_y_norm_r']*100:.0f}% del tronco)",
    ]


def auto_detect_exercise_detailed(frames: List[Dict]) -> Tuple[str, float, List[Dict], List[str]]:
    """
    Clasificador biomecánico probabilístico (prototipos gaussianos normalizados + softmax)
    sobre características invariantes al zoom, velocidad y ángulo lateral/oblicuo.
    """
    if not frames:
        return "squat", 0.25, [], ["Sin suficientes fotogramas para clasificar el movimiento."]

    ft = extract_exercise_features(frames)
    # Si el usuario casi no movió ninguna articulación principal
    if max(ft["knee_r"], ft["hip_r"], ft["elbow_r"], ft["sh_r"]) < 14.0:
        return "squat", 0.30, [], ["Patrón de movimiento ambiguo o estático; se aplicó Sentadilla por defecto."]

    dists: Dict[str, float] = {}
    for ex_id, proto in _EXERCISE_PROTOTYPES.items():
        w_sum = 0.0
        err_sum = 0.0
        for fkey, (mu, sigma, w) in proto.items():
            if fkey == "wr_hv_ratio" and ft["use_hv"] < 0.5:
                continue
            if fkey in ("el_to_wr_ratio", "wr_above_hip_min") and ft["has_arm_rel"] < 0.5:
                continue
            if fkey == "knee_med" and ex_id == "cable_row" and ft["elbow_r"] < 20.0:
                continue
            val = ft[fkey]
            z = min(abs(val - mu) / max(sigma, 1e-4), 3.0)
            err_sum += w * (z * z)
            w_sum += w
        dists[ex_id] = err_sum / max(w_sum, 1e-4)

    min_d = min(dists.values())
    temp = 2.0
    exps = {k: float(np.exp(-(v - min_d) * temp)) for k, v in dists.items()}
    total_e = sum(exps.values()) or 1.0
    probs = {k: v / total_e for k, v in exps.items()}

    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    best_id, best_prob = ordered[0]
    candidates = [
        {
            "id": ex_id,
            "name_es": EXERCISES[ex_id].name_es,
            "confidence": round(min(0.98, max(0.02, p)), 2),
        }
        for ex_id, p in ordered[:3]
        if p >= 0.02
    ]
    confidence = round(min(0.97, max(0.32, best_prob)), 2)
    reasons = _build_reasons_es(best_id, ft)
    if confidence < 0.62:
        reasons.append("Confianza moderada: si no coincide, pulsa una alternativa o elige el ejercicio arriba.")
    return best_id, confidence, candidates, reasons


def auto_detect_exercise(frames: List[Dict]) -> Tuple[str, float]:
    """Compatibilidad directa: devuelve (exercise_id, confidence)."""
    ex_id, conf, _, _ = auto_detect_exercise_detailed(frames)
    return ex_id, conf


def get_exercise_catalog() -> List[Dict]:
    """Serializa la lista de ejercicios para la API y la interfaz web."""
    items = []
    for spec in EXERCISES.values():
        items.append({
            "id": spec.id,
            "name_es": spec.name_es,
            "category": spec.category,
            "recommended_view": spec.recommended_view,
            "primary_angle": spec.primary_angle,
            "primary_label_es": spec.primary_label_es,
            "secondary_label_es": spec.secondary_label_es,
            "description_es": spec.description_es,
            "muscles": [
                {
                    "muscle_id": m.muscle_id,
                    "name_es": m.name_es,
                    "role": m.role,
                    "base_weight": m.base_weight,
                }
                for m in spec.muscles
            ],
        })
    return items
