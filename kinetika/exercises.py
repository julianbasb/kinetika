"""Biblioteca biomecánica completa de 65 ejercicios de gimnasio (estilo VivaGym), curvas ideales y auto-detección."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


EXERCISE_GROUPS: List[str] = [
    "Pecho",
    "Espalda",
    "Pierna · Cuádriceps",
    "Pierna · Femoral y Glúteo",
    "Gemelos",
    "Hombro y Trapecio",
    "Brazos · Bíceps y Tríceps",
    "Core / Abdomen",
]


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
    body_groups: List[str] = field(default_factory=list)
    compensatory_muscles: Dict[str, float] = field(default_factory=dict)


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
    peak_angle_ideal: float
    peak_tolerance_full: float
    min_rom_for_rep: float
    ideal_eccentric_s: Tuple[float, float]
    ideal_concentric_s: Tuple[float, float]
    key_joints_overlay: List[str]
    description_es: str
    muscles: List[MuscleTarget]
    ideal_secondary_at_peak: float
    ideal_secondary_at_start: float
    check_rep_fn: Optional[Callable[[Dict, List[Dict]], List[FaultCheckResult]]] = None
    group_es: str = "General"
    overlay_mode: str = "upper"       # "upper" | "lower" | "ankle"
    vel_track: str = "wrist_y"        # "hip_y" | "sh_y" | "knee_y" | "ankle_y" | "wrist_xy" | "wrist_y"
    isometric: bool = False
    auto_detect: bool = False


def _smooth_bell(p: float) -> float:
    """Curva suave 0 -> 1 -> 0 con ligera pausa en el fondo/pico (0.48..0.56)."""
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


def _m(muscle_id: str, name_es: str, role: str, base_weight: float) -> MuscleTarget:
    return MuscleTarget(muscle_id=muscle_id, name_es=name_es, role=role, base_weight=base_weight)


def _spec(
    ex_id: str,
    name_es: str,
    group_es: str,
    category: str,
    recommended_view: str,
    primary_angle: str,
    secondary_angle: str,
    primary_label_es: str,
    secondary_label_es: str,
    phase_direction: str,
    start_angle_ideal: float,
    peak_angle_ideal: float,
    ideal_sec_start: float,
    ideal_sec_peak: float,
    min_rom: float,
    overlay_mode: str,
    vel_track: str,
    description_es: str,
    muscles: List[MuscleTarget],
    check_fn: Optional[Callable[[Dict, List[Dict]], List[FaultCheckResult]]] = None,
    auto_detect: bool = False,
    isometric: bool = False,
    ideal_ecc: Tuple[float, float] = (1.5, 3.0),
    ideal_con: Tuple[float, float] = (0.7, 1.5),
) -> ExerciseSpec:
    joints = (
        ["ankle", "knee"] if overlay_mode == "ankle"
        else ["knee", "hip"] if overlay_mode == "lower"
        else ["elbow", "shoulder"]
    )
    return ExerciseSpec(
        id=ex_id,
        name_es=name_es,
        group_es=group_es,
        category=category,
        recommended_view=recommended_view,
        primary_angle=primary_angle,
        secondary_angle=secondary_angle,
        primary_label_es=primary_label_es,
        secondary_label_es=secondary_label_es,
        phase_direction=phase_direction,
        start_angle_ideal=start_angle_ideal,
        peak_angle_ideal=peak_angle_ideal,
        peak_tolerance_full=12.0 if min_rom >= 10 else 0.15,
        min_rom_for_rep=min_rom,
        ideal_eccentric_s=ideal_ecc,
        ideal_concentric_s=ideal_con,
        key_joints_overlay=joints,
        description_es=description_es,
        muscles=muscles,
        ideal_secondary_at_peak=ideal_sec_peak,
        ideal_secondary_at_start=ideal_sec_start,
        check_rep_fn=check_fn,
        overlay_mode=overlay_mode,
        vel_track=vel_track,
        isometric=isometric,
        auto_detect=auto_detect,
    )


# ---------------- Constructores de comprobación biomecánica reutilizables ----------------

def _make_squat_check(
    shallow: float = 110,
    borderline: float = 98,
    max_torso_err: float = 48,
    max_torso_warn: float = 40,
    allow_valgus: bool = True,
    min_ecc: float = 0.85,
    hips_rise_thr: float = 9.5,
    bar_drift: bool = True,
) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        min_k = r["peak_angle"]
        max_t = max(x["angles"]["torso_tilt"] for x in frames)
        peak_f = frames[r["peak_local_idx"]]
        if min_k > shallow:
            f.append(FaultCheckResult("squat_shallow", "Profundidad insuficiente", f"La rodilla solo cerró hasta {min_k:.0f}° (objetivo ≤ {shallow - 12:.0f}°).", "Baja más la cadera manteniendo el pecho alto hasta alcanzar la paralela.", "error", 24, ["muslo", "pantorrilla"]))
        elif min_k > borderline and peak_f["angles"]["hip_depth_norm"] < -0.08:
            f.append(FaultCheckResult("squat_borderline", "Cerca de la paralela", f"Rodilla en {min_k:.0f}°; faltan pocos centímetros.", "Abre ligeramente las puntas o trabaja movilidad de tobillo.", "warning", 10, ["muslo"]))
        if max_t > max_torso_err:
            f.append(FaultCheckResult("squat_torso_lean", "Excesiva inclinación del tronco", f"El torso se inclinó hasta {max_t:.0f}° (límite ~{max_torso_warn:.0f}°).", "Activa el core y lidera la subida con el pecho.", "error", 20, ["tronco"], {"lower_back": 0.45}))
        elif max_t > max_torso_warn:
            f.append(FaultCheckResult("squat_torso_warn", "Torso ligeramente adelantado", f"Inclinación máxima: {max_t:.0f}°.", "Mantén la mirada neutra y abdomen firme.", "warning", 8, ["tronco"], {"lower_back": 0.22}))
        if allow_valgus and peak_f["view_plane"] == "frontal":
            mr = min(x["angles"]["knee_to_ankle_ratio"] for x in frames)
            if mr < 0.78:
                f.append(FaultCheckResult("squat_valgus", "Valgo de rodilla", f"Anchura entre rodillas bajó al {mr * 100:.0f}% de los tobillos.", "Empuja activamente las rodillas hacia fuera.", "error", 20, ["muslo", "pantorrilla"], {"glutes": -0.2}))
        if r["eccentric_s"] < min_ecc:
            f.append(FaultCheckResult("squat_fast_drop", "Descenso demasiado rápido", f"Bajada de {r['eccentric_s']}s; controla entre 1.5–3s.", "Baja más controlado para proteger las rodillas.", "warning", 8, []))
        asc = frames[r["peak_local_idx"]:]
        if len(asc) >= 5:
            early_end = max(2, int(len(asc) * 0.42))
            torso_bot = asc[0]["angles"]["torso_tilt"]
            torso_early_max = max(x["angles"]["torso_tilt"] for x in asc[:early_end])
            if torso_early_max - torso_bot >= hips_rise_thr:
                f.append(FaultCheckResult("squat_hips_rise_early", "La cadera sube antes que los hombros", f"Al iniciar la subida, el tronco se inclinó {torso_early_max - torso_bot:.0f}° extra antes de extenderse.", "Empuja el suelo manteniendo pecho y cadera subiendo al mismo ritmo en el primer tercio.", "error", 14, ["tronco", "muslo"], {"lower_back": 0.35}))
        if bar_drift and peak_f["view_plane"] == "lateral" and len(frames) >= 5:
            xs = [x["angles"]["wrist_x"] for x in frames]
            torso_l = max(float(np.median([x["angles"]["torso_len"] for x in frames])), 0.08)
            drift = (max(xs) - min(xs)) / torso_l
            if drift > 0.34:
                f.append(FaultCheckResult("squat_bar_drift", "Trayectoria horizontal inestable", f"Las muñecas/barra se desplazaron {drift * 100:.0f}% del largo del tronco en horizontal.", "Mantén el peso centrado sobre la mitad del pie buscando una línea vertical recta.", "warning", 8, ["brazo", "tronco"]))
        return f
    return _fn


def _make_press_check(
    shallow: float = 105,
    max_forearm: float = 22,
    lockout: float = 155,
    min_torso: Optional[float] = None,
    max_torso: Optional[float] = None,
    max_swing: Optional[float] = None,
    prefix: str = "bench",
    cue_low: str = "Desciende controladamente hasta la línea media del pecho.",
) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        mf = max(x["angles"]["forearm_tilt"] for x in frames)
        end_e = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
        t_vals = [x["angles"]["torso_tilt"] for x in frames]
        t_med = float(np.median(t_vals))
        if r["peak_angle"] > shallow:
            f.append(FaultCheckResult(f"{prefix}_shallow", "Recorrido incompleto", f"El codo bajó solo a {r['peak_angle']:.0f}° (objetivo ≤ {shallow - 15:.0f}°).", cue_low, "error", 22, ["brazo", "antebrazo"]))
        if mf > max_forearm:
            f.append(FaultCheckResult(f"{prefix}_forearm_tilt", "Antebrazos no verticales", f"Desviación de {mf:.0f}° respecto a la vertical.", "Ajusta el agarre o la trayectoria para apilar muñecas y codos.", "warning", 12, ["antebrazo"], {"front_delt": 0.25}))
        if end_e < lockout:
            f.append(FaultCheckResult(f"{prefix}_no_lockout", "Extensión final corta", f"Los codos terminaron en {end_e:.0f}°.", "Completa el empuje manteniendo escápulas retraídas y estables.", "warning", 8, ["brazo"]))
        if min_torso is not None and t_med < min_torso:
            f.append(FaultCheckResult(f"{prefix}_too_upright", "Respaldo demasiado vertical", f"Inclinación media de tronco ~{t_med:.0f}°; se parece más a un press militar.", "Ajusta el banco (30°–45° en inclinado) para enfocar el pectoral superior.", "warning", 8, ["tronco"], {"front_delt": 0.28}))
        if max_torso is not None and max(t_vals) > max_torso:
            f.append(FaultCheckResult(f"{prefix}_hyperextend", "Posible arqueo lumbar excesivo", f"Inclinación máxima del tronco: {max(t_vals):.0f}°.", "Mantén espalda y glúteos firmes apoyados sin hiperextender la lumbar.", "warning", 12, ["tronco"], {"lower_back": 0.35}))
        if max_swing is not None and max(t_vals) - min(t_vals) > max_swing:
            f.append(FaultCheckResult(f"{prefix}_swing", "Inestabilidad del tronco", f"El torso osciló {max(t_vals) - min(t_vals):.0f}°.", "Aprieta abdomen y apoya bien los pies para ganar estabilidad.", "warning", 10, ["tronco"]))
        return f
    return _fn


def _make_hinge_check(
    shallow: float = 110,
    max_torso: float = 78,
    lockout: float = 160,
    max_knee_bend: Optional[float] = None,
    hips_rise_thr: float = 9.0,
    prefix: str = "dl",
) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        max_t = max(x["angles"]["torso_tilt"] for x in frames)
        end_h = frames[-1]["angles"]["hip"]
        if r["peak_angle"] > shallow:
            f.append(FaultCheckResult(f"{prefix}_shallow_hinge", "Bisagra de cadera corta", f"La cadera solo cerró hasta {r['peak_angle']:.0f}°.", "Lleva la cadera atrás con la carga pegada a muslos y espinillas.", "error", 20, ["tronco", "muslo"]))
        if max_t > max_torso:
            f.append(FaultCheckResult(f"{prefix}_excess_lean", "Tronco muy inclinado", f"Inclinación de {max_t:.0f}°.", "Mantén la espalda neutra sin redondear la zona lumbar.", "warning", 12, ["tronco"], {"lower_back": 0.4}))
        if end_h < lockout:
            f.append(FaultCheckResult(f"{prefix}_incomplete_lockout", "Bloqueo de cadera incompleto", f"Cadera terminó en {end_h:.0f}°.", "Aprieta glúteos arriba sin hiperextender la espalda.", "warning", 10, ["tronco", "muslo"]))
        if max_knee_bend is not None:
            min_k = min(x["angles"]["knee"] for x in frames)
            if min_k < max_knee_bend:
                f.append(FaultCheckResult(f"{prefix}_too_much_knee", "Demasiada flexión de rodilla", f"Rodilla bajó a {min_k:.0f}°; parece más una sentadilla.", "Mantén rodillas semirrígidas y centra el movimiento en llevar la cadera atrás.", "warning", 10, ["muslo", "pantorrilla"]))
        asc = frames[r["peak_local_idx"]:]
        if len(asc) >= 5:
            early_end = max(2, int(len(asc) * 0.42))
            torso_bot = asc[0]["angles"]["torso_tilt"]
            torso_early_max = max(x["angles"]["torso_tilt"] for x in asc[:early_end])
            if torso_early_max - torso_bot >= hips_rise_thr:
                f.append(FaultCheckResult(f"{prefix}_hips_rise_early", "Caderas suben antes que la espalda", f"El tronco se inclinó {torso_early_max - torso_bot:.0f}° extra al despegar.", "Empuja el suelo manteniendo el pecho firme para proteger la lumbar.", "error", 14, ["tronco"], {"lower_back": 0.35}))
        return f
    return _fn


def _make_curl_check(short_top: float = 62, short_bot: float = 145, max_ua: float = 28, max_swing: float = 14) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        start_e = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
        max_uav = max(x["angles"]["upper_arm_tilt"] for x in frames)
        tv = [x["angles"]["torso_tilt"] for x in frames]
        swing = max(tv) - min(tv)
        if r["peak_angle"] > short_top:
            f.append(FaultCheckResult("curl_short_top", "Flexión incompleta arriba", f"El codo solo cerró hasta {r['peak_angle']:.0f}°.", "Aprieta el bíceps 1s arriba llevando la carga hacia el hombro.", "warning", 14, ["antebrazo"]))
        if start_e < short_bot:
            f.append(FaultCheckResult("curl_short_bottom", "Extensión corta abajo", f"Solo abriste hasta {start_e:.0f}°.", "Extiende abajo para aprovechar todo el recorrido.", "warning", 10, ["antebrazo"]))
        if max_uav > max_ua:
            f.append(FaultCheckResult("curl_elbow_drift", "Codos inestables / adelantados", f"El húmero se desplazó hasta {max_uav:.0f}°.", "Fija los codos y deja trabajar solo al codo.", "error", 18, ["brazo"], {"front_delt": 0.35}))
        if swing > max_swing:
            f.append(FaultCheckResult("curl_swing", "Balanceo de tronco (inercia)", f"El torso osciló {swing:.0f}°.", "Baja el peso y estabiliza abdomen y glúteos.", "error", 22, ["tronco"], {"lower_back": 0.38, "front_delt": 0.2}))
        return f
    return _fn


def _make_ohp_check(lockout: float = 160, bottom_max: float = 95, max_torso: float = 18) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        max_t = max(x["angles"]["torso_tilt"] for x in frames)
        min_e = min(x["angles"]["elbow"] for x in frames)
        if r["peak_angle"] < lockout:
            f.append(FaultCheckResult("ohp_short_lockout", "Bloqueo superior incompleto", f"Extensión máxima de codo: {r['peak_angle']:.0f}°.", "Alinea muñecas, hombros y cadera arriba.", "error", 18, ["brazo", "antebrazo"]))
        if min_e > bottom_max:
            f.append(FaultCheckResult("ohp_shallow_bottom", "Descenso corto", f"Los codos solo bajaron a {min_e:.0f}°.", "Baja hasta la barbilla/orejas antes de volver a empujar.", "warning", 12, ["antebrazo"]))
        if max_t > max_torso:
            f.append(FaultCheckResult("ohp_hyperextend", "Excesiva inclinación lumbar", f"Torso inclinado {max_t:.0f}°.", "Contrae glúteos y abdomen para proteger la lumbar.", "error", 20, ["tronco"], {"lower_back": 0.42}))
        return f
    return _fn


def _make_lunge_check(shallow: float = 108, max_torso: float = 26) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        max_t = max(x["angles"]["torso_tilt"] for x in frames)
        if r["peak_angle"] > shallow:
            f.append(FaultCheckResult("lunge_shallow", "Recorrido poco profundo", f"Rodilla delantera en {r['peak_angle']:.0f}° (ideal ~90°).", "Desciende verticalmente acercando la rodilla trasera al suelo.", "error", 20, ["muslo", "pantorrilla"]))
        if max_t > max_torso:
            f.append(FaultCheckResult("lunge_lean", "Tronco muy inclinado delante", f"Inclinación máxima: {max_t:.0f}°.", "Mantén pecho erguido y peso repartido en la pierna delantera.", "warning", 12, ["tronco"], {"lower_back": 0.25}))
        return f
    return _fn


def _make_row_check(
    short_pull: float = 98,
    short_stretch: float = 146,
    min_torso: Optional[float] = None,
    max_swing: float = 18,
    min_sh_check: Optional[float] = None,
    prefix: str = "row",
) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        tv = [x["angles"]["torso_tilt"] for x in frames]
        swing = max(tv) - min(tv)
        start_e = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
        if r["peak_angle"] > short_pull:
            f.append(FaultCheckResult(f"{prefix}_short_pull", "Tirón incompleto", f"El codo solo cerró hasta {r['peak_angle']:.0f}°.", "Lleva los codos atrás juntando las escápulas al final del tirón.", "warning", 15, ["brazo"]))
        if start_e < short_stretch:
            f.append(FaultCheckResult(f"{prefix}_short_stretch", "Extensión frontal corta", f"Los codos solo se extendieron hasta {start_e:.0f}° al soltar.", "Deja avanzar los brazos para estirar el dorsal sin perder postura.", "warning", 10, ["antebrazo"]))
        if min_torso is not None and float(np.mean(tv)) < min_torso:
            f.append(FaultCheckResult(f"{prefix}_too_upright", "Torso demasiado erguido", f"Inclinación media: {float(np.mean(tv)):.0f}°.", "Inclina más la cadera atrás para cargar la espalda.", "warning", 12, ["tronco"], {"traps": 0.35}))
        if min_sh_check is not None:
            min_sh = min(x["angles"]["shoulder"] for x in frames)
            if min_sh > min_sh_check:
                f.append(FaultCheckResult(f"{prefix}_low_shoulder_ext", "Codos poco retrasados", f"El hombro solo cerró hasta {min_sh:.0f}°; domina el bíceps.", "Inicia el tirón llevando los codos atrás, no flexionando solo las manos.", "warning", 14, ["brazo"], {"biceps": 0.35}))
        if swing > max_swing:
            f.append(FaultCheckResult(f"{prefix}_swing", "Balanceo excesivo de espalda", f"El torso osciló {swing:.0f}°.", "Mantén pecho alto y tronco estable; baja el peso si necesitas impulsarte.", "error", 18, ["tronco"], {"lower_back": 0.4}))
        return f
    return _fn


def _make_pullup_check(short_top: float = 82, short_bot: float = 145) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        max_e = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
        if r["peak_angle"] > short_top:
            f.append(FaultCheckResult("pull_short_top", "Tirón incompleto", f"Flexión mínima de codo: {r['peak_angle']:.0f}°.", "Lleva la barra hacia la clavícula bajando codos a las costillas.", "error", 20, ["brazo", "antebrazo"]))
        if max_e < short_bot:
            f.append(FaultCheckResult("pull_short_bottom", "Extensión incompleta arriba/abajo", f"Solo extendiste hasta {max_e:.0f}°.", "Controla la fase excéntrica hasta estirar casi por completo.", "warning", 12, ["antebrazo"]))
        return f
    return _fn


def _make_hip_thrust_check(lockout: float = 162, bot_max: float = 125, shin_max: float = 26, max_torso: float = 102, min_ecc: float = 0.7) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        bot_h = min(frames[0]["angles"]["hip"], frames[-1]["angles"]["hip"])
        peak_f = frames[r["peak_local_idx"]]
        shin_p = peak_f["angles"].get("shin_tilt", 0.0)
        max_t = max(x["angles"]["torso_tilt"] for x in frames)
        if r["peak_angle"] < lockout:
            f.append(FaultCheckResult("ht_incomplete_lockout", "Bloqueo de cadera incompleto", f"La cadera solo abrió hasta {r['peak_angle']:.0f}° arriba (objetivo ≥ {lockout + 8:.0f}°).", "Empuja con los talones y contrae glúteos al máximo arriba hasta alinear hombros, cadera y rodillas.", "error", 22, ["tronco", "muslo"], {"glutes": -0.22}))
        if bot_h > bot_max:
            f.append(FaultCheckResult("ht_shallow_rom", "Descenso corto", f"La cadera solo cerró hasta {bot_h:.0f}° abajo (ideal ~90°–110°).", "Controla la bajada un poco más para estirar el glúteo antes de volver a subir.", "warning", 12, ["muslo"]))
        if shin_p > shin_max:
            f.append(FaultCheckResult("ht_shin_tilt", "Espinillas inclinadas en el bloqueo", f"Inclinación tibial de {shin_p:.0f}° arriba (ideal ≤ 18°).", "Ajusta la distancia de los pies para que queden debajo de las rodillas (90°) arriba.", "warning", 10, ["pantorrilla"], {"hamstrings": 0.25}))
        if max_t > max_torso:
            f.append(FaultCheckResult("ht_hyperextend", "Posible hiperextensión lumbar", f"La cadera subió por encima de la línea de hombros (tronco {max_t:.0f}°).", "Haz retroversión pélvica arriba y evita arquear la lumbar.", "warning", 12, ["tronco"], {"lower_back": 0.35}))
        if r["eccentric_s"] < min_ecc:
            f.append(FaultCheckResult("ht_fast_drop", "Descenso demasiado rápido", f"Bajada de {r['eccentric_s']}s; controla para evitar rebote.", "Baja la cadera de forma controlada durante 1,2–2,5 s.", "warning", 8, []))
        return f
    return _fn


def _make_raise_check(short_peak: float = 70, too_high: float = 115, max_swing: float = 12, check_elbow_bend: bool = False) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        tv = [x["angles"]["torso_tilt"] for x in frames]
        swing = max(tv) - min(tv)
        if r["peak_angle"] < short_peak:
            f.append(FaultCheckResult("raise_short", "Elevación corta", f"Ángulo máximo de hombro: {r['peak_angle']:.0f}°.", "Sube hasta la línea horizontal de los hombros.", "warning", 14, ["brazo"]))
        elif r["peak_angle"] > too_high:
            f.append(FaultCheckResult("raise_too_high", "Elevación excesiva", f"Subiste hasta {r['peak_angle']:.0f}°.", "Frena a la altura del hombro para mantener tensión en el deltoides.", "warning", 10, ["brazo"], {"traps": 0.35}))
        if swing > max_swing:
            f.append(FaultCheckResult("raise_swing", "Impulso con el tronco", f"Balanceo de {swing:.0f}°.", "Reduce carga y controla subida y bajada.", "error", 18, ["tronco"], {"traps": 0.25}))
        if check_elbow_bend and min(x["angles"]["elbow"] for x in frames) < 120:
            f.append(FaultCheckResult("raise_elbow_bend", "Demasiada flexión de codo", f"El codo cerró a {min(x['angles']['elbow'] for x in frames):.0f}°.", "Mantén los codos semiflexionados fijos (~150°–165°) durante todo el recorrido.", "warning", 10, ["antebrazo"]))
        return f
    return _fn


def _make_leg_press_check(shallow: float = 102, max_lock: float = 176, min_ecc: float = 0.8) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        end_k = max(frames[0]["angles"]["knee"], frames[-1]["angles"]["knee"])
        hip_vals = [x["angles"]["hip"] for x in frames]
        if r["peak_angle"] > shallow:
            f.append(FaultCheckResult("lp_shallow", "Recorrido corto en prensa", f"La rodilla solo cerró hasta {r['peak_angle']:.0f}° (ideal ≤ 90°).", "Baja la plataforma controladamente sin despegar el sacro del respaldo.", "error", 22, ["muslo", "pantorrilla"]))
        if end_k > max_lock:
            f.append(FaultCheckResult("lp_hyper_lock", "Bloqueo total de rodillas", f"Extensión máxima de rodilla: {end_k:.0f}°.", "Frena justo antes del bloqueo completo para mantener tensión y proteger la articulación.", "warning", 10, ["pantorrilla"]))
        if min(hip_vals) < 42:
            f.append(FaultCheckResult("lp_pelvis_tuck", "Posible despegue lumbar / butt wink", f"La cadera cerró hasta {min(hip_vals):.0f}°.", "No bajes más allá del punto donde el glúteo se levanta del respaldo.", "warning", 14, ["tronco"], {"lower_back": 0.35}))
        if r["eccentric_s"] < min_ecc:
            f.append(FaultCheckResult("lp_fast_drop", "Descenso muy rápido", f"Bajada de {r['eccentric_s']}s.", "Controla la bajada 1,5–2,5 s para aprovechar el estímulo.", "warning", 8, []))
        return f
    return _fn


def _make_leg_ext_check() -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        bot_k = min(frames[0]["angles"]["knee"], frames[-1]["angles"]["knee"])
        hip_vals = [x["angles"]["hip"] for x in frames]
        if r["peak_angle"] < 160:
            f.append(FaultCheckResult("le_short_top", "Extensión incompleta arriba", f"Rodilla solo llegó a {r['peak_angle']:.0f}° (objetivo ≥ 168°).", "Aprieta el cuádriceps 1s arriba extendiendo por completo la pierna.", "error", 20, ["pantorrilla"]))
        if bot_k > 108:
            f.append(FaultCheckResult("le_short_bottom", "Flexión corta abajo", f"Solo cerraste hasta {bot_k:.0f}°.", "Ajusta el rodillo y baja hasta ~90° para máximo estiramiento.", "warning", 12, ["muslo"]))
        if max(hip_vals) - min(hip_vals) > 18:
            f.append(FaultCheckResult("le_hip_lift", "Cadera/torso inestable", f"La cadera osciló {max(hip_vals) - min(hip_vals):.0f}°.", "Agárrate fuerte a las asas y mantén el glúteo pegado al asiento.", "warning", 10, ["tronco"]))
        return f
    return _fn


def _make_leg_curl_check() -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        start_k = max(frames[0]["angles"]["knee"], frames[-1]["angles"]["knee"])
        hip_vals = [x["angles"]["hip"] for x in frames]
        if r["peak_angle"] > 76:
            f.append(FaultCheckResult("lc_short_curl", "Flexión femoral corta", f"La rodilla solo cerró hasta {r['peak_angle']:.0f}° (ideal ≤ 60°).", "Lleva los talones hasta el final del recorrido y sostén 1s.", "error", 18, ["pantorrilla"]))
        if start_k < 152:
            f.append(FaultCheckResult("lc_short_ext", "Extensión incompleta", f"Solo abriste hasta {start_k:.0f}°.", "Controla el regreso hasta estirar casi por completo para trabajar el femoral.", "warning", 10, ["pantorrilla"]))
        if max(hip_vals) - min(hip_vals) > 18:
            f.append(FaultCheckResult("lc_hip_lift", "Compensación con cadera/lumbar", f"La cadera osciló {max(hip_vals) - min(hip_vals):.0f}°.", "Mantén pelvis fija contra el asiento/banco y baja la carga si se despega.", "warning", 12, ["tronco"], {"lower_back": 0.3}))
        return f
    return _fn


def _make_tricep_ext_check(lockout: float = 160, stretch_max: float = 95, max_ua: float = 26, is_overhead: bool = False) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        start_e = min(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
        tv = [x["angles"]["torso_tilt"] for x in frames]
        swing = max(tv) - min(tv)
        if r["peak_angle"] < lockout:
            f.append(FaultCheckResult("tri_short_lockout", "Extensión incompleta de codo", f"Extensión máxima: {r['peak_angle']:.0f}° (objetivo ≥ 165°).", "Extiende por completo el codo apretando el tríceps al final.", "error", 18, ["antebrazo"]))
        if start_e > stretch_max:
            cue = "Deja bajar el antebrazo detrás de la cabeza para estirar la cabeza larga." if is_overhead else "Sube hasta ~80°–90° sin mover los hombros."
            f.append(FaultCheckResult("tri_short_stretch", "Estiramiento corto", f"Solo flexionaste hasta {start_e:.0f}°.", cue, "warning", 10, ["antebrazo"]))
        if not is_overhead:
            ua_max = max(x["angles"]["upper_arm_tilt"] for x in frames)
            if ua_max > max_ua:
                f.append(FaultCheckResult("tri_elbow_drift", "Hombros/codos se balancean", f"El brazo se movió {ua_max:.0f}° de la vertical.", "Pega los codos a las costillas y mueve solo los antebrazos.", "warning", 14, ["brazo"], {"front_delt": 0.25}))
        if swing > 15:
            f.append(FaultCheckResult("tri_swing", "Impulso con el torso", f"El tronco osciló {swing:.0f}°.", "Activa el abdomen y reduce el peso para aislar el tríceps.", "warning", 12, ["tronco"], {"lower_back": 0.25}))
        return f
    return _fn


def _make_calf_check(min_rom: float = 22, check_knee_straight: bool = True) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        if r["rom_deg"] < min_rom:
            f.append(FaultCheckResult("calf_short_rom", "Recorrido de tobillo corto", f"ROM de tobillo: {r['rom_deg']:.0f}° (objetivo ≥ {min_rom:.0f}°).", "Baja el talón buscando estiramiento y sube hasta puntillas con pausa de 1s.", "error", 20, ["pie", "pantorrilla"]))
        if check_knee_straight:
            min_k = min(x["angles"]["knee"] for x in frames)
            if min_k < 152:
                f.append(FaultCheckResult("calf_knee_bend", "Rodillas flexionadas (rebote)", f"La rodilla bajó a {min_k:.0f}°.", "Mantén las rodillas casi bloqueadas para enfocar el gastrocnemio sin rebotar.", "warning", 12, ["pantorrilla"]))
        if r["eccentric_s"] < 0.8:
            f.append(FaultCheckResult("calf_bounce", "Rebote abajo (excéntrica rápida)", f"Bajada de {r['eccentric_s']}s.", "Haz una pausa de 1s abajo para eliminar el rebote del tendón de Aquiles.", "warning", 10, ["pie"]))
        return f
    return _fn


def _make_dips_check(shallow: float = 102, is_chest: bool = False) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        t_med = float(np.median([x["angles"]["torso_tilt"] for x in frames]))
        end_e = max(frames[0]["angles"]["elbow"], frames[-1]["angles"]["elbow"])
        if r["peak_angle"] > shallow:
            f.append(FaultCheckResult("dips_shallow", "Profundidad insuficiente", f"El codo solo cerró hasta {r['peak_angle']:.0f}° (ideal ~85°–95°).", "Baja controladamente hasta que el hombro alcance la altura del codo.", "error", 20, ["brazo", "antebrazo"]))
        if end_e < 156:
            f.append(FaultCheckResult("dips_no_lockout", "Extensión final corta", f"Codos terminaron en {end_e:.0f}°.", "Completa el empuje arriba deprimiendo los hombros.", "warning", 8, ["brazo"]))
        if is_chest and t_med < 14:
            f.append(FaultCheckResult("dips_too_upright", "Poco inclinado para pecho", f"Tronco casi vertical ({t_med:.0f}°); enfatiza más el tríceps.", "Inclina ligeramente el torso adelante (20°–35°) para cargar el pectoral.", "warning", 8, ["tronco"], {"triceps": 0.25}))
        if not is_chest and t_med > 32:
            f.append(FaultCheckResult("dips_too_leaned", "Muy inclinado para tríceps", f"Inclinación de {t_med:.0f}°.", "Mantén el torso más erguido y codos pegados al cuerpo para aislar tríceps.", "warning", 8, ["tronco"], {"chest": 0.25}))
        return f
    return _fn


def _make_pushup_check(shallow: float = 108, min_plank: float = 156) -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        min_p = min(x["angles"]["plank"] for x in frames)
        if r["peak_angle"] > shallow:
            f.append(FaultCheckResult("pushup_shallow", "Flexión corta", f"El codo solo llegó a {r['peak_angle']:.0f}°.", "Baja el pecho hasta quedar cerca del suelo.", "error", 22, ["brazo", "antebrazo"]))
        if min_p < min_plank:
            f.append(FaultCheckResult("pushup_hip_sag", "Cadera caída o elevada", f"Alineación plancha mínima de {min_p:.0f}°.", "Aprieta abdomen y glúteos para formar una línea recta.", "error", 20, ["tronco"], {"lower_back": 0.35}))
        return f
    return _fn


def _make_core_flex_check(short_peak: float = 110, label: str = "abdomen") -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        if r["peak_angle"] > short_peak:
            f.append(FaultCheckResult("core_short_rom", "Flexión abdominal corta", f"La cadera/tronco solo cerró hasta {r['peak_angle']:.0f}°.", f"Enrolla el {label} acercando costillas hacia pelvis sin tirar con el cuello.", "warning", 14, ["tronco"]))
        if r["concentric_s"] < 0.45:
            f.append(FaultCheckResult("core_momentum", "Demasiada inercia", f"Subida muy rápida ({r['concentric_s']}s).", "Controla la subida y haz una pausa breve arriba exhalando.", "warning", 10, ["tronco"]))
        return f
    return _fn


def _make_simple_rom_check(min_rom: float = 25, max_swing: float = 16, prefix: str = "ex", body_groups: Optional[List[str]] = None, cue_rom: str = "Busca un recorrido completo y controlado con pausa breve en el pico.") -> Callable[[Dict, List[Dict]], List[FaultCheckResult]]:
    bgs = body_groups if body_groups is not None else ["brazo"]

    def _fn(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
        f: List[FaultCheckResult] = []
        tv = [x["angles"]["torso_tilt"] for x in frames]
        swing = max(tv) - min(tv)
        if r["rom_deg"] < min_rom:
            f.append(FaultCheckResult(f"{prefix}_short_rom", "Recorrido incompleto", f"Recorrido medio de {r['rom_deg']:.0f}° (objetivo ≥ {min_rom:.0f}°).", cue_rom, "warning", 16, bgs))
        if max_swing < 90 and swing > max_swing:
            f.append(FaultCheckResult(f"{prefix}_swing", "Balanceo de tronco", f"El torso osciló {swing:.0f}°.", "Estabiliza el abdomen y controla el movimiento sin inercia.", "warning", 14, ["tronco"], {"lower_back": 0.25}))
        return f
    return _fn


def _check_back_extension(r: Dict, frames: List[Dict]) -> List[FaultCheckResult]:
    f: List[FaultCheckResult] = []
    if r["peak_angle"] < 162:
        f.append(FaultCheckResult("be_short_top", "Extensión corta arriba", f"Cadera solo llegó a {r['peak_angle']:.0f}°.", "Sube hasta alinear torso y piernas apretando glúteos.", "warning", 14, ["tronco"]))
    if min(x["angles"]["torso_tilt"] for x in frames) < 25:
        f.append(FaultCheckResult("be_hyperext", "Posible hiperextensión lumbar", "El torso sobrepasó la línea neutra de las piernas.", "Detente al alinear hombros, cadera y tobillos.", "warning", 14, ["tronco"], {"lower_back": 0.4}))
    return f


# ---------------- Biblioteca completa (65 ejercicios estilo VivaGym) ----------------

EXERCISES: Dict[str, ExerciseSpec] = {
    # 1. PECHO (9)
    "bench_press": _spec("bench_press", "Press de banca con barra", "Pecho", "Empuje horizontal / Barra", "lateral o 45°", "elbow", "forearm_tilt", "Ángulo de codo", "Verticalidad de antebrazo", "decreasing", 168, 82, 5, 6, 34, "upper", "wrist_y", "Evalúa recorrido hasta el pecho, verticalidad de antebrazos y extensión final.", [_m("chest", "Pectoral mayor", "primary", 1.0), _m("triceps", "Tríceps", "secondary", 0.76), _m("front_delt", "Deltoides anterior", "secondary", 0.72), _m("core", "Core", "stabilizer", 0.3)], _make_press_check(prefix="bench"), auto_detect=True),
    "db_bench_press": _spec("db_bench_press", "Press plano con mancuernas", "Pecho", "Empuje horizontal / Mancuernas", "lateral o 45°", "elbow", "forearm_tilt", "Ángulo de codo", "Verticalidad de antebrazo", "decreasing", 166, 78, 6, 8, 36, "upper", "wrist_y", "Mayor estiramiento pectoral y simetría bilateral; controla antebrazos y bloqueo.", [_m("chest", "Pectoral mayor", "primary", 1.0), _m("triceps", "Tríceps", "secondary", 0.7), _m("front_delt", "Deltoides anterior", "secondary", 0.72), _m("core", "Core", "stabilizer", 0.35)], _make_press_check(shallow=100, prefix="dbb", cue_low="Baja las mancuernas controladamente por fuera del pecho hasta ~80° de codo.")),
    "incline_bench_press": _spec("incline_bench_press", "Press inclinado con barra", "Pecho", "Empuje inclinado / Barra", "lateral o 45°", "elbow", "torso_tilt", "Ángulo de codo", "Ángulo de respaldo", "decreasing", 168, 82, 48, 48, 34, "upper", "wrist_y", "Enfatiza el haz clavicular (pecho superior); evalúa profundidad, antebrazo e inclinación del banco.", [_m("chest", "Pectoral superior", "primary", 1.0), _m("front_delt", "Deltoides anterior", "secondary", 0.8), _m("triceps", "Tríceps", "secondary", 0.72), _m("core", "Core", "stabilizer", 0.3)], _make_press_check(prefix="incb", min_torso=24, cue_low="Baja la barra hasta la parte alta del pecho con los antebrazos verticales.")),
    "incline_db_press": _spec("incline_db_press", "Press inclinado con mancuernas", "Pecho", "Empuje inclinado / Mancuernas", "lateral o 45°", "elbow", "torso_tilt", "Ángulo de codo", "Ángulo de respaldo", "decreasing", 166, 78, 48, 48, 34, "upper", "wrist_y", "Pectoral superior con mancuernas (banco 30°–45°); controla recorrido completo, antebrazos y simetría.", [_m("chest", "Pectoral superior", "primary", 1.0), _m("front_delt", "Deltoides anterior", "secondary", 0.78), _m("triceps", "Tríceps", "secondary", 0.68), _m("core", "Core", "stabilizer", 0.3)], _make_press_check(shallow=100, prefix="incdb", min_torso=24, cue_low="Baja las mancuernas hasta el nivel clavicular/pecho alto sin abrir en exceso los codos."), auto_detect=True),
    "decline_bench_press": _spec("decline_bench_press", "Press declinado", "Pecho", "Empuje declinado / Barra o máquina", "lateral", "elbow", "forearm_tilt", "Ángulo de codo", "Verticalidad de antebrazo", "decreasing", 168, 84, 6, 8, 34, "upper", "wrist_y", "Enfatiza pectoral inferior; evalúa recorrido completo y control sin rebotar abajo.", [_m("chest", "Pectoral inferior", "primary", 1.0), _m("triceps", "Tríceps", "secondary", 0.78), _m("front_delt", "Deltoides anterior", "secondary", 0.58)], _make_press_check(prefix="decb", cue_low="Desciende hasta la parte baja del pecho y empuja sin perder control escapular.")),
    "chest_press_machine": _spec("chest_press_machine", "Press de pecho en máquina", "Pecho", "Empuje horizontal / Máquina", "lateral o 45°", "elbow", "torso_tilt", "Ángulo de codo", "Estabilidad de espalda", "decreasing", 166, 82, 10, 10, 34, "upper", "wrist_xy", "Trayectoria guiada convergente; vigila estiramiento atrás, bloqueo suave y espalda pegada al respaldo.", [_m("chest", "Pectoral mayor", "primary", 1.0), _m("triceps", "Tríceps", "secondary", 0.74), _m("front_delt", "Deltoides anterior", "secondary", 0.68)], _make_press_check(prefix="cpm", max_forearm=95, max_swing=16, cue_low="Deja retroceder las asas hasta sentir estiramiento sin despegar los hombros del respaldo.")),
    "chest_fly": _spec("chest_fly", "Aperturas / Cruces en polea / Pec deck", "Pecho", "Aislamiento / Pectoral", "frontal o 45°", "shoulder", "elbow", "Abertura de hombro", "Flexión de codo fija", "decreasing", 88, 28, 155, 155, 26, "upper", "wrist_xy", "Evalúa amplitud de aducción horizontal manteniendo codos semiflexionados y torso estable.", [_m("chest", "Pectoral mayor", "primary", 1.0), _m("front_delt", "Deltoides anterior", "secondary", 0.55), _m("biceps", "Bíceps (estabilizador)", "stabilizer", 0.25)], _make_simple_rom_check(min_rom=26, max_swing=14, prefix="fly", body_groups=["brazo"], cue_rom="Abre controladamente hasta la línea del torso y cierra apretando el pecho con codos semiflexionados.")),
    "pushup": _spec("pushup", "Flexiones", "Pecho", "Empuje / Peso corporal", "lateral", "elbow", "plank", "Ángulo de codo", "Alineación plancha", "decreasing", 170, 86, 176, 174, 34, "upper", "wrist_y", "Analiza profundidad del pecho y alineación recta hombro–cadera–tobillo.", [_m("chest", "Pectoral mayor", "primary", 1.0), _m("triceps", "Tríceps", "secondary", 0.8), _m("front_delt", "Deltoides anterior", "secondary", 0.68), _m("core", "Core / Abdomen", "stabilizer", 0.68)], _make_pushup_check(), auto_detect=True),
    "dips_chest": _spec("dips_chest", "Fondos en paralelas (pecho)", "Pecho", "Empuje vertical / Peso corporal", "lateral o 45°", "elbow", "torso_tilt", "Ángulo de codo", "Inclinación de torso", "decreasing", 168, 86, 22, 28, 34, "upper", "hip_y", "Fondos inclinados adelante para énfasis pectoral; controla profundidad y estabilidad escapular.", [_m("chest", "Pectoral inferior", "primary", 1.0), _m("triceps", "Tríceps", "secondary", 0.78), _m("front_delt", "Deltoides anterior", "secondary", 0.72), _m("core", "Core", "stabilizer", 0.35)], _make_dips_check(is_chest=True)),

    # 2. ESPALDA (10)
    "pullup": _spec("pullup", "Dominadas / Jalón al pecho", "Espalda", "Tirón vertical / Espalda", "frontal o posterior", "elbow", "shoulder", "Flexión de codo", "Ángulo de hombro", "decreasing", 168, 60, 165, 58, 40, "upper", "hip_y", "Mide extensión completa abajo y altura del tirón hasta barbilla/clavícula.", [_m("lats", "Dorsal ancho", "primary", 1.0), _m("upper_back", "Espalda media", "secondary", 0.78), _m("biceps", "Bíceps", "secondary", 0.76), _m("forearms", "Antebrazo", "stabilizer", 0.55), _m("core", "Core", "stabilizer", 0.4)], _make_pullup_check(), auto_detect=True),
    "lat_pulldown_close": _spec("lat_pulldown_close", "Jalón agarre estrecho / neutro", "Espalda", "Tirón vertical / Polea", "lateral o 45°", "elbow", "shoulder", "Flexión de codo", "Extensión de hombro", "decreasing", 168, 62, 160, 42, 38, "upper", "wrist_y", "Mayor recorrido de extensión de hombro para el dorsal; evita balancear la espalda atrás.", [_m("lats", "Dorsal ancho", "primary", 1.0), _m("biceps", "Bíceps / Braquial", "secondary", 0.78), _m("upper_back", "Espalda media", "secondary", 0.68), _m("forearms", "Antebrazo", "stabilizer", 0.5)], _make_row_check(short_pull=88, short_stretch=148, max_swing=18, prefix="latc")),
    "row": _spec("row", "Remo inclinado con barra", "Espalda", "Tirón horizontal / Barra", "lateral", "elbow", "torso_tilt", "Ángulo de codo", "Estabilidad de tronco", "decreasing", 168, 74, 50, 48, 35, "upper", "wrist_y", "Evalúa tirón completo, retracción escapular y estabilidad lumbar.", [_m("lats", "Dorsal ancho", "primary", 1.0), _m("upper_back", "Espalda media", "primary", 0.9), _m("rear_delt", "Deltoides posterior", "secondary", 0.68), _m("biceps", "Bíceps", "secondary", 0.62), _m("lower_back", "Erectores espinales", "stabilizer", 0.55)], _make_row_check(min_torso=28, max_swing=16, prefix="row"), auto_detect=True),
    "cable_row": _spec("cable_row", "Remo en polea baja (Gironda)", "Espalda", "Tirón horizontal / Polea", "lateral o 45°", "elbow", "shoulder", "Flexión de codo", "Extensión de hombro", "decreasing", 168, 74, 78, 16, 34, "upper", "wrist_xy", "Evalúa recorrido horizontal del tirón, retracción del codo atrás, extensión frontal y control del balanceo.", [_m("lats", "Dorsal ancho", "primary", 1.0), _m("upper_back", "Romboides / Espalda media", "primary", 0.92), _m("rear_delt", "Deltoides posterior", "secondary", 0.72), _m("biceps", "Bíceps", "secondary", 0.6), _m("forearms", "Antebrazo", "stabilizer", 0.45), _m("core", "Core", "stabilizer", 0.35)], _make_row_check(min_sh_check=46, max_swing=20, prefix="crow"), auto_detect=True),
    "machine_row": _spec("machine_row", "Remo en máquina (pecho apoyado)", "Espalda", "Tirón horizontal / Máquina", "lateral o 45°", "elbow", "shoulder", "Flexión de codo", "Extensión de hombro", "decreasing", 166, 74, 75, 18, 34, "upper", "wrist_xy", "Aísla dorsal y espalda media sin carga lumbar; controla retracción escapular y estiramiento.", [_m("lats", "Dorsal ancho", "primary", 0.96), _m("upper_back", "Romboides / Espalda media", "primary", 1.0), _m("rear_delt", "Deltoides posterior", "secondary", 0.75), _m("biceps", "Bíceps", "secondary", 0.58)], _make_row_check(min_sh_check=48, max_swing=14, prefix="mrow")),
    "tbar_row": _spec("tbar_row", "Remo en punta (T-Bar)", "Espalda", "Tirón horizontal / Barra", "lateral o 45°", "elbow", "torso_tilt", "Ángulo de codo", "Estabilidad de tronco", "decreasing", 166, 72, 46, 44, 34, "upper", "wrist_y", "Gran estímulo de densidad de espalda media y dorsal manteniendo la bisagra estable.", [_m("upper_back", "Espalda media / Romboides", "primary", 1.0), _m("lats", "Dorsal ancho", "primary", 0.92), _m("rear_delt", "Deltoides posterior", "secondary", 0.65), _m("biceps", "Bíceps", "secondary", 0.62), _m("lower_back", "Erectores espinales", "stabilizer", 0.6)], _make_row_check(min_torso=26, max_swing=16, prefix="tbar")),
    "db_row": _spec("db_row", "Remo unilateral con mancuerna", "Espalda", "Tirón horizontal / Mancuerna", "lateral", "elbow", "shoulder", "Flexión de codo", "Extensión de hombro", "decreasing", 168, 74, 70, 20, 34, "upper", "wrist_y", "Trabajo unilateral de dorsal llevando la mancuerna en arco hacia la cadera sin rotar el tronco.", [_m("lats", "Dorsal ancho", "primary", 1.0), _m("upper_back", "Espalda media", "primary", 0.85), _m("rear_delt", "Deltoides posterior", "secondary", 0.62), _m("biceps", "Bíceps", "secondary", 0.58), _m("core", "Core (anti-rotación)", "stabilizer", 0.45)], _make_row_check(max_swing=14, prefix="dbrow")),
    "straight_arm_pulldown": _spec("straight_arm_pulldown", "Pullover en polea alta", "Espalda", "Aislamiento / Dorsal", "lateral", "shoulder", "elbow", "Extensión de hombro", "Estabilidad de codo", "decreasing", 132, 20, 162, 165, 36, "upper", "wrist_y", "Aísla el dorsal con brazos casi rectos llevando la barra o cuerda hacia los muslos.", [_m("lats", "Dorsal ancho", "primary", 1.0), _m("triceps", "Tríceps (cabeza larga)", "secondary", 0.48), _m("core", "Core", "stabilizer", 0.45)], _make_simple_rom_check(min_rom=36, max_swing=16, prefix="sap", body_groups=["brazo"], cue_rom="Extiende el hombro llevando la cuerda hasta los muslos con codos fijos.")),
    "face_pull": _spec("face_pull", "Face pull en polea", "Espalda", "Salud de hombro / Polea", "lateral o 45°", "elbow", "shoulder", "Flexión de codo", "Altura de hombro", "decreasing", 166, 68, 88, 86, 32, "upper", "wrist_xy", "Fortalece deltoides posterior, trapecio medio y manguito rotador tirando hacia la frente.", [_m("rear_delt", "Deltoides posterior", "primary", 1.0), _m("upper_back", "Espalda media / Romboides", "primary", 0.9), _m("traps", "Trapecio", "secondary", 0.65), _m("core", "Core", "stabilizer", 0.35)], _make_row_check(short_pull=92, max_swing=15, prefix="fp")),
    "back_extension": _spec("back_extension", "Hiperextensiones lumbares (45°)", "Espalda", "Cadena posterior / Banco", "lateral", "hip", "torso_tilt", "Extensión de cadera", "Inclinación de tronco", "increasing", 105, 178, 118, 46, 30, "lower", "sh_y", "Fortalece erectores, glúteo e isquios; evita hiperextender la columna arriba.", [_m("lower_back", "Erectores espinales", "primary", 1.0), _m("glutes", "Glúteo mayor", "primary", 0.88), _m("hamstrings", "Isquiotibiales", "secondary", 0.72)], _check_back_extension),

    # 3. PIERNA · CUÁDRICEPS (10)
    "squat": _spec("squat", "Sentadilla libre con barra", "Pierna · Cuádriceps", "Pierna / Compuesto", "lateral o 45°", "knee", "torso_tilt", "Ángulo de rodilla", "Inclinación de tronco", "decreasing", 172, 86, 8, 32, 32, "lower", "hip_y", "Evalúa profundidad (paralela), alineación de rodillas, inclinación del tronco y ritmo.", [_m("quads", "Cuádriceps", "primary", 1.0), _m("glutes", "Glúteo mayor", "primary", 0.9), _m("hamstrings", "Isquiotibiales", "secondary", 0.55), _m("core", "Core / Abdomen", "stabilizer", 0.5), _m("lower_back", "Erectores espinales", "stabilizer", 0.45), _m("calves", "Gemelos", "secondary", 0.35)], _make_squat_check(), auto_detect=True),
    "front_squat": _spec("front_squat", "Sentadilla frontal", "Pierna · Cuádriceps", "Pierna / Barra frontal", "lateral o 45°", "knee", "torso_tilt", "Ángulo de rodilla", "Verticalidad de tronco", "decreasing", 172, 82, 6, 20, 32, "lower", "hip_y", "Mayor demanda de cuádriceps y torso vertical; controla que los codos no caigan.", [_m("quads", "Cuádriceps", "primary", 1.0), _m("glutes", "Glúteo mayor", "secondary", 0.78), _m("core", "Core / Abdomen", "stabilizer", 0.72), _m("upper_back", "Espalda alta", "stabilizer", 0.58)], _make_squat_check(max_torso_err=34, max_torso_warn=26, hips_rise_thr=8.5)),
    "goblet_squat": _spec("goblet_squat", "Sentadilla goblet", "Pierna · Cuádriceps", "Pierna / Mancuerna o pesa rusa", "lateral o 45°", "knee", "torso_tilt", "Ángulo de rodilla", "Verticalidad de tronco", "decreasing", 172, 82, 6, 22, 32, "lower", "hip_y", "Ideal para profundidad limpia manteniendo el pecho alto y la carga pegada al esternón.", [_m("quads", "Cuádriceps", "primary", 0.96), _m("glutes", "Glúteo mayor", "primary", 0.86), _m("core", "Core", "stabilizer", 0.58), _m("upper_back", "Espalda alta", "stabilizer", 0.35)], _make_squat_check(max_torso_err=38, max_torso_warn=30, bar_drift=False)),
    "smith_squat": _spec("smith_squat", "Sentadilla en multipower (Smith)", "Pierna · Cuádriceps", "Pierna / Guiada", "lateral", "knee", "torso_tilt", "Ángulo de rodilla", "Inclinación de tronco", "decreasing", 172, 84, 6, 24, 32, "lower", "hip_y", "Barra guiada para maximizar estímulo en cuádriceps con estabilidad extra.", [_m("quads", "Cuádriceps", "primary", 1.0), _m("glutes", "Glúteo mayor", "primary", 0.84), _m("hamstrings", "Isquiotibiales", "secondary", 0.45), _m("core", "Core", "stabilizer", 0.35)], _make_squat_check(max_torso_err=42, max_torso_warn=34, bar_drift=False)),
    "hack_squat": _spec("hack_squat", "Sentadilla Hack (Jaca)", "Pierna · Cuádriceps", "Pierna / Máquina", "lateral", "knee", "torso_tilt", "Ángulo de rodilla", "Ángulo de espalda", "decreasing", 170, 80, 28, 28, 32, "lower", "hip_y", "Aislamiento potente de cuádriceps en máquina; vigila profundidad y espalda apoyada.", [_m("quads", "Cuádriceps", "primary", 1.0), _m("glutes", "Glúteo mayor", "secondary", 0.72), _m("calves", "Gemelos", "stabilizer", 0.3)], _make_squat_check(shallow=104, borderline=92, max_torso_err=60, max_torso_warn=52, allow_valgus=False, bar_drift=False)),
    "leg_press": _spec("leg_press", "Prensa de piernas (45° / horizontal)", "Pierna · Cuádriceps", "Pierna / Máquina", "lateral", "knee", "hip", "Ángulo de rodilla", "Ángulo de cadera", "decreasing", 168, 84, 112, 58, 34, "lower", "knee_y", "Evalúa profundidad de rodilla, bloqueo seguro (sin hiperextender) y que el glúteo no se despegue del respaldo.", [_m("quads", "Cuádriceps", "primary", 1.0), _m("glutes", "Glúteo mayor", "primary", 0.85), _m("hamstrings", "Isquiotibiales", "secondary", 0.5), _m("calves", "Gemelos", "stabilizer", 0.3)], _make_leg_press_check(), auto_detect=True),
    "leg_extension": _spec("leg_extension", "Extensión de cuádriceps en máquina", "Pierna · Cuádriceps", "Aislamiento / Máquina", "lateral", "knee", "hip", "Extensión de rodilla", "Estabilidad de cadera", "increasing", 92, 174, 96, 96, 32, "lower", "ankle_y", "Aísla los cuatro vientres del cuádriceps; evalúa extensión completa arriba y cadera fija.", [_m("quads", "Cuádriceps", "primary", 1.0)], _make_leg_ext_check(), auto_detect=True),
    "lunge": _spec("lunge", "Zancadas / Estocadas", "Pierna · Cuádriceps", "Pierna / Unilateral", "lateral", "knee", "torso_tilt", "Ángulo rodilla delantera", "Verticalidad de tronco", "decreasing", 172, 90, 6, 14, 32, "lower", "hip_y", "Mide profundidad de la rodilla delantera y estabilidad del tronco.", [_m("quads", "Cuádriceps", "primary", 0.96), _m("glutes", "Glúteo mayor", "primary", 0.94), _m("hamstrings", "Isquiotibiales", "secondary", 0.58), _m("core", "Core", "stabilizer", 0.45)], _make_lunge_check(), auto_detect=True),
    "bulgarian_split_squat": _spec("bulgarian_split_squat", "Sentadilla búlgara", "Pierna · Cuádriceps", "Pierna / Unilateral", "lateral", "knee", "torso_tilt", "Rodilla delantera", "Inclinación de tronco", "decreasing", 170, 88, 10, 22, 32, "lower", "hip_y", "Gran estímulo unilateral para glúteo y cuádriceps; vigila profundidad y estabilidad de cadera.", [_m("glutes", "Glúteo mayor", "primary", 0.98), _m("quads", "Cuádriceps", "primary", 0.95), _m("hamstrings", "Isquiotibiales", "secondary", 0.58), _m("core", "Core", "stabilizer", 0.52)], _make_lunge_check(max_torso=34)),
    "step_up": _spec("step_up", "Subida al cajón (Step-up)", "Pierna · Cuádriceps", "Pierna / Unilateral", "lateral", "knee", "torso_tilt", "Ángulo de rodilla", "Inclinación de tronco", "increasing", 92, 172, 22, 8, 30, "lower", "hip_y", "Controla la subida desde la pierna de arriba evitando impulsarte con la de abajo.", [_m("quads", "Cuádriceps", "primary", 0.92), _m("glutes", "Glúteo mayor", "primary", 0.96), _m("hamstrings", "Isquiotibiales", "secondary", 0.5), _m("core", "Core", "stabilizer", 0.45)], _make_simple_rom_check(min_rom=36, max_swing=26, prefix="step", body_groups=["muslo", "pantorrilla"], cue_rom="Extiende por completo cadera y rodilla arriba bajando con control.")),

    # 4. PIERNA · FEMORAL Y GLÚTEO (9)
    "deadlift": _spec("deadlift", "Peso muerto convencional / sumo", "Pierna · Femoral y Glúteo", "Cadena posterior / Barra", "lateral", "hip", "torso_tilt", "Ángulo de cadera", "Inclinación de espalda", "decreasing", 174, 74, 6, 58, 34, "lower", "hip_y", "Evalúa bisagra de cadera, ángulo del tronco y bloqueo completo.", [_m("glutes", "Glúteo mayor", "primary", 1.0), _m("hamstrings", "Isquiotibiales", "primary", 0.95), _m("lower_back", "Erectores espinales", "primary", 0.85), _m("lats", "Dorsal ancho", "stabilizer", 0.55), _m("traps", "Trapecio", "secondary", 0.5), _m("forearms", "Antebrazo", "stabilizer", 0.45)], _make_hinge_check(prefix="dl"), auto_detect=True),
    "rdl": _spec("rdl", "Peso muerto rumano (RDL)", "Pierna · Femoral y Glúteo", "Cadena posterior / Barra o mancuernas", "lateral", "hip", "torso_tilt", "Bisagra de cadera", "Inclinación de espalda", "decreasing", 174, 78, 6, 68, 34, "lower", "hip_y", "Enfatiza estiramiento de isquios y glúteo manteniendo rodillas semirrígidas y espalda neutra.", [_m("hamstrings", "Isquiotibiales", "primary", 1.0), _m("glutes", "Glúteo mayor", "primary", 0.96), _m("lower_back", "Erectores espinales", "secondary", 0.72), _m("forearms", "Antebrazo", "stabilizer", 0.48), _m("lats", "Dorsal ancho", "stabilizer", 0.45)], _make_hinge_check(max_torso=84, max_knee_bend=132, prefix="rdl")),
    "hip_thrust": _spec("hip_thrust", "Hip thrust (barra / máquina)", "Pierna · Femoral y Glúteo", "Glúteo / Empuje de cadera", "lateral", "hip", "torso_tilt", "Extensión de cadera", "Inclinación de tronco", "increasing", 94, 178, 46, 90, 26, "lower", "hip_y", "Evalúa extensión/bloqueo de cadera arriba, descenso controlado, verticalidad de espinillas y control lumbar.", [_m("glutes", "Glúteo mayor", "primary", 1.0), _m("hamstrings", "Isquiotibiales", "secondary", 0.68), _m("quads", "Cuádriceps", "secondary", 0.42), _m("core", "Core / Abdomen", "stabilizer", 0.5), _m("lower_back", "Erectores espinales", "stabilizer", 0.4)], _make_hip_thrust_check(), auto_detect=True),
    "glute_bridge": _spec("glute_bridge", "Puente de glúteo", "Pierna · Femoral y Glúteo", "Glúteo / Suelo o banco", "lateral", "hip", "torso_tilt", "Extensión de cadera", "Inclinación de tronco", "increasing", 112, 178, 68, 86, 24, "lower", "hip_y", "Versión en suelo con menor recorrido que el hip thrust; busca retroversión pélvica arriba.", [_m("glutes", "Glúteo mayor", "primary", 1.0), _m("hamstrings", "Isquiotibiales", "secondary", 0.62), _m("core", "Core", "stabilizer", 0.48)], _make_hip_thrust_check(bot_max=138)),
    "leg_curl_seated": _spec("leg_curl_seated", "Curl femoral sentado", "Pierna · Femoral y Glúteo", "Aislamiento / Máquina", "lateral", "knee", "hip", "Flexión de rodilla", "Estabilidad de cadera", "decreasing", 172, 62, 88, 88, 34, "lower", "ankle_y", "Trabaja isquiotibiales en posición elongada; controla flexión completa y pelvis fija.", [_m("hamstrings", "Isquiotibiales", "primary", 1.0), _m("calves", "Gemelos", "secondary", 0.32)], _make_leg_curl_check()),
    "leg_curl_lying": _spec("leg_curl_lying", "Curl femoral tumbado", "Pierna · Femoral y Glúteo", "Aislamiento / Máquina", "lateral", "knee", "hip", "Flexión de rodilla", "Estabilidad pélvica", "decreasing", 174, 58, 172, 172, 34, "lower", "ankle_y", "Evita arquear la lumbar o despegar la cadera del banco al flexionar los talones.", [_m("hamstrings", "Isquiotibiales", "primary", 1.0), _m("calves", "Gemelos", "secondary", 0.35), _m("glutes", "Glúteo (estabilizador)", "stabilizer", 0.25)], _make_leg_curl_check()),
    "cable_kickback": _spec("cable_kickback", "Patada de glúteo en polea", "Pierna · Femoral y Glúteo", "Glúteo / Polea", "lateral", "hip", "torso_tilt", "Extensión de cadera", "Estabilidad lumbar", "increasing", 145, 180, 28, 28, 18, "lower", "ankle_y", "Aísla el glúteo mayor extendiendo la pierna atrás sin arquear la espalda baja.", [_m("glutes", "Glúteo mayor", "primary", 1.0), _m("hamstrings", "Isquiotibiales", "secondary", 0.55), _m("core", "Core", "stabilizer", 0.4)], _make_simple_rom_check(min_rom=20, max_swing=14, prefix="kick", body_groups=["muslo"], cue_rom="Extiende la pierna atrás contrayendo el glúteo sin balancear la zona lumbar.")),
    "hip_abduction": _spec("hip_abduction", "Abductores en máquina (glúteo medio)", "Pierna · Femoral y Glúteo", "Glúteo / Máquina", "frontal", "knee_to_ankle_ratio", "torso_tilt", "Apertura de piernas", "Estabilidad de tronco", "increasing", 0.75, 1.55, 10, 15, 0.22, "lower", "hip_y", "Vista frontal recomendada: evalúa apertura controlada y estabilidad del torso.", [_m("glutes", "Glúteo medio / menor", "primary", 1.0), _m("core", "Core", "stabilizer", 0.28)], _make_simple_rom_check(min_rom=0.22, max_swing=16, prefix="abd", body_groups=["muslo"], cue_rom="Abre controladamente hasta el máximo cómodo y sostén 1s.")),
    "hip_adduction": _spec("hip_adduction", "Aductores en máquina", "Pierna · Femoral y Glúteo", "Pierna / Máquina", "frontal", "knee_to_ankle_ratio", "torso_tilt", "Cierre de piernas", "Estabilidad de tronco", "decreasing", 1.55, 0.78, 8, 8, 0.22, "lower", "hip_y", "Vista frontal recomendada: evalúa recorrido completo y control en la apertura excéntrica.", [_m("quads", "Aductores / Muslo interno", "primary", 0.92), _m("glutes", "Glúteo (estabilizador)", "stabilizer", 0.25)], _make_simple_rom_check(min_rom=0.22, max_swing=14, prefix="add", body_groups=["muslo"], cue_rom="Controla la apertura excéntrica y cierra sin golpear las placas.")),

    # 5. GEMELOS (2)
    "calf_raise_standing": _spec("calf_raise_standing", "Elevación de gemelos de pie", "Gemelos", "Pierna / Máquina o multipower", "lateral", "ankle", "knee", "Flexión de tobillo", "Extensión de rodilla", "increasing", 82, 126, 174, 174, 18, "ankle", "hip_y", "Trabaja gastrocnemio con rodillas extendidas; prioriza pausa abajo y recorrido completo.", [_m("calves", "Gastrocnemio / Gemelos", "primary", 1.0)], _make_calf_check(min_rom=20, check_knee_straight=True)),
    "calf_raise_seated": _spec("calf_raise_seated", "Elevación de gemelos sentado", "Gemelos", "Pierna / Máquina", "lateral", "ankle", "knee", "Flexión de tobillo", "Ángulo de rodilla", "increasing", 82, 124, 92, 92, 18, "ankle", "knee_y", "Enfatiza el sóleo con rodillas a 90°; evita rebotes abajo y controla el descenso.", [_m("calves", "Sóleo / Gemelos", "primary", 1.0)], _make_calf_check(min_rom=20, check_knee_straight=False)),

    # 6. HOMBRO Y TRAPECIO (8)
    "overhead_press": _spec("overhead_press", "Press militar con barra", "Hombro y Trapecio", "Empuje vertical / Barra", "lateral o 45°", "elbow", "torso_tilt", "Extensión de codo", "Control lumbar", "increasing", 78, 172, 6, 7, 36, "upper", "wrist_y", "Vigila el bloqueo sobre la cabeza y el control de arqueo lumbar.", [_m("front_delt", "Deltoides anterior", "primary", 1.0), _m("triceps", "Tríceps", "primary", 0.85), _m("side_delt", "Deltoides lateral", "secondary", 0.72), _m("traps", "Trapecio", "secondary", 0.55), _m("core", "Core", "stabilizer", 0.5)], _make_ohp_check(), auto_detect=True),
    "db_shoulder_press": _spec("db_shoulder_press", "Press de hombro con mancuernas", "Hombro y Trapecio", "Empuje vertical / Mancuernas", "frontal o 45°", "elbow", "torso_tilt", "Extensión de codo", "Estabilidad de tronco", "increasing", 78, 170, 8, 8, 36, "upper", "wrist_y", "Evalúa bajada hasta orejas/hombros, extensión vertical y simetría entre brazos.", [_m("front_delt", "Deltoides anterior", "primary", 1.0), _m("side_delt", "Deltoides lateral", "secondary", 0.78), _m("triceps", "Tríceps", "secondary", 0.8), _m("traps", "Trapecio", "secondary", 0.48), _m("core", "Core", "stabilizer", 0.4)], _make_ohp_check(max_torso=20)),
    "arnold_press": _spec("arnold_press", "Press Arnold", "Hombro y Trapecio", "Empuje vertical / Mancuernas", "frontal o 45°", "elbow", "torso_tilt", "Extensión de codo", "Estabilidad lumbar", "increasing", 72, 170, 8, 8, 36, "upper", "wrist_y", "Combina rotación externa con empuje vertical; vigila control y bloqueo completo.", [_m("front_delt", "Deltoides anterior", "primary", 1.0), _m("side_delt", "Deltoides lateral", "primary", 0.85), _m("triceps", "Tríceps", "secondary", 0.72), _m("core", "Core", "stabilizer", 0.35)], _make_ohp_check(bottom_max=92, max_torso=20)),
    "machine_shoulder_press": _spec("machine_shoulder_press", "Press de hombro en máquina", "Hombro y Trapecio", "Empuje vertical / Máquina", "lateral o 45°", "elbow", "torso_tilt", "Extensión de codo", "Apoyo de espalda", "increasing", 78, 168, 10, 10, 34, "upper", "wrist_y", "Trayectoria guiada estable para llevar el deltoides cerca del fallo con seguridad.", [_m("front_delt", "Deltoides anterior", "primary", 1.0), _m("side_delt", "Deltoides lateral", "secondary", 0.75), _m("triceps", "Tríceps", "secondary", 0.78)], _make_ohp_check(lockout=158, max_torso=22)),
    "lateral_raise": _spec("lateral_raise", "Elevaciones laterales (mancuerna / polea)", "Hombro y Trapecio", "Hombro / Aislamiento", "frontal", "shoulder", "torso_tilt", "Abducción de hombro", "Balanceo de tronco", "increasing", 14, 90, 5, 6, 32, "upper", "wrist_y", "Comprueba altura (90°), control excéntrico y ausencia de balanceo.", [_m("side_delt", "Deltoides lateral", "primary", 1.0), _m("traps", "Trapecio superior", "secondary", 0.45), _m("front_delt", "Deltoides anterior", "stabilizer", 0.3)], _make_raise_check(check_elbow_bend=True), auto_detect=True),
    "front_raise": _spec("front_raise", "Elevaciones frontales", "Hombro y Trapecio", "Hombro / Aislamiento", "lateral", "shoulder", "torso_tilt", "Flexión de hombro", "Balanceo de tronco", "increasing", 14, 92, 5, 6, 32, "upper", "wrist_y", "Enfatiza deltoides anterior elevando los brazos hasta la horizontal sin balanceo.", [_m("front_delt", "Deltoides anterior", "primary", 1.0), _m("side_delt", "Deltoides lateral", "secondary", 0.48), _m("upper_back", "Estabilización escapular", "stabilizer", 0.3)], _make_raise_check(check_elbow_bend=True)),
    "rear_delt_fly": _spec("rear_delt_fly", "Pájaros / Deltoides posterior", "Hombro y Trapecio", "Hombro / Mancuerna o Pec deck inverso", "frontal o posterior", "shoulder", "elbow", "Apertura posterior", "Estabilidad de codo", "increasing", 20, 86, 155, 155, 26, "upper", "wrist_xy", "Aísla deltoides posterior y espalda alta manteniendo los codos casi extendidos.", [_m("rear_delt", "Deltoides posterior", "primary", 1.0), _m("upper_back", "Romboides / Espalda media", "secondary", 0.78), _m("traps", "Trapecio medio", "secondary", 0.55)], _make_raise_check(short_peak=64, too_high=120, max_swing=14)),
    "shrug": _spec("shrug", "Encogimientos de trapecio", "Hombro y Trapecio", "Trapecio / Barra o mancuernas", "frontal", "shoulder", "torso_tilt", "Elevación de hombro", "Verticalidad de tronco", "increasing", 12, 28, 4, 4, 8, "upper", "sh_y", "Eleva los hombros en vertical hacia las orejas haciendo una pausa arriba sin rodar.", [_m("traps", "Trapecio superior", "primary", 1.0), _m("forearms", "Antebrazo / Agarre", "stabilizer", 0.45)], _make_simple_rom_check(min_rom=8, max_swing=10, prefix="shrug", body_groups=["tronco"], cue_rom="Eleva los hombros en vertical con pausa de 1s arriba y descenso lento.")),

    # 7. BRAZOS · BÍCEPS Y TRÍCEPS (11)
    "bicep_curl": _spec("bicep_curl", "Curl de bíceps (barra / mancuernas)", "Brazos · Bíceps y Tríceps", "Brazo / Aislamiento", "lateral", "elbow", "upper_arm_tilt", "Flexión de codo", "Estabilidad del brazo", "decreasing", 166, 42, 6, 10, 45, "upper", "wrist_y", "Controla recorrido completo, codos fijos y ausencia de balanceo lumbar.", [_m("biceps", "Bíceps braquial", "primary", 1.0), _m("forearms", "Antebrazo", "secondary", 0.65), _m("front_delt", "Deltoides anterior", "stabilizer", 0.28), _m("core", "Core", "stabilizer", 0.25)], _make_curl_check(), auto_detect=True),
    "hammer_curl": _spec("hammer_curl", "Curl martillo", "Brazos · Bíceps y Tríceps", "Brazo / Mancuernas", "lateral", "elbow", "upper_arm_tilt", "Flexión de codo", "Estabilidad del brazo", "decreasing", 168, 46, 6, 10, 42, "upper", "wrist_y", "Agarre neutro que enfatiza braquial y braquiorradial; evita balanceo y codo adelantado.", [_m("biceps", "Bíceps / Braquial", "primary", 0.96), _m("forearms", "Antebrazo / Braquiorradial", "primary", 0.88), _m("core", "Core", "stabilizer", 0.22)], _make_curl_check(short_top=64)),
    "preacher_curl": _spec("preacher_curl", "Curl en banco Scott (predicador)", "Brazos · Bíceps y Tríceps", "Brazo / Banco o máquina", "lateral", "elbow", "upper_arm_tilt", "Flexión de codo", "Apoyo del húmero", "decreasing", 162, 44, 42, 42, 40, "upper", "wrist_y", "Elimina la inercia del tronco; controla la extensión abajo sin golpear el codo.", [_m("biceps", "Bíceps braquial", "primary", 1.0), _m("forearms", "Antebrazo", "secondary", 0.58)], _make_curl_check(short_bot=140, max_ua=60, max_swing=12)),
    "incline_bicep_curl": _spec("incline_bicep_curl", "Curl inclinado con mancuernas", "Brazos · Bíceps y Tríceps", "Brazo / Banco inclinado", "lateral", "elbow", "torso_tilt", "Flexión de codo", "Inclinación de espalda", "decreasing", 168, 48, 42, 42, 42, "upper", "wrist_y", "Trabaja la cabeza larga del bíceps en máximo estiramiento; mantén hombros atrás.", [_m("biceps", "Bíceps (cabeza larga)", "primary", 1.0), _m("forearms", "Antebrazo", "secondary", 0.55), _m("front_delt", "Deltoides anterior", "stabilizer", 0.25)], _make_curl_check(short_top=68, max_ua=34, max_swing=12)),
    "cable_bicep_curl": _spec("cable_bicep_curl", "Curl de bíceps en polea baja", "Brazos · Bíceps y Tríceps", "Brazo / Polea", "lateral", "elbow", "upper_arm_tilt", "Flexión de codo", "Estabilidad del brazo", "decreasing", 166, 42, 8, 12, 42, "upper", "wrist_y", "Tensión constante en todo el arco del curl; fija codos y torso.", [_m("biceps", "Bíceps braquial", "primary", 1.0), _m("forearms", "Antebrazo", "secondary", 0.62), _m("core", "Core", "stabilizer", 0.28)], _make_curl_check(max_ua=30)),
    "tricep_pushdown": _spec("tricep_pushdown", "Extensión de tríceps en polea", "Brazos · Bíceps y Tríceps", "Tríceps / Polea", "lateral", "elbow", "upper_arm_tilt", "Extensión de codo", "Estabilidad del brazo", "increasing", 76, 170, 8, 8, 36, "upper", "wrist_y", "Aísla tríceps pegando los codos al costado; busca bloqueo limpio abajo.", [_m("triceps", "Tríceps", "primary", 1.0), _m("forearms", "Antebrazo", "stabilizer", 0.35), _m("core", "Core", "stabilizer", 0.25)], _make_tricep_ext_check(is_overhead=False), auto_detect=True),
    "tricep_overhead": _spec("tricep_overhead", "Extensión de tríceps sobre cabeza", "Brazos · Bíceps y Tríceps", "Tríceps / Polea o mancuerna", "lateral", "elbow", "torso_tilt", "Extensión de codo", "Control lumbar", "increasing", 66, 168, 10, 10, 38, "upper", "wrist_y", "Enfatiza la cabeza larga del tríceps en estiramiento; evita arquear la lumbar.", [_m("triceps", "Tríceps (cabeza larga)", "primary", 1.0), _m("core", "Core", "stabilizer", 0.38)], _make_tricep_ext_check(is_overhead=True, stretch_max=90)),
    "skull_crusher": _spec("skull_crusher", "Press francés (Rompecráneos)", "Brazos · Bíceps y Tríceps", "Tríceps / Barra Z o mancuernas", "lateral", "elbow", "upper_arm_tilt", "Extensión de codo", "Estabilidad del húmero", "increasing", 68, 168, 15, 15, 38, "upper", "wrist_y", "Tumbado en banco; mantén el húmero fijo y controla la bajada hacia la frente/coronilla.", [_m("triceps", "Tríceps", "primary", 1.0), _m("forearms", "Antebrazo", "stabilizer", 0.35)], _make_tricep_ext_check(is_overhead=True, stretch_max=92)),
    "tricep_kickback": _spec("tricep_kickback", "Patada de tríceps", "Brazos · Bíceps y Tríceps", "Tríceps / Mancuerna o polea", "lateral", "elbow", "torso_tilt", "Extensión de codo", "Estabilidad de tronco", "increasing", 84, 170, 56, 56, 34, "upper", "wrist_xy", "Mantén el codo alto pegado al costado y extiende atrás con pausa breve.", [_m("triceps", "Tríceps", "primary", 1.0), _m("rear_delt", "Deltoides posterior (estabil.)", "stabilizer", 0.25)], _make_tricep_ext_check(is_overhead=True, stretch_max=100)),
    "close_grip_bench": _spec("close_grip_bench", "Press banca agarre estrecho", "Brazos · Bíceps y Tríceps", "Tríceps / Barra", "lateral", "elbow", "forearm_tilt", "Ángulo de codo", "Verticalidad de antebrazo", "decreasing", 170, 80, 5, 8, 36, "upper", "wrist_y", "Compuesto pesado para tríceps manteniendo los codos cerca del torso.", [_m("triceps", "Tríceps", "primary", 1.0), _m("chest", "Pectoral mayor", "secondary", 0.72), _m("front_delt", "Deltoides anterior", "secondary", 0.62)], _make_press_check(prefix="cgb", cue_low="Baja la barra controladamente hacia el pecho bajo con codos cerca del cuerpo.")),
    "dips_triceps": _spec("dips_triceps", "Fondos para tríceps (paralelas / banco)", "Brazos · Bíceps y Tríceps", "Tríceps / Peso corporal", "lateral", "elbow", "torso_tilt", "Ángulo de codo", "Verticalidad de tronco", "decreasing", 170, 88, 8, 10, 34, "upper", "hip_y", "Fondos erguidos para maximizar extensión de codo y trabajo del tríceps.", [_m("triceps", "Tríceps", "primary", 1.0), _m("front_delt", "Deltoides anterior", "secondary", 0.62), _m("chest", "Pectoral", "secondary", 0.58)], _make_dips_check(is_chest=False)),

    # 8. CORE / ABDOMEN (6)
    "crunch": _spec("crunch", "Crunch abdominal (suelo)", "Core / Abdomen", "Core / Flexión de tronco", "lateral", "hip", "torso_tilt", "Flexión abdominal", "Elevación de tronco", "decreasing", 132, 92, 82, 52, 18, "lower", "sh_y", "Eleva las escápulas enrollando el abdomen sin tirar del cuello.", [_m("core", "Recto abdominal", "primary", 1.0)], _make_core_flex_check(short_peak=112, label="abdomen")),
    "cable_crunch": _spec("cable_crunch", "Crunch en polea alta", "Core / Abdomen", "Core / Polea", "lateral", "hip", "torso_tilt", "Flexión abdominal", "Inclinación de tronco", "decreasing", 108, 62, 18, 68, 22, "lower", "sh_y", "De rodillas, flexiona la columna acercando costillas hacia pelvis con cadera fija.", [_m("core", "Recto abdominal", "primary", 1.0)], _make_core_flex_check(short_peak=85, label="abdomen")),
    "hanging_leg_raise": _spec("hanging_leg_raise", "Elevación de piernas colgado", "Core / Abdomen", "Core / Barra o silla romana", "lateral", "hip", "knee", "Flexión de cadera", "Estabilidad de rodilla", "decreasing", 174, 76, 170, 155, 36, "lower", "knee_y", "Enfatiza abdomen inferior y flexores; controla el balanceo al bajar las piernas.", [_m("core", "Abdomen inferior / Core", "primary", 1.0), _m("forearms", "Antebrazo / Agarre", "stabilizer", 0.45)], _make_core_flex_check(short_peak=102, label="pelvis hacia el pecho")),
    "russian_twist": _spec("russian_twist", "Giros rusos", "Core / Abdomen", "Core / Rotación", "frontal o 45°", "shoulder", "torso_tilt", "Rotación de brazos/hombros", "Inclinación de tronco", "increasing", 28, 62, 38, 38, 18, "upper", "wrist_xy", "Trabaja oblicuos rotando la caja torácica con la espalda recta y pies firmes o elevados.", [_m("core", "Oblicuos / Core", "primary", 1.0)], _make_simple_rom_check(min_rom=18, max_swing=99, prefix="rt", body_groups=["tronco"], cue_rom="Rota el tronco completo (no solo los brazos) manteniendo control.")),
    "plank": _spec("plank", "Plancha abdominal (isométrica)", "Core / Abdomen", "Core / Isométrico", "lateral", "plank", "torso_tilt", "Alineación plancha", "Inclinación horizontal", "decreasing", 178, 176, 84, 84, 0, "lower", "hip_y", "Evalúa la alineación recta hombro–cadera–tobillo mantenida durante el tiempo del vídeo.", [_m("core", "Core / Transverso", "primary", 1.0), _m("front_delt", "Deltoides anterior", "stabilizer", 0.42), _m("glutes", "Glúteo (retroversión)", "stabilizer", 0.42)], lambda r, frames: [], isometric=True),
    "woodchopper": _spec("woodchopper", "Leñador en polea (Woodchopper)", "Core / Abdomen", "Core / Rotación diagonal", "frontal o 45°", "shoulder", "torso_tilt", "Recorrido diagonal", "Estabilidad de tronco", "increasing", 28, 112, 10, 12, 30, "upper", "wrist_xy", "Potencia y control rotacional para oblicuos manteniendo caderas estables.", [_m("core", "Oblicuos / Core", "primary", 1.0), _m("side_delt", "Deltoides", "secondary", 0.42)], _make_simple_rom_check(min_rom=30, max_swing=26, prefix="wc", body_groups=["tronco"], cue_rom="Gira desde el tronco y la cadera manteniendo brazos extendidos con control.")),
}


# ---------------- Clasificador biomecánico probabilístico (16 prototipos distintos) ----------------

def _smooth_vec(vals: List[float], win: int = 5) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 3:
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


_EXERCISE_PROTOTYPES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "cable_row": {
        "torso_med": (12.0, 16.0, 1.2), "knee_r": (8.0, 16.0, 1.4), "elbow_r": (84.0, 28.0, 1.5), "sh_r": (56.0, 22.0, 1.9),
        "ua_max": (74.0, 24.0, 1.8), "ua_med": (46.0, 20.0, 1.3), "fa_med": (72.0, 22.0, 1.1),
        "el_to_wr_ratio": (0.68, 0.22, 2.3), "corr_elbow_sh": (0.85, 0.30, 2.7),
        "wr_above_sh_max": (0.04, 0.36, 1.9), "wr_rel_sh_y_r": (0.24, 0.24, 1.3),
        "wr_hv_ratio": (2.20, 1.05, 1.8), "hip_y_norm_r": (0.05, 0.14, 0.9), "knee_med": (118.0, 46.0, 0.5),
    },
    "row": {
        "torso_med": (52.0, 15.0, 2.6), "knee_r": (10.0, 16.0, 1.4), "elbow_r": (82.0, 28.0, 1.5), "sh_r": (48.0, 22.0, 1.5),
        "el_to_wr_ratio": (0.62, 0.24, 1.6), "corr_elbow_sh": (0.78, 0.38, 1.7),
        "hip_y_norm_r": (0.06, 0.15, 1.1), "sh_y_norm_r": (0.08, 0.16, 1.3), "wr_above_sh_max": (-0.28, 0.45, 1.3),
    },
    "bicep_curl": {
        "torso_med": (8.0, 15.0, 1.4), "knee_r": (6.0, 14.0, 1.3), "elbow_r": (108.0, 28.0, 1.8), "sh_r": (13.0, 13.0, 2.0),
        "ua_max": (18.0, 16.0, 1.9), "ua_med": (10.0, 12.0, 1.7), "el_to_wr_ratio": (0.18, 0.16, 2.4),
        "corr_elbow_sh": (-0.45, 0.45, 2.6), "wr_above_sh_max": (0.12, 0.34, 1.6),
        "wr_rel_sh_y_r": (1.12, 0.32, 1.7), "wr_hv_ratio": (0.48, 0.38, 1.8), "wr_above_hip_min": (-0.28, 0.26, 1.4),
    },
    "tricep_pushdown": {
        "torso_med": (14.0, 16.0, 1.3), "knee_r": (6.0, 14.0, 1.3), "elbow_r": (86.0, 26.0, 2.0), "sh_r": (12.0, 12.0, 2.1),
        "ua_max": (18.0, 14.0, 1.8), "ua_med": (10.0, 10.0, 1.6), "el_to_wr_ratio": (0.18, 0.16, 2.1),
        "wr_above_sh_max": (-0.48, 0.26, 2.4), "wr_above_hip_min": (-0.62, 0.26, 2.1),
    },
    "lateral_raise": {
        "torso_med": (6.0, 14.0, 1.3), "knee_r": (6.0, 14.0, 1.2), "sh_r": (76.0, 22.0, 2.8),
        "elbow_r": (10.0, 14.0, 2.6), "wr_above_sh_max": (0.10, 0.32, 1.2),
    },
    "overhead_press": {
        "torso_med": (8.0, 15.0, 1.5), "knee_r": (8.0, 16.0, 1.2), "elbow_r": (88.0, 26.0, 1.5), "sh_r": (72.0, 26.0, 1.5),
        "wr_above_sh_max": (1.02, 0.30, 2.5), "hip_y_norm_r": (0.05, 0.13, 2.0),
        "corr_elbow_sh": (0.80, 0.36, 1.3), "fa_med": (14.0, 18.0, 1.3),
    },
    "pullup": {
        "torso_med": (10.0, 16.0, 1.0), "elbow_r": (92.0, 28.0, 1.5), "sh_r": (82.0, 28.0, 1.5),
        "wr_above_sh_max": (1.08, 0.30, 2.4), "hip_y_norm_r": (0.65, 0.28, 2.3), "corr_elbow_sh": (0.82, 0.36, 1.3),
    },
    "pushup": {
        "torso_med": (78.0, 15.0, 2.5), "elbow_r": (72.0, 26.0, 1.6), "hip_r": (14.0, 26.0, 0.9),
        "knee_med": (168.0, 22.0, 2.0), "hip_y_norm_r": (0.48, 0.24, 1.9),
        "sh_y_norm_r": (0.72, 0.28, 1.6), "knee_r": (8.0, 16.0, 1.2),
    },
    "bench_press": {
        "torso_med": (84.0, 14.0, 2.6), "elbow_r": (78.0, 26.0, 1.6), "hip_r": (10.0, 16.0, 1.5),
        "hip_y_norm_r": (0.04, 0.12, 2.2), "sh_y_norm_r": (0.06, 0.14, 1.7), "knee_r": (10.0, 18.0, 1.0),
    },
    "incline_db_press": {
        "torso_med": (48.0, 12.0, 2.8), "elbow_r": (78.0, 26.0, 1.8), "sh_r": (50.0, 22.0, 1.4),
        "wr_above_sh_max": (0.78, 0.34, 2.0), "hip_y_norm_r": (0.04, 0.12, 2.2),
        "sh_y_norm_r": (0.06, 0.14, 1.8), "knee_r": (10.0, 16.0, 1.4), "knee_med": (104.0, 24.0, 1.4),
        "fa_med": (12.0, 16.0, 1.6),
    },
    "squat": {
        "torso_med": (24.0, 18.0, 1.4), "knee_r": (82.0, 24.0, 2.7), "hip_r": (72.0, 26.0, 1.8),
        "knee_sym_gap": (2.5, 5.5, 2.2), "hip_y_norm_r": (0.72, 0.30, 1.5), "knee_hip_ratio": (1.10, 0.38, 1.2),
    },
    "lunge": {
        "torso_med": (14.0, 16.0, 1.2), "knee_r": (68.0, 24.0, 2.2), "hip_r": (46.0, 22.0, 1.4),
        "knee_sym_gap": (20.0, 10.5, 2.4), "hip_y_norm_r": (0.62, 0.30, 1.2),
    },
    "leg_press": {
        "torso_med": (46.0, 16.0, 2.2), "knee_r": (78.0, 24.0, 2.5), "hip_r": (58.0, 24.0, 1.8),
        "sh_y_norm_r": (0.05, 0.12, 2.4), "hip_y_norm_r": (0.08, 0.14, 2.2),
        "elbow_r": (8.0, 14.0, 1.5),
    },
    "leg_extension": {
        "torso_med": (10.0, 14.0, 1.6), "knee_r": (76.0, 24.0, 2.8), "hip_r": (8.0, 14.0, 2.4),
        "knee_med": (130.0, 26.0, 1.3), "hip_y_norm_r": (0.04, 0.10, 2.2), "sh_y_norm_r": (0.05, 0.12, 1.6),
        "elbow_r": (8.0, 14.0, 1.4),
    },
    "deadlift": {
        "torso_med": (36.0, 18.0, 1.5), "torso_max": (62.0, 16.0, 2.0), "hip_r": (82.0, 26.0, 2.5),
        "knee_r": (34.0, 20.0, 1.8), "knee_med": (158.0, 26.0, 1.6), "sh_y_norm_r": (0.72, 0.30, 1.7),
        "elbow_r": (8.0, 16.0, 2.1), "knee_hip_ratio": (0.42, 0.24, 1.8),
    },
    "hip_thrust": {
        "torso_med": (62.0, 20.0, 1.8), "torso_max": (78.0, 18.0, 1.5), "hip_r": (60.0, 28.0, 2.3),
        "knee_r": (16.0, 18.0, 1.6), "knee_med": (92.0, 22.0, 2.5), "elbow_r": (18.0, 26.0, 1.0),
        "hip_y_norm_r": (0.55, 0.28, 1.5), "sh_y_norm_r": (0.14, 0.24, 1.1),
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
    if ex_id == "incline_db_press":
        return [
            f"Tronco en ángulo inclinado (~{ft['torso_med']:.0f}°) con empuje de codos ({ft['elbow_r']:.0f}°)",
            "Manos sobre los hombros con cadera y pies fijos en el banco",
        ]
    if ex_id == "leg_press":
        return [
            f"Gran flexión/extensión de rodilla ({ft['knee_r']:.0f}°) y cadera ({ft['hip_r']:.0f}°) con tronco inclinado fijo (~{ft['torso_med']:.0f}°)",
            "Hombros y cadera inmóviles en el respaldo de la prensa",
        ]
    if ex_id == "leg_extension":
        return [f"Extensión aislada de rodilla ({ft['knee_r']:.0f}°) con cadera fija ({ft['hip_r']:.0f}°) y postura sentada"]
    if ex_id == "tricep_pushdown":
        return [
            f"Extensión aislada de codo ({ft['elbow_r']:.0f}°) con húmero pegado al costado (hombro {ft['sh_r']:.0f}°)",
            "Manos operando por debajo del pecho con recorrido vertical",
        ]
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
    if not frames:
        return "squat", 0.25, [], ["Sin suficientes fotogramas para clasificar el movimiento."]

    ft = extract_exercise_features(frames)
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
    ex_id, conf, _, _ = auto_detect_exercise_detailed(frames)
    return ex_id, conf


def get_exercise_catalog() -> List[Dict]:
    items = []
    for spec in EXERCISES.values():
        items.append({
            "id": spec.id,
            "name_es": spec.name_es,
            "group_es": spec.group_es,
            "category": spec.category,
            "recommended_view": spec.recommended_view,
            "primary_angle": spec.primary_angle,
            "primary_label_es": spec.primary_label_es,
            "secondary_label_es": spec.secondary_label_es,
            "overlay_mode": spec.overlay_mode,
            "isometric": spec.isometric,
            "auto_detect": spec.auto_detect,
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
