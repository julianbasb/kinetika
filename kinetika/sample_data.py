"""Generador cinemático sintético realista para pruebas automáticas y demostración interactiva."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from . import landmarks as lm
from .biomechanics import analyze_pose_sequence


def _make_empty_pose() -> np.ndarray:
    p = np.zeros((33, 4), dtype=np.float64)
    p[:, 3] = 0.96
    return p


def _place_bone(origin: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    """
    Coloca un punto a 'length' desde origin.
    0° = vertical hacia arriba, +90° = derecha, 180° = vertical hacia abajo, -90° = izquierda.
    (Coordenadas de imagen donde Y crece hacia abajo.)
    """
    rad = math.radians(angle_deg)
    return np.array([origin[0] + math.sin(rad) * length, origin[1] - math.cos(rad) * length, 0.0, 0.96])


def _phase_bell(t_norm: float) -> float:
    if t_norm < 0.48:
        return 0.5 * (1.0 - math.cos(math.pi * (t_norm / 0.48)))
    if t_norm <= 0.56:
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * ((t_norm - 0.56) / 0.44)))


def _pose_squat(s: float, faulty: bool = False) -> np.ndarray:
    p = _make_empty_pose()
    depth = 0.54 if faulty else 1.0
    b = s * depth

    # Tobillo fijo en el suelo (perfil derecho mirando a la derecha)
    ankle_x, ankle_y = 0.49, 0.86
    shin_len, thigh_len, torso_len = 0.21, 0.22, 0.26
    upper_arm, forearm = 0.14, 0.13

    shin_ang = 5.0 + 17.0 * b            # espinilla se inclina hacia delante
    thigh_ang = -4.0 - (68.0 * b)        # muslo baja hasta paralela (~86° rodilla en ideal, ~128° en media sentadilla)
    torso_ang = 7.0 + (48.0 * s if faulty else 25.0 * b)  # en fallo: torso cae a ~55°

    ankle_l = np.array([ankle_x - 0.014, ankle_y, 0.02, 0.92])
    ankle_r = np.array([ankle_x + 0.014, ankle_y, -0.02, 0.98])
    heel_l = np.array([ankle_l[0] - 0.032, ankle_y + 0.022, 0.02, 0.90])
    heel_r = np.array([ankle_r[0] - 0.032, ankle_y + 0.022, -0.02, 0.96])
    foot_l = np.array([ankle_l[0] + 0.068, ankle_y + 0.024, 0.02, 0.90])
    foot_r = np.array([ankle_r[0] + 0.068, ankle_y + 0.024, -0.02, 0.96])

    knee_r = _place_bone(ankle_r, shin_len, shin_ang)
    knee_l = _place_bone(ankle_l, shin_len, shin_ang)
    hip_r = _place_bone(knee_r, thigh_len, thigh_ang)
    hip_l = _place_bone(knee_l, thigh_len, thigh_ang)
    sh_r = _place_bone(hip_r, torso_len, torso_ang)
    sh_l = _place_bone(hip_l, torso_len, torso_ang)

    # Brazos sosteniendo barra sobre trapecio
    el_r = _place_bone(sh_r, upper_arm, 175.0 - torso_ang * 0.25)
    el_l = _place_bone(sh_l, upper_arm, 175.0 - torso_ang * 0.25)
    wr_r = _place_bone(el_r, forearm, 18.0)
    wr_l = _place_bone(el_l, forearm, 18.0)

    nose = _place_bone(sh_r, 0.095, torso_ang * 0.55)
    nose[0] += 0.015

    # Leve asimetría realista entre izquierda/derecha
    sh_l[3] = 0.88; hip_l[3] = 0.86; knee_l[3] = 0.86
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.035, 18.0)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.035, 18.0)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL], p[lm.RIGHT_HEEL] = heel_l, heel_r
    p[lm.LEFT_FOOT_INDEX], p[lm.RIGHT_FOOT_INDEX] = foot_l, foot_r
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.025, 0.005, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.02, 0.005, -0.02, 0.0])
    return p


def _pose_deadlift(s: float, faulty: bool = False) -> np.ndarray:
    p = _make_empty_pose()
    ankle_r = np.array([0.48, 0.86, -0.02, 0.98])
    ankle_l = np.array([0.46, 0.86, 0.02, 0.90])
    shin_ang = 4.0 + (10.0 * s)
    thigh_ang = -3.0 - (38.0 * s)
    torso_ang = 6.0 + ((76.0 if faulty else 58.0) * s)

    knee_r = _place_bone(ankle_r, 0.21, shin_ang)
    knee_l = _place_bone(ankle_l, 0.21, shin_ang)
    hip_r = _place_bone(knee_r, 0.22, thigh_ang)
    hip_l = _place_bone(knee_l, 0.22, thigh_ang)
    sh_r = _place_bone(hip_r, 0.26, torso_ang)
    sh_l = _place_bone(hip_l, 0.26, torso_ang)

    # Brazos colgando verticales sosteniendo la barra pegada a la pierna
    el_r = _place_bone(sh_r, 0.145, 178.0)
    el_l = _place_bone(sh_l, 0.145, 178.0)
    wr_r = _place_bone(el_r, 0.135, 179.0)
    wr_l = _place_bone(el_l, 0.135, 179.0)

    nose = _place_bone(sh_r, 0.095, torso_ang * 0.82)
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.032, 180.0)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.032, 180.0)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL] = ankle_l + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.RIGHT_HEEL] = ankle_r + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX] = ankle_l + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.RIGHT_FOOT_INDEX] = ankle_r + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.02, 0.01, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.015, 0.01, -0.02, 0.0])
    return p


def _pose_bicep_curl(s: float, faulty: bool = False) -> np.ndarray:
    p = _make_empty_pose()
    ankle_r = np.array([0.48, 0.87, -0.02, 0.98])
    ankle_l = np.array([0.46, 0.87, 0.02, 0.90])
    knee_r = _place_bone(ankle_r, 0.21, 2.0)
    knee_l = _place_bone(ankle_l, 0.21, 2.0)
    hip_r = _place_bone(knee_r, 0.22, -2.0)
    hip_l = _place_bone(knee_l, 0.22, -2.0)

    torso_ang = 4.0 - (18.0 * s if faulty else 2.5 * s)
    sh_r = _place_bone(hip_r, 0.26, torso_ang)
    sh_l = _place_bone(hip_l, 0.26, torso_ang)

    upper_ang = 175.0 - (34.0 * s if faulty else 8.0 * s)
    forearm_ang = 172.0 - ((118.0 if faulty else 142.0) * s)

    el_r = _place_bone(sh_r, 0.145, upper_ang)
    el_l = _place_bone(sh_l, 0.145, upper_ang)
    wr_r = _place_bone(el_r, 0.138, forearm_ang)
    wr_l = _place_bone(el_l, 0.138, forearm_ang)

    nose = _place_bone(sh_r, 0.095, torso_ang * 0.4)
    nose[0] += 0.015
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.032, forearm_ang)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.032, forearm_ang)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL] = ankle_l + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.RIGHT_HEEL] = ankle_r + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX] = ankle_l + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.RIGHT_FOOT_INDEX] = ankle_r + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.025, 0.004, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.02, 0.004, -0.02, 0.0])
    return p


def _pose_pushup(s: float, faulty: bool = False) -> np.ndarray:
    p = _make_empty_pose()
    foot_r = np.array([0.20, 0.72, -0.02, 0.98])
    foot_l = np.array([0.20, 0.71, 0.02, 0.90])
    ankle_r = foot_r + np.array([0.02, -0.05, 0.0, 0.0])
    ankle_l = foot_l + np.array([0.02, -0.05, 0.0, 0.0])

    # En la bajada el cuerpo desciende pivoteando desde los tobillos
    body_elev = (1.0 - s * (0.45 if faulty else 0.85)) * 0.24
    hip_sag = (0.095 * s) if faulty else 0.0
    knee_r = np.array([0.40, 0.67 - body_elev * 0.36, -0.02, 0.98])
    knee_l = knee_r + np.array([0.0, -0.01, 0.04, -0.08])
    hip_r = np.array([0.56, 0.65 - body_elev * 0.62 + hip_sag, -0.02, 0.98])
    hip_l = hip_r + np.array([0.0, -0.01, 0.04, -0.08])
    sh_r = np.array([0.74, 0.63 - body_elev * 0.96, -0.02, 0.98])
    sh_l = sh_r + np.array([0.0, -0.01, 0.04, -0.08])

    wr_r = np.array([0.76, 0.74, -0.02, 0.98])
    wr_l = np.array([0.76, 0.73, 0.02, 0.90])
    elbow_back = 0.055 if faulty else 0.105
    el_r = np.array([0.72 - elbow_back * s, (sh_r[1] + wr_r[1]) * 0.5 - 0.01 * s, -0.02, 0.98])
    el_l = el_r + np.array([0.0, -0.01, 0.04, -0.08])

    nose = sh_r + np.array([0.085, -0.02, 0.0, 0.0])
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = wr_l + np.array([0.035, 0.0, 0.0, 0.0])
    p[lm.RIGHT_INDEX] = wr_r + np.array([0.035, 0.0, 0.0, 0.0])
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL], p[lm.RIGHT_HEEL] = ankle_l + np.array([-0.02, 0.0, 0.0, 0.0]), ankle_r + np.array([-0.02, 0.0, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX], p[lm.RIGHT_FOOT_INDEX] = foot_l, foot_r
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = sh_l + np.array([0.055, -0.03, 0.0, 0.0])
    p[lm.RIGHT_EAR] = sh_r + np.array([0.055, -0.03, 0.0, 0.0])
    return p


def _pose_overhead_press(s: float, faulty: bool = False) -> np.ndarray:
    p = _make_empty_pose()
    ankle_r = np.array([0.48, 0.87, -0.02, 0.98])
    ankle_l = np.array([0.46, 0.87, 0.02, 0.90])
    knee_r = _place_bone(ankle_r, 0.21, 1.0)
    knee_l = _place_bone(ankle_l, 0.21, 1.0)
    hip_r = _place_bone(knee_r, 0.22, -1.0)
    hip_l = _place_bone(knee_l, 0.22, -1.0)
    torso_ang = 3.0 - (22.0 * s if faulty else 3.0 * s)
    sh_r = _place_bone(hip_r, 0.25, torso_ang)
    sh_l = _place_bone(hip_l, 0.25, torso_ang)

    upper_ang = 118.0 - 110.0 * s
    forearm_ang = 10.0 - (14.0 * s if faulty else 8.0 * s)
    el_r = _place_bone(sh_r, 0.145, upper_ang)
    el_l = _place_bone(sh_l, 0.145, upper_ang)
    wr_r = _place_bone(el_r, 0.14, forearm_ang)
    wr_l = _place_bone(el_l, 0.14, forearm_ang)

    nose = _place_bone(sh_r, 0.095, torso_ang)
    nose[0] += 0.015
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.032, forearm_ang)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.032, forearm_ang)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL], p[lm.RIGHT_HEEL] = ankle_l + np.array([-0.03, 0.022, 0.0, 0.0]), ankle_r + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX], p[lm.RIGHT_FOOT_INDEX] = ankle_l + np.array([0.07, 0.024, 0.0, 0.0]), ankle_r + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.02, 0.005, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.015, 0.005, -0.02, 0.0])
    return p


def _pose_lunge(s: float, faulty: bool = False) -> np.ndarray:
    p = _make_empty_pose()
    depth = 0.52 if faulty else 1.0
    b = s * depth
    # Pie delantero (derecho) y pie trasero (izquierdo)
    ankle_r = np.array([0.60, 0.86, -0.02, 0.98])
    shin_r_ang = 4.0 + 16.0 * b
    thigh_r_ang = -12.0 - 72.0 * b
    knee_r = _place_bone(ankle_r, 0.21, shin_r_ang)
    hip_r = _place_bone(knee_r, 0.22, thigh_r_ang)
    hip_l = hip_r + np.array([-0.02, 0.0, 0.04, -0.06])
    knee_l = _place_bone(hip_l, 0.22, 174.0 - 6.0 * b)
    ankle_l_adj = _place_bone(knee_l, 0.21, 182.0 + 68.0 * b)
    ankle_l_adj[1] = min(0.86, ankle_l_adj[1])

    torso_ang = 5.0 + (32.0 * s if faulty else 10.0 * b)
    sh_r = _place_bone(hip_r, 0.25, torso_ang)
    sh_l = sh_r + np.array([-0.015, 0.0, 0.04, -0.06])
    el_r = _place_bone(sh_r, 0.14, 178.0)
    el_l = _place_bone(sh_l, 0.14, 178.0)
    wr_r = _place_bone(el_r, 0.13, 176.0)
    wr_l = _place_bone(el_l, 0.13, 176.0)
    nose = _place_bone(sh_r, 0.095, torso_ang * 0.6)
    nose[0] += 0.012

    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.03, 176.0)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.03, 176.0)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l_adj, ankle_r
    p[lm.LEFT_HEEL] = ankle_l_adj + np.array([-0.025, 0.015, 0.0, 0.0])
    p[lm.RIGHT_HEEL] = ankle_r + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX] = ankle_l_adj + np.array([0.055, 0.025, 0.0, 0.0])
    p[lm.RIGHT_FOOT_INDEX] = ankle_r + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.02, 0.005, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.015, 0.005, -0.02, 0.0])
    return p


def _pose_lateral_raise(s: float, faulty: bool = False) -> np.ndarray:
    """Vista frontal para elevaciones laterales."""
    p = _make_empty_pose()
    mid_x = 0.50
    hip_l = np.array([mid_x + 0.06, 0.55, 0.0, 0.98])
    hip_r = np.array([mid_x - 0.06, 0.55, 0.0, 0.98])
    sh_l = np.array([mid_x + 0.095, 0.30, 0.0, 0.98])
    sh_r = np.array([mid_x - 0.095, 0.30, 0.0, 0.98])
    swing = 0.03 * s if faulty else 0.0
    sh_l[0] += swing; sh_r[0] += swing

    arm_deg = 14.0 + (108.0 if faulty else 78.0) * s  # desde abajo hacia horizontal/arriba
    el_l = _place_bone(sh_l, 0.145, 180.0 - arm_deg)
    el_r = _place_bone(sh_r, 0.145, -(180.0 - arm_deg))
    wr_l = _place_bone(el_l, 0.135, 180.0 - arm_deg - 10.0)
    wr_r = _place_bone(el_r, 0.135, -(180.0 - arm_deg - 10.0))

    knee_l = np.array([mid_x + 0.068, 0.72, 0.0, 0.98])
    knee_r = np.array([mid_x - 0.068, 0.72, 0.0, 0.98])
    ankle_l = np.array([mid_x + 0.072, 0.89, 0.0, 0.98])
    ankle_r = np.array([mid_x - 0.072, 0.89, 0.0, 0.98])
    nose = np.array([mid_x + swing, 0.20, 0.0, 0.98])

    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.03, 180.0 - arm_deg - 10.0)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.03, -(180.0 - arm_deg - 10.0))
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL], p[lm.RIGHT_HEEL] = ankle_l + np.array([-0.01, 0.02, 0.0, 0.0]), ankle_r + np.array([0.01, 0.02, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX], p[lm.RIGHT_FOOT_INDEX] = ankle_l + np.array([0.025, 0.025, 0.0, 0.0]), ankle_r + np.array([-0.025, 0.025, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([0.03, 0.0, 0.0, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.03, 0.0, 0.0, 0.0])
    return p


def _pose_cable_row(s: float, faulty: bool = False, seated: bool = True) -> np.ndarray:
    """Remo horizontal en polea/máquina (sentado o de pie, perfil lateral derecho)."""
    p = _make_empty_pose()
    if seated:
        hip_r = np.array([0.42, 0.62, -0.02, 0.98])
        hip_l = np.array([0.40, 0.62, 0.02, 0.90])
        knee_r = _place_bone(hip_r, 0.22, 88.0)   # muslo horizontal sentado
        knee_l = _place_bone(hip_l, 0.22, 88.0)
        ankle_r = _place_bone(knee_r, 0.21, 174.0)
        ankle_l = _place_bone(knee_l, 0.21, 174.0)
    else:
        ankle_r = np.array([0.44, 0.87, -0.02, 0.98])
        ankle_l = np.array([0.42, 0.87, 0.02, 0.90])
        knee_r = _place_bone(ankle_r, 0.21, 6.0)
        knee_l = _place_bone(ankle_l, 0.21, 6.0)
        hip_r = _place_bone(knee_r, 0.22, -6.0)
        hip_l = _place_bone(knee_l, 0.22, -6.0)

    # Torso erguido estable (en fallo se balancea hacia atrás 28°)
    torso_ang = 8.0 - (26.0 * s if faulty else 3.0 * s)
    sh_r = _place_bone(hip_r, 0.26, torso_ang)
    sh_l = _place_bone(hip_l, 0.26, torso_ang)

    # Húmero pasa de apuntar al frente (~96°) a retraerse detrás del torso (~194°)
    upper_ang = 96.0 + ((58.0 if faulty else 98.0) * s)
    # Antebrazo permanece casi horizontal hacia el cable
    forearm_ang = 90.0 + ((8.0 if faulty else 2.0) * s)

    el_r = _place_bone(sh_r, 0.145, upper_ang)
    el_l = _place_bone(sh_l, 0.145, upper_ang)
    wr_r = _place_bone(el_r, 0.138, forearm_ang)
    wr_l = _place_bone(el_l, 0.138, forearm_ang)

    nose = _place_bone(sh_r, 0.095, torso_ang * 0.5)
    nose[0] += 0.015
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.032, forearm_ang)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.032, forearm_ang)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL] = ankle_l + np.array([-0.025, 0.02, 0.0, 0.0])
    p[lm.RIGHT_HEEL] = ankle_r + np.array([-0.025, 0.02, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX] = ankle_l + np.array([0.065, 0.022, 0.0, 0.0])
    p[lm.RIGHT_FOOT_INDEX] = ankle_r + np.array([0.065, 0.022, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.025, 0.004, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.02, 0.004, -0.02, 0.0])
    return p


def _pose_row(s: float, faulty: bool = False) -> np.ndarray:
    """Remo inclinado con barra/mancuernas (torso ~52°)."""
    p = _make_empty_pose()
    ankle_r = np.array([0.48, 0.87, -0.02, 0.98])
    ankle_l = np.array([0.46, 0.87, 0.02, 0.90])
    knee_r = _place_bone(ankle_r, 0.21, 10.0)
    knee_l = _place_bone(ankle_l, 0.21, 10.0)
    hip_r = _place_bone(knee_r, 0.22, -22.0)
    hip_l = _place_bone(knee_l, 0.22, -22.0)
    torso_ang = 52.0 - (20.0 * s if faulty else 2.0 * s)
    sh_r = _place_bone(hip_r, 0.26, torso_ang)
    sh_l = _place_bone(hip_l, 0.26, torso_ang)

    upper_ang = 176.0 + ((44.0 if faulty else 76.0) * s)
    forearm_ang = 176.0 - (22.0 * s)
    el_r = _place_bone(sh_r, 0.145, upper_ang)
    el_l = _place_bone(sh_l, 0.145, upper_ang)
    wr_r = _place_bone(el_r, 0.138, forearm_ang)
    wr_l = _place_bone(el_l, 0.138, forearm_ang)

    nose = _place_bone(sh_r, 0.095, torso_ang * 0.8)
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = _place_bone(wr_l, 0.032, forearm_ang)
    p[lm.RIGHT_INDEX] = _place_bone(wr_r, 0.032, forearm_ang)
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL] = ankle_l + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.RIGHT_HEEL] = ankle_r + np.array([-0.03, 0.022, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX] = ankle_l + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.RIGHT_FOOT_INDEX] = ankle_r + np.array([0.07, 0.024, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.02, 0.006, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.015, 0.006, -0.02, 0.0])
    return p


def _pose_hip_thrust(s: float, faulty: bool = False) -> np.ndarray:
    """Hip thrust en banco (espalda alta apoyada a la izquierda, pies fijos a la derecha)."""
    p = _make_empty_pose()
    sh_r = np.array([0.32, 0.62, -0.02, 0.98])
    sh_l = np.array([0.32, 0.61, 0.02, 0.90])
    torso_len, thigh_len, shin_len = 0.25, 0.22, 0.22

    # s=0 abajo (~136°, tronco inclinado 44°); s=1 arriba (~90° horizontal ideal, ~106° bloqueo corto si faulty)
    sh_to_hip_deg = 136.0 - ((30.0 if faulty else 46.0) * s)
    hip_r = _place_bone(sh_r, torso_len, sh_to_hip_deg)
    hip_l = _place_bone(sh_l, torso_len, sh_to_hip_deg)

    # En fallo: pies demasiado adelantados (espinilla inclinada y menos extensión)
    ankle_r = np.array([0.89 if faulty else 0.79, 0.84, -0.02, 0.98])
    ankle_l = np.array([0.88 if faulty else 0.78, 0.83, 0.02, 0.90])

    def _ik_knee(hip: np.ndarray, ankle: np.ndarray) -> np.ndarray:
        dx = float(ankle[0] - hip[0])
        dy = float(ankle[1] - hip[1])
        d = max(1e-4, min(thigh_len + shin_len - 1e-4, math.hypot(dx, dy)))
        a = (thigh_len * thigh_len - shin_len * shin_len + d * d) / (2.0 * d)
        h = math.sqrt(max(0.0, thigh_len * thigh_len - a * a))
        mx = float(hip[0]) + (a / d) * dx
        my = float(hip[1]) + (a / d) * dy
        # Normal apuntando hacia arriba (Y negativa)
        nx, ny = dy / d, -dx / d
        if ny > 0:
            nx, ny = -nx, -ny
        return np.array([mx + h * nx, my + h * ny, float(hip[2]), float(hip[3])])

    knee_r = _ik_knee(hip_r, ankle_r)
    knee_l = _ik_knee(hip_l, ankle_l)

    # Manos sujetando la barra sobre la cadera
    wr_r = np.array([hip_r[0] + 0.015, hip_r[1] - 0.025, -0.02, 0.98])
    wr_l = np.array([hip_l[0] + 0.015, hip_l[1] - 0.025, 0.02, 0.90])
    el_r = np.array([0.5 * (sh_r[0] + wr_r[0]), 0.5 * (sh_r[1] + wr_r[1]) + 0.055, -0.02, 0.98])
    el_l = np.array([0.5 * (sh_l[0] + wr_l[0]), 0.5 * (sh_l[1] + wr_l[1]) + 0.055, 0.02, 0.90])

    nose = sh_r + np.array([-0.055, -0.075, 0.0, 0.0])
    p[lm.LEFT_SHOULDER], p[lm.RIGHT_SHOULDER] = sh_l, sh_r
    p[lm.LEFT_ELBOW], p[lm.RIGHT_ELBOW] = el_l, el_r
    p[lm.LEFT_WRIST], p[lm.RIGHT_WRIST] = wr_l, wr_r
    p[lm.LEFT_INDEX] = wr_l + np.array([0.025, -0.01, 0.0, 0.0])
    p[lm.RIGHT_INDEX] = wr_r + np.array([0.025, -0.01, 0.0, 0.0])
    p[lm.LEFT_HIP], p[lm.RIGHT_HIP] = hip_l, hip_r
    p[lm.LEFT_KNEE], p[lm.RIGHT_KNEE] = knee_l, knee_r
    p[lm.LEFT_ANKLE], p[lm.RIGHT_ANKLE] = ankle_l, ankle_r
    p[lm.LEFT_HEEL] = ankle_l + np.array([-0.025, 0.02, 0.0, 0.0])
    p[lm.RIGHT_HEEL] = ankle_r + np.array([-0.025, 0.02, 0.0, 0.0])
    p[lm.LEFT_FOOT_INDEX] = ankle_l + np.array([0.068, 0.022, 0.0, 0.0])
    p[lm.RIGHT_FOOT_INDEX] = ankle_r + np.array([0.068, 0.022, 0.0, 0.0])
    p[lm.NOSE] = nose
    p[lm.LEFT_EAR] = nose + np.array([-0.02, 0.01, 0.02, 0.0])
    p[lm.RIGHT_EAR] = nose + np.array([-0.015, 0.01, -0.02, 0.0])
    return p


POSE_BUILDERS = {
    "squat": _pose_squat,
    "deadlift": _pose_deadlift,
    "bicep_curl": _pose_bicep_curl,
    "pushup": _pose_pushup,
    "overhead_press": _pose_overhead_press,
    "lunge": _pose_lunge,
    "lateral_raise": _pose_lateral_raise,
    "row": _pose_row,
    "cable_row": _pose_cable_row,
    "hip_thrust": _pose_hip_thrust,
}


def generate_demo_report(
    exercise_id: str = "squat",
    faulty: bool = False,
    fatigued: bool = False,
    reps: int = 3,
    fps: float = 25.0,
) -> Dict:
    """Genera un informe completo de demostración biomecánica (sin vídeo real)."""
    builder = POSE_BUILDERS.get(exercise_id, _pose_squat)
    if fatigued:
        reps = 4
    pause_frames = 10

    rng = np.random.default_rng(77 if fatigued else 42 if not faulty else 99)
    poses: List[np.ndarray] = []
    timestamps: List[float] = []
    t = 0.0
    dt = 1.0 / fps

    for _ in range(pause_frames):
        poses.append(builder(0.0, faulty=False if fatigued else faulty))
        timestamps.append(t)
        t += dt

    for r in range(reps):
        if fatigued:
            # Simular serie real al fallo: cada rep baja velocidad concéntrica, pierde algo de profundidad y mete ligero grind
            ecc_dur = 1.35 + r * 0.08
            con_dur = 0.85 * (1.0 + r * 0.34)  # +102% en rep 4 (gran caída de velocidad)
            n_ecc = int(round(ecc_dur * fps))
            n_con = int(round(con_dur * fps))
            amp_factor = max(0.68, 1.0 - r * 0.095)
            use_faulty = r >= 3
            for k in range(n_ecc):
                u = k / max(n_ecc - 1, 1)
                s = 0.5 * (1.0 - math.cos(math.pi * u)) * amp_factor
                pose = builder(s, faulty=use_faulty)
                pose[:, :2] += rng.normal(0.0, 0.0018, size=(33, 2))
                poses.append(pose)
                timestamps.append(t)
                t += dt
            for k in range(n_con):
                u = k / max(n_con - 1, 1)
                # En la última rep metemos un pequeño "sticking point" (meseta breve al 45%)
                if r == reps - 1:
                    eased = u - 0.14 * math.sin(2.0 * math.pi * u) * math.exp(-((u - 0.45) ** 2) / 0.04)
                    eased = max(0.0, min(1.0, eased))
                else:
                    eased = 0.5 * (1.0 - math.cos(math.pi * u))
                s = (1.0 - eased) * amp_factor
                pose = builder(s, faulty=use_faulty)
                pose[:, :2] += rng.normal(0.0, 0.0020, size=(33, 2))
                poses.append(pose)
                timestamps.append(t)
                t += dt
        else:
            rep_dur_s = 2.6 if not faulty else 2.0
            frames_per_rep = int(round(rep_dur_s * fps))
            for k in range(frames_per_rep):
                s = _phase_bell(k / max(frames_per_rep - 1, 1))
                jitter = rng.normal(0.0, 0.0018, size=(33, 2))
                pose = builder(s, faulty=faulty)
                pose[:, :2] += jitter
                poses.append(pose)
                timestamps.append(t)
                t += dt
        for _ in range(pause_frames // 2):
            poses.append(builder(0.0, faulty=False if fatigued else faulty))
            timestamps.append(t)
            t += dt

    suffix = "_al_fallo" if fatigued else ("_con_errores" if faulty else "_ideal")
    meta = {
        "filename": f"simulacion_{exercise_id}{suffix}.mp4",
        "width": 1280,
        "height": 720,
        "source": "simulacion_biomecanica",
        "is_demo": True,
    }
    return analyze_pose_sequence(poses, timestamps, fps=fps, exercise_id=exercise_id, video_meta=meta)


def render_synthetic_test_video(
    output_path: str | Path,
    exercise_id: str = "squat",
    faulty: bool = False,
    reps: int = 2,
    fps: float = 20.0,
    width: int = 640,
    height: int = 480,
) -> Tuple[Path, Dict]:
    """Genera un vídeo sintético MP4 con una figura humana simple (silueta) para probar el pipeline."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = generate_demo_report(exercise_id=exercise_id, faulty=faulty, reps=reps, fps=fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))
    for fd in report["frames"]:
        img = np.full((height, width, 3), (24, 28, 34), dtype=np.uint8)
        # Suelo de gimnasio estilizado
        floor_y = int(height * 0.89)
        cv2.line(img, (0, floor_y), (width, floor_y), (62, 68, 78), 2)
        pose = fd["landmarks"]
        # Silueta suave de fondo (simula persona real)
        for seg in lm.SKELETON_SEGMENTS:
            p1 = (int(pose[seg.start][0] * width), int(pose[seg.start][1] * height))
            p2 = (int(pose[seg.end][0] * width), int(pose[seg.end][1] * height))
            cv2.line(img, p1, p2, (98, 108, 122), max(10, int(18 * seg.thickness)), cv2.LINE_AA)
        nose = (int(pose[lm.NOSE][0] * width), int(pose[lm.NOSE][1] * height))
        cv2.circle(img, nose, 22, (112, 122, 136), -1, cv2.LINE_AA)
        writer.write(img)
    writer.release()
    return out, report
