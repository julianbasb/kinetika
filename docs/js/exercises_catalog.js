// Kinétika — Catálogo completo de ejercicios de gimnasio (estilo VivaGym: peso libre, racks, poleas, máquinas, peso corporal y core)
// Todos los porcentajes musculares usan los muscle_id del mapa SVG anatómico:
// quads, glutes, hamstrings, calves, core, lower_back, upper_back, lats, chest, front_delt, side_delt, rear_delt, biceps, triceps, forearms, traps.

const mean = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);
const median = (arr) => {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
};

export const EXERCISE_GROUPS = [
  "Pecho",
  "Espalda",
  "Pierna · Cuádriceps",
  "Pierna · Femoral y Glúteo",
  "Gemelos",
  "Hombro y Trapecio",
  "Brazos · Bíceps y Tríceps",
  "Core / Abdomen",
];

// ---------- Funciones de comprobación biomecánica reutilizables y parametrizables ----------
function makeSquatCheck(p = {}) {
  const shallow = p.shallow ?? 110;
  const borderline = p.borderline ?? 98;
  const maxTorsoErr = p.maxTorsoErr ?? 48;
  const maxTorsoWarn = p.maxTorsoWarn ?? 40;
  const allowValgus = p.allowValgus ?? true;
  const minEcc = p.minEcc ?? 0.85;
  const hipsRiseThr = p.hipsRiseThr ?? 9.5;
  const barDrift = p.barDrift ?? true;
  return (r, frames) => {
    const f = [];
    const minK = r.peak_angle;
    const maxT = Math.max(...frames.map((x) => x.angles.torso_tilt));
    const peakF = frames[r.peak_local_idx];
    if (minK > shallow) f.push({ code: "squat_shallow", title_es: "Profundidad insuficiente", detail_es: `La rodilla solo cerró hasta ${Math.round(minK)}° (objetivo ≤ ${shallow - 12}°).`, cue_es: "Baja más la cadera manteniendo el pecho alto hasta alcanzar la paralela.", severity: "error", penalty: 24, body_groups: ["muslo", "pantorrilla"] });
    else if (minK > borderline && peakF.angles.hip_depth_norm < -0.08) f.push({ code: "squat_borderline", title_es: "Cerca de la paralela", detail_es: `Rodilla en ${Math.round(minK)}°; faltan pocos centímetros.`, cue_es: "Abre ligeramente las puntas o trabaja movilidad de tobillo.", severity: "warning", penalty: 10, body_groups: ["muslo"] });
    if (maxT > maxTorsoErr) f.push({ code: "squat_torso_lean", title_es: "Excesiva inclinación del tronco", detail_es: `El torso se inclinó hasta ${Math.round(maxT)}° (límite ~${maxTorsoWarn}°).`, cue_es: "Activa el core y lidera la subida con el pecho.", severity: "error", penalty: 20, body_groups: ["tronco"], comp: { lower_back: 0.45 } });
    else if (maxT > maxTorsoWarn) f.push({ code: "squat_torso_warn", title_es: "Torso ligeramente adelantado", detail_es: `Inclinación máxima: ${Math.round(maxT)}°.`, cue_es: "Mantén la mirada neutra y abdomen firme.", severity: "warning", penalty: 8, body_groups: ["tronco"], comp: { lower_back: 0.22 } });
    if (allowValgus && peakF.view_plane === "frontal") {
      const mr = Math.min(...frames.map((x) => x.angles.knee_to_ankle_ratio));
      if (mr < 0.78) f.push({ code: "squat_valgus", title_es: "Valgo de rodilla", detail_es: `Anchura entre rodillas bajó al ${Math.round(mr * 100)}% de los tobillos.`, cue_es: "Empuja activamente las rodillas hacia fuera.", severity: "error", penalty: 20, body_groups: ["muslo", "pantorrilla"], comp: { glutes: -0.2 } });
    }
    if (r.eccentric_s < minEcc) f.push({ code: "squat_fast_drop", title_es: "Descenso demasiado rápido", detail_es: `Bajada de ${r.eccentric_s}s; controla entre 1.5–3s.`, cue_es: "Baja más controlado para proteger las rodillas.", severity: "warning", penalty: 8, body_groups: [] });
    const asc = frames.slice(r.peak_local_idx);
    if (asc.length >= 5) {
      const earlyEnd = Math.max(2, Math.floor(asc.length * 0.42));
      const torsoBot = asc[0].angles.torso_tilt;
      const torsoEarlyMax = Math.max(...asc.slice(0, earlyEnd).map((x) => x.angles.torso_tilt));
      if (torsoEarlyMax - torsoBot >= hipsRiseThr) {
        f.push({ code: "squat_hips_rise_early", title_es: "La cadera sube antes que los hombros", detail_es: `Al iniciar la subida, el tronco se inclinó ${Math.round(torsoEarlyMax - torsoBot)}° extra antes de extenderse.`, cue_es: "Empuja el suelo manteniendo pecho y cadera subiendo al mismo ritmo en el primer tercio.", severity: "error", penalty: 14, body_groups: ["tronco", "muslo"], comp: { lower_back: 0.35 } });
      }
    }
    if (barDrift && peakF.view_plane === "lateral" && frames.length >= 5) {
      const xs = frames.map((x) => x.angles.wrist_x);
      const torsoL = Math.max(median(frames.map((x) => x.angles.torso_len)), 0.08);
      const driftRatio = (Math.max(...xs) - Math.min(...xs)) / torsoL;
      if (driftRatio > 0.34) f.push({ code: "squat_bar_drift", title_es: "Trayectoria horizontal inestable", detail_es: `Las muñecas/barra se desplazaron ${Math.round(driftRatio * 100)}% del largo del tronco en horizontal.`, cue_es: "Mantén el peso centrado sobre la mitad del pie buscando una línea vertical recta.", severity: "warning", penalty: 8, body_groups: ["brazo", "tronco"] });
    }
    return f;
  };
}

function makePressCheck(p = {}) {
  const shallow = p.shallow ?? 105;
  const maxForearm = p.maxForearm ?? 22;
  const lockout = p.lockout ?? 155;
  const minTorso = p.minTorso ?? null;
  const maxTorso = p.maxTorso ?? null;
  const maxSwing = p.maxSwing ?? null;
  const prefix = p.prefix ?? "bench";
  const cueLow = p.cueLow ?? "Desciende controladamente hasta la línea media del pecho.";
  return (r, frames) => {
    const f = [];
    const mf = Math.max(...frames.map((x) => x.angles.forearm_tilt));
    const endE = Math.max(frames[0].angles.elbow, frames[frames.length - 1].angles.elbow);
    const tVals = frames.map((x) => x.angles.torso_tilt);
    const tMed = median(tVals);
    if (r.peak_angle > shallow) f.push({ code: `${prefix}_shallow`, title_es: "Recorrido incompleto", detail_es: `El codo bajó solo a ${Math.round(r.peak_angle)}° (objetivo ≤ ${shallow - 15}°).`, cue_es: cueLow, severity: "error", penalty: 22, body_groups: ["brazo", "antebrazo"] });
    if (mf > maxForearm) f.push({ code: `${prefix}_forearm_tilt`, title_es: "Antebrazos no verticales", detail_es: `Desviación de ${Math.round(mf)}° respecto a la vertical.`, cue_es: "Ajusta el agarre o la trayectoria para apilar muñecas y codos.", severity: "warning", penalty: 12, body_groups: ["antebrazo"], comp: { front_delt: 0.25 } });
    if (endE < lockout) f.push({ code: `${prefix}_no_lockout`, title_es: "Extensión final corta", detail_es: `Los codos terminaron en ${Math.round(endE)}°.`, cue_es: "Completa el empuje manteniendo escápulas retraídas y estables.", severity: "warning", penalty: 8, body_groups: ["brazo"] });
    if (minTorso !== null && tMed < minTorso) f.push({ code: `${prefix}_too_upright`, title_es: "Respaldo demasiado vertical", detail_es: `Inclinación media de tronco ~${Math.round(tMed)}°; se parece más a un press militar.`, cue_es: "Ajusta el banco (30°–45° en inclinado) para enfocar el pectoral superior.", severity: "warning", penalty: 8, body_groups: ["tronco"], comp: { front_delt: 0.28 } });
    if (maxTorso !== null && Math.max(...tVals) > maxTorso) f.push({ code: `${prefix}_hyperextend`, title_es: "Posible arqueo lumbar excesivo", detail_es: `Inclinación máxima del tronco: ${Math.round(Math.max(...tVals))}°.`, cue_es: "Mantén espalda y glúteos firmes apoyados sin hiperextender la lumbar.", severity: "warning", penalty: 12, body_groups: ["tronco"], comp: { lower_back: 0.35 } });
    if (maxSwing !== null && Math.max(...tVals) - Math.min(...tVals) > maxSwing) f.push({ code: `${prefix}_swing`, title_es: "Inestabilidad del tronco", detail_es: `El torso osciló ${Math.round(Math.max(...tVals) - Math.min(...tVals))}°.`, cue_es: "Aprieta abdomen y apoya bien los pies para ganar estabilidad.", severity: "warning", penalty: 10, body_groups: ["tronco"] });
    return f;
  };
}

function makeHingeCheck(p = {}) {
  const shallow = p.shallow ?? 110;
  const maxTorso = p.maxTorso ?? 78;
  const lockout = p.lockout ?? 160;
  const maxKneeBend = p.maxKneeBend ?? null;
  const hipsRiseThr = p.hipsRiseThr ?? 9.0;
  const prefix = p.prefix ?? "dl";
  return (r, frames) => {
    const f = [];
    const maxT = Math.max(...frames.map((x) => x.angles.torso_tilt));
    const endH = frames[frames.length - 1].angles.hip;
    if (r.peak_angle > shallow) f.push({ code: `${prefix}_shallow_hinge`, title_es: "Bisagra de cadera corta", detail_es: `La cadera solo cerró hasta ${Math.round(r.peak_angle)}°.`, cue_es: "Lleva la cadera atrás con la carga pegada a muslos y espinillas.", severity: "error", penalty: 20, body_groups: ["tronco", "muslo"] });
    if (maxT > maxTorso) f.push({ code: `${prefix}_excess_lean`, title_es: "Tronco muy inclinado", detail_es: `Inclinación de ${Math.round(maxT)}°.`, cue_es: "Mantén la espalda neutra sin redondear la zona lumbar.", severity: "warning", penalty: 12, body_groups: ["tronco"], comp: { lower_back: 0.4 } });
    if (endH < lockout) f.push({ code: `${prefix}_incomplete_lockout`, title_es: "Bloqueo de cadera incompleto", detail_es: `Cadera terminó en ${Math.round(endH)}°.`, cue_es: "Aprieta glúteos arriba sin hiperextender la espalda.", severity: "warning", penalty: 10, body_groups: ["tronco", "muslo"] });
    if (maxKneeBend !== null && Math.min(...frames.map((x) => x.angles.knee)) < maxKneeBend) {
      f.push({ code: `${prefix}_too_much_knee`, title_es: "Demasiada flexión de rodilla", detail_es: `Rodilla bajó a ${Math.round(Math.min(...frames.map((x) => x.angles.knee)))}°; parece más una sentadilla.`, cue_es: "Mantén rodillas semirrígidas y centra el movimiento en llevar la cadera atrás.", severity: "warning", penalty: 10, body_groups: ["muslo", "pantorrilla"] });
    }
    const asc = frames.slice(r.peak_local_idx);
    if (asc.length >= 5) {
      const earlyEnd = Math.max(2, Math.floor(asc.length * 0.42));
      const torsoBot = asc[0].angles.torso_tilt;
      const torsoEarlyMax = Math.max(...asc.slice(0, earlyEnd).map((x) => x.angles.torso_tilt));
      if (torsoEarlyMax - torsoBot >= hipsRiseThr) f.push({ code: `${prefix}_hips_rise_early`, title_es: "Caderas suben antes que la espalda", detail_es: `El tronco se inclinó ${Math.round(torsoEarlyMax - torsoBot)}° extra al despegar.`, cue_es: "Empuja el suelo manteniendo el pecho firme para proteger la lumbar.", severity: "error", penalty: 14, body_groups: ["tronco"], comp: { lower_back: 0.35 } });
    }
    return f;
  };
}

function makeCurlCheck(p = {}) {
  const shortTop = p.shortTop ?? 62;
  const shortBot = p.shortBot ?? 145;
  const maxUA = p.maxUA ?? 28;
  const maxSwing = p.maxSwing ?? 14;
  return (r, frames) => {
    const f = [];
    const startE = Math.max(frames[0].angles.elbow, frames[frames.length - 1].angles.elbow);
    const maxUAV = Math.max(...frames.map((x) => x.angles.upper_arm_tilt));
    const tv = frames.map((x) => x.angles.torso_tilt);
    const swing = Math.max(...tv) - Math.min(...tv);
    if (r.peak_angle > shortTop) f.push({ code: "curl_short_top", title_es: "Flexión incompleta arriba", detail_es: `El codo solo cerró hasta ${Math.round(r.peak_angle)}°.`, cue_es: "Aprieta el bíceps 1s arriba llevando la carga hacia el hombro.", severity: "warning", penalty: 14, body_groups: ["antebrazo"] });
    if (startE < shortBot) f.push({ code: "curl_short_bottom", title_es: "Extensión corta abajo", detail_es: `Solo abriste hasta ${Math.round(startE)}°.`, cue_es: "Extiende abajo para aprovechar todo el recorrido.", severity: "warning", penalty: 10, body_groups: ["antebrazo"] });
    if (maxUAV > maxUA) f.push({ code: "curl_elbow_drift", title_es: "Codos inestables / adelantados", detail_es: `El húmero se desplazó hasta ${Math.round(maxUAV)}°.`, cue_es: "Fija los codos y deja trabajar solo al codo.", severity: "error", penalty: 18, body_groups: ["brazo"], comp: { front_delt: 0.35 } });
    if (swing > maxSwing) f.push({ code: "curl_swing", title_es: "Balanceo de tronco (inercia)", detail_es: `El torso osciló ${Math.round(swing)}°.`, cue_es: "Baja el peso y estabiliza abdomen y glúteos.", severity: "error", penalty: 22, body_groups: ["tronco"], comp: { lower_back: 0.38, front_delt: 0.2 } });
    return f;
  };
}

function makeOhpCheck(p = {}) {
  const lockout = p.lockout ?? 160;
  const bottomMax = p.bottomMax ?? 95;
  const maxTorso = p.maxTorso ?? 18;
  return (r, frames) => {
    const f = [];
    const maxT = Math.max(...frames.map((x) => x.angles.torso_tilt));
    const minE = Math.min(...frames.map((x) => x.angles.elbow));
    if (r.peak_angle < lockout) f.push({ code: "ohp_short_lockout", title_es: "Bloqueo superior incompleto", detail_es: `Extensión máxima de codo: ${Math.round(r.peak_angle)}°.`, cue_es: "Alinea muñecas, hombros y cadera arriba.", severity: "error", penalty: 18, body_groups: ["brazo", "antebrazo"] });
    if (minE > bottomMax) f.push({ code: "ohp_shallow_bottom", title_es: "Descenso corto", detail_es: `Los codos solo bajaron a ${Math.round(minE)}°.`, cue_es: "Baja hasta la barbilla/orejas antes de volver a empujar.", severity: "warning", penalty: 12, body_groups: ["antebrazo"] });
    if (maxT > maxTorso) f.push({ code: "ohp_hyperextend", title_es: "Excesiva inclinación lumbar", detail_es: `Torso inclinado ${Math.round(maxT)}°.`, cue_es: "Contrae glúteos y abdomen para proteger la lumbar.", severity: "error", penalty: 20, body_groups: ["tronco"], comp: { lower_back: 0.42 } });
    return f;
  };
}

function makeLungeCheck(p = {}) {
  const shallow = p.shallow ?? 108;
  const maxTorso = p.maxTorso ?? 26;
  return (r, frames) => {
    const f = [];
    const maxT = Math.max(...frames.map((x) => x.angles.torso_tilt));
    if (r.peak_angle > shallow) f.push({ code: "lunge_shallow", title_es: "Recorrido poco profundo", detail_es: `Rodilla delantera en ${Math.round(r.peak_angle)}° (ideal ~90°).`, cue_es: "Desciende verticalmente acercando la rodilla trasera al suelo.", severity: "error", penalty: 20, body_groups: ["muslo", "pantorrilla"] });
    if (maxT > maxTorso) f.push({ code: "lunge_lean", title_es: "Tronco muy inclinado delante", detail_es: `Inclinación máxima: ${Math.round(maxT)}°.`, cue_es: "Mantén pecho erguido y peso repartido en la pierna delantera.", severity: "warning", penalty: 12, body_groups: ["tronco"], comp: { lower_back: 0.25 } });
    return f;
  };
}

function makeRowCheck(p = {}) {
  const shortPull = p.shortPull ?? 98;
  const shortStretch = p.shortStretch ?? 146;
  const minTorso = p.minTorso ?? null;
  const maxSwing = p.maxSwing ?? 18;
  const minShCheck = p.minShCheck ?? null;
  const prefix = p.prefix ?? "row";
  return (r, frames) => {
    const f = [];
    const tv = frames.map((x) => x.angles.torso_tilt);
    const swing = Math.max(...tv) - Math.min(...tv);
    const startE = Math.max(frames[0].angles.elbow, frames[frames.length - 1].angles.elbow);
    if (r.peak_angle > shortPull) f.push({ code: `${prefix}_short_pull`, title_es: "Tirón incompleto", detail_es: `El codo solo cerró hasta ${Math.round(r.peak_angle)}°.`, cue_es: "Lleva los codos atrás juntando las escápulas al final del tirón.", severity: "warning", penalty: 15, body_groups: ["brazo"] });
    if (startE < shortStretch) f.push({ code: `${prefix}_short_stretch`, title_es: "Extensión frontal corta", detail_es: `Los codos solo se extendieron hasta ${Math.round(startE)}° al soltar.`, cue_es: "Deja avanzar los brazos para estirar el dorsal sin perder postura.", severity: "warning", penalty: 10, body_groups: ["antebrazo"] });
    if (minTorso !== null && mean(tv) < minTorso) f.push({ code: `${prefix}_too_upright`, title_es: "Torso demasiado erguido", detail_es: `Inclinación media: ${Math.round(mean(tv))}°.`, cue_es: "Inclina más la cadera atrás para cargar la espalda.", severity: "warning", penalty: 12, body_groups: ["tronco"], comp: { traps: 0.35 } });
    if (minShCheck !== null && Math.min(...frames.map((x) => x.angles.shoulder)) > minShCheck) f.push({ code: `${prefix}_low_shoulder_ext`, title_es: "Codos poco retrasados", detail_es: `El hombro solo cerró hasta ${Math.round(Math.min(...frames.map((x) => x.angles.shoulder)))}°; domina el bíceps.`, cue_es: "Inicia el tirón llevando los codos atrás, no flexionando solo las manos.", severity: "warning", penalty: 14, body_groups: ["brazo"], comp: { biceps: 0.35 } });
    if (swing > maxSwing) f.push({ code: `${prefix}_swing`, title_es: "Balanceo excesivo de espalda", detail_es: `El torso osciló ${Math.round(swing)}°.`, cue_es: "Mantén pecho alto y tronco estable; baja el peso si necesitas impulsarte.", severity: "error", penalty: 18, body_groups: ["tronco"], comp: { lower_back: 0.4 } });
    return f;
  };
}

function makePullupCheck(p = {}) {
  const shortTop = p.shortTop ?? 82;
  const shortBot = p.shortBot ?? 145;
  return (r, frames) => {
    const f = [];
    const maxE = Math.max(frames[0].angles.elbow, frames[frames.length - 1].angles.elbow);
    if (r.peak_angle > shortTop) f.push({ code: "pull_short_top", title_es: "Tirón incompleto", detail_es: `Flexión mínima de codo: ${Math.round(r.peak_angle)}°.`, cue_es: "Lleva la barra hacia la clavícula bajando codos a las costillas.", severity: "error", penalty: 20, body_groups: ["brazo", "antebrazo"] });
    if (maxE < shortBot) f.push({ code: "pull_short_bottom", title_es: "Extensión incompleta arriba/abajo", detail_es: `Solo extendiste hasta ${Math.round(maxE)}°.`, cue_es: "Controla la fase excéntrica hasta estirar casi por completo.", severity: "warning", penalty: 12, body_groups: ["antebrazo"] });
    return f;
  };
}

function makeHipThrustCheck(p = {}) {
  const lockout = p.lockout ?? 162;
  const botMax = p.botMax ?? 125;
  const shinMax = p.shinMax ?? 26;
  const maxTorso = p.maxTorso ?? 102;
  const minEcc = p.minEcc ?? 0.7;
  return (r, frames) => {
    const f = [];
    const botH = Math.min(frames[0].angles.hip, frames[frames.length - 1].angles.hip);
    const peakF = frames[r.peak_local_idx];
    const shinP = peakF.angles.shin_tilt ?? 0;
    const maxT = Math.max(...frames.map((x) => x.angles.torso_tilt));
    if (r.peak_angle < lockout) f.push({ code: "ht_incomplete_lockout", title_es: "Bloqueo de cadera incompleto", detail_es: `La cadera solo abrió hasta ${Math.round(r.peak_angle)}° arriba (objetivo ≥ ${lockout + 8}°).`, cue_es: "Empuja con los talones y contrae glúteos al máximo arriba hasta alinear hombros, cadera y rodillas.", severity: "error", penalty: 22, body_groups: ["tronco", "muslo"], comp: { glutes: -0.22 } });
    if (botH > botMax) f.push({ code: "ht_shallow_rom", title_es: "Descenso corto", detail_es: `La cadera solo cerró hasta ${Math.round(botH)}° abajo (ideal ~90°–110°).`, cue_es: "Controla la bajada un poco más para estirar el glúteo antes de volver a subir.", severity: "warning", penalty: 12, body_groups: ["muslo"] });
    if (shinP > shinMax) f.push({ code: "ht_shin_tilt", title_es: "Espinillas inclinadas en el bloqueo", detail_es: `Inclinación tibial de ${Math.round(shinP)}° arriba (ideal ≤ 18°).`, cue_es: "Ajusta la distancia de los pies para que queden debajo de las rodillas (90°) arriba.", severity: "warning", penalty: 10, body_groups: ["pantorrilla"], comp: { hamstrings: 0.25 } });
    if (maxT > maxTorso) f.push({ code: "ht_hyperextend", title_es: "Posible hiperextensión lumbar", detail_es: `La cadera subió por encima de la línea de hombros (tronco ${Math.round(maxT)}°).`, cue_es: "Haz retroversión pélvica arriba y evita arquear la lumbar.", severity: "warning", penalty: 12, body_groups: ["tronco"], comp: { lower_back: 0.35 } });
    if (r.eccentric_s < minEcc) f.push({ code: "ht_fast_drop", title_es: "Descenso demasiado rápido", detail_es: `Bajada de ${r.eccentric_s}s; controla para evitar rebote.`, cue_es: "Baja la cadera de forma controlada durante 1,2–2,5 s.", severity: "warning", penalty: 8, body_groups: [] });
    return f;
  };
}

function makeRaiseCheck(p = {}) {
  const shortPeak = p.shortPeak ?? 70;
  const tooHigh = p.tooHigh ?? 115;
  const maxSwing = p.maxSwing ?? 12;
  const checkElbowBend = p.checkElbowBend ?? false;
  return (r, frames) => {
    const f = [];
    const tv = frames.map((x) => x.angles.torso_tilt);
    const swing = Math.max(...tv) - Math.min(...tv);
    if (r.peak_angle < shortPeak) f.push({ code: "raise_short", title_es: "Elevación corta", detail_es: `Ángulo máximo de hombro: ${Math.round(r.peak_angle)}°.`, cue_es: "Sube hasta la línea horizontal de los hombros.", severity: "warning", penalty: 14, body_groups: ["brazo"] });
    else if (r.peak_angle > tooHigh) f.push({ code: "raise_too_high", title_es: "Elevación excesiva", detail_es: `Subiste hasta ${Math.round(r.peak_angle)}°.`, cue_es: "Frena a la altura del hombro para mantener tensión en el deltoides.", severity: "warning", penalty: 10, body_groups: ["brazo"], comp: { traps: 0.35 } });
    if (swing > maxSwing) f.push({ code: "raise_swing", title_es: "Impulso con el tronco", detail_es: `Balanceo de ${Math.round(swing)}°.`, cue_es: "Reduce carga y controla subida y bajada.", severity: "error", penalty: 18, body_groups: ["tronco"], comp: { traps: 0.25 } });
    if (checkElbowBend && Math.min(...frames.map((x) => x.angles.elbow)) < 120) {
      f.push({ code: "raise_elbow_bend", title_es: "Demasiada flexión de codo", detail_es: `El codo cerró a ${Math.round(Math.min(...frames.map((x) => x.angles.elbow)))}°.`, cue_es: "Mantén los codos semiflexionados fijos (~150°–165°) durante todo el recorrido.", severity: "warning", penalty: 10, body_groups: ["antebrazo"] });
    }
    return f;
  };
}

function makeLegPressCheck(p = {}) {
  const shallow = p.shallow ?? 102;
  const maxLock = p.maxLock ?? 176;
  const minEcc = p.minEcc ?? 0.8;
  return (r, frames) => {
    const f = [];
    const peakK = r.peak_angle;
    const endK = Math.max(frames[0].angles.knee, frames[frames.length - 1].angles.knee);
    const hipVals = frames.map((x) => x.angles.hip);
    if (peakK > shallow) f.push({ code: "lp_shallow", title_es: "Recorrido corto en prensa", detail_es: `La rodilla solo cerró hasta ${Math.round(peakK)}° (ideal ≤ 90°).`, cue_es: "Baja la plataforma controladamente sin despegar el sacro del respaldo.", severity: "error", penalty: 22, body_groups: ["muslo", "pantorrilla"] });
    if (endK > maxLock) f.push({ code: "lp_hyper_lock", title_es: "Bloqueo total de rodillas", detail_es: `Extensión máxima de rodilla: ${Math.round(endK)}°.`, cue_es: "Frena justo antes del bloqueo completo para mantener tensión y proteger la articulación.", severity: "warning", penalty: 10, body_groups: ["pantorrilla"] });
    if (Math.min(...hipVals) < 42) f.push({ code: "lp_pelvis_tuck", title_es: "Posible despegue lumbar / butt wink", detail_es: `La cadera cerró hasta ${Math.round(Math.min(...hipVals))}°.`, cue_es: "No bajes más allá del punto donde el glúteo se levanta del respaldo.", severity: "warning", penalty: 14, body_groups: ["tronco"], comp: { lower_back: 0.35 } });
    if (r.eccentric_s < minEcc) f.push({ code: "lp_fast_drop", title_es: "Descenso muy rápido", detail_es: `Bajada de ${r.eccentric_s}s.`, cue_es: "Controla la bajada 1,5–2,5 s para aprovechar el estímulo.", severity: "warning", penalty: 8, body_groups: [] });
    return f;
  };
}

function makeLegExtCheck() {
  return (r, frames) => {
    const f = [];
    const botK = Math.min(frames[0].angles.knee, frames[frames.length - 1].angles.knee);
    const hipVals = frames.map((x) => x.angles.hip);
    if (r.peak_angle < 160) f.push({ code: "le_short_top", title_es: "Extensión incompleta arriba", detail_es: `Rodilla solo llegó a ${Math.round(r.peak_angle)}° (objetivo ≥ 168°).`, cue_es: "Aprieta el cuádriceps 1s arriba extendiendo por completo la pierna.", severity: "error", penalty: 20, body_groups: ["pantorrilla"] });
    if (botK > 108) f.push({ code: "le_short_bottom", title_es: "Flexión corta abajo", detail_es: `Solo cerraste hasta ${Math.round(botK)}°.`, cue_es: "Ajusta el rodillo y baja hasta ~90° para máximo estiramiento.", severity: "warning", penalty: 12, body_groups: ["muslo"] });
    if (Math.max(...hipVals) - Math.min(...hipVals) > 18) f.push({ code: "le_hip_lift", title_es: "Cadera/torso inestable", detail_es: `La cadera osciló ${Math.round(Math.max(...hipVals) - Math.min(...hipVals))}°.`, cue_es: "Agárrate fuerte a las asas y mantén el glúteo pegado al asiento.", severity: "warning", penalty: 10, body_groups: ["tronco"] });
    return f;
  };
}

function makeLegCurlCheck() {
  return (r, frames) => {
    const f = [];
    const startK = Math.max(frames[0].angles.knee, frames[frames.length - 1].angles.knee);
    const hipVals = frames.map((x) => x.angles.hip);
    if (r.peak_angle > 76) f.push({ code: "lc_short_curl", title_es: "Flexión femoral corta", detail_es: `La rodilla solo cerró hasta ${Math.round(r.peak_angle)}° (ideal ≤ 60°).`, cue_es: "Lleva los talones hasta el final del recorrido y sostén 1s.", severity: "error", penalty: 18, body_groups: ["pantorrilla"] });
    if (startK < 152) f.push({ code: "lc_short_ext", title_es: "Extensión incompleta", detail_es: `Solo abriste hasta ${Math.round(startK)}°.`, cue_es: "Controla el regreso hasta estirar casi por completo para trabajar el femoral.", severity: "warning", penalty: 10, body_groups: ["pantorrilla"] });
    if (Math.max(...hipVals) - Math.min(...hipVals) > 18) f.push({ code: "lc_hip_lift", title_es: "Compensación con cadera/lumbar", detail_es: `La cadera osciló ${Math.round(Math.max(...hipVals) - Math.min(...hipVals))}°.`, cue_es: "Mantén pelvis fija contra el asiento/banco y baja la carga si se despega.", severity: "warning", penalty: 12, body_groups: ["tronco"], comp: { lower_back: 0.3 } });
    return f;
  };
}

function makeTricepExtCheck(p = {}) {
  const lockout = p.lockout ?? 160;
  const stretchMax = p.stretchMax ?? 95;
  const maxUA = p.maxUA ?? 26;
  const isOverhead = p.isOverhead ?? false;
  return (r, frames) => {
    const f = [];
    const startE = Math.min(frames[0].angles.elbow, frames[frames.length - 1].angles.elbow);
    const tv = frames.map((x) => x.angles.torso_tilt);
    const swing = Math.max(...tv) - Math.min(...tv);
    if (r.peak_angle < lockout) f.push({ code: "tri_short_lockout", title_es: "Extensión incompleta de codo", detail_es: `Extensión máxima: ${Math.round(r.peak_angle)}° (objetivo ≥ 165°).`, cue_es: "Extiende por completo el codo apretando el tríceps al final.", severity: "error", penalty: 18, body_groups: ["antebrazo"] });
    if (startE > stretchMax) f.push({ code: "tri_short_stretch", title_es: "Estiramiento corto", detail_es: `Solo flexionaste hasta ${Math.round(startE)}°.`, cue_es: isOverhead ? "Deja bajar el antebrazo detrás de la cabeza para estirar la cabeza larga." : "Sube hasta ~80°–90° sin mover los hombros.", severity: "warning", penalty: 10, body_groups: ["antebrazo"] });
    if (!isOverhead) {
      const uaMax = Math.max(...frames.map((x) => x.angles.upper_arm_tilt));
      if (uaMax > maxUA) f.push({ code: "tri_elbow_drift", title_es: "Hombros/codos se balancean", detail_es: `El brazo se movió ${Math.round(uaMax)}° de la vertical.`, cue_es: "Pega los codos a las costillas y mueve solo los antebrazos.", severity: "warning", penalty: 14, body_groups: ["brazo"], comp: { front_delt: 0.25 } });
    }
    if (swing > 15) f.push({ code: "tri_swing", title_es: "Impulso con el torso", detail_es: `El tronco osciló ${Math.round(swing)}°.`, cue_es: "Activa el abdomen y reduce el peso para aislar el tríceps.", severity: "warning", penalty: 12, body_groups: ["tronco"], comp: { lower_back: 0.25 } });
    return f;
  };
}

function makeCalfCheck(p = {}) {
  const minRom = p.minRom ?? 22;
  const checkKneeStraight = p.checkKneeStraight ?? true;
  return (r, frames) => {
    const f = [];
    if (r.rom_deg < minRom) f.push({ code: "calf_short_rom", title_es: "Recorrido de tobillo corto", detail_es: `ROM de tobillo: ${Math.round(r.rom_deg)}° (objetivo ≥ ${minRom}°).`, cue_es: "Baja el talón buscando estiramiento y sube hasta puntillas con pausa de 1s.", severity: "error", penalty: 20, body_groups: ["pie", "pantorrilla"] });
    if (checkKneeStraight && Math.min(...frames.map((x) => x.angles.knee)) < 152) {
      f.push({ code: "calf_knee_bend", title_es: "Rodillas flexionadas (rebote)", detail_es: `La rodilla bajó a ${Math.round(Math.min(...frames.map((x) => x.angles.knee)))}°.`, cue_es: "Mantén las rodillas casi bloqueadas para enfocar el gastrocnemio sin rebotar.", severity: "warning", penalty: 12, body_groups: ["pantorrilla"] });
    }
    if (r.eccentric_s < 0.8) f.push({ code: "calf_bounce", title_es: "Rebote abajo (excéntrica rápida)", detail_es: `Bajada de ${r.eccentric_s}s.`, cue_es: "Haz una pausa de 1s abajo para eliminar el rebote del tendón de Aquiles.", severity: "warning", penalty: 10, body_groups: ["pie"] });
    return f;
  };
}

function makeDipsCheck(p = {}) {
  const shallow = p.shallow ?? 102;
  const isChest = p.isChest ?? false;
  return (r, frames) => {
    const f = [];
    const tMed = median(frames.map((x) => x.angles.torso_tilt));
    const endE = Math.max(frames[0].angles.elbow, frames[frames.length - 1].angles.elbow);
    if (r.peak_angle > shallow) f.push({ code: "dips_shallow", title_es: "Profundidad insuficiente", detail_es: `El codo solo cerró hasta ${Math.round(r.peak_angle)}° (ideal ~85°–95°).`, cue_es: "Baja controladamente hasta que el hombro alcance la altura del codo.", severity: "error", penalty: 20, body_groups: ["brazo", "antebrazo"] });
    if (endE < 156) f.push({ code: "dips_no_lockout", title_es: "Extensión final corta", detail_es: `Codos terminaron en ${Math.round(endE)}°.`, cue_es: "Completa el empuje arriba deprimiendo los hombros.", severity: "warning", penalty: 8, body_groups: ["brazo"] });
    if (isChest && tMed < 14) f.push({ code: "dips_too_upright", title_es: "Poco inclinado para pecho", detail_es: `Tronco casi vertical (${Math.round(tMed)}°); enfatiza más el tríceps.`, cue_es: "Inclina ligeramente el torso adelante (20°–35°) para cargar el pectoral.", severity: "warning", penalty: 8, body_groups: ["tronco"], comp: { triceps: 0.25 } });
    if (!isChest && tMed > 32) f.push({ code: "dips_too_leaned", title_es: "Muy inclinado para tríceps", detail_es: `Inclinación de ${Math.round(tMed)}°.`, cue_es: "Mantén el torso más erguido y codos pegados al cuerpo para aislar tríceps.", severity: "warning", penalty: 8, body_groups: ["tronco"], comp: { chest: 0.25 } });
    return f;
  };
}

function makePushupCheck(p = {}) {
  const shallow = p.shallow ?? 108;
  const minPlank = p.minPlank ?? 156;
  return (r, frames) => {
    const f = [];
    const minP = Math.min(...frames.map((x) => x.angles.plank));
    if (r.peak_angle > shallow) f.push({ code: "pushup_shallow", title_es: "Flexión corta", detail_es: `El codo solo llegó a ${Math.round(r.peak_angle)}°.`, cue_es: "Baja el pecho hasta quedar cerca del suelo.", severity: "error", penalty: 22, body_groups: ["brazo", "antebrazo"] });
    if (minP < minPlank) f.push({ code: "pushup_hip_sag", title_es: "Cadera caída o elevada", detail_es: `Alineación plancha mínima de ${Math.round(minP)}°.`, cue_es: "Aprieta abdomen y glúteos para formar una línea recta.", severity: "error", penalty: 20, body_groups: ["tronco"], comp: { lower_back: 0.35 } });
    return f;
  };
}

function makeCoreFlexCheck(p = {}) {
  const shortPeak = p.shortPeak ?? 110;
  const label = p.label ?? "abdomen";
  return (r, frames) => {
    const f = [];
    if (r.peak_angle > shortPeak) f.push({ code: "core_short_rom", title_es: "Flexión abdominal corta", detail_es: `La cadera/tronco solo cerró hasta ${Math.round(r.peak_angle)}°.`, cue_es: `Enrolla el ${label} acercando costillas hacia pelvis sin tirar con el cuello.`, severity: "warning", penalty: 14, body_groups: ["tronco"] });
    if (r.concentric_s < 0.45) f.push({ code: "core_momentum", title_es: "Demasiada inercia", detail_es: `Subida muy rápida (${r.concentric_s}s).`, cue_es: "Controla la subida y haz una pausa breve arriba exhalando.", severity: "warning", penalty: 10, body_groups: ["tronco"] });
    return f;
  };
}

function makeSimpleRomCheck(p = {}) {
  const minRom = p.minRom ?? 25;
  const maxSwing = p.maxSwing ?? 16;
  const prefix = p.prefix ?? "ex";
  const cueRom = p.cueRom ?? "Busca un recorrido completo y controlado con pausa breve en el pico.";
  return (r, frames) => {
    const f = [];
    const tv = frames.map((x) => x.angles.torso_tilt);
    const swing = Math.max(...tv) - Math.min(...tv);
    if (r.rom_deg < minRom) f.push({ code: `${prefix}_short_rom`, title_es: "Recorrido incompleto", detail_es: `Recorrido medio de ${Math.round(r.rom_deg)}° (objetivo ≥ ${minRom}°).`, cue_es: cueRom, severity: "warning", penalty: 16, body_groups: p.bodyGroups || ["brazo"] });
    if (maxSwing < 90 && swing > maxSwing) f.push({ code: `${prefix}_swing`, title_es: "Balanceo de tronco", detail_es: `El torso osciló ${Math.round(swing)}°.`, cue_es: "Estabiliza el abdomen y controla el movimiento sin inercia.", severity: "warning", penalty: 14, body_groups: ["tronco"], comp: { lower_back: 0.25 } });
    return f;
  };
}

// ---------- Biblioteca completa (65 ejercicios estilo VivaGym) ----------
const M = (muscle_id, name_es, role, w) => ({ muscle_id, name_es, role, w });

export const EXERCISES = {
  // ===== 1. PECHO =====
  bench_press: {
    id: "bench_press", name_es: "Press de banca con barra", group_es: "Pecho", category: "Empuje horizontal / Barra",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "forearm_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Verticalidad de antebrazo",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 82,
    ideal_sec_start: 5, ideal_sec_peak: 6, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Evalúa recorrido hasta el pecho, verticalidad de antebrazos y extensión final.",
    muscles: [M("chest", "Pectoral mayor", "primary", 1.0), M("triceps", "Tríceps", "secondary", 0.76), M("front_delt", "Deltoides anterior", "secondary", 0.72), M("core", "Core", "stabilizer", 0.3)],
    check: makePressCheck({ prefix: "bench" }),
  },
  db_bench_press: {
    id: "db_bench_press", name_es: "Press plano con mancuernas", group_es: "Pecho", category: "Empuje horizontal / Mancuernas",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "forearm_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Verticalidad de antebrazo",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 78,
    ideal_sec_start: 6, ideal_sec_peak: 8, min_rom: 36, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Mayor estiramiento pectoral y simetría bilateral; controla antebrazos y bloqueo.",
    muscles: [M("chest", "Pectoral mayor", "primary", 1.0), M("triceps", "Tríceps", "secondary", 0.7), M("front_delt", "Deltoides anterior", "secondary", 0.72), M("core", "Core", "stabilizer", 0.35)],
    check: makePressCheck({ shallow: 100, prefix: "dbb", cueLow: "Baja las mancuernas controladamente por fuera del pecho hasta ~80° de codo." }),
  },
  incline_bench_press: {
    id: "incline_bench_press", name_es: "Press inclinado con barra", group_es: "Pecho", category: "Empuje inclinado / Barra",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Ángulo de respaldo",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 82,
    ideal_sec_start: 48, ideal_sec_peak: 48, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Enfatiza el haz clavicular (pecho superior); evalúa profundidad, antebrazo e inclinación del banco.",
    muscles: [M("chest", "Pectoral superior", "primary", 1.0), M("front_delt", "Deltoides anterior", "secondary", 0.8), M("triceps", "Tríceps", "secondary", 0.72), M("core", "Core", "stabilizer", 0.3)],
    check: makePressCheck({ prefix: "incb", minTorso: 24, cueLow: "Baja la barra hasta la parte alta del pecho con los antebrazos verticales." }),
  },
  incline_db_press: {
    id: "incline_db_press", name_es: "Press inclinado con mancuernas", group_es: "Pecho", category: "Empuje inclinado / Mancuernas",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Ángulo de respaldo",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 78,
    ideal_sec_start: 48, ideal_sec_peak: 48, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Pectoral superior con mancuernas (banco 30°–45°); controla recorrido completo, antebrazos y simetría.",
    muscles: [M("chest", "Pectoral superior", "primary", 1.0), M("front_delt", "Deltoides anterior", "secondary", 0.78), M("triceps", "Tríceps", "secondary", 0.68), M("core", "Core", "stabilizer", 0.3)],
    check: makePressCheck({ shallow: 100, prefix: "incdb", minTorso: 24, cueLow: "Baja las mancuernas hasta el nivel clavicular/pecho alto sin abrir en exceso los codos." }),
  },
  decline_bench_press: {
    id: "decline_bench_press", name_es: "Press declinado", group_es: "Pecho", category: "Empuje declinado / Barra o máquina",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "forearm_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Verticalidad de antebrazo",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 84,
    ideal_sec_start: 6, ideal_sec_peak: 8, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Enfatiza pectoral inferior; evalúa recorrido completo y control sin rebotar abajo.",
    muscles: [M("chest", "Pectoral inferior", "primary", 1.0), M("triceps", "Tríceps", "secondary", 0.78), M("front_delt", "Deltoides anterior", "secondary", 0.58)],
    check: makePressCheck({ prefix: "decb", cueLow: "Desciende hasta la parte baja del pecho y empuja sin perder control escapular." }),
  },
  chest_press_machine: {
    id: "chest_press_machine", name_es: "Press de pecho en máquina", group_es: "Pecho", category: "Empuje horizontal / Máquina",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Estabilidad de espalda",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 82,
    ideal_sec_start: 10, ideal_sec_peak: 10, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Trayectoria guiada convergente; vigila estiramiento atrás, bloqueo suave y espalda pegada al respaldo.",
    muscles: [M("chest", "Pectoral mayor", "primary", 1.0), M("triceps", "Tríceps", "secondary", 0.74), M("front_delt", "Deltoides anterior", "secondary", 0.68)],
    check: makePressCheck({ prefix: "cpm", maxForearm: 95, maxSwing: 16, cueLow: "Deja retroceder las asas hasta sentir estiramiento sin despegar los hombros del respaldo." }),
  },
  chest_fly: {
    id: "chest_fly", name_es: "Aperturas / Cruces en polea / Pec deck", group_es: "Pecho", category: "Aislamiento / Pectoral",
    recommended_view: "frontal o 45°", primary_angle: "shoulder", secondary_angle: "elbow",
    primary_label_es: "Abertura de hombro", secondary_label_es: "Flexión de codo fija",
    phase_direction: "decreasing", start_angle_ideal: 88, peak_angle_ideal: 28,
    ideal_sec_start: 155, ideal_sec_peak: 155, min_rom: 26, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Evalúa amplitud de aducción horizontal manteniendo codos semiflexionados y torso estable.",
    muscles: [M("chest", "Pectoral mayor", "primary", 1.0), M("front_delt", "Deltoides anterior", "secondary", 0.55), M("biceps", "Bíceps (estabilizador)", "stabilizer", 0.25)],
    check: makeSimpleRomCheck({ minRom: 26, maxSwing: 14, prefix: "fly", bodyGroups: ["brazo"], cueRom: "Abre controladamente hasta la línea del torso y cierra apretando el pecho con codos semiflexionados." }),
  },
  pushup: {
    id: "pushup", name_es: "Flexiones", group_es: "Pecho", category: "Empuje / Peso corporal",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "plank",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Alineación plancha",
    phase_direction: "decreasing", start_angle_ideal: 170, peak_angle_ideal: 86,
    ideal_sec_start: 176, ideal_sec_peak: 174, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Analiza profundidad del pecho y alineación recta hombro–cadera–tobillo.",
    muscles: [M("chest", "Pectoral mayor", "primary", 1.0), M("triceps", "Tríceps", "secondary", 0.8), M("front_delt", "Deltoides anterior", "secondary", 0.68), M("core", "Core / Abdomen", "stabilizer", 0.68)],
    check: makePushupCheck(),
  },
  dips_chest: {
    id: "dips_chest", name_es: "Fondos en paralelas (pecho)", group_es: "Pecho", category: "Empuje vertical / Peso corporal",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Inclinación de torso",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 86,
    ideal_sec_start: 22, ideal_sec_peak: 28, min_rom: 34, overlay_mode: "upper", vel_track: "hip_y",
    description_es: "Fondos inclinados adelante para énfasis pectoral; controla profundidad y estabilidad escapular.",
    muscles: [M("chest", "Pectoral inferior", "primary", 1.0), M("triceps", "Tríceps", "secondary", 0.78), M("front_delt", "Deltoides anterior", "secondary", 0.72), M("core", "Core", "stabilizer", 0.35)],
    check: makeDipsCheck({ isChest: true }),
  },

  // ===== 2. ESPALDA =====
  pullup: {
    id: "pullup", name_es: "Dominadas / Jalón al pecho", group_es: "Espalda", category: "Tirón vertical / Espalda",
    recommended_view: "frontal o posterior", primary_angle: "elbow", secondary_angle: "shoulder",
    primary_label_es: "Flexión de codo", secondary_label_es: "Ángulo de hombro",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 60,
    ideal_sec_start: 165, ideal_sec_peak: 58, min_rom: 40, overlay_mode: "upper", vel_track: "hip_y",
    auto_detect: true,
    description_es: "Mide extensión completa abajo y altura del tirón hasta barbilla/clavícula.",
    muscles: [M("lats", "Dorsal ancho", "primary", 1.0), M("upper_back", "Espalda media", "secondary", 0.78), M("biceps", "Bíceps", "secondary", 0.76), M("forearms", "Antebrazo", "stabilizer", 0.55), M("core", "Core", "stabilizer", 0.4)],
    check: makePullupCheck(),
  },
  lat_pulldown_close: {
    id: "lat_pulldown_close", name_es: "Jalón agarre estrecho / neutro", group_es: "Espalda", category: "Tirón vertical / Polea",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "shoulder",
    primary_label_es: "Flexión de codo", secondary_label_es: "Extensión de hombro",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 62,
    ideal_sec_start: 160, ideal_sec_peak: 42, min_rom: 38, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Mayor recorrido de extensión de hombro para el dorsal; evita balancear la espalda atrás.",
    muscles: [M("lats", "Dorsal ancho", "primary", 1.0), M("biceps", "Bíceps / Braquial", "secondary", 0.78), M("upper_back", "Espalda media", "secondary", 0.68), M("forearms", "Antebrazo", "stabilizer", 0.5)],
    check: makeRowCheck({ shortPull: 88, shortStretch: 148, maxSwing: 18, prefix: "latc" }),
  },
  row: {
    id: "row", name_es: "Remo inclinado con barra", group_es: "Espalda", category: "Tirón horizontal / Barra",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Estabilidad de tronco",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 74,
    ideal_sec_start: 50, ideal_sec_peak: 48, min_rom: 35, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Evalúa tirón completo, retracción escapular y estabilidad lumbar.",
    muscles: [M("lats", "Dorsal ancho", "primary", 1.0), M("upper_back", "Espalda media", "primary", 0.9), M("rear_delt", "Deltoides posterior", "secondary", 0.68), M("biceps", "Bíceps", "secondary", 0.62), M("lower_back", "Erectores espinales", "stabilizer", 0.55)],
    check: makeRowCheck({ minTorso: 28, maxSwing: 16, prefix: "row" }),
  },
  cable_row: {
    id: "cable_row", name_es: "Remo en polea baja (Gironda)", group_es: "Espalda", category: "Tirón horizontal / Polea",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "shoulder",
    primary_label_es: "Flexión de codo", secondary_label_es: "Extensión de hombro",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 74,
    ideal_sec_start: 78, ideal_sec_peak: 16, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_xy",
    auto_detect: true,
    description_es: "Evalúa recorrido horizontal del tirón, retracción del codo atrás, extensión frontal y control del balanceo.",
    muscles: [M("lats", "Dorsal ancho", "primary", 1.0), M("upper_back", "Romboides / Espalda media", "primary", 0.92), M("rear_delt", "Deltoides posterior", "secondary", 0.72), M("biceps", "Bíceps", "secondary", 0.6), M("forearms", "Antebrazo", "stabilizer", 0.45), M("core", "Core", "stabilizer", 0.35)],
    check: makeRowCheck({ minShCheck: 46, maxSwing: 20, prefix: "crow" }),
  },
  machine_row: {
    id: "machine_row", name_es: "Remo en máquina (pecho apoyado)", group_es: "Espalda", category: "Tirón horizontal / Máquina",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "shoulder",
    primary_label_es: "Flexión de codo", secondary_label_es: "Extensión de hombro",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 74,
    ideal_sec_start: 75, ideal_sec_peak: 18, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Aísla dorsal y espalda media sin carga lumbar; controla retracción escapular y estiramiento.",
    muscles: [M("lats", "Dorsal ancho", "primary", 0.96), M("upper_back", "Romboides / Espalda media", "primary", 1.0), M("rear_delt", "Deltoides posterior", "secondary", 0.75), M("biceps", "Bíceps", "secondary", 0.58)],
    check: makeRowCheck({ minShCheck: 48, maxSwing: 14, prefix: "mrow" }),
  },
  tbar_row: {
    id: "tbar_row", name_es: "Remo en punta (T-Bar)", group_es: "Espalda", category: "Tirón horizontal / Barra",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Estabilidad de tronco",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 72,
    ideal_sec_start: 46, ideal_sec_peak: 44, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Gran estímulo de densidad de espalda media y dorsal manteniendo la bisagra estable.",
    muscles: [M("upper_back", "Espalda media / Romboides", "primary", 1.0), M("lats", "Dorsal ancho", "primary", 0.92), M("rear_delt", "Deltoides posterior", "secondary", 0.65), M("biceps", "Bíceps", "secondary", 0.62), M("lower_back", "Erectores espinales", "stabilizer", 0.6)],
    check: makeRowCheck({ minTorso: 26, maxSwing: 16, prefix: "tbar" }),
  },
  db_row: {
    id: "db_row", name_es: "Remo unilateral con mancuerna", group_es: "Espalda", category: "Tirón horizontal / Mancuerna",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "shoulder",
    primary_label_es: "Flexión de codo", secondary_label_es: "Extensión de hombro",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 74,
    ideal_sec_start: 70, ideal_sec_peak: 20, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Trabajo unilateral de dorsal llevando la mancuerna en arco hacia la cadera sin rotar el tronco.",
    muscles: [M("lats", "Dorsal ancho", "primary", 1.0), M("upper_back", "Espalda media", "primary", 0.85), M("rear_delt", "Deltoides posterior", "secondary", 0.62), M("biceps", "Bíceps", "secondary", 0.58), M("core", "Core (anti-rotación)", "stabilizer", 0.45)],
    check: makeRowCheck({ maxSwing: 14, prefix: "dbrow" }),
  },
  straight_arm_pulldown: {
    id: "straight_arm_pulldown", name_es: "Pullover en polea alta", group_es: "Espalda", category: "Aislamiento / Dorsal",
    recommended_view: "lateral", primary_angle: "shoulder", secondary_angle: "elbow",
    primary_label_es: "Extensión de hombro", secondary_label_es: "Estabilidad de codo",
    phase_direction: "decreasing", start_angle_ideal: 132, peak_angle_ideal: 20,
    ideal_sec_start: 162, ideal_sec_peak: 165, min_rom: 36, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Aísla el dorsal con brazos casi rectos llevando la barra o cuerda hacia los muslos.",
    muscles: [M("lats", "Dorsal ancho", "primary", 1.0), M("triceps", "Tríceps (cabeza larga)", "secondary", 0.48), M("core", "Core", "stabilizer", 0.45)],
    check: makeSimpleRomCheck({ minRom: 36, maxSwing: 16, prefix: "sap", bodyGroups: ["brazo"], cueRom: "Extiende el hombro llevando la cuerda hasta los muslos con codos fijos." }),
  },
  face_pull: {
    id: "face_pull", name_es: "Face pull en polea", group_es: "Espalda", category: "Salud de hombro / Polea",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "shoulder",
    primary_label_es: "Flexión de codo", secondary_label_es: "Altura de hombro",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 68,
    ideal_sec_start: 88, ideal_sec_peak: 86, min_rom: 32, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Fortalece deltoides posterior, trapecio medio y manguito rotador tirando hacia la frente.",
    muscles: [M("rear_delt", "Deltoides posterior", "primary", 1.0), M("upper_back", "Espalda media / Romboides", "primary", 0.9), M("traps", "Trapecio", "secondary", 0.65), M("core", "Core", "stabilizer", 0.35)],
    check: makeRowCheck({ shortPull: 92, maxSwing: 15, prefix: "fp" }),
  },
  back_extension: {
    id: "back_extension", name_es: "Hiperextensiones lumbares (45°)", group_es: "Espalda", category: "Cadena posterior / Banco",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de cadera", secondary_label_es: "Inclinación de tronco",
    phase_direction: "increasing", start_angle_ideal: 105, peak_angle_ideal: 178,
    ideal_sec_start: 118, ideal_sec_peak: 46, min_rom: 30, overlay_mode: "lower", vel_track: "sh_y",
    description_es: "Fortalece erectores, glúteo e isquios; evita hiperextender la columna arriba.",
    muscles: [M("lower_back", "Erectores espinales", "primary", 1.0), M("glutes", "Glúteo mayor", "primary", 0.88), M("hamstrings", "Isquiotibiales", "secondary", 0.72)],
    check: (r, frames) => {
      const f = [];
      if (r.peak_angle < 162) f.push({ code: "be_short_top", title_es: "Extensión corta arriba", detail_es: `Cadera solo llegó a ${Math.round(r.peak_angle)}°.`, cue_es: "Sube hasta alinear torso y piernas apretando glúteos.", severity: "warning", penalty: 14, body_groups: ["tronco"] });
      if (Math.min(...frames.map((x) => x.angles.torso_tilt)) < 25) f.push({ code: "be_hyperext", title_es: "Posible hiperextensión lumbar", detail_es: "El torso sobrepasó la línea neutra de las piernas.", cue_es: "Detente al alinear hombros, cadera y tobillos.", severity: "warning", penalty: 14, body_groups: ["tronco"], comp: { lower_back: 0.4 } });
      return f;
    },
  },

  // ===== 3. PIERNA · CUÁDRICEPS =====
  squat: {
    id: "squat", name_es: "Sentadilla libre con barra", group_es: "Pierna · Cuádriceps", category: "Pierna / Compuesto",
    recommended_view: "lateral o 45°", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de rodilla", secondary_label_es: "Inclinación de tronco",
    phase_direction: "decreasing", start_angle_ideal: 172, peak_angle_ideal: 86,
    ideal_sec_start: 8, ideal_sec_peak: 32, min_rom: 32, overlay_mode: "lower", vel_track: "hip_y",
    auto_detect: true,
    description_es: "Evalúa profundidad (paralela), alineación de rodillas, inclinación del tronco y ritmo.",
    muscles: [M("quads", "Cuádriceps", "primary", 1.0), M("glutes", "Glúteo mayor", "primary", 0.9), M("hamstrings", "Isquiotibiales", "secondary", 0.55), M("core", "Core / Abdomen", "stabilizer", 0.5), M("lower_back", "Erectores espinales", "stabilizer", 0.45), M("calves", "Gemelos", "secondary", 0.35)],
    check: makeSquatCheck(),
  },
  front_squat: {
    id: "front_squat", name_es: "Sentadilla frontal", group_es: "Pierna · Cuádriceps", category: "Pierna / Barra frontal",
    recommended_view: "lateral o 45°", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de rodilla", secondary_label_es: "Verticalidad de tronco",
    phase_direction: "decreasing", start_angle_ideal: 172, peak_angle_ideal: 82,
    ideal_sec_start: 6, ideal_sec_peak: 20, min_rom: 32, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Mayor demanda de cuádriceps y torso vertical; controla que los codos no caigan.",
    muscles: [M("quads", "Cuádriceps", "primary", 1.0), M("glutes", "Glúteo mayor", "secondary", 0.78), M("core", "Core / Abdomen", "stabilizer", 0.72), M("upper_back", "Espalda alta", "stabilizer", 0.58)],
    check: makeSquatCheck({ maxTorsoErr: 34, maxTorsoWarn: 26, hipsRiseThr: 8.5 }),
  },
  goblet_squat: {
    id: "goblet_squat", name_es: "Sentadilla goblet", group_es: "Pierna · Cuádriceps", category: "Pierna / Mancuerna o pesa rusa",
    recommended_view: "lateral o 45°", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de rodilla", secondary_label_es: "Verticalidad de tronco",
    phase_direction: "decreasing", start_angle_ideal: 172, peak_angle_ideal: 82,
    ideal_sec_start: 6, ideal_sec_peak: 22, min_rom: 32, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Ideal para profundidad limpia manteniendo el pecho alto y la carga pegada al esternón.",
    muscles: [M("quads", "Cuádriceps", "primary", 0.96), M("glutes", "Glúteo mayor", "primary", 0.86), M("core", "Core", "stabilizer", 0.58), M("upper_back", "Espalda alta", "stabilizer", 0.35)],
    check: makeSquatCheck({ maxTorsoErr: 38, maxTorsoWarn: 30, barDrift: false }),
  },
  smith_squat: {
    id: "smith_squat", name_es: "Sentadilla en multipower (Smith)", group_es: "Pierna · Cuádriceps", category: "Pierna / Guiada",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de rodilla", secondary_label_es: "Inclinación de tronco",
    phase_direction: "decreasing", start_angle_ideal: 172, peak_angle_ideal: 84,
    ideal_sec_start: 6, ideal_sec_peak: 24, min_rom: 32, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Barra guiada para maximizar estímulo en cuádriceps con estabilidad extra.",
    muscles: [M("quads", "Cuádriceps", "primary", 1.0), M("glutes", "Glúteo mayor", "primary", 0.84), M("hamstrings", "Isquiotibiales", "secondary", 0.45), M("core", "Core", "stabilizer", 0.35)],
    check: makeSquatCheck({ maxTorsoErr: 42, maxTorsoWarn: 34, barDrift: false }),
  },
  hack_squat: {
    id: "hack_squat", name_es: "Sentadilla Hack (Jaca)", group_es: "Pierna · Cuádriceps", category: "Pierna / Máquina",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de rodilla", secondary_label_es: "Ángulo de espalda",
    phase_direction: "decreasing", start_angle_ideal: 170, peak_angle_ideal: 80,
    ideal_sec_start: 28, ideal_sec_peak: 28, min_rom: 32, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Aislamiento potente de cuádriceps en máquina; vigila profundidad y espalda apoyada.",
    muscles: [M("quads", "Cuádriceps", "primary", 1.0), M("glutes", "Glúteo mayor", "secondary", 0.72), M("calves", "Gemelos", "stabilizer", 0.3)],
    check: makeSquatCheck({ shallow: 104, borderline: 92, maxTorsoErr: 60, maxTorsoWarn: 52, allowValgus: false, barDrift: false }),
  },
  leg_press: {
    id: "leg_press", name_es: "Prensa de piernas (45° / horizontal)", group_es: "Pierna · Cuádriceps", category: "Pierna / Máquina",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "hip",
    primary_label_es: "Ángulo de rodilla", secondary_label_es: "Ángulo de cadera",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 84,
    ideal_sec_start: 112, ideal_sec_peak: 58, min_rom: 34, overlay_mode: "lower", vel_track: "knee_y",
    auto_detect: true,
    description_es: "Evalúa profundidad de rodilla, bloqueo seguro (sin hiperextender) y que el glúteo no se despegue del respaldo.",
    muscles: [M("quads", "Cuádriceps", "primary", 1.0), M("glutes", "Glúteo mayor", "primary", 0.85), M("hamstrings", "Isquiotibiales", "secondary", 0.5), M("calves", "Gemelos", "stabilizer", 0.3)],
    check: makeLegPressCheck(),
  },
  leg_extension: {
    id: "leg_extension", name_es: "Extensión de cuádriceps en máquina", group_es: "Pierna · Cuádriceps", category: "Aislamiento / Máquina",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "hip",
    primary_label_es: "Extensión de rodilla", secondary_label_es: "Estabilidad de cadera",
    phase_direction: "increasing", start_angle_ideal: 92, peak_angle_ideal: 174,
    ideal_sec_start: 96, ideal_sec_peak: 96, min_rom: 32, overlay_mode: "lower", vel_track: "ankle_y",
    auto_detect: true,
    description_es: "Aísla los cuatro vientres del cuádriceps; evalúa extensión completa arriba y cadera fija.",
    muscles: [M("quads", "Cuádriceps", "primary", 1.0)],
    check: makeLegExtCheck(),
  },
  lunge: {
    id: "lunge", name_es: "Zancadas / Estocadas", group_es: "Pierna · Cuádriceps", category: "Pierna / Unilateral",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo rodilla delantera", secondary_label_es: "Verticalidad de tronco",
    phase_direction: "decreasing", start_angle_ideal: 172, peak_angle_ideal: 90,
    ideal_sec_start: 6, ideal_sec_peak: 14, min_rom: 32, overlay_mode: "lower", vel_track: "hip_y",
    auto_detect: true,
    description_es: "Mide profundidad de la rodilla delantera y estabilidad del tronco.",
    muscles: [M("quads", "Cuádriceps", "primary", 0.96), M("glutes", "Glúteo mayor", "primary", 0.94), M("hamstrings", "Isquiotibiales", "secondary", 0.58), M("core", "Core", "stabilizer", 0.45)],
    check: makeLungeCheck(),
  },
  bulgarian_split_squat: {
    id: "bulgarian_split_squat", name_es: "Sentadilla búlgara", group_es: "Pierna · Cuádriceps", category: "Pierna / Unilateral",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Rodilla delantera", secondary_label_es: "Inclinación de tronco",
    phase_direction: "decreasing", start_angle_ideal: 170, peak_angle_ideal: 88,
    ideal_sec_start: 10, ideal_sec_peak: 22, min_rom: 32, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Gran estímulo unilateral para glúteo y cuádriceps; vigila profundidad y estabilidad de cadera.",
    muscles: [M("glutes", "Glúteo mayor", "primary", 0.98), M("quads", "Cuádriceps", "primary", 0.95), M("hamstrings", "Isquiotibiales", "secondary", 0.58), M("core", "Core", "stabilizer", 0.52)],
    check: makeLungeCheck({ maxTorso: 34 }),
  },
  step_up: {
    id: "step_up", name_es: "Subida al cajón (Step-up)", group_es: "Pierna · Cuádriceps", category: "Pierna / Unilateral",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de rodilla", secondary_label_es: "Inclinación de tronco",
    phase_direction: "increasing", start_angle_ideal: 92, peak_angle_ideal: 172,
    ideal_sec_start: 22, ideal_sec_peak: 8, min_rom: 30, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Controla la subida desde la pierna de arriba evitando impulsarte con la de abajo.",
    muscles: [M("quads", "Cuádriceps", "primary", 0.92), M("glutes", "Glúteo mayor", "primary", 0.96), M("hamstrings", "Isquiotibiales", "secondary", 0.5), M("core", "Core", "stabilizer", 0.45)],
    check: makeSimpleRomCheck({ minRom: 36, maxSwing: 26, prefix: "step", bodyGroups: ["muslo", "pantorrilla"], cueRom: "Extiende por completo cadera y rodilla arriba bajando con control." }),
  },

  // ===== 4. PIERNA · FEMORAL Y GLÚTEO =====
  deadlift: {
    id: "deadlift", name_es: "Peso muerto convencional / sumo", group_es: "Pierna · Femoral y Glúteo", category: "Cadena posterior / Barra",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de cadera", secondary_label_es: "Inclinación de espalda",
    phase_direction: "decreasing", start_angle_ideal: 174, peak_angle_ideal: 74,
    ideal_sec_start: 6, ideal_sec_peak: 58, min_rom: 34, overlay_mode: "lower", vel_track: "hip_y",
    auto_detect: true,
    description_es: "Evalúa bisagra de cadera, ángulo del tronco y bloqueo completo.",
    muscles: [M("glutes", "Glúteo mayor", "primary", 1.0), M("hamstrings", "Isquiotibiales", "primary", 0.95), M("lower_back", "Erectores espinales", "primary", 0.85), M("lats", "Dorsal ancho", "stabilizer", 0.55), M("traps", "Trapecio", "secondary", 0.5), M("forearms", "Antebrazo", "stabilizer", 0.45)],
    check: makeHingeCheck({ prefix: "dl" }),
  },
  rdl: {
    id: "rdl", name_es: "Peso muerto rumano (RDL)", group_es: "Pierna · Femoral y Glúteo", category: "Cadena posterior / Barra o mancuernas",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Bisagra de cadera", secondary_label_es: "Inclinación de espalda",
    phase_direction: "decreasing", start_angle_ideal: 174, peak_angle_ideal: 78,
    ideal_sec_start: 6, ideal_sec_peak: 68, min_rom: 34, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Enfatiza estiramiento de isquios y glúteo manteniendo rodillas semirrígidas y espalda neutra.",
    muscles: [M("hamstrings", "Isquiotibiales", "primary", 1.0), M("glutes", "Glúteo mayor", "primary", 0.96), M("lower_back", "Erectores espinales", "secondary", 0.72), M("forearms", "Antebrazo", "stabilizer", 0.48), M("lats", "Dorsal ancho", "stabilizer", 0.45)],
    check: makeHingeCheck({ maxTorso: 84, maxKneeBend: 132, prefix: "rdl" }),
  },
  hip_thrust: {
    id: "hip_thrust", name_es: "Hip thrust (barra / máquina)", group_es: "Pierna · Femoral y Glúteo", category: "Glúteo / Empuje de cadera",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de cadera", secondary_label_es: "Inclinación de tronco",
    phase_direction: "increasing", start_angle_ideal: 94, peak_angle_ideal: 178,
    ideal_sec_start: 46, ideal_sec_peak: 90, min_rom: 26, overlay_mode: "lower", vel_track: "hip_y",
    auto_detect: true,
    description_es: "Evalúa extensión/bloqueo de cadera arriba, descenso controlado, verticalidad de espinillas y control lumbar.",
    muscles: [M("glutes", "Glúteo mayor", "primary", 1.0), M("hamstrings", "Isquiotibiales", "secondary", 0.68), M("quads", "Cuádriceps", "secondary", 0.42), M("core", "Core / Abdomen", "stabilizer", 0.5), M("lower_back", "Erectores espinales", "stabilizer", 0.4)],
    check: makeHipThrustCheck(),
  },
  glute_bridge: {
    id: "glute_bridge", name_es: "Puente de glúteo", group_es: "Pierna · Femoral y Glúteo", category: "Glúteo / Suelo o banco",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de cadera", secondary_label_es: "Inclinación de tronco",
    phase_direction: "increasing", start_angle_ideal: 112, peak_angle_ideal: 178,
    ideal_sec_start: 68, ideal_sec_peak: 86, min_rom: 24, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Versión en suelo con menor recorrido que el hip thrust; busca retroversión pélvica arriba.",
    muscles: [M("glutes", "Glúteo mayor", "primary", 1.0), M("hamstrings", "Isquiotibiales", "secondary", 0.62), M("core", "Core", "stabilizer", 0.48)],
    check: makeHipThrustCheck({ botMax: 138 }),
  },
  leg_curl_seated: {
    id: "leg_curl_seated", name_es: "Curl femoral sentado", group_es: "Pierna · Femoral y Glúteo", category: "Aislamiento / Máquina",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "hip",
    primary_label_es: "Flexión de rodilla", secondary_label_es: "Estabilidad de cadera",
    phase_direction: "decreasing", start_angle_ideal: 172, peak_angle_ideal: 62,
    ideal_sec_start: 88, ideal_sec_peak: 88, min_rom: 34, overlay_mode: "lower", vel_track: "ankle_y",
    description_es: "Trabaja isquiotibiales en posición elongada; controla flexión completa y pelvis fija.",
    muscles: [M("hamstrings", "Isquiotibiales", "primary", 1.0), M("calves", "Gemelos", "secondary", 0.32)],
    check: makeLegCurlCheck(),
  },
  leg_curl_lying: {
    id: "leg_curl_lying", name_es: "Curl femoral tumbado", group_es: "Pierna · Femoral y Glúteo", category: "Aislamiento / Máquina",
    recommended_view: "lateral", primary_angle: "knee", secondary_angle: "hip",
    primary_label_es: "Flexión de rodilla", secondary_label_es: "Estabilidad pélvica",
    phase_direction: "decreasing", start_angle_ideal: 174, peak_angle_ideal: 58,
    ideal_sec_start: 172, ideal_sec_peak: 172, min_rom: 34, overlay_mode: "lower", vel_track: "ankle_y",
    description_es: "Evita arquear la lumbar o despegar la cadera del banco al flexionar los talones.",
    muscles: [M("hamstrings", "Isquiotibiales", "primary", 1.0), M("calves", "Gemelos", "secondary", 0.35), M("glutes", "Glúteo (estabilizador)", "stabilizer", 0.25)],
    check: makeLegCurlCheck(),
  },
  cable_kickback: {
    id: "cable_kickback", name_es: "Patada de glúteo en polea", group_es: "Pierna · Femoral y Glúteo", category: "Glúteo / Polea",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de cadera", secondary_label_es: "Estabilidad lumbar",
    phase_direction: "increasing", start_angle_ideal: 145, peak_angle_ideal: 180,
    ideal_sec_start: 28, ideal_sec_peak: 28, min_rom: 18, overlay_mode: "lower", vel_track: "ankle_y",
    description_es: "Aísla el glúteo mayor extendiendo la pierna atrás sin arquear la espalda baja.",
    muscles: [M("glutes", "Glúteo mayor", "primary", 1.0), M("hamstrings", "Isquiotibiales", "secondary", 0.55), M("core", "Core", "stabilizer", 0.4)],
    check: makeSimpleRomCheck({ minRom: 20, maxSwing: 14, prefix: "kick", bodyGroups: ["muslo"], cueRom: "Extiende la pierna atrás contrayendo el glúteo sin balancear la zona lumbar." }),
  },
  hip_abduction: {
    id: "hip_abduction", name_es: "Abductores en máquina (glúteo medio)", group_es: "Pierna · Femoral y Glúteo", category: "Glúteo / Máquina",
    recommended_view: "frontal", primary_angle: "knee_to_ankle_ratio", secondary_angle: "torso_tilt",
    primary_label_es: "Apertura de piernas", secondary_label_es: "Estabilidad de tronco",
    phase_direction: "increasing", start_angle_ideal: 0.75, peak_angle_ideal: 1.55,
    ideal_sec_start: 10, ideal_sec_peak: 15, min_rom: 0.22, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Vista frontal recomendada: evalúa apertura controlada y estabilidad del torso.",
    muscles: [M("glutes", "Glúteo medio / menor", "primary", 1.0), M("core", "Core", "stabilizer", 0.28)],
    check: makeSimpleRomCheck({ minRom: 0.22, maxSwing: 16, prefix: "abd", bodyGroups: ["muslo"], cueRom: "Abre controladamente hasta el máximo cómodo y sostén 1s." }),
  },
  hip_adduction: {
    id: "hip_adduction", name_es: "Aductores en máquina", group_es: "Pierna · Femoral y Glúteo", category: "Pierna / Máquina",
    recommended_view: "frontal", primary_angle: "knee_to_ankle_ratio", secondary_angle: "torso_tilt",
    primary_label_es: "Cierre de piernas", secondary_label_es: "Estabilidad de tronco",
    phase_direction: "decreasing", start_angle_ideal: 1.55, peak_angle_ideal: 0.78,
    ideal_sec_start: 8, ideal_sec_peak: 8, min_rom: 0.22, overlay_mode: "lower", vel_track: "hip_y",
    description_es: "Vista frontal recomendada: evalúa recorrido completo y control en la apertura excéntrica.",
    muscles: [M("quads", "Aductores / Muslo interno", "primary", 0.92), M("glutes", "Glúteo (estabilizador)", "stabilizer", 0.25)],
    check: makeSimpleRomCheck({ minRom: 0.22, maxSwing: 14, prefix: "add", bodyGroups: ["muslo"], cueRom: "Controla la apertura excéntrica y cierra sin golpear las placas." }),
  },

  // ===== 5. GEMELOS =====
  calf_raise_standing: {
    id: "calf_raise_standing", name_es: "Elevación de gemelos de pie", group_es: "Gemelos", category: "Pierna / Máquina o multipower",
    recommended_view: "lateral", primary_angle: "ankle", secondary_angle: "knee",
    primary_label_es: "Flexión de tobillo", secondary_label_es: "Extensión de rodilla",
    phase_direction: "increasing", start_angle_ideal: 82, peak_angle_ideal: 126,
    ideal_sec_start: 174, ideal_sec_peak: 174, min_rom: 18, overlay_mode: "ankle", vel_track: "hip_y",
    description_es: "Trabaja gastrocnemio con rodillas extendidas; prioriza pausa abajo y recorrido completo.",
    muscles: [M("calves", "Gastrocnemio / Gemelos", "primary", 1.0)],
    check: makeCalfCheck({ minRom: 20, checkKneeStraight: true }),
  },
  calf_raise_seated: {
    id: "calf_raise_seated", name_es: "Elevación de gemelos sentado", group_es: "Gemelos", category: "Pierna / Máquina",
    recommended_view: "lateral", primary_angle: "ankle", secondary_angle: "knee",
    primary_label_es: "Flexión de tobillo", secondary_label_es: "Ángulo de rodilla",
    phase_direction: "increasing", start_angle_ideal: 82, peak_angle_ideal: 124,
    ideal_sec_start: 92, ideal_sec_peak: 92, min_rom: 18, overlay_mode: "ankle", vel_track: "knee_y",
    description_es: "Enfatiza el sóleo con rodillas a 90°; evita rebotes abajo y controla el descenso.",
    muscles: [M("calves", "Sóleo / Gemelos", "primary", 1.0)],
    check: makeCalfCheck({ minRom: 20, checkKneeStraight: false }),
  },

  // ===== 6. HOMBRO Y TRAPECIO =====
  overhead_press: {
    id: "overhead_press", name_es: "Press militar con barra", group_es: "Hombro y Trapecio", category: "Empuje vertical / Barra",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Control lumbar",
    phase_direction: "increasing", start_angle_ideal: 78, peak_angle_ideal: 172,
    ideal_sec_start: 6, ideal_sec_peak: 7, min_rom: 36, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Vigila el bloqueo sobre la cabeza y el control de arqueo lumbar.",
    muscles: [M("front_delt", "Deltoides anterior", "primary", 1.0), M("triceps", "Tríceps", "primary", 0.85), M("side_delt", "Deltoides lateral", "secondary", 0.72), M("traps", "Trapecio", "secondary", 0.55), M("core", "Core", "stabilizer", 0.5)],
    check: makeOhpCheck(),
  },
  db_shoulder_press: {
    id: "db_shoulder_press", name_es: "Press de hombro con mancuernas", group_es: "Hombro y Trapecio", category: "Empuje vertical / Mancuernas",
    recommended_view: "frontal o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Estabilidad de tronco",
    phase_direction: "increasing", start_angle_ideal: 78, peak_angle_ideal: 170,
    ideal_sec_start: 8, ideal_sec_peak: 8, min_rom: 36, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Evalúa bajada hasta orejas/hombros, extensión vertical y simetría entre brazos.",
    muscles: [M("front_delt", "Deltoides anterior", "primary", 1.0), M("side_delt", "Deltoides lateral", "secondary", 0.78), M("triceps", "Tríceps", "secondary", 0.8), M("traps", "Trapecio", "secondary", 0.48), M("core", "Core", "stabilizer", 0.4)],
    check: makeOhpCheck({ maxTorso: 20 }),
  },
  arnold_press: {
    id: "arnold_press", name_es: "Press Arnold", group_es: "Hombro y Trapecio", category: "Empuje vertical / Mancuernas",
    recommended_view: "frontal o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Estabilidad lumbar",
    phase_direction: "increasing", start_angle_ideal: 72, peak_angle_ideal: 170,
    ideal_sec_start: 8, ideal_sec_peak: 8, min_rom: 36, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Combina rotación externa con empuje vertical; vigila control y bloqueo completo.",
    muscles: [M("front_delt", "Deltoides anterior", "primary", 1.0), M("side_delt", "Deltoides lateral", "primary", 0.85), M("triceps", "Tríceps", "secondary", 0.72), M("core", "Core", "stabilizer", 0.35)],
    check: makeOhpCheck({ bottomMax: 92, maxTorso: 20 }),
  },
  machine_shoulder_press: {
    id: "machine_shoulder_press", name_es: "Press de hombro en máquina", group_es: "Hombro y Trapecio", category: "Empuje vertical / Máquina",
    recommended_view: "lateral o 45°", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Apoyo de espalda",
    phase_direction: "increasing", start_angle_ideal: 78, peak_angle_ideal: 168,
    ideal_sec_start: 10, ideal_sec_peak: 10, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Trayectoria guiada estable para llevar el deltoides cerca del fallo con seguridad.",
    muscles: [M("front_delt", "Deltoides anterior", "primary", 1.0), M("side_delt", "Deltoides lateral", "secondary", 0.75), M("triceps", "Tríceps", "secondary", 0.78)],
    check: makeOhpCheck({ lockout: 158, maxTorso: 22 }),
  },
  lateral_raise: {
    id: "lateral_raise", name_es: "Elevaciones laterales (mancuerna / polea)", group_es: "Hombro y Trapecio", category: "Hombro / Aislamiento",
    recommended_view: "frontal", primary_angle: "shoulder", secondary_angle: "torso_tilt",
    primary_label_es: "Abducción de hombro", secondary_label_es: "Balanceo de tronco",
    phase_direction: "increasing", start_angle_ideal: 14, peak_angle_ideal: 90,
    ideal_sec_start: 5, ideal_sec_peak: 6, min_rom: 32, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Comprueba altura (90°), control excéntrico y ausencia de balanceo.",
    muscles: [M("side_delt", "Deltoides lateral", "primary", 1.0), M("traps", "Trapecio superior", "secondary", 0.45), M("front_delt", "Deltoides anterior", "stabilizer", 0.3)],
    check: makeRaiseCheck({ checkElbowBend: true }),
  },
  front_raise: {
    id: "front_raise", name_es: "Elevaciones frontales", group_es: "Hombro y Trapecio", category: "Hombro / Aislamiento",
    recommended_view: "lateral", primary_angle: "shoulder", secondary_angle: "torso_tilt",
    primary_label_es: "Flexión de hombro", secondary_label_es: "Balanceo de tronco",
    phase_direction: "increasing", start_angle_ideal: 14, peak_angle_ideal: 92,
    ideal_sec_start: 5, ideal_sec_peak: 6, min_rom: 32, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Enfatiza deltoides anterior elevando los brazos hasta la horizontal sin balanceo.",
    muscles: [M("front_delt", "Deltoides anterior", "primary", 1.0), M("side_delt", "Deltoides lateral", "secondary", 0.48), M("upper_back", "Estabilización escapular", "stabilizer", 0.3)],
    check: makeRaiseCheck({ checkElbowBend: true }),
  },
  rear_delt_fly: {
    id: "rear_delt_fly", name_es: "Pájaros / Deltoides posterior", group_es: "Hombro y Trapecio", category: "Hombro / Mancuerna o Pec deck inverso",
    recommended_view: "frontal o posterior", primary_angle: "shoulder", secondary_angle: "elbow",
    primary_label_es: "Apertura posterior", secondary_label_es: "Estabilidad de codo",
    phase_direction: "increasing", start_angle_ideal: 20, peak_angle_ideal: 86,
    ideal_sec_start: 155, ideal_sec_peak: 155, min_rom: 26, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Aísla deltoides posterior y espalda alta manteniendo los codos casi extendidos.",
    muscles: [M("rear_delt", "Deltoides posterior", "primary", 1.0), M("upper_back", "Romboides / Espalda media", "secondary", 0.78), M("traps", "Trapecio medio", "secondary", 0.55)],
    check: makeRaiseCheck({ shortPeak: 64, tooHigh: 120, maxSwing: 14 }),
  },
  shrug: {
    id: "shrug", name_es: "Encogimientos de trapecio", group_es: "Hombro y Trapecio", category: "Trapecio / Barra o mancuernas",
    recommended_view: "frontal", primary_angle: "shoulder", secondary_angle: "torso_tilt",
    primary_label_es: "Elevación de hombro", secondary_label_es: "Verticalidad de tronco",
    phase_direction: "increasing", start_angle_ideal: 12, peak_angle_ideal: 28,
    ideal_sec_start: 4, ideal_sec_peak: 4, min_rom: 8, overlay_mode: "upper", vel_track: "sh_y",
    description_es: "Eleva los hombros en vertical hacia las orejas haciendo una pausa arriba sin rodar.",
    muscles: [M("traps", "Trapecio superior", "primary", 1.0), M("forearms", "Antebrazo / Agarre", "stabilizer", 0.45)],
    check: makeSimpleRomCheck({ minRom: 8, maxSwing: 10, prefix: "shrug", bodyGroups: ["tronco"], cueRom: "Eleva los hombros en vertical con pausa de 1s arriba y descenso lento." }),
  },

  // ===== 7. BRAZOS · BÍCEPS Y TRÍCEPS =====
  bicep_curl: {
    id: "bicep_curl", name_es: "Curl de bíceps (barra / mancuernas)", group_es: "Brazos · Bíceps y Tríceps", category: "Brazo / Aislamiento",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "upper_arm_tilt",
    primary_label_es: "Flexión de codo", secondary_label_es: "Estabilidad del brazo",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 42,
    ideal_sec_start: 6, ideal_sec_peak: 10, min_rom: 45, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Controla recorrido completo, codos fijos y ausencia de balanceo lumbar.",
    muscles: [M("biceps", "Bíceps braquial", "primary", 1.0), M("forearms", "Antebrazo", "secondary", 0.65), M("front_delt", "Deltoides anterior", "stabilizer", 0.28), M("core", "Core", "stabilizer", 0.25)],
    check: makeCurlCheck(),
  },
  hammer_curl: {
    id: "hammer_curl", name_es: "Curl martillo", group_es: "Brazos · Bíceps y Tríceps", category: "Brazo / Mancuernas",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "upper_arm_tilt",
    primary_label_es: "Flexión de codo", secondary_label_es: "Estabilidad del brazo",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 46,
    ideal_sec_start: 6, ideal_sec_peak: 10, min_rom: 42, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Agarre neutro que enfatiza braquial y braquiorradial; evita balanceo y codo adelantado.",
    muscles: [M("biceps", "Bíceps / Braquial", "primary", 0.96), M("forearms", "Antebrazo / Braquiorradial", "primary", 0.88), M("core", "Core", "stabilizer", 0.22)],
    check: makeCurlCheck({ shortTop: 64 }),
  },
  preacher_curl: {
    id: "preacher_curl", name_es: "Curl en banco Scott (predicador)", group_es: "Brazos · Bíceps y Tríceps", category: "Brazo / Banco o máquina",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "upper_arm_tilt",
    primary_label_es: "Flexión de codo", secondary_label_es: "Apoyo del húmero",
    phase_direction: "decreasing", start_angle_ideal: 162, peak_angle_ideal: 44,
    ideal_sec_start: 42, ideal_sec_peak: 42, min_rom: 40, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Elimina la inercia del tronco; controla la extensión abajo sin golpear el codo.",
    muscles: [M("biceps", "Bíceps braquial", "primary", 1.0), M("forearms", "Antebrazo", "secondary", 0.58)],
    check: makeCurlCheck({ shortBot: 140, maxUA: 60, maxSwing: 12 }),
  },
  incline_bicep_curl: {
    id: "incline_bicep_curl", name_es: "Curl inclinado con mancuernas", group_es: "Brazos · Bíceps y Tríceps", category: "Brazo / Banco inclinado",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Flexión de codo", secondary_label_es: "Inclinación de espalda",
    phase_direction: "decreasing", start_angle_ideal: 168, peak_angle_ideal: 48,
    ideal_sec_start: 42, ideal_sec_peak: 42, min_rom: 42, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Trabaja la cabeza larga del bíceps en máximo estiramiento; mantén hombros atrás.",
    muscles: [M("biceps", "Bíceps (cabeza larga)", "primary", 1.0), M("forearms", "Antebrazo", "secondary", 0.55), M("front_delt", "Deltoides anterior", "stabilizer", 0.25)],
    check: makeCurlCheck({ shortTop: 68, maxUA: 34, maxSwing: 12 }),
  },
  cable_bicep_curl: {
    id: "cable_bicep_curl", name_es: "Curl de bíceps en polea baja", group_es: "Brazos · Bíceps y Tríceps", category: "Brazo / Polea",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "upper_arm_tilt",
    primary_label_es: "Flexión de codo", secondary_label_es: "Estabilidad del brazo",
    phase_direction: "decreasing", start_angle_ideal: 166, peak_angle_ideal: 42,
    ideal_sec_start: 8, ideal_sec_peak: 12, min_rom: 42, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Tensión constante en todo el arco del curl; fija codos y torso.",
    muscles: [M("biceps", "Bíceps braquial", "primary", 1.0), M("forearms", "Antebrazo", "secondary", 0.62), M("core", "Core", "stabilizer", 0.28)],
    check: makeCurlCheck({ maxUA: 30 }),
  },
  tricep_pushdown: {
    id: "tricep_pushdown", name_es: "Extensión de tríceps en polea", group_es: "Brazos · Bíceps y Tríceps", category: "Tríceps / Polea",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "upper_arm_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Estabilidad del brazo",
    phase_direction: "increasing", start_angle_ideal: 76, peak_angle_ideal: 170,
    ideal_sec_start: 8, ideal_sec_peak: 8, min_rom: 36, overlay_mode: "upper", vel_track: "wrist_y",
    auto_detect: true,
    description_es: "Aísla tríceps pegando los codos al costado; busca bloqueo limpio abajo.",
    muscles: [M("triceps", "Tríceps", "primary", 1.0), M("forearms", "Antebrazo", "stabilizer", 0.35), M("core", "Core", "stabilizer", 0.25)],
    check: makeTricepExtCheck({ isOverhead: false }),
  },
  tricep_overhead: {
    id: "tricep_overhead", name_es: "Extensión de tríceps sobre cabeza", group_es: "Brazos · Bíceps y Tríceps", category: "Tríceps / Polea o mancuerna",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Control lumbar",
    phase_direction: "increasing", start_angle_ideal: 66, peak_angle_ideal: 168,
    ideal_sec_start: 10, ideal_sec_peak: 10, min_rom: 38, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Enfatiza la cabeza larga del tríceps en estiramiento; evita arquear la lumbar.",
    muscles: [M("triceps", "Tríceps (cabeza larga)", "primary", 1.0), M("core", "Core", "stabilizer", 0.38)],
    check: makeTricepExtCheck({ isOverhead: true, stretchMax: 90 }),
  },
  skull_crusher: {
    id: "skull_crusher", name_es: "Press francés (Rompecráneos)", group_es: "Brazos · Bíceps y Tríceps", category: "Tríceps / Barra Z o mancuernas",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "upper_arm_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Estabilidad del húmero",
    phase_direction: "increasing", start_angle_ideal: 68, peak_angle_ideal: 168,
    ideal_sec_start: 15, ideal_sec_peak: 15, min_rom: 38, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Tumbado en banco; mantén el húmero fijo y controla la bajada hacia la frente/coronilla.",
    muscles: [M("triceps", "Tríceps", "primary", 1.0), M("forearms", "Antebrazo", "stabilizer", 0.35)],
    check: makeTricepExtCheck({ isOverhead: true, stretchMax: 92 }),
  },
  tricep_kickback: {
    id: "tricep_kickback", name_es: "Patada de tríceps", group_es: "Brazos · Bíceps y Tríceps", category: "Tríceps / Mancuerna o polea",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Extensión de codo", secondary_label_es: "Estabilidad de tronco",
    phase_direction: "increasing", start_angle_ideal: 84, peak_angle_ideal: 170,
    ideal_sec_start: 56, ideal_sec_peak: 56, min_rom: 34, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Mantén el codo alto pegado al costado y extiende atrás con pausa breve.",
    muscles: [M("triceps", "Tríceps", "primary", 1.0), M("rear_delt", "Deltoides posterior (estabil.)", "stabilizer", 0.25)],
    check: makeTricepExtCheck({ isOverhead: true, stretchMax: 100 }),
  },
  close_grip_bench: {
    id: "close_grip_bench", name_es: "Press banca agarre estrecho", group_es: "Brazos · Bíceps y Tríceps", category: "Tríceps / Barra",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "forearm_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Verticalidad de antebrazo",
    phase_direction: "decreasing", start_angle_ideal: 170, peak_angle_ideal: 80,
    ideal_sec_start: 5, ideal_sec_peak: 8, min_rom: 36, overlay_mode: "upper", vel_track: "wrist_y",
    description_es: "Compuesto pesado para tríceps manteniendo los codos cerca del torso.",
    muscles: [M("triceps", "Tríceps", "primary", 1.0), M("chest", "Pectoral mayor", "secondary", 0.72), M("front_delt", "Deltoides anterior", "secondary", 0.62)],
    check: makePressCheck({ prefix: "cgb", cueLow: "Baja la barra controladamente hacia el pecho bajo con codos cerca del cuerpo." }),
  },
  dips_triceps: {
    id: "dips_triceps", name_es: "Fondos para tríceps (paralelas / banco)", group_es: "Brazos · Bíceps y Tríceps", category: "Tríceps / Peso corporal",
    recommended_view: "lateral", primary_angle: "elbow", secondary_angle: "torso_tilt",
    primary_label_es: "Ángulo de codo", secondary_label_es: "Verticalidad de tronco",
    phase_direction: "decreasing", start_angle_ideal: 170, peak_angle_ideal: 88,
    ideal_sec_start: 8, ideal_sec_peak: 10, min_rom: 34, overlay_mode: "upper", vel_track: "hip_y",
    description_es: "Fondos erguidos para maximizar extensión de codo y trabajo del tríceps.",
    muscles: [M("triceps", "Tríceps", "primary", 1.0), M("front_delt", "Deltoides anterior", "secondary", 0.62), M("chest", "Pectoral", "secondary", 0.58)],
    check: makeDipsCheck({ isChest: false }),
  },

  // ===== 8. CORE / ABDOMEN =====
  crunch: {
    id: "crunch", name_es: "Crunch abdominal (suelo)", group_es: "Core / Abdomen", category: "Core / Flexión de tronco",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Flexión abdominal", secondary_label_es: "Elevación de tronco",
    phase_direction: "decreasing", start_angle_ideal: 132, peak_angle_ideal: 92,
    ideal_sec_start: 82, ideal_sec_peak: 52, min_rom: 18, overlay_mode: "lower", vel_track: "sh_y",
    description_es: "Eleva las escápulas enrollando el abdomen sin tirar del cuello.",
    muscles: [M("core", "Recto abdominal", "primary", 1.0)],
    check: makeCoreFlexCheck({ shortPeak: 112, label: "abdomen" }),
  },
  cable_crunch: {
    id: "cable_crunch", name_es: "Crunch en polea alta", group_es: "Core / Abdomen", category: "Core / Polea",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "torso_tilt",
    primary_label_es: "Flexión abdominal", secondary_label_es: "Inclinación de tronco",
    phase_direction: "decreasing", start_angle_ideal: 108, peak_angle_ideal: 62,
    ideal_sec_start: 18, ideal_sec_peak: 68, min_rom: 22, overlay_mode: "lower", vel_track: "sh_y",
    description_es: "De rodillas, flexiona la columna acercando costillas hacia pelvis con cadera fija.",
    muscles: [M("core", "Recto abdominal", "primary", 1.0)],
    check: makeCoreFlexCheck({ shortPeak: 85, label: "abdomen" }),
  },
  hanging_leg_raise: {
    id: "hanging_leg_raise", name_es: "Elevación de piernas colgado", group_es: "Core / Abdomen", category: "Core / Barra o silla romana",
    recommended_view: "lateral", primary_angle: "hip", secondary_angle: "knee",
    primary_label_es: "Flexión de cadera", secondary_label_es: "Estabilidad de rodilla",
    phase_direction: "decreasing", start_angle_ideal: 174, peak_angle_ideal: 76,
    ideal_sec_start: 170, ideal_sec_peak: 155, min_rom: 36, overlay_mode: "lower", vel_track: "knee_y",
    description_es: "Enfatiza abdomen inferior y flexores; controla el balanceo al bajar las piernas.",
    muscles: [M("core", "Abdomen inferior / Core", "primary", 1.0), M("forearms", "Antebrazo / Agarre", "stabilizer", 0.45)],
    check: makeCoreFlexCheck({ shortPeak: 102, label: "pelvis hacia el pecho" }),
  },
  russian_twist: {
    id: "russian_twist", name_es: "Giros rusos", group_es: "Core / Abdomen", category: "Core / Rotación",
    recommended_view: "frontal o 45°", primary_angle: "shoulder", secondary_angle: "torso_tilt",
    primary_label_es: "Rotación de brazos/hombros", secondary_label_es: "Inclinación de tronco",
    phase_direction: "increasing", start_angle_ideal: 28, peak_angle_ideal: 62,
    ideal_sec_start: 38, ideal_sec_peak: 38, min_rom: 18, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Trabaja oblicuos rotando la caja torácica con la espalda recta y pies firmes o elevados.",
    muscles: [M("core", "Oblicuos / Core", "primary", 1.0)],
    check: makeSimpleRomCheck({ minRom: 18, maxSwing: 99, prefix: "rt", bodyGroups: ["tronco"], cueRom: "Rota el tronco completo (no solo los brazos) manteniendo control." }),
  },
  plank: {
    id: "plank", name_es: "Plancha abdominal (isométrica)", group_es: "Core / Abdomen", category: "Core / Isométrico",
    recommended_view: "lateral", primary_angle: "plank", secondary_angle: "torso_tilt",
    primary_label_es: "Alineación plancha", secondary_label_es: "Inclinación horizontal",
    phase_direction: "decreasing", start_angle_ideal: 178, peak_angle_ideal: 176,
    ideal_sec_start: 84, ideal_sec_peak: 84, min_rom: 0, overlay_mode: "lower", vel_track: "hip_y",
    isometric: true,
    description_es: "Evalúa la alineación recta hombro–cadera–tobillo mantenida durante el tiempo del vídeo.",
    muscles: [M("core", "Core / Transverso", "primary", 1.0), M("front_delt", "Deltoides anterior", "stabilizer", 0.42), M("glutes", "Glúteo (retroversión)", "stabilizer", 0.42)],
    check: () => [],
  },
  woodchopper: {
    id: "woodchopper", name_es: "Leñador en polea (Woodchopper)", group_es: "Core / Abdomen", category: "Core / Rotación diagonal",
    recommended_view: "frontal o 45°", primary_angle: "shoulder", secondary_angle: "torso_tilt",
    primary_label_es: "Recorrido diagonal", secondary_label_es: "Estabilidad de tronco",
    phase_direction: "increasing", start_angle_ideal: 28, peak_angle_ideal: 112,
    ideal_sec_start: 10, ideal_sec_peak: 12, min_rom: 30, overlay_mode: "upper", vel_track: "wrist_xy",
    description_es: "Potencia y control rotacional para oblicuos manteniendo caderas estables.",
    muscles: [M("core", "Oblicuos / Core", "primary", 1.0), M("side_delt", "Deltoides", "secondary", 0.42)],
    check: makeSimpleRomCheck({ minRom: 30, maxSwing: 26, prefix: "wc", bodyGroups: ["tronco"], cueRom: "Gira desde el tronco y la cadera manteniendo brazos extendidos con control." }),
  },
};

export const EXERCISE_PROTOTYPES = {
  cable_row: {
    torso_med: [12, 16, 1.2], knee_r: [8, 16, 1.4], elbow_r: [84, 28, 1.5], sh_r: [56, 22, 1.9],
    ua_max: [74, 24, 1.8], ua_med: [46, 20, 1.3], fa_med: [72, 22, 1.1],
    el_to_wr_ratio: [0.68, 0.22, 2.3], corr_elbow_sh: [0.85, 0.30, 2.7],
    wr_above_sh_max: [0.04, 0.36, 1.9], wr_rel_sh_y_r: [0.24, 0.24, 1.3],
    wr_hv_ratio: [2.20, 1.05, 1.8], hip_y_norm_r: [0.05, 0.14, 0.9], knee_med: [118, 46, 0.5],
  },
  row: {
    torso_med: [52, 15, 2.6], knee_r: [10, 16, 1.4], elbow_r: [82, 28, 1.5], sh_r: [48, 22, 1.5],
    el_to_wr_ratio: [0.62, 0.24, 1.6], corr_elbow_sh: [0.78, 0.38, 1.7],
    hip_y_norm_r: [0.06, 0.15, 1.1], sh_y_norm_r: [0.08, 0.16, 1.3], wr_above_sh_max: [-0.28, 0.45, 1.3],
  },
  bicep_curl: {
    torso_med: [8, 15, 1.4], knee_r: [6, 14, 1.3], elbow_r: [108, 28, 1.8], sh_r: [13, 13, 2.0],
    ua_max: [18, 16, 1.9], ua_med: [10, 12, 1.7], el_to_wr_ratio: [0.18, 0.16, 2.4],
    corr_elbow_sh: [-0.45, 0.45, 2.6], wr_above_sh_max: [0.12, 0.34, 1.6],
    wr_rel_sh_y_r: [1.12, 0.32, 1.7], wr_hv_ratio: [0.48, 0.38, 1.8], wr_above_hip_min: [-0.28, 0.26, 1.4],
  },
  tricep_pushdown: {
    torso_med: [14, 16, 1.3], knee_r: [6, 14, 1.3], elbow_r: [86, 26, 2.0], sh_r: [12, 12, 2.1],
    ua_max: [18, 14, 1.8], ua_med: [10, 10, 1.6], el_to_wr_ratio: [0.18, 0.16, 2.1],
    wr_above_sh_max: [-0.48, 0.26, 2.4], wr_above_hip_min: [-0.62, 0.26, 2.1],
  },
  lateral_raise: {
    torso_med: [6, 14, 1.3], knee_r: [6, 14, 1.2], sh_r: [76, 22, 2.8],
    elbow_r: [10, 14, 2.6], wr_above_sh_max: [0.10, 0.32, 1.2],
  },
  overhead_press: {
    torso_med: [8, 15, 1.5], knee_r: [8, 16, 1.2], elbow_r: [88, 26, 1.5], sh_r: [72, 26, 1.5],
    wr_above_sh_max: [1.02, 0.30, 2.5], hip_y_norm_r: [0.05, 0.13, 2.0],
    corr_elbow_sh: [0.80, 0.36, 1.3], fa_med: [14, 18, 1.3],
  },
  pullup: {
    torso_med: [10, 16, 1.0], elbow_r: [92, 28, 1.5], sh_r: [82, 28, 1.5],
    wr_above_sh_max: [1.08, 0.30, 2.4], hip_y_norm_r: [0.65, 0.28, 2.3], corr_elbow_sh: [0.82, 0.36, 1.3],
  },
  pushup: {
    torso_med: [78, 15, 2.5], elbow_r: [72, 26, 1.6], hip_r: [14, 26, 0.9],
    knee_med: [168, 22, 2.0], hip_y_norm_r: [0.48, 0.24, 1.9],
    sh_y_norm_r: [0.72, 0.28, 1.6], knee_r: [8, 16, 1.2],
  },
  bench_press: {
    torso_med: [84, 14, 2.6], elbow_r: [78, 26, 1.6], hip_r: [10, 16, 1.5],
    hip_y_norm_r: [0.04, 0.12, 2.2], sh_y_norm_r: [0.06, 0.14, 1.7], knee_r: [10, 18, 1.0],
  },
  incline_db_press: {
    torso_med: [48, 12, 2.8], elbow_r: [78, 26, 1.8], sh_r: [50, 22, 1.4],
    wr_above_sh_max: [0.78, 0.34, 2.0], hip_y_norm_r: [0.04, 0.12, 2.2],
    sh_y_norm_r: [0.06, 0.14, 1.8], knee_r: [10, 16, 1.4], knee_med: [104, 24, 1.4],
    fa_med: [12, 16, 1.6],
  },
  squat: {
    torso_med: [24, 18, 1.4], knee_r: [82, 24, 2.7], hip_r: [72, 26, 1.8],
    knee_sym_gap: [2.5, 5.5, 2.2], hip_y_norm_r: [0.72, 0.30, 1.5], knee_hip_ratio: [1.10, 0.38, 1.2],
  },
  lunge: {
    torso_med: [14, 16, 1.2], knee_r: [68, 24, 2.2], hip_r: [46, 22, 1.4],
    knee_sym_gap: [20.0, 10.5, 2.4], hip_y_norm_r: [0.62, 0.30, 1.2],
  },
  leg_press: {
    torso_med: [46, 16, 2.2], knee_r: [78, 24, 2.5], hip_r: [58, 24, 1.8],
    sh_y_norm_r: [0.05, 0.12, 2.4], hip_y_norm_r: [0.08, 0.14, 2.2],
    elbow_r: [8, 14, 1.5],
  },
  leg_extension: {
    torso_med: [10, 14, 1.6], knee_r: [76, 24, 2.8], hip_r: [8, 14, 2.4],
    knee_med: [130, 26, 1.3], hip_y_norm_r: [0.04, 0.10, 2.2], sh_y_norm_r: [0.05, 0.12, 1.6],
    elbow_r: [8, 14, 1.4],
  },
  deadlift: {
    torso_med: [36, 18, 1.5], torso_max: [62, 16, 2.0], hip_r: [82, 26, 2.5],
    knee_r: [34, 20, 1.8], knee_med: [158, 26, 1.6], sh_y_norm_r: [0.72, 0.30, 1.7],
    elbow_r: [8, 16, 2.1], knee_hip_ratio: [0.42, 0.24, 1.8],
  },
  hip_thrust: {
    torso_med: [62, 20, 1.8], torso_max: [78, 18, 1.5], hip_r: [60, 28, 2.3],
    knee_r: [16, 18, 1.6], knee_med: [92, 22, 2.5], elbow_r: [18, 26, 1.0],
    hip_y_norm_r: [0.55, 0.28, 1.5], sh_y_norm_r: [0.14, 0.24, 1.1],
  },
};

export function getExerciseCatalogList() {
  return Object.values(EXERCISES).map((spec) => ({
    id: spec.id,
    name_es: spec.name_es,
    group_es: spec.group_es,
    category: spec.category,
    recommended_view: spec.recommended_view,
    primary_angle: spec.primary_angle,
    primary_label_es: spec.primary_label_es,
    secondary_label_es: spec.secondary_label_es,
    overlay_mode: spec.overlay_mode || "upper",
    auto_detect: Boolean(spec.auto_detect),
    isometric: Boolean(spec.isometric),
  }));
}
