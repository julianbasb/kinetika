import {
  LM, SKELETON_SEGMENTS, KEY_JOINTS, TRAIL_JOINTS, PoseSmoother, EXERCISES, EXERCISE_GROUPS,
  selectPrimarySubject, interpolateMissing, refinePoseSequence, analyzePoseSequence,
  generateDemoReport, renderMarkdownSummary, estimateRollFromImageDataList,
} from "./engine.js?v=10";
import { getYoloPoseDetector, getTopDownVitPoseDetector, detectDeviceCapabilities } from "./pose_yolo.js?v=10";

const MODEL_URLS = {
  lite: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
  full: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
  heavy: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
};

const COLORS = {
  left: "#38bdf8",
  right: "#fb923c",
  center: "#e8edf3",
  good: "#22c55e",
  warn: "#f59e0b",
  err: "#ef4444",
  ghost: "rgba(232, 237, 243, 0.36)",
};

const state = {
  report: null,
  rawPoses: null,
  rawTimestamps: null,
  rawFps: 20,
  rawMeta: null,
  idealCache: {},
  idealRefFrames: null,
  currentExercise: "squat",
  demoMode: "ideal",
  frameIdx: 0,
  playing: true,
  speed: 1,
  hasVideo: false,
  videoObjectUrl: null,
  cancelProc: false,
  landmarkerCache: {},
  globalLastTsMs: 0,
  lastRafTs: 0,
  accumS: 0,
};

const $ = (id) => document.getElementById(id);
const canvas = $("pose-canvas");
const ctx = canvas.getContext("2d");
const curveCanvas = $("curve-canvas");
const cctx = curveCanvas.getContext("2d");
const videoEl = $("source-video");

// Offscreen canvases para difuminar el fondo y aislar a la persona principal en vivo
const bgCanvas = document.createElement("canvas");
const bgCtx = bgCanvas.getContext("2d");
const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");

function populateExerciseSelect() {
  const sel = $("exercise-select");
  if (!sel) return;
  const cur = sel.value || "auto";
  sel.innerHTML = "";
  const autoOpt = document.createElement("option");
  autoOpt.value = "auto";
  autoOpt.textContent = "Auto-detectar (patrón principal)";
  sel.appendChild(autoOpt);

  for (const grp of EXERCISE_GROUPS) {
    const items = Object.values(EXERCISES).filter((ex) => ex.group_es === grp);
    if (!items.length) continue;
    const og = document.createElement("optgroup");
    og.label = `${grp} (${items.length})`;
    for (const ex of items) {
      const opt = document.createElement("option");
      opt.value = ex.id;
      opt.textContent = ex.name_es;
      og.appendChild(opt);
    }
    sel.appendChild(og);
  }
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  else sel.value = "auto";
}

function showToast(msg, ms = 3600) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => { el.hidden = true; }, ms);
}

function resizeCanvases() {
  const stageRect = $("stage-frame").getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (stageRect.width > 0 && stageRect.height > 0) {
    canvas.width = Math.round(stageRect.width * dpr);
    canvas.height = Math.round(stageRect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  const curveRect = curveCanvas.parentElement.getBoundingClientRect();
  if (curveRect.width > 0) {
    const cw = Math.round(curveRect.width);
    const ch = 185;
    curveCanvas.width = cw * dpr;
    curveCanvas.height = ch * dpr;
    curveCanvas.style.height = ch + "px";
    cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  drawCurrentFrame();
  drawCurveChart();
}

function loadDemo(exerciseId, mode = "ideal") {
  const ex = ["squat", "deadlift", "bicep_curl", "pushup", "hip_thrust"].includes(exerciseId) ? exerciseId : "squat";
  state.currentExercise = ex;
  state.demoMode = mode;
  state.hasVideo = false;
  state.rawPoses = null;
  state.rawMeta = null;
  if (state.videoObjectUrl) {
    URL.revokeObjectURL(state.videoObjectUrl);
    state.videoObjectUrl = null;
  }
  videoEl.pause();
  videoEl.removeAttribute("src");
  $("demo-segmented").hidden = false;
  $("btn-record-webm").hidden = true;
  $("floor-adjust-wrap").hidden = true;
  $("btn-demo-ideal").classList.toggle("active", mode === "ideal");
  $("btn-demo-fault").classList.toggle("active", mode === "fault");
  $("btn-demo-fatigue").classList.toggle("active", mode === "fatigue");

  const rep = generateDemoReport(ex, mode, 25);
  if (mode === "ideal") {
    state.idealCache[ex] = rep.frames;
    state.idealRefFrames = rep.frames;
  } else {
    if (!state.idealCache[ex]) state.idealCache[ex] = generateDemoReport(ex, "ideal", 25).frames;
    state.idealRefFrames = state.idealCache[ex];
  }
  applyReport(rep, true);
}

function applyReport(report, isDemo = false, preserveFrame = false) {
  state.report = report;
  if (preserveFrame && report.frames.length) {
    state.frameIdx = Math.max(0, Math.min(report.frames.length - 1, state.frameIdx));
  } else {
    state.frameIdx = 0;
    state.accumS = 0;
  }

  const ex = report.exercise, sm = report.summary, meta = report.meta, ft = report.fatigue || {};
  const iso = meta.isolation || null;
  const cam = meta.camera || null;
  const badge = $("source-badge");
  const ref = meta.refinement || null;
  if (isDemo || meta.is_demo) {
    badge.textContent = "Simulación de ejemplo";
    badge.className = "status-tag status-demo";
  } else {
    const extraIso = iso && iso.distractor_people_count > 0 ? ` · ${iso.distractor_people_count} fondo desc.` : "";
    const extraRef = ref && ref.reconstructed_frames > 0 ? ` · ${ref.reconstructed_frames} fr. est.` : "";
    const engTag = meta.engine_label ? `${meta.engine_label} · ` : "";
    badge.textContent = `${engTag}${meta.detection_rate ?? 100}% tracking${extraIso}${extraRef}`;
    badge.className = "status-tag status-live";
  }
  const camParts = [];
  if (cam && Math.abs(cam.roll_deg || 0) >= 0.8) {
    const sign = cam.roll_deg > 0 ? "+" : "";
    camParts.push(`suelo ${sign}${cam.roll_deg.toFixed(1)}°`);
  }
  if (cam && Math.abs(cam.pitch_deg || 0) >= 2.0) {
    const signP = cam.pitch_deg > 0 ? "+" : "";
    camParts.push(`pitch ${signP}${cam.pitch_deg.toFixed(1)}°`);
  }
  const camExtra = camParts.length ? `, ${camParts.join(", ")}` : "";
  $("source-filename").textContent = `${ex.name_es} · ${meta.filename} (${meta.duration_s}s, vista ${meta.view_plane}${camExtra})`;

  // Sincronizar control manual de nivelado de suelo solo cuando haya suelo detectado o ajuste activo
  const floorWrap = $("floor-adjust-wrap");
  const showFloorControls = !isDemo && !meta.is_demo && state.rawPoses && cam && (
    (cam.floor_y_norm !== null && cam.floor_y_norm !== undefined) || cam.roll_source === "manual" || $("opt-floor")?.checked
  );
  if (showFloorControls) {
    floorWrap.hidden = false;
    const r = Number(cam.roll_deg || 0);
    $("floor-roll-slider").value = String(Math.max(-20, Math.min(20, Math.round(r * 2) / 2)));
    $("floor-roll-val").textContent = `${r > 0 ? "+" : ""}${r.toFixed(1)}°`;
    $("btn-floor-auto").classList.toggle("active", cam.roll_source !== "manual");
  } else {
    floorWrap.hidden = true;
  }

  const score = Math.round(sm.form_score);
  const circ = 2 * Math.PI * 37;
  const ring = $("score-ring-fg");
  const tone = sm.verdict_tone === "good" ? COLORS.good : sm.verdict_tone === "warning" ? COLORS.warn : COLORS.err;
  ring.style.stroke = tone;
  ring.style.strokeDasharray = String(circ);
  ring.style.strokeDashoffset = String(circ * (1 - score / 100));
  $("metric-score").textContent = String(score);
  $("verdict-label").textContent = sm.verdict_label;
  $("verdict-label").style.color = tone;
  $("exercise-heading").textContent = ex.name_es + (ex.auto_detected ? ` (auto ${Math.round(ex.confidence * 100)}%)` : "");
  $("exercise-desc").textContent = ex.description_es;
  $("detect-reasons").textContent = ex.detection_reasons_es?.length ? `Detección: ${ex.detection_reasons_es[0]}` : "";

  // Botones de candidatos alternativos si hay vídeo real cargado
  const candEl = $("candidate-pills");
  candEl.innerHTML = "";
  if (state.rawPoses && ex.candidates?.length) {
    ex.candidates.forEach((c) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn btn-ghost btn-sm";
      b.style.fontSize = "11px";
      b.style.padding = "2px 7px";
      if (c.id === ex.id) b.style.borderColor = COLORS.left;
      b.textContent = `${c.name_es} ${Math.round(c.confidence * 100)}%`;
      b.onclick = () => {
        $("exercise-select").value = c.id;
        reanalyzeCurrentVideo(c.id);
      };
      candEl.appendChild(b);
    });
  }

  // Tarjeta RIR
  const rirCol = ft.zone === "failure" ? COLORS.err : ft.zone === "near_failure" ? COLORS.warn : ft.zone === "moderate" ? COLORS.left : COLORS.good;
  $("metric-rir").textContent = ft.rir_range_label || "Sin datos";
  $("metric-rir").style.color = rirCol;
  $("metric-rir-conf").textContent = `Conf. ${ft.confidence || "baja"}`;
  $("metric-rir-conf").className = `issue-badge ${ft.zone === "failure" ? "badge-error" : ft.zone === "near_failure" ? "badge-warning" : "badge-good"}`;
  $("metric-vloss").textContent = `Pérdida vel. ${Math.round(ft.velocity_loss_pct || 0)}%`;

  // KPIs
  if (ex.isometric) {
    const avgPlank = report.frames.length
      ? report.frames.reduce((a, f) => a + (f.angles.plank ?? 175), 0) / report.frames.length
      : 175;
    $("metric-reps").textContent = "Isom.";
    $("metric-depth").textContent = `${Math.round(avgPlank)}°`;
    $("metric-rom-sub").textContent = `alineación media (${meta.duration_s}s)`;
    $("metric-tempo").textContent = `${meta.duration_s}s`;
  } else {
    $("metric-reps").textContent = `${sm.valid_reps} / ${sm.total_reps}`;
    $("metric-depth").textContent = `${Math.round(sm.depth_pct)}%`;
    $("metric-rom-sub").textContent = `${Math.round(sm.rom_deg)}° de recorrido`;
    $("metric-tempo").textContent = `${sm.avg_eccentric_s.toFixed(1)} / ${sm.avg_concentric_s.toFixed(1)}s`;
  }
  $("metric-sym").textContent = sm.symmetry_pct !== null && sm.symmetry_pct !== undefined ? `${Math.round(sm.symmetry_pct)}%` : "N/A";
  $("metric-sym-sub").textContent = sm.symmetry_pct !== null && sm.symmetry_pct !== undefined ? "simetría bilateral" : "vista lateral (1 plano)";

  $("curve-title").textContent = `${ex.primary_label_es} frente a la referencia ideal`;
  const consSuffix = sm.total_reps >= 2 && sm.best_rep_num !== null && sm.consistency_pct !== null
    ? ` · Consist. vs #${sm.best_rep_num}: ${Math.round(sm.consistency_pct)}%`
    : "";
  $("curve-match-chip").textContent = `Coinc. ${Math.round(sm.curve_match_pct)}% · RMSE ${sm.rmse_deg}°${consSuffix}`;

  const slider = $("timeline-slider");
  slider.min = "0";
  slider.max = String(Math.max(0, report.frames.length - 1));
  slider.value = String(state.frameIdx);

  renderMusclePanel(report.muscles, sm.disclaimer_es);
  renderFatiguePanel(ft);
  renderRepsPanel(report.reps);
  renderIssuesPanel(report.issues);
  drawCurrentFrame();
  drawCurveChart();
}

function renderMusclePanel(muscles, disclaimer) {
  document.querySelectorAll(".muscle-region").forEach((el) => { el.style.fill = "#242b38"; el.style.opacity = "0.95"; });
  const roleEs = { primary: "Principal", secondary: "Secundario", stabilizer: "Estabilizador", compensatory: "Compensación" };
  const list = $("muscle-list");
  list.innerHTML = "";
  [...muscles].sort((a, b) => b.activation_pct - a.activation_pct).forEach((m) => {
    const fill = m.status === "overload" || m.is_compensatory ? COLORS.err : m.status === "under" ? COLORS.warn : m.role === "primary" ? COLORS.good : COLORS.left;
    document.querySelectorAll(`[data-muscle="${m.muscle_id}"]`).forEach((p) => { p.style.fill = fill; p.style.opacity = String(0.35 + (m.activation_pct / 100) * 0.65); });
    const row = document.createElement("div");
    row.className = "muscle-row";
    row.innerHTML = `<div class="muscle-name">${m.name_es}<small>${roleEs[m.role] || m.role}</small></div><div class="bar-bg"><div class="bar-fg" style="width:${Math.round(m.activation_pct)}%;background:${fill}"></div></div><span class="mono" style="text-align:right;color:${fill}">${Math.round(m.activation_pct)}%</span>`;
    list.appendChild(row);
  });
  $("disclaimer-text").textContent = disclaimer || "";
}

function renderFatiguePanel(ft) {
  $("fatigue-explanation").textContent = ft.explanation_es || "Sin datos suficientes.";
  $("fatigue-disclaimer").textContent = ft.disclaimer_es || "";
  $("fatigue-metrics-row").innerHTML = `
    <div class="fatigue-mini"><strong>-${Math.round(ft.velocity_loss_pct || 0)}%</strong><span>Velocidad</span></div>
    <div class="fatigue-mini"><strong>-${Math.round(ft.depth_drop_pct || 0)}%</strong><span>Profundidad</span></div>
    <div class="fatigue-mini"><strong>${ft.sticking_point_detected ? `Rep #${ft.sticking_point_rep}` : "No"}</strong><span>Sticking pt.</span></div>
  `;
  const list = $("fatigue-list");
  list.innerHTML = "";
  (ft.per_rep_fatigue || []).forEach((p) => {
    const col = p.estimated_rir <= 1.0 ? COLORS.err : p.estimated_rir <= 2.3 ? COLORS.warn : COLORS.good;
    const pct = Math.max(8, Math.min(100, Math.round(p.grind_score)));
    const linPart = p.lin_vel_torso_s ? ` · ${p.lin_vel_torso_s} t/s` : "";
    const row = document.createElement("div");
    row.className = "muscle-row";
    row.innerHTML = `<div class="muscle-name">Rep #${p.rep}<small>${p.con_vel_deg_s}°/s${linPart} · -${Math.round(p.velocity_loss_pct)}%</small></div><div class="bar-bg"><div class="bar-fg" style="width:${pct}%;background:${col}"></div></div><span class="mono" style="text-align:right;color:${col}">RIR ${p.estimated_rir}</span>`;
    list.appendChild(row);
  });
}

function renderRepsPanel(reps) {
  const el = $("reps-list");
  el.innerHTML = "";
  if (state.report?.exercise?.isometric) {
    const dur = state.report.meta?.duration_s ?? 0;
    const sc = Math.round(state.report.summary?.form_score ?? 0);
    el.innerHTML = `<p class="tab-hint">Ejercicio isométrico: tiempo mantenido <strong>${dur}s</strong> con puntuación de alineación <strong>${sc}/100</strong>.</p>`;
    return;
  }
  if (!reps.length) {
    el.innerHTML = `<p class="tab-hint">No se segmentaron repeticiones completas. Prueba con un clip que muestre al menos 1–2 repeticiones claras de cuerpo completo.</p>`;
    return;
  }
  reps.forEach((r) => {
    const col = r.form_score >= 85 ? COLORS.good : r.form_score >= 70 ? COLORS.warn : COLORS.err;
    const b = document.createElement("button");
    b.type = "button";
    b.className = "rep-item";
    b.innerHTML = `<span class="rep-num">#${r.rep}</span><div><div style="font-weight:600;font-size:12.5px;">Prof. ${Math.round(r.depth_pct)}% · ${Math.round(r.rom_deg)}° ROM</div><div class="rep-meta">${r.start_t}–${r.end_t}s · Exc ${r.eccentric_s}s / Conc ${r.concentric_s}s</div></div><span class="rep-score" style="color:${col}">${Math.round(r.form_score)}</span>`;
    b.onclick = () => jumpToFrame(r.start_idx, true);
    el.appendChild(b);
  });
}

function renderIssuesPanel(issues) {
  const el = $("issues-list");
  el.innerHTML = "";
  if (!issues.length) {
    el.innerHTML = `<div class="issue-card"><div class="issue-head"><span class="issue-title">Sin desviaciones críticas</span><span class="issue-badge badge-good">Óptimo</span></div><p class="issue-detail">Profundidad, ritmo y alineación dentro del rango de referencia.</p></div>`;
    return;
  }
  issues.forEach((iss) => {
    const card = document.createElement("div");
    card.className = "issue-card";
    const cls = iss.severity === "error" ? "badge-error" : "badge-warning";
    card.innerHTML = `<div class="issue-head"><span class="issue-title">${iss.title_es}</span><span class="issue-badge ${cls}">${iss.severity === "error" ? "Corregir" : "Ajuste"} · ${iss.count}×</span></div><p class="issue-detail">${iss.detail_es}</p><p class="issue-cue"><strong>Cómo corregirlo:</strong> ${iss.cue_es}</p>`;
    if (iss.timestamps?.length) {
      const jump = document.createElement("button");
      jump.type = "button";
      jump.className = "btn btn-ghost btn-sm";
      jump.style.cssText = "margin-top:4px;align-self:flex-start;";
      jump.textContent = `Ver en ${iss.timestamps[0]} s`;
      jump.onclick = () => {
        const idx = state.report.frames.findIndex((f) => f.t >= iss.timestamps[0]);
        if (idx >= 0) jumpToFrame(idx, false);
      };
      card.appendChild(jump);
    }
    el.appendChild(card);
  });
}

function jumpToFrame(idx, autoPlay = false) {
  if (!state.report) return;
  state.frameIdx = Math.max(0, Math.min(state.report.frames.length - 1, idx));
  $("timeline-slider").value = String(state.frameIdx);
  if (state.hasVideo) videoEl.currentTime = state.report.frames[state.frameIdx].t;
  if (autoPlay) setPlaying(true);
  drawCurrentFrame();
  drawCurveChart();
}

function setPlaying(flag) {
  state.playing = flag;
  $("btn-play").textContent = flag ? "Pausa" : "Reproducir";
  if (state.hasVideo) {
    if (flag) videoEl.play().catch(() => {});
    else videoEl.pause();
  }
}

function getDrawBox(vw, vh, sw, sh) {
  const scale = Math.min(vw / sw, vh / sh);
  const dw = sw * scale, dh = sh * scale;
  return { x: (vw - dw) / 2, y: (vh - dh) / 2, w: dw, h: dh };
}

function drawIsolatedVideoFrame(pose, box, vw, vh) {
  // 1. Dibujar fondo oscurecido, desaturado y difuminado
  bgCanvas.width = Math.max(1, Math.round(vw));
  bgCanvas.height = Math.max(1, Math.round(vh));
  bgCtx.clearRect(0, 0, bgCanvas.width, bgCanvas.height);
  bgCtx.filter = "blur(9px) saturate(0.22) brightness(0.42)";
  bgCtx.drawImage(videoEl, box.x, box.y, box.w, box.h);
  bgCtx.filter = "none";
  ctx.drawImage(bgCanvas, 0, 0, vw, vh);

  // 2. Recortar corredor anatómico alrededor de la persona principal
  maskCanvas.width = bgCanvas.width;
  maskCanvas.height = bgCanvas.height;
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  maskCtx.save();
  maskCtx.lineCap = "round";
  maskCtx.lineJoin = "round";
  maskCtx.strokeStyle = "#fff";
  maskCtx.fillStyle = "#fff";
  const ls = pose[LM.LEFT_SHOULDER], rs = pose[LM.RIGHT_SHOULDER];
  const lh = pose[LM.LEFT_HIP], rh = pose[LM.RIGHT_HIP];
  const torsoPx = Math.max(36, Math.hypot((0.5 * (ls[0] + rs[0]) - 0.5 * (lh[0] + rh[0])) * box.w, (0.5 * (ls[1] + rs[1]) - 0.5 * (lh[1] + rh[1])) * box.h));
  maskCtx.filter = "blur(10px)";
  for (const s of SKELETON_SEGMENTS) {
    const p1 = pose[s.start], p2 = pose[s.end];
    if ((p1[3] ?? 1) < 0.2 || (p2[3] ?? 1) < 0.2) continue;
    maskCtx.lineWidth = Math.max(24, torsoPx * (s.group === "tronco" ? 0.52 : s.group === "muslo" || s.group === "pantorrilla" ? 0.38 : 0.30));
    maskCtx.beginPath();
    maskCtx.moveTo(box.x + p1[0] * box.w, box.y + p1[1] * box.h);
    maskCtx.lineTo(box.x + p2[0] * box.w, box.y + p2[1] * box.h);
    maskCtx.stroke();
  }
  const nose = pose[LM.NOSE];
  if ((nose[3] ?? 1) >= 0.2) {
    maskCtx.beginPath();
    maskCtx.arc(box.x + nose[0] * box.w, box.y + nose[1] * box.h, torsoPx * 0.32, 0, Math.PI * 2);
    maskCtx.fill();
  }
  maskCtx.filter = "none";
  maskCtx.globalCompositeOperation = "source-in";
  maskCtx.drawImage(videoEl, box.x, box.y, box.w, box.h);
  maskCtx.restore();
  ctx.drawImage(maskCanvas, 0, 0, vw, vh);
}

function drawSkeleton(pose, box, opts = {}) {
  const {
    ghost = false, faultGroups = new Set(), showAngles = false,
    angles = null, exId = "squat", reconstructedJoints = [],
  } = opts;
  const reconSet = new Set(reconstructedJoints || []);
  const pt = (i) => ({ x: box.x + pose[i][0] * box.w, y: box.y + pose[i][1] * box.h, v: pose[i][3] ?? 1 });
  ctx.save();
  ctx.lineCap = "round";
  if (ghost) {
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 2.8;
    ctx.strokeStyle = COLORS.ghost;
    for (const s of SKELETON_SEGMENTS) {
      const p1 = pt(s.start), p2 = pt(s.end);
      if (p1.v < 0.25 || p2.v < 0.25) continue;
      ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
    }
    ctx.restore();
    return;
  }
  const bt = Math.max(3, Math.min(6.5, box.h * 0.011));
  for (const s of SKELETON_SEGMENTS) {
    const p1 = pt(s.start), p2 = pt(s.end);
    if (p1.v < 0.25 || p2.v < 0.25) continue;
    const col = faultGroups.has(s.group) ? COLORS.err : s.side === "left" ? COLORS.left : s.side === "right" ? COLORS.right : COLORS.center;
    const isEst = reconSet.has(s.start) || reconSet.has(s.end);
    ctx.setLineDash(isEst ? [7, 5] : []);
    ctx.strokeStyle = isEst ? "rgba(8,10,14,0.62)" : "rgba(8,10,14,0.8)";
    ctx.lineWidth = bt * s.w * (isEst ? 0.85 : 1) + 3;
    ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
    ctx.strokeStyle = col;
    ctx.lineWidth = bt * s.w * (isEst ? 0.85 : 1);
    ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
  }
  ctx.setLineDash([]);
  const ls = pt(LM.LEFT_SHOULDER), rs = pt(LM.RIGHT_SHOULDER), nose = pt(LM.NOSE);
  if (ls.v >= 0.25 && rs.v >= 0.25 && nose.v >= 0.25) {
    const mx = 0.5 * (ls.x + rs.x), my = 0.5 * (ls.y + rs.y);
    ctx.strokeStyle = COLORS.center; ctx.lineWidth = bt * 0.85;
    ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(nose.x, nose.y); ctx.stroke();
    const r = Math.max(9, Math.min(26, Math.hypot(nose.x - mx, nose.y - my) * 0.42));
    ctx.fillStyle = "rgba(12,15,20,0.45)"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(nose.x, nose.y, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
  for (const j of KEY_JOINTS) {
    const p = pt(j);
    if (p.v < 0.25) continue;
    const isEstJ = reconSet.has(j);
    const isL = [LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST, LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.LEFT_HEEL, LM.LEFT_FOOT_INDEX].includes(j);
    const rad = [LM.LEFT_HEEL, LM.RIGHT_HEEL, LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX].includes(j) ? Math.max(3, bt * 0.65) : Math.max(5, bt * 1.15);
    ctx.globalAlpha = isEstJ ? 0.82 : 1;
    ctx.fillStyle = "#0b0e13"; ctx.beginPath(); ctx.arc(p.x, p.y, rad + 2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = isL ? COLORS.left : COLORS.right; ctx.beginPath(); ctx.arc(p.x, p.y, rad, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = isEstJ ? "#cbd5e1" : "#f4f7fb"; ctx.beginPath(); ctx.arc(p.x, p.y, rad * (isEstJ ? 0.34 : 0.42), 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1;
  if (showAngles && angles) {
    const useR = (pt(LM.RIGHT_HIP).v + pt(LM.RIGHT_KNEE).v) >= (pt(LM.LEFT_HIP).v + pt(LM.LEFT_KNEE).v);
    const hip = pt(useR ? LM.RIGHT_HIP : LM.LEFT_HIP), knee = pt(useR ? LM.RIGHT_KNEE : LM.LEFT_KNEE), ankle = pt(useR ? LM.RIGHT_ANKLE : LM.LEFT_ANKLE);
    const sh = pt(useR ? LM.RIGHT_SHOULDER : LM.LEFT_SHOULDER), el = pt(useR ? LM.RIGHT_ELBOW : LM.LEFT_ELBOW), wr = pt(useR ? LM.RIGHT_WRIST : LM.LEFT_WRIST);
    const arc = (a, b, c, val, lbl, col) => {
      if (a.v < 0.25 || b.v < 0.25 || c.v < 0.25) return;
      const a1 = Math.atan2(a.y - b.y, a.x - b.x), a2 = Math.atan2(c.y - b.y, c.x - b.x);
      let d = a2 - a1;
      while (d > Math.PI) d -= Math.PI * 2;
      while (d < -Math.PI) d += Math.PI * 2;
      const r = Math.max(18, Math.min(32, box.h * 0.052));
      ctx.strokeStyle = col; ctx.lineWidth = 2.1;
      ctx.beginPath(); ctx.arc(b.x, b.y, r, a1, a1 + d, d < 0); ctx.stroke();
      const mid = a1 + d * 0.5, tx = b.x + Math.cos(mid) * (r + 28), ty = b.y + Math.sin(mid) * (r + 22);
      const txt = `${lbl} ${Math.round(val)}°`;
      ctx.font = '600 11px "JetBrains Mono", monospace';
      const tw = ctx.measureText(txt).width;
      ctx.fillStyle = "rgba(12,15,20,0.88)"; ctx.strokeStyle = col; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(tx - tw / 2 - 5, ty - 9, tw + 10, 18, 4); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#edf1f6"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(txt, tx, ty + 0.5);
    };
    const mode = state.report?.exercise?.overlay_mode || (["squat", "lunge", "deadlift", "hip_thrust"].includes(exId) ? "lower" : "upper");
    if (mode === "ankle") {
      const toe = pt(useR ? LM.RIGHT_FOOT_INDEX : LM.LEFT_FOOT_INDEX);
      arc(knee, ankle, toe, angles.ankle ?? 90, "Tob", faultGroups.has("pie") ? COLORS.err : COLORS.good);
      arc(hip, knee, ankle, angles.knee, "Rod", faultGroups.has("pantorrilla") ? COLORS.err : COLORS.left);
    } else if (mode === "lower") {
      arc(hip, knee, ankle, angles.knee, "Rod", faultGroups.has("pantorrilla") ? COLORS.err : COLORS.good);
      arc(sh, hip, knee, angles.hip, "Cad", faultGroups.has("tronco") ? COLORS.err : COLORS.left);
    } else {
      arc(sh, el, wr, angles.elbow, "Codo", faultGroups.has("antebrazo") ? COLORS.err : COLORS.good);
      arc(hip, sh, el, angles.shoulder, "Hom", faultGroups.has("brazo") ? COLORS.err : COLORS.right);
    }
  }
  ctx.restore();
}

function drawFloorReference(fd, rep, box) {
  const cam = rep.meta?.camera;
  if (!cam || !$("opt-floor")?.checked) return;
  const rollDeg = Number(cam.roll_deg || 0);
  const isManual = cam.roll_source === "manual";
  // No inventar una línea de suelo móvil pegada a los tobillos (p.ej. en hip thrust sobre máquina o press)
  if ((cam.floor_y_norm === null || cam.floor_y_norm === undefined) && !isManual) return;
  const anchorY = cam.floor_y_norm !== null && cam.floor_y_norm !== undefined ? cam.floor_y_norm : 0.89;
  const rad = (rollDeg * Math.PI) / 180;
  const cx = box.x + box.w * 0.5;
  const cy = box.y + box.h * anchorY;
  const halfSpan = box.w * 0.44;
  const dy = halfSpan * Math.tan(rad);
  const tilted = Math.abs(rollDeg) >= 0.8 || cam.roll_source === "manual";
  ctx.save();
  ctx.setLineDash([7, 6]);
  ctx.lineWidth = tilted ? 1.8 : 1.3;
  ctx.strokeStyle = tilted ? "rgba(56,189,248,0.68)" : "rgba(235,241,248,0.34)";
  ctx.beginPath();
  ctx.moveTo(cx - halfSpan, cy - dy);
  ctx.lineTo(cx + halfSpan, cy + dy);
  ctx.stroke();
  ctx.setLineDash([]);
  const lbl = Math.abs(rollDeg) < 0.5
    ? "Suelo nivelado"
    : `Suelo ${rollDeg > 0 ? "+" : ""}${rollDeg.toFixed(1)}°${cam.roll_source === "manual" ? " (manual)" : ""}`;
  ctx.font = '500 10.5px "JetBrains Mono", monospace';
  const tw = ctx.measureText(lbl).width;
  const lx = box.x + 14;
  const ly = Math.max(box.y + 34, Math.min(box.y + box.h - 14, cy - dy * 0.88 - 14));
  ctx.fillStyle = "rgba(12,15,20,0.78)";
  ctx.strokeStyle = tilted ? "rgba(56,189,248,0.45)" : "rgba(235,241,248,0.22)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(lx - 4, ly - 9, tw + 10, 17, 4);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = tilted ? "#7dd3fc" : "rgba(226,232,240,0.82)";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(lbl, lx + 1, ly);
  ctx.restore();
}

function drawCurrentFrame() {
  const rect = $("stage-frame").getBoundingClientRect();
  const vw = rect.width, vh = rect.height;
  if (!vw || !vh) return;
  ctx.clearRect(0, 0, vw, vh);
  if (!state.report?.frames.length) return;
  const rep = state.report, fd = rep.frames[state.frameIdx], ex = rep.exercise;
  const box = getDrawBox(vw, vh, rep.meta.width || 1280, rep.meta.height || 720);

  if (state.hasVideo && videoEl.readyState >= 2) {
    if ($("opt-isolate").checked) drawIsolatedVideoFrame(fd.landmarks, box, vw, vh);
    else { ctx.drawImage(videoEl, box.x, box.y, box.w, box.h); ctx.fillStyle = "rgba(9,12,17,0.14)"; ctx.fillRect(box.x, box.y, box.w, box.h); }
    drawFloorReference(fd, rep, box);
  } else {
    const grad = ctx.createLinearGradient(0, 0, 0, vh);
    grad.addColorStop(0, "#10151d"); grad.addColorStop(1, "#080a0e");
    ctx.fillStyle = grad; ctx.fillRect(0, 0, vw, vh);
    const fy = box.y + box.h * 0.89;
    if ($("opt-floor")?.checked) {
      ctx.strokeStyle = "rgba(235,241,248,0.16)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(box.x + box.w * 0.08, fy); ctx.lineTo(box.x + box.w * 0.92, fy); ctx.stroke();
    }
    ctx.fillStyle = "rgba(152,163,179,0.45)"; ctx.font = '500 11px "JetBrains Mono", monospace';
    ctx.fillText(`VISTA ${rep.meta.view_plane.toUpperCase()} · ${ex.name_es.toUpperCase()}`, box.x + 20, fy + 20);
  }

  if ($("opt-trails").checked) {
    const st = Math.max(0, state.frameIdx - 22);
    ctx.save(); ctx.lineCap = "round";
    for (const j of TRAIL_JOINTS) {
      const isL = [LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.LEFT_WRIST, LM.LEFT_ELBOW].includes(j);
      for (let i = st + 1; i <= state.frameIdx; i++) {
        const p0 = rep.frames[i - 1].landmarks[j], p1 = rep.frames[i].landmarks[j];
        if ((p0[3] ?? 1) < 0.25 || (p1[3] ?? 1) < 0.25) continue;
        const a = ((i - st) / (state.frameIdx - st + 1)) * 0.72;
        ctx.strokeStyle = isL ? `rgba(56,189,248,${a.toFixed(2)})` : `rgba(251,146,60,${a.toFixed(2)})`;
        ctx.lineWidth = 1.5 + a * 3;
        ctx.beginPath(); ctx.moveTo(box.x + p0[0] * box.w, box.y + p0[1] * box.h); ctx.lineTo(box.x + p1[0] * box.w, box.y + p1[1] * box.h); ctx.stroke();
      }
    }
    ctx.restore();
  }

  if ($("opt-ghost").checked && !state.hasVideo && state.demoMode !== "ideal" && state.idealRefFrames?.length) {
    const ri = Math.min(state.idealRefFrames.length - 1, Math.round((state.frameIdx / Math.max(1, rep.frames.length - 1)) * (state.idealRefFrames.length - 1)));
    drawSkeleton(state.idealRefFrames[ri].landmarks, box, { ghost: true });
  }
  if ($("opt-skeleton").checked) {
    const faults = $("opt-color-fault").checked ? new Set(fd.fault_groups || []) : new Set();
    drawSkeleton(fd.landmarks, box, {
      faultGroups: faults, showAngles: $("opt-angles").checked,
      angles: fd.angles, exId: ex.id, reconstructedJoints: fd.reconstructed_joints || [],
    });
  }

  $("hud-phase").textContent = fd.phase;
  $("hud-rep").textContent = fd.rep ? `Rep ${fd.rep}/${rep.summary.total_reps}` : `Reps ${rep.summary.total_reps}`;
  $("time-readout").textContent = `${fd.t.toFixed(2)} / ${rep.meta.duration_s.toFixed(2)} s`;
  const prim = fd.angles[ex.primary_angle] ?? ex.ideal_start_angle;
  const span = ex.ideal_peak_angle - ex.ideal_start_angle;
  const prog = Math.abs(span) < 1e-4 ? 0 : Math.max(0, Math.min(1, (prim - ex.ideal_start_angle) / span));
  $("depth-fill").style.height = `${Math.round(prog * 100)}%`;
  $("depth-fill").style.background = prog >= 0.85 ? COLORS.good : prog >= 0.55 ? COLORS.warn : COLORS.left;
  $("depth-live-label").textContent = `${Math.round(prog * 100)}%`;
}

function drawCurveChart() {
  if (!state.report) return;
  const w = curveCanvas.parentElement.getBoundingClientRect().width, h = 185;
  if (w < 80) return;
  cctx.clearRect(0, 0, w, h);
  const pad = { l: 42, r: 16, t: 16, b: 28 }, pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const ideal = state.report.curves.ideal_primary, actual = state.report.curves.actual_primary;
  const bestRep = state.report.summary.total_reps >= 2 && state.report.curves.best_rep_primary?.length === ideal.length
    ? state.report.curves.best_rep_primary
    : null;
  const all = bestRep ? [...ideal, ...actual, ...bestRep] : [...ideal, ...actual];
  const isRatio = state.report.exercise.primary_angle === "knee_to_ankle_ratio";
  const mn = isRatio ? Math.max(0, Math.floor((Math.min(...all) - 0.15) * 10) / 10) : Math.floor((Math.min(...all) - 10) / 10) * 10;
  const mx = isRatio ? Math.ceil((Math.max(...all) + 0.15) * 10) / 10 : Math.ceil((Math.max(...all) + 10) / 10) * 10;
  const ry = Math.max(isRatio ? 0.4 : 20, mx - mn);
  const xOf = (i) => pad.l + (i / (ideal.length - 1)) * pw;
  const yOf = (v) => pad.t + ph - ((v - mn) / ry) * ph;

  cctx.strokeStyle = "rgba(235,241,248,0.08)"; cctx.fillStyle = "#6c7788"; cctx.font = '10.5px "JetBrains Mono", monospace';
  cctx.textAlign = "right"; cctx.textBaseline = "middle";
  for (let k = 0; k <= 4; k++) {
    const v = mn + (ry * k) / 4;
    const y = yOf(v);
    cctx.beginPath(); cctx.moveTo(pad.l, y); cctx.lineTo(w - pad.r, y); cctx.stroke();
    cctx.fillText(isRatio ? `${v.toFixed(1)}×` : `${Math.round(v)}°`, pad.l - 6, y);
  }
  cctx.textBaseline = "top";
  cctx.textAlign = "left";
  cctx.fillText("0% Inicio", pad.l, h - 18);
  cctx.textAlign = "center";
  cctx.fillText("50% Fondo/Pico", xOf(25), h - 18);
  cctx.textAlign = "right";
  cctx.fillText("100% Retorno", w - pad.r, h - 18);
  cctx.save(); cctx.setLineDash([5, 5]); cctx.strokeStyle = "rgba(237,241,246,0.62)"; cctx.lineWidth = 1.8;
  cctx.beginPath(); ideal.forEach((v, i) => (i ? cctx.lineTo(xOf(i), yOf(v)) : cctx.moveTo(xOf(i), yOf(v)))); cctx.stroke(); cctx.restore();
  if (bestRep) {
    cctx.save(); cctx.setLineDash([2, 3]); cctx.strokeStyle = "rgba(34,197,94,0.72)"; cctx.lineWidth = 1.7;
    cctx.beginPath(); bestRep.forEach((v, i) => (i ? cctx.lineTo(xOf(i), yOf(v)) : cctx.moveTo(xOf(i), yOf(v)))); cctx.stroke(); cctx.restore();
  }
  cctx.strokeStyle = COLORS.left; cctx.lineWidth = 2.4;
  cctx.beginPath(); actual.forEach((v, i) => (i ? cctx.lineTo(xOf(i), yOf(v)) : cctx.moveTo(xOf(i), yOf(v)))); cctx.stroke();
  const fd = state.report.frames[state.frameIdx];
  const rep = state.report.reps.find((r) => r.rep === fd.rep);
  if (rep) {
    const cx = pad.l + Math.max(0, Math.min(1, (state.frameIdx - rep.start_idx) / Math.max(1, rep.end_idx - rep.start_idx))) * pw;
    cctx.strokeStyle = "rgba(251,146,60,0.75)"; cctx.lineWidth = 1.2; cctx.beginPath(); cctx.moveTo(cx, pad.t); cctx.lineTo(cx, pad.t + ph); cctx.stroke();
  }
}

// ---------- MediaPipe Pose Landmarker 100% en el navegador ----------
async function createLandmarkerWithDelegate(modelKey, delegate) {
  const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs");
  const fileset = await vision.FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm");
  const url = MODEL_URLS[modelKey] || MODEL_URLS.full;
  return vision.PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: url, delegate },
    runningMode: "VIDEO",
    numPoses: 5,
    minPoseDetectionConfidence: 0.35,
    minPosePresenceConfidence: 0.35,
    minTrackingConfidence: 0.35,
    outputSegmentationMasks: false,
  });
}

async function getLandmarker(modelKey, forceCpu = false) {
  const cacheKey = `${modelKey}:${forceCpu ? "CPU" : "AUTO"}`;
  if (state.landmarkerCache[cacheKey]) return state.landmarkerCache[cacheKey];
  let lm;
  let usedDelegate = "CPU";
  if (!forceCpu) {
    try {
      lm = await createLandmarkerWithDelegate(modelKey, "GPU");
      usedDelegate = "GPU";
    } catch (gpuErr) {
      console.warn("GPU delegate no disponible, usando CPU:", gpuErr);
      lm = await createLandmarkerWithDelegate(modelKey, "CPU");
      usedDelegate = "CPU";
    }
  } else {
    lm = await createLandmarkerWithDelegate(modelKey, "CPU");
  }
  lm._kinetikaDelegate = usedDelegate;
  state.landmarkerCache[cacheKey] = lm;
  return lm;
}

function waitForEventOrTimeout(target, eventName, timeoutMs = 4500) {
  return new Promise((resolve, reject) => {
    let done = false;
    const finish = (fn, arg) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      target.removeEventListener(eventName, onOk);
      target.removeEventListener("error", onErr);
      fn(arg);
    };
    const onOk = () => finish(resolve);
    const onErr = () => finish(reject, new Error("No se pudo decodificar el fotograma del vídeo."));
    const timer = setTimeout(() => finish(resolve), timeoutMs);
    target.addEventListener(eventName, onOk, { once: true });
    target.addEventListener("error", onErr, { once: true });
  });
}

async function ensureVideoReady(v) {
  if (v.readyState >= 2 && v.videoWidth > 0) return;
  await new Promise((resolve, reject) => {
    let done = false;
    const finish = (fn, arg) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      v.removeEventListener("loadeddata", checkReady);
      v.removeEventListener("canplay", checkReady);
      v.removeEventListener("loadedmetadata", checkMeta);
      v.removeEventListener("error", onErr);
      fn(arg);
    };
    const checkReady = () => {
      if (v.readyState >= 2 && v.videoWidth > 0) finish(resolve);
    };
    const checkMeta = () => {
      // Forzar carga del primer frame en navegadores móviles
      if (v.readyState >= 2 && v.videoWidth > 0) finish(resolve);
      else try { v.currentTime = 0.001; } catch {}
    };
    const onErr = () => finish(reject, new Error("Formato de vídeo no soportado. Prueba MP4 (H.264) o WebM."));
    const timer = setTimeout(() => {
      if (v.videoWidth > 0) finish(resolve);
      else finish(reject, new Error("El vídeo tardó demasiado en cargar. Prueba un clip más corto o MP4 (H.264)."));
    }, 15000);
    v.addEventListener("loadeddata", checkReady);
    v.addEventListener("canplay", checkReady);
    v.addEventListener("loadedmetadata", checkMeta);
    v.addEventListener("error", onErr);
    v.load();
  });
}

async function seekVideo(v, t) {
  const dur = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : t;
  const target = Math.max(0, Math.min(Math.max(0, dur - 0.02), t));
  // Evitar el deadlock clásico de HTML5 <video> cuando currentTime ya coincide con target (t === 0)
  if (Math.abs((v.currentTime || 0) - target) < 0.008 && v.readyState >= 2) {
    return;
  }
  const wait = waitForEventOrTimeout(v, "seeked", 4000);
  v.currentTime = target;
  await wait;
}

function yieldUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function reanalyzeCurrentVideo(exerciseId, preserveFrame = false) {
  if (!state.rawPoses) return;
  const rep = analyzePoseSequence(state.rawPoses, state.rawTimestamps, state.rawFps, exerciseId, state.rawMeta);
  applyReport(rep, false, preserveFrame);
}

async function processVideoInBrowser(file) {
  if (!file) return;
  state.cancelProc = false;
  $("loading-overlay").hidden = false;
  $("loading-bar").style.width = "3%";
  $("loading-title").textContent = `Preparando «${file.name}»...`;
  $("loading-sub").textContent = "Cargando vídeo localmente (no se sube a ningún servidor)...";

  const objUrl = URL.createObjectURL(file);
  const probe = document.createElement("video");
  probe.muted = true;
  probe.playsInline = true;
  probe.setAttribute("playsinline", "");
  probe.setAttribute("muted", "");
  probe.preload = "auto";
  probe.style.cssText = "position:fixed;left:-9999px;top:0;width:2px;height:2px;opacity:0.001;pointer-events:none;";
  document.body.appendChild(probe);
  probe.src = objUrl;

  const inferCanvas = document.createElement("canvas");
  const inferCtx = inferCanvas.getContext("2d", { willReadFrequently: false });
  let wakeLock = null;

  try {
    // Mantener la pantalla encendida en móvil para evitar que el sistema frene CPU/GPU a mitad del análisis
    if (navigator.wakeLock?.request) {
      try { wakeLock = await navigator.wakeLock.request("screen"); } catch {}
    }
    await ensureVideoReady(probe);
    const dur = probe.duration;
    if (!dur || !Number.isFinite(dur) || dur < 0.3) throw new Error("Duración del vídeo inválida o demasiado corta.");

    const modelKey = $("model-select").value;
    const wantsVit = modelKey.startsWith("vitpose");
    const wantsYolo = modelKey.startsWith("yolo");
    $("loading-bar").style.width = "6%";

    let yoloDetector = null;
    let landmarker = null;
    let activeEngineLabel = modelKey;

    if (wantsVit) {
      $("loading-title").textContent = "Cargando YOLO26n + ViTPose...";
      $("loading-sub").textContent = "Primera vez: descarga los modelos a la caché local de tu navegador.";
      await yieldUI();
      try {
        yoloDetector = await getTopDownVitPoseDetector(modelKey, (msg) => {
          $("loading-sub").textContent = msg;
        });
        if (yoloDetector.resetTracking) yoloDetector.resetTracking();
        activeEngineLabel = `${yoloDetector.label || yoloDetector.modelKey.toUpperCase()} · ${yoloDetector.delegate}`;
      } catch (vitErr) {
        console.warn("ViTPose no disponible, usando YOLO26m como respaldo:", vitErr);
        try {
          yoloDetector = await getYoloPoseDetector("yolo_auto", (msg) => {
            $("loading-sub").textContent = msg;
          });
          activeEngineLabel = `${yoloDetector.modelKey.toUpperCase()} · ${yoloDetector.delegate}`;
        } catch (yoloErr) {
          console.warn("YOLO26 no disponible, usando MediaPipe Full como respaldo:", yoloErr);
          landmarker = await getLandmarker("full", false);
          activeEngineLabel = `MediaPipe full · ${landmarker._kinetikaDelegate}`;
        }
      }
    } else if (wantsYolo) {
      $("loading-title").textContent = "Cargando YOLO26 Pose...";
      $("loading-sub").textContent = "Primera vez: descarga el modelo a la caché local de tu navegador.";
      await yieldUI();
      try {
        yoloDetector = await getYoloPoseDetector(modelKey, (msg) => {
          $("loading-sub").textContent = msg;
        });
        activeEngineLabel = `${yoloDetector.modelKey.toUpperCase()} · ${yoloDetector.delegate}`;
      } catch (yoloErr) {
        console.warn("YOLO26 Pose no disponible, usando MediaPipe Full como respaldo:", yoloErr);
        $("loading-title").textContent = "Cargando MediaPipe (full)...";
        $("loading-sub").textContent = "Respaldo automático activado.";
        await yieldUI();
        landmarker = await getLandmarker("full", false);
        activeEngineLabel = `MediaPipe full · ${landmarker._kinetikaDelegate}`;
      }
    } else {
      $("loading-title").textContent = `Cargando MediaPipe (${modelKey})...`;
      $("loading-sub").textContent = "Primera vez: descarga el modelo a la caché de tu navegador.";
      await yieldUI();
      landmarker = await getLandmarker(modelKey, false);
      activeEngineLabel = `MediaPipe ${modelKey} · ${landmarker._kinetikaDelegate}`;
    }

    // Ajustar resolución de inferencia: 640px basta para YOLO solo (ahorra RAM/copia en móvil); 720px para recortes ViTPose
    const srcW = probe.videoWidth || 720;
    const srcH = probe.videoHeight || 405;
    const maxInferDim = yoloDetector?.isTopDown ? 720 : 640;
    const scale = Math.min(1, maxInferDim / Math.max(srcW, srcH));
    inferCanvas.width = Math.max(2, Math.round(srcW * scale));
    inferCanvas.height = Math.max(2, Math.round(srcH * scale));

    // FPS adaptativo según aceleración real o preferencia explícita del usuario
    const fpsChoice = $("fps-select")?.value || "auto";
    const isGpuRun = Boolean(yoloDetector?.isGpu || (!yoloDetector && landmarker?._kinetikaDelegate === "GPU"));
    const threads = yoloDetector?.threads || 1;
    let sampleFps;
    if (fpsChoice !== "auto" && Number.isFinite(Number(fpsChoice))) {
      sampleFps = Number(fpsChoice);
    } else if (isGpuRun) {
      sampleFps = dur > 25 ? 12 : 15;
    } else if (threads >= 2) {
      sampleFps = dur > 22 ? 10 : 12;
    } else {
      sampleFps = dur > 18 ? 8 : 10;
    }
    const maxDur = Math.min(dur, 45);
    const totalSteps = Math.max(1, Math.floor(maxDur * sampleFps));
    const aspect = srcW / Math.max(srcH, 1);

    // Muestrear hasta 6 fotogramas reducidos (<= 240px) para estimar inclinación por bordes verticales del entorno
    const rollCanvas = document.createElement("canvas");
    const rScale = Math.min(1, 240 / Math.max(inferCanvas.width, inferCanvas.height, 1));
    rollCanvas.width = Math.max(16, Math.round(inferCanvas.width * rScale));
    rollCanvas.height = Math.max(16, Math.round(inferCanvas.height * rScale));
    const rollCtx = rollCanvas.getContext("2d", { willReadFrequently: true });
    const nRollSamples = Math.min(6, totalSteps);
    const rollSampleSet = new Set();
    for (let k = 0; k < nRollSamples; k++) {
      rollSampleSet.add(Math.min(totalSteps - 1, Math.round((k * (totalSteps - 1)) / Math.max(1, nRollSamples - 1))));
    }
    const rollFrames = [];

    const candsPerFrame = [];
    const worldCandsPerFrame = [];
    const allTs = [];

    $("loading-title").textContent = `Analizando «${file.name}»...`;
    $("loading-sub").textContent = `0/${totalSteps} fotogramas (${sampleFps} FPS) · ${activeEngineLabel}`;
    await yieldUI();
    const loopStartMs = performance.now();

    for (let i = 0; i < totalSteps; i++) {
      if (state.cancelProc) throw new Error("Análisis cancelado.");
      const t = i / sampleFps;
      await seekVideo(probe, t);

      if (probe.readyState < 2 && i > 0) {
        await waitForEventOrTimeout(probe, "loadeddata", 1500);
      }
      inferCtx.drawImage(probe, 0, 0, inferCanvas.width, inferCanvas.height);
      if (rollSampleSet.has(i)) {
        try {
          rollCtx.drawImage(inferCanvas, 0, 0, rollCanvas.width, rollCanvas.height);
          rollFrames.push(rollCtx.getImageData(0, 0, rollCanvas.width, rollCanvas.height));
        } catch {}
      }

      const cands = [];
      const wcands = [];

      if (yoloDetector) {
        const yoloPoses = await yoloDetector.detect(inferCanvas, 0.22);
        for (const p of yoloPoses) {
          cands.push(p);
          wcands.push(null);
        }
      } else {
        state.globalLastTsMs += Math.max(1, Math.round(1000 / sampleFps));
        let result;
        try {
          result = landmarker.detectForVideo(inferCanvas, state.globalLastTsMs);
        } catch (infErr) {
          if (landmarker._kinetikaDelegate !== "CPU") {
            console.warn("Reintentando inferencia con delegado CPU:", infErr);
            landmarker = await getLandmarker(modelKey, true);
            activeEngineLabel = `MediaPipe ${modelKey} · CPU`;
            state.globalLastTsMs += 50;
            result = landmarker.detectForVideo(inferCanvas, state.globalLastTsMs);
          } else {
            throw infErr;
          }
        }
        const rawLms = result.landmarks || [];
        const rawWorld = result.worldLandmarks || [];
        for (let pi = 0; pi < rawLms.length; pi++) {
          cands.push(rawLms[pi].map((p) => [p.x, p.y, p.z ?? 0, p.visibility ?? 1]));
          wcands.push(
            pi < rawWorld.length && rawWorld[pi]?.length >= 33
              ? rawWorld[pi].map((p) => [p.x, p.y, p.z ?? 0, p.visibility ?? 1])
              : null
          );
        }
      }

      candsPerFrame.push(cands);
      worldCandsPerFrame.push(wcands);
      allTs.push(t);

      const pct = Math.min(99, 6 + Math.round(((i + 1) / totalSteps) * 93));
      const elapsedMs = performance.now() - loopStartMs;
      const msPerF = elapsedMs / (i + 1);
      const etaS = Math.max(0, Math.round(((totalSteps - (i + 1)) * msPerF) / 1000));
      $("loading-bar").style.width = `${pct}%`;
      $("loading-sub").textContent = `${i + 1}/${totalSteps} f (${sampleFps} FPS) · ${Math.round(msPerF)} ms/f · ETA ${etaS}s · ${activeEngineLabel}`;
      if (i % 2 === 0 || i === totalSteps - 1) await yieldUI();
    }

    const wallRoll = estimateRollFromImageDataList(rollFrames);

    const { isolated, stats } = selectPrimarySubject(candsPerFrame);
    // Emparejar worldLandmarks 3D con la persona principal elegida en cada fotograma
    const isolatedWorld = isolated.map((chosen, fi) => {
      if (!chosen) return null;
      const cands = candsPerFrame[fi] || [];
      const wcands = worldCandsPerFrame[fi] || [];
      for (let ci = 0; ci < cands.length; ci++) {
        if (cands[ci] === chosen) return wcands[ci] || null;
      }
      return null;
    });
    const detRaw = isolated.filter(Boolean).length;
    const filled = interpolateMissing(isolated, 14);
    const filledWorld = interpolateMissing(isolatedWorld, 14);
    // Suavizado ligero One-Euro (alta frecuencia de corte para no introducir retardo de fase ni aplanar picos;
    // el suavizado principal de fase cero lo aplica Savitzky-Golay dentro de refinePoseSequence).
    const smoother = new PoseSmoother(3.4, 0.14, 1.0, 0.25);
    const posesRaw = [], worldPoses = [], timestamps = [];
    filled.forEach((p, idx) => {
      if (!p) return;
      posesRaw.push(smoother.smooth(p, allTs[idx]));
      worldPoses.push(filledWorld[idx] || null);
      timestamps.push(allTs[idx]);
    });

    if (posesRaw.length < 4) {
      throw new Error("No se detectó suficientemente a la persona principal. Prueba con cuerpo completo visible y buena luz.");
    }

    // Refinamiento cinemático en espacio isotrópico (corrige proporción ancho/alto)
    const { poses, reconstructed, stats: refStats } = refinePoseSequence(posesRaw, sampleFps, aspect);

    if (state.videoObjectUrl) URL.revokeObjectURL(state.videoObjectUrl);
    state.videoObjectUrl = objUrl;
    state.hasVideo = true;
    videoEl.src = objUrl;
    videoEl.playbackRate = state.speed;
    videoEl.load();

    state.rawPoses = poses;
    state.rawTimestamps = timestamps;
    state.rawFps = sampleFps;
    state.rawMeta = {
      filename: file.name,
      width: probe.videoWidth || 1280,
      height: probe.videoHeight || 720,
      detection_rate: Math.round((detRaw / totalSteps) * 1000) / 10,
      isolation: stats,
      refinement: refStats,
      wall_roll_deg: wallRoll.roll_deg,
      wall_conf: wallRoll.conf,
      manual_roll_deg: null,
      world_poses: worldPoses,
      reconstructed_joints: reconstructed,
      engine_label: activeEngineLabel,
      is_demo: false,
    };

    $("demo-segmented").hidden = true;
    $("btn-record-webm").hidden = false;

    const exChoice = $("exercise-select").value;
    const rep = analyzePoseSequence(poses, timestamps, sampleFps, exChoice, state.rawMeta);
    applyReport(rep, false);
    setPlaying(true);
    const isoMsg = stats.distractor_people_count > 0 ? ` · ${stats.distractor_people_count} persona(s) de fondo filtradas` : "";
    const recMsg = refStats.reconstructed_frames > 0 ? ` · ${refStats.reconstructed_frames} fr. reconstruidos` : "";
    const camRoll = rep.meta.camera?.roll_deg || 0;
    const rollMsg = Math.abs(camRoll) >= 1.0 ? ` · suelo nivelado ${camRoll > 0 ? "+" : ""}${camRoll.toFixed(1)}°` : "";
    showToast(`¡Listo! ${rep.exercise.name_es} (${Math.round(rep.summary.form_score)}/100)${isoMsg}${recMsg}${rollMsg}`, 5200);
  } catch (err) {
    console.error("Error procesando vídeo:", err);
    if (err.message !== "Análisis cancelado.") showToast(`Error: ${err.message}`, 7000);
    if (!state.hasVideo) URL.revokeObjectURL(objUrl);
  } finally {
    if (wakeLock) {
      try { await wakeLock.release(); } catch {}
    }
    probe.removeAttribute("src");
    probe.remove();
    $("loading-overlay").hidden = true;
  }
}

async function exportAnnotatedWebM() {
  if (!state.hasVideo || !state.report?.frames.length) return;
  if (!canvas.captureStream || typeof MediaRecorder === "undefined") {
    showToast("Tu navegador no soporta exportación WebM directa.");
    return;
  }
  const btn = $("btn-record-webm");
  btn.disabled = true;
  btn.textContent = "Grabando...";
  setPlaying(false);
  const fps = Math.min(30, state.report.meta.fps || 20);
  const stream = canvas.captureStream(fps);
  const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9") ? "video/webm;codecs=vp9" : "video/webm";
  const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 3_500_000 });
  const chunks = [];
  rec.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
  rec.onstop = () => {
    const blob = new Blob(chunks, { type: "video/webm" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `kinetika_${state.report.exercise.id}_anotado.webm`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    btn.disabled = false;
    btn.textContent = "Exportar vídeo WebM";
    showToast("Vídeo anotado WebM descargado.");
  };
  rec.start();
  for (let i = 0; i < state.report.frames.length; i++) {
    state.frameIdx = i;
    await seekVideo(videoEl, state.report.frames[i].t);
    drawCurrentFrame();
    await new Promise((r) => setTimeout(r, Math.max(20, 1000 / fps)));
  }
  rec.stop();
}

function tick(ts) {
  if (!state.lastRafTs) state.lastRafTs = ts;
  const dt = Math.min(0.1, (ts - state.lastRafTs) / 1000);
  state.lastRafTs = ts;
  if (state.report?.frames.length > 1) {
    if (state.hasVideo && videoEl.readyState >= 2) {
      if (!videoEl.paused) {
        const curT = videoEl.currentTime;
        const frames = state.report.frames;
        let lo = 0, hi = frames.length - 1;
        while (lo < hi) { const m = (lo + hi + 1) >> 1; if (frames[m].t <= curT) lo = m; else hi = m - 1; }
        state.frameIdx = lo;
        $("timeline-slider").value = String(lo);
      }
      drawCurrentFrame();
      drawCurveChart();
    } else if (state.playing) {
      state.accumS += dt * state.speed;
      const step = 1 / (state.report.meta.fps || 25);
      if (state.accumS >= step) {
        const adv = Math.floor(state.accumS / step);
        state.accumS -= adv * step;
        state.frameIdx = (state.frameIdx + adv) % state.report.frames.length;
        $("timeline-slider").value = String(state.frameIdx);
        drawCurrentFrame();
        drawCurveChart();
      }
    }
  }
  requestAnimationFrame(tick);
}

// Eventos
$("btn-upload-trigger").onclick = () => $("video-file-input").click();
$("video-file-input").onchange = (e) => { if (e.target.files?.[0]) processVideoInBrowser(e.target.files[0]); e.target.value = ""; };
$("btn-cancel-proc").onclick = () => { state.cancelProc = true; };
$("btn-record-webm").onclick = exportAnnotatedWebM;
$("exercise-select").onchange = (e) => {
  const val = e.target.value;
  if (state.rawPoses) reanalyzeCurrentVideo(val);
  else if (val !== "auto") {
    if (["squat", "deadlift", "bicep_curl", "pushup", "hip_thrust"].includes(val)) {
      loadDemo(val, state.demoMode);
    } else if (EXERCISES[val]) {
      showToast(`Sube un vídeo para analizar «${EXERCISES[val].name_es}» (la simulación de ejemplo solo incluye 5 ejercicios base).`, 4600);
    }
  }
};
$("btn-demo-ideal").onclick = () => loadDemo(state.currentExercise, "ideal");
$("btn-demo-fault").onclick = () => loadDemo(state.currentExercise, "fault");
$("btn-demo-fatigue").onclick = () => loadDemo(state.currentExercise, "fatigue");
$("btn-play").onclick = () => setPlaying(!state.playing);
$("btn-prev-frame").onclick = () => { setPlaying(false); jumpToFrame(state.frameIdx - 1); };
$("btn-next-frame").onclick = () => { setPlaying(false); jumpToFrame(state.frameIdx + 1); };
$("timeline-slider").oninput = (e) => { setPlaying(false); jumpToFrame(Number(e.target.value)); };
document.querySelectorAll(".speed-btn").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".speed-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.speed = Number(b.dataset.speed);
    videoEl.playbackRate = state.speed;
  };
});
["opt-isolate", "opt-skeleton", "opt-trails", "opt-angles", "opt-ghost", "opt-color-fault", "opt-floor"].forEach((id) => {
  $(id).onchange = () => {
    if (id === "opt-floor" && state.report && state.rawPoses && !state.report.meta?.is_demo) {
      const cam = state.report.meta?.camera;
      $("floor-adjust-wrap").hidden = !($("opt-floor").checked || (cam && (cam.floor_y_norm !== null && cam.floor_y_norm !== undefined || cam.roll_source === "manual")));
    }
    drawCurrentFrame();
  };
});
$("floor-roll-slider").oninput = (e) => {
  if (!state.rawMeta) return;
  state.rawMeta.manual_roll_deg = Number(e.target.value);
  reanalyzeCurrentVideo($("exercise-select").value, true);
};
$("btn-floor-auto").onclick = () => {
  if (!state.rawMeta) return;
  state.rawMeta.manual_roll_deg = null;
  reanalyzeCurrentVideo($("exercise-select").value, true);
};
document.querySelectorAll(".tab-btn").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    b.classList.add("active");
    $(`tab-${b.dataset.tab}`).classList.add("active");
  };
});
$("btn-snapshot").onclick = () => { const a = document.createElement("a"); a.download = `kinetika_pose_${state.frameIdx}.png`; a.href = canvas.toDataURL("image/png"); a.click(); };
$("btn-export-json").onclick = () => {
  if (!state.report) return;
  const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: "application/json" });
  const u = URL.createObjectURL(blob); const a = document.createElement("a"); a.href = u; a.download = `kinetika_${state.report.exercise.id}.json`; a.click(); URL.revokeObjectURL(u);
};
$("btn-export-md").onclick = () => {
  if (!state.report) return;
  const blob = new Blob([renderMarkdownSummary(state.report)], { type: "text/markdown;charset=utf-8" });
  const u = URL.createObjectURL(blob); const a = document.createElement("a"); a.href = u; a.download = `informe_${state.report.exercise.id}.md`; a.click(); URL.revokeObjectURL(u);
};
const stage = $("stage-frame");
["dragenter", "dragover"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.add("dragover"); $("dropzone-overlay").hidden = false; }));
["dragleave", "drop"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.remove("dragover"); $("dropzone-overlay").hidden = true; }));
stage.addEventListener("drop", (e) => { const f = e.dataTransfer?.files?.[0]; if (f) processVideoInBrowser(f); });
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
  else if (e.code === "ArrowLeft") { e.preventDefault(); setPlaying(false); jumpToFrame(state.frameIdx - 1); }
  else if (e.code === "ArrowRight") { e.preventDefault(); setPlaying(false); jumpToFrame(state.frameIdx + 1); }
});
window.addEventListener("resize", resizeCanvases);
populateExerciseSelect();
detectDeviceCapabilities().then((caps) => {
  const pill = $("hw-caps-pill");
  if (!pill) return;
  pill.textContent = caps.summary;
  pill.classList.toggle("hw-gpu", caps.webgpu);
  pill.classList.toggle("hw-mt", !caps.webgpu && caps.recommendedThreads > 1);
  pill.title = `Núcleos: ${caps.cores} · WebGPU: ${caps.webgpu ? (caps.webgpuFp16 ? "Sí (FP16)" : "Sí") : "No"} · Aislado (SharedArrayBuffer): ${caps.isolated ? "Sí" : "No"} · Hilos WASM: ${caps.recommendedThreads} · SIMD: ${caps.wasmSimd ? "Sí" : "No"} · WebNN: ${caps.webnn ? "Presente" : "No"}`;
}).catch(() => {});
resizeCanvases();
loadDemo("squat", "ideal");
requestAnimationFrame(tick);
