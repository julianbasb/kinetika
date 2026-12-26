(() => {
  "use strict";

  const LM = {
    NOSE: 0, LEFT_EAR: 7, RIGHT_EAR: 8,
    LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12,
    LEFT_ELBOW: 13, RIGHT_ELBOW: 14,
    LEFT_WRIST: 15, RIGHT_WRIST: 16,
    LEFT_INDEX: 19, RIGHT_INDEX: 20,
    LEFT_HIP: 23, RIGHT_HIP: 24,
    LEFT_KNEE: 25, RIGHT_KNEE: 26,
    LEFT_ANKLE: 27, RIGHT_ANKLE: 28,
    LEFT_HEEL: 29, RIGHT_HEEL: 30,
    LEFT_FOOT_INDEX: 31, RIGHT_FOOT_INDEX: 32,
  };

  // Segmentos anatómicos explicitando brazo, antebrazo, muslo, pantorrilla, pie y tronco
  const SEGMENTS = [
    { a: LM.LEFT_SHOULDER, b: LM.RIGHT_SHOULDER, side: "center", group: "tronco", w: 1.1 },
    { a: LM.LEFT_HIP, b: LM.RIGHT_HIP, side: "center", group: "tronco", w: 1.1 },
    { a: LM.LEFT_SHOULDER, b: LM.LEFT_HIP, side: "left", group: "tronco", w: 1.0 },
    { a: LM.RIGHT_SHOULDER, b: LM.RIGHT_HIP, side: "right", group: "tronco", w: 1.0 },
    // Brazo y antebrazo izq
    { a: LM.LEFT_SHOULDER, b: LM.LEFT_ELBOW, side: "left", group: "brazo", w: 1.25 },
    { a: LM.LEFT_ELBOW, b: LM.LEFT_WRIST, side: "left", group: "antebrazo", w: 1.05 },
    { a: LM.LEFT_WRIST, b: LM.LEFT_INDEX, side: "left", group: "mano", w: 0.7 },
    // Brazo y antebrazo der
    { a: LM.RIGHT_SHOULDER, b: LM.RIGHT_ELBOW, side: "right", group: "brazo", w: 1.25 },
    { a: LM.RIGHT_ELBOW, b: LM.RIGHT_WRIST, side: "right", group: "antebrazo", w: 1.05 },
    { a: LM.RIGHT_WRIST, b: LM.RIGHT_INDEX, side: "right", group: "mano", w: 0.7 },
    // Pierna izq: muslo, pantorrilla y pie
    { a: LM.LEFT_HIP, b: LM.LEFT_KNEE, side: "left", group: "muslo", w: 1.35 },
    { a: LM.LEFT_KNEE, b: LM.LEFT_ANKLE, side: "left", group: "pantorrilla", w: 1.1 },
    { a: LM.LEFT_ANKLE, b: LM.LEFT_HEEL, side: "left", group: "pie", w: 0.8 },
    { a: LM.LEFT_HEEL, b: LM.LEFT_FOOT_INDEX, side: "left", group: "pie", w: 0.85 },
    { a: LM.LEFT_ANKLE, b: LM.LEFT_FOOT_INDEX, side: "left", group: "pie", w: 0.7 },
    // Pierna der: muslo, pantorrilla y pie
    { a: LM.RIGHT_HIP, b: LM.RIGHT_KNEE, side: "right", group: "muslo", w: 1.35 },
    { a: LM.RIGHT_KNEE, b: LM.RIGHT_ANKLE, side: "right", group: "pantorrilla", w: 1.1 },
    { a: LM.RIGHT_ANKLE, b: LM.RIGHT_HEEL, side: "right", group: "pie", w: 0.8 },
    { a: LM.RIGHT_HEEL, b: LM.RIGHT_FOOT_INDEX, side: "right", group: "pie", w: 0.85 },
    { a: LM.RIGHT_ANKLE, b: LM.RIGHT_FOOT_INDEX, side: "right", group: "pie", w: 0.7 },
  ];

  const KEY_JOINTS = [
    LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW,
    LM.LEFT_WRIST, LM.RIGHT_WRIST, LM.LEFT_HIP, LM.RIGHT_HIP,
    LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
    LM.LEFT_HEEL, LM.RIGHT_HEEL, LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX,
  ];

  const TRAIL_JOINTS = [
    LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
    LM.LEFT_WRIST, LM.RIGHT_WRIST, LM.LEFT_ELBOW, LM.RIGHT_ELBOW,
  ];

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
    idealRefFrames: null,
    idealCache: {},
    currentExercise: "squat",
    demoFaulty: false,
    frameIdx: 0,
    playing: true,
    speed: 1,
    hasVideo: false,
    videoModeAnnotated: false,
    lastRafTs: 0,
    accumS: 0,
  };

  const $ = (id) => document.getElementById(id);
  const canvas = $("pose-canvas");
  const ctx = canvas.getContext("2d");
  const curveCanvas = $("curve-canvas");
  const cctx = curveCanvas.getContext("2d");
  const videoEl = $("source-video");

  function showToast(msg, ms = 3200) {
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

  async function loadDemo(exerciseId, mode = "ideal") {
    const supported = ["squat", "deadlift", "bicep_curl", "pushup", "overhead_press", "lunge", "lateral_raise"];
    const targetEx = supported.includes(exerciseId) ? exerciseId : "squat";
    const faulty = mode === "fault";
    const fatigued = mode === "fatigue";
    state.currentExercise = targetEx;
    state.demoMode = mode;
    state.demoFaulty = faulty || fatigued;
    state.hasVideo = false;
    state.videoModeAnnotated = false;
    videoEl.pause();
    videoEl.removeAttribute("src");
    videoEl.hidden = true;
    $("btn-download-video").hidden = true;
    $("btn-view-mode").hidden = true;
    $("demo-controls").hidden = false;
    $("btn-demo-ideal").classList.toggle("active", mode === "ideal");
    $("btn-demo-fault").classList.toggle("active", mode === "fault");
    $("btn-demo-fatigue").classList.toggle("active", mode === "fatigue");

    try {
      const qs = fatigued ? "fatigued=true" : `faulty=${faulty}`;
      const repRes = await fetch(`/api/demo/${targetEx}?${qs}`);
      if (!repRes.ok) throw new Error("No se pudo cargar la simulación");
      const rep = await repRes.json();
      if (mode === "ideal") {
        state.idealCache[targetEx] = rep.frames;
        state.idealRefFrames = rep.frames;
      } else if (state.idealCache[targetEx]) {
        state.idealRefFrames = state.idealCache[targetEx];
      } else {
        const idealRes = await fetch(`/api/demo/${targetEx}?faulty=false`);
        state.idealRefFrames = idealRes.ok ? (await idealRes.json()).frames : null;
        if (state.idealRefFrames) state.idealCache[targetEx] = state.idealRefFrames;
      }
      applyReport(rep, true);
    } catch (err) {
      showToast("Error cargando simulación: " + err.message);
    }
  }

  function applyReport(report, isDemo = false) {
    state.report = report;
    state.frameIdx = 0;
    state.accumS = 0;

    const ex = report.exercise;
    const sm = report.summary;
    const meta = report.meta;
    const ft = report.fatigue || {};
    const iso = meta.isolation || null;

    const badge = $("source-badge");
    if (isDemo || meta.is_demo) {
      badge.textContent = "Simulación de ejemplo";
      badge.className = "status-tag status-demo";
    } else {
      const extraIso = iso && iso.distractor_people_count > 0 ? ` · ${iso.distractor_people_count} fondo desc.` : "";
      badge.textContent = `Sujeto aislado · ${meta.detection_rate || 100}% tracking${extraIso}`;
      badge.className = "status-tag status-live";
    }
    $("source-filename").textContent = `${ex.name_es} · ${meta.filename} (${meta.duration_s}s, vista ${meta.view_plane})`;

    // Anillo de puntuación
    const score = Math.round(sm.form_score);
    const circ = 2 * Math.PI * 37;
    const ring = $("score-ring-fg");
    const toneColor = sm.verdict_tone === "good" ? COLORS.good : sm.verdict_tone === "warning" ? COLORS.warn : COLORS.err;
    ring.style.stroke = toneColor;
    ring.style.strokeDasharray = String(circ);
    ring.style.strokeDashoffset = String(circ * (1 - score / 100));
    $("metric-score").textContent = String(score);
    $("verdict-label").textContent = sm.verdict_label;
    $("verdict-label").style.color = toneColor;
    $("exercise-heading").textContent = ex.name_es + (ex.auto_detected ? ` (auto ${Math.round(ex.confidence * 100)}%)` : "");
    $("exercise-desc").textContent = ex.description_es;

    const detEl = $("detect-reasons");
    if (ex.detection_reasons_es && ex.detection_reasons_es.length) {
      detEl.textContent = `Detección: ${ex.detection_reasons_es[0]}`;
    } else {
      detEl.textContent = "";
    }

    // Tarjeta RIR / Fallo muscular
    const rirVal = $("metric-rir");
    const rirConf = $("metric-rir-conf");
    const rirVloss = $("metric-vloss");
    rirVal.textContent = ft.rir_range_label || "Sin datos";
    const rirColor = ft.zone === "failure" ? COLORS.err : ft.zone === "near_failure" ? COLORS.warn : ft.zone === "moderate" ? COLORS.left : COLORS.good;
    rirVal.style.color = rirColor;
    rirConf.textContent = `Conf. ${ft.confidence || "baja"}`;
    rirConf.className = `issue-badge ${ft.zone === "failure" ? "badge-error" : ft.zone === "near_failure" ? "badge-warning" : "badge-good"}`;
    rirVloss.textContent = `Pérdida vel. ${Math.round(ft.velocity_loss_pct || 0)}%`;

    // KPIs
    $("metric-reps").textContent = `${sm.valid_reps} / ${sm.total_reps}`;
    $("metric-reps-sub").textContent = sm.total_reps === 1 ? "repetición válida" : "válidas / totales";
    $("metric-depth").textContent = `${Math.round(sm.depth_pct)}%`;
    $("metric-rom-sub").textContent = `${Math.round(sm.rom_deg)}° de recorrido`;
    $("metric-tempo").textContent = `${sm.avg_eccentric_s.toFixed(1)} / ${sm.avg_concentric_s.toFixed(1)}s`;
    $("metric-sym").textContent = sm.symmetry_pct !== null && sm.symmetry_pct !== undefined ? `${Math.round(sm.symmetry_pct)}%` : "N/A";
    $("metric-sym-sub").textContent = sm.symmetry_pct !== null && sm.symmetry_pct !== undefined ? "simetría bilateral" : "vista lateral (1 plano)";

    // Curva ideal vs real
    $("curve-title").textContent = `${ex.primary_label_es} frente a la referencia ideal`;
    $("curve-match-chip").textContent = `Coincidencia ${Math.round(sm.curve_match_pct)}% · RMSE ${sm.rmse_deg}°`;

    // Timeline
    const slider = $("timeline-slider");
    slider.min = "0";
    slider.max = String(Math.max(0, report.frames.length - 1));
    slider.value = "0";

    renderMusclePanel(report.muscles, sm.disclaimer_es);
    renderFatiguePanel(ft);
    renderRepsPanel(report.reps);
    renderIssuesPanel(report.issues);

    drawCurrentFrame();
    drawCurveChart();
  }

  function renderFatiguePanel(ft) {
    $("fatigue-explanation").textContent = ft.explanation_es || "Sin datos suficientes de fatiga.";
    $("fatigue-disclaimer").textContent = ft.disclaimer_es || "";

    const mini = $("fatigue-metrics-row");
    mini.innerHTML = `
      <div class="fatigue-mini"><strong>-${Math.round(ft.velocity_loss_pct || 0)}%</strong><span>Velocidad</span></div>
      <div class="fatigue-mini"><strong>-${Math.round(ft.depth_drop_pct || 0)}%</strong><span>Profundidad</span></div>
      <div class="fatigue-mini"><strong>${ft.sticking_point_detected ? `Rep #${ft.sticking_point_rep}` : "No"}</strong><span>Sticking point</span></div>
    `;

    const list = $("fatigue-list");
    list.innerHTML = "";
    (ft.per_rep_fatigue || []).forEach((p) => {
      const col = p.estimated_rir <= 1.0 ? COLORS.err : p.estimated_rir <= 2.3 ? COLORS.warn : COLORS.good;
      const pct = Math.max(8, Math.min(100, Math.round(p.grind_score)));
      const row = document.createElement("div");
      row.className = "muscle-row";
      row.innerHTML = `
        <div class="muscle-name">Rep #${p.rep}<small>${p.con_vel_deg_s}°/s · -${Math.round(p.velocity_loss_pct)}%</small></div>
        <div class="bar-bg"><div class="bar-fg" style="width:${pct}%; background:${col}"></div></div>
        <span class="mono" style="text-align:right; color:${col}">RIR ${p.estimated_rir}</span>
      `;
      list.appendChild(row);
    });
  }

  function renderMusclePanel(muscles, disclaimer) {
    // Limpiar SVG
    document.querySelectorAll(".muscle-region").forEach((el) => {
      el.style.fill = "#242b38";
      el.style.opacity = "0.95";
    });

    const roleEs = {
      primary: "Principal",
      secondary: "Secundario",
      stabilizer: "Estabilizador",
      compensatory: "Compensación",
    };

    const listEl = $("muscle-list");
    listEl.innerHTML = "";

    const sorted = [...muscles].sort((a, b) => b.activation_pct - a.activation_pct);
    sorted.forEach((m) => {
      let fill = "#38bdf8";
      if (m.status === "overload" || m.is_compensatory) fill = COLORS.err;
      else if (m.status === "under") fill = COLORS.warn;
      else if (m.role === "primary") fill = COLORS.good;
      else fill = "#38bdf8";

      document.querySelectorAll(`[data-muscle="${m.muscle_id}"]`).forEach((path) => {
        path.style.fill = fill;
        path.style.opacity = String(0.35 + (m.activation_pct / 100) * 0.65);
      });

      const row = document.createElement("div");
      row.className = "muscle-row";
      row.innerHTML = `
        <div class="muscle-name">${m.name_es}<small>${roleEs[m.role] || m.role}</small></div>
        <div class="bar-bg"><div class="bar-fg" style="width:${Math.round(m.activation_pct)}%; background:${fill}"></div></div>
        <span class="mono" style="text-align:right; color:${fill}">${Math.round(m.activation_pct)}%</span>
      `;
      listEl.appendChild(row);
    });

    $("disclaimer-text").textContent = disclaimer || "";
  }

  function renderRepsPanel(reps) {
    const el = $("reps-list");
    el.innerHTML = "";
    if (!reps || reps.length === 0) {
      el.innerHTML = `<p class="tab-hint">No se segmentaron repeticiones completas en este clip. Prueba con un vídeo de 1 o más repeticiones claras.</p>`;
      return;
    }
    reps.forEach((r) => {
      const col = r.form_score >= 85 ? COLORS.good : r.form_score >= 70 ? COLORS.warn : COLORS.err;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rep-item";
      btn.innerHTML = `
        <span class="rep-num">#${r.rep}</span>
        <div>
          <div style="font-weight:600; font-size:12.5px;">Prof. ${Math.round(r.depth_pct)}% · ${Math.round(r.rom_deg)}° ROM</div>
          <div class="rep-meta">${r.start_t}–${r.end_t}s · Exc ${r.eccentric_s}s / Conc ${r.concentric_s}s${r.faults.length ? ` · ${r.faults.length} alerta${r.faults.length > 1 ? "s" : ""}` : ""}</div>
        </div>
        <span class="rep-score" style="color:${col}">${Math.round(r.form_score)}</span>
      `;
      btn.addEventListener("click", () => jumpToFrame(r.start_idx, true));
      el.appendChild(btn);
    });
  }

  function renderIssuesPanel(issues) {
    const el = $("issues-list");
    el.innerHTML = "";
    if (!issues || issues.length === 0) {
      el.innerHTML = `
        <div class="issue-card">
          <div class="issue-head">
            <span class="issue-title">Sin desviaciones críticas</span>
            <span class="issue-badge badge-good">Óptimo</span>
          </div>
          <p class="issue-detail">Profundidad, ritmo y alineación articular dentro de los rangos de referencia para este ejercicio.</p>
        </div>
      `;
      return;
    }
    issues.forEach((iss) => {
      const card = document.createElement("div");
      card.className = "issue-card";
      const cls = iss.severity === "error" ? "badge-error" : "badge-warning";
      const label = iss.severity === "error" ? "Corregir" : "Ajuste";
      card.innerHTML = `
        <div class="issue-head">
          <span class="issue-title">${iss.title_es}</span>
          <span class="issue-badge ${cls}">${label} · ${iss.count}×</span>
        </div>
        <p class="issue-detail">${iss.detail_es}</p>
        <p class="issue-cue"><strong>Cómo corregirlo:</strong> ${iss.cue_es}</p>
      `;
      if (iss.timestamps && iss.timestamps.length > 0) {
        const jump = document.createElement("button");
        jump.type = "button";
        jump.className = "btn btn-ghost btn-sm";
        jump.style.marginTop = "4px";
        jump.style.alignSelf = "flex-start";
        jump.textContent = `Ver en ${iss.timestamps[0]} s`;
        jump.addEventListener("click", () => {
          const targetIdx = state.report.frames.findIndex((f) => f.t >= iss.timestamps[0]);
          if (targetIdx >= 0) jumpToFrame(targetIdx, false);
        });
        card.appendChild(jump);
      }
      el.appendChild(card);
    });
  }

  function jumpToFrame(idx, autoPlay = false) {
    if (!state.report) return;
    state.frameIdx = Math.max(0, Math.min(state.report.frames.length - 1, idx));
    $("timeline-slider").value = String(state.frameIdx);
    if (state.hasVideo && !videoEl.hidden) {
      videoEl.currentTime = state.report.frames[state.frameIdx].t;
    }
    if (autoPlay) setPlaying(true);
    drawCurrentFrame();
    drawCurveChart();
  }

  function setPlaying(flag) {
    state.playing = flag;
    $("btn-play").textContent = flag ? "Pausa" : "Reproducir";
    if (state.hasVideo && !videoEl.hidden) {
      if (flag) videoEl.play().catch(() => {});
      else videoEl.pause();
    }
  }

  // ---- Geometría de proyección en el canvas (respeta aspect ratio del vídeo o simulación) ----
  function getDrawBox(vw, vh, srcW, srcH) {
    const scale = Math.min(vw / srcW, vh / srcH);
    const dw = srcW * scale;
    const dh = srcH * scale;
    return { x: (vw - dw) / 2, y: (vh - dh) / 2, w: dw, h: dh };
  }

  function drawSkeleton(pose, box, opts = {}) {
    const {
      ghost = false,
      faultGroups = new Set(),
      showAngles = false,
      angles = null,
      exId = "squat",
    } = opts;

    const pt = (i) => ({ x: box.x + pose[i][0] * box.w, y: box.y + pose[i][1] * box.h, v: pose[i][3] ?? 1 });
    const minVis = 0.25;

    ctx.save();
    if (ghost) {
      ctx.setLineDash([6, 6]);
      ctx.lineCap = "round";
      ctx.lineWidth = 3;
      ctx.strokeStyle = COLORS.ghost;
      for (const s of SEGMENTS) {
        const p1 = pt(s.a);
        const p2 = pt(s.b);
        if (p1.v < minVis || p2.v < minVis) continue;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      }
      ctx.restore();
      return;
    }

    ctx.lineCap = "round";
    const baseThick = Math.max(3, Math.min(7, box.h * 0.011));

    // Huesos diferenciando brazo, antebrazo, muslo, pantorrilla, pie y tronco
    for (const s of SEGMENTS) {
      const p1 = pt(s.a);
      const p2 = pt(s.b);
      if (p1.v < minVis || p2.v < minVis) continue;
      const thick = baseThick * s.w;
      const isFault = faultGroups.has(s.group);
      const color = isFault ? COLORS.err : s.side === "left" ? COLORS.left : s.side === "right" ? COLORS.right : COLORS.center;

      // Halo oscuro sutil para contraste sobre vídeo real
      ctx.strokeStyle = "rgba(8, 10, 14, 0.78)";
      ctx.lineWidth = thick + 4;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();

      ctx.strokeStyle = color;
      ctx.lineWidth = thick;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }

    // Cabeza y cuello
    const ls = pt(LM.LEFT_SHOULDER);
    const rs = pt(LM.RIGHT_SHOULDER);
    const nose = pt(LM.NOSE);
    if (ls.v >= minVis && rs.v >= minVis && nose.v >= minVis) {
      const mx = (ls.x + rs.x) * 0.5;
      const my = (ls.y + rs.y) * 0.5;
      ctx.strokeStyle = COLORS.center;
      ctx.lineWidth = baseThick * 0.85;
      ctx.beginPath();
      ctx.moveTo(mx, my);
      ctx.lineTo(nose.x, nose.y);
      ctx.stroke();

      const r = Math.max(9, Math.min(28, Math.hypot(nose.x - mx, nose.y - my) * 0.42));
      ctx.fillStyle = "rgba(12, 15, 20, 0.55)";
      ctx.strokeStyle = COLORS.center;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(nose.x, nose.y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Articulaciones
    for (const j of KEY_JOINTS) {
      const p = pt(j);
      if (p.v < minVis) continue;
      const isLeft = [LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST, LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.LEFT_HEEL, LM.LEFT_FOOT_INDEX].includes(j);
      const isFoot = [LM.LEFT_HEEL, LM.RIGHT_HEEL, LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX].includes(j);
      const rad = isFoot ? Math.max(3, baseThick * 0.65) : Math.max(5, baseThick * 1.15);

      ctx.fillStyle = "#0b0e13";
      ctx.beginPath();
      ctx.arc(p.x, p.y, rad + 2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = isLeft ? COLORS.left : COLORS.right;
      ctx.beginPath();
      ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#f4f7fb";
      ctx.beginPath();
      ctx.arc(p.x, p.y, rad * 0.42, 0, Math.PI * 2);
      ctx.fill();
    }

    // Arcos de ángulo en vivo
    if (showAngles && angles) {
      const useR = (pt(LM.RIGHT_HIP).v + pt(LM.RIGHT_KNEE).v) >= (pt(LM.LEFT_HIP).v + pt(LM.LEFT_KNEE).v);
      const hip = pt(useR ? LM.RIGHT_HIP : LM.LEFT_HIP);
      const knee = pt(useR ? LM.RIGHT_KNEE : LM.LEFT_KNEE);
      const ankle = pt(useR ? LM.RIGHT_ANKLE : LM.LEFT_ANKLE);
      const sh = pt(useR ? LM.RIGHT_SHOULDER : LM.LEFT_SHOULDER);
      const el = pt(useR ? LM.RIGHT_ELBOW : LM.LEFT_ELBOW);
      const wr = pt(useR ? LM.RIGHT_WRIST : LM.LEFT_WRIST);

      const drawArc = (a, b, c, val, label, col) => {
        if (a.v < minVis || b.v < minVis || c.v < minVis) return;
        const a1 = Math.atan2(a.y - b.y, a.x - b.x);
        const a2 = Math.atan2(c.y - b.y, c.x - b.x);
        let diff = a2 - a1;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        const r = Math.max(20, Math.min(34, box.h * 0.055));
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(b.x, b.y, r, a1, a1 + diff, diff < 0);
        ctx.stroke();

        const mid = a1 + diff * 0.5;
        const tx = b.x + Math.cos(mid) * (r + 22);
        const ty = b.y + Math.sin(mid) * (r + 18);
        const txt = `${label} ${Math.round(val)}°`;
        ctx.font = '600 11.5px "JetBrains Mono", monospace';
        const tw = ctx.measureText(txt).width;
        ctx.fillStyle = "rgba(12, 15, 20, 0.86)";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(tx - tw / 2 - 6, ty - 10, tw + 12, 20, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#edf1f6";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, tx, ty + 0.5);
      };

      if (["squat", "lunge", "deadlift", "hip_thrust"].includes(exId)) {
        drawArc(hip, knee, ankle, angles.knee, "Rod", faultGroups.has("pantorrilla") ? COLORS.err : COLORS.good);
        drawArc(sh, hip, knee, angles.hip, "Cad", faultGroups.has("tronco") ? COLORS.err : COLORS.left);
      } else {
        drawArc(sh, el, wr, angles.elbow, "Codo", faultGroups.has("antebrazo") ? COLORS.err : COLORS.good);
        drawArc(hip, sh, el, angles.shoulder, "Hom", faultGroups.has("brazo") ? COLORS.err : COLORS.right);
      }
    }

    ctx.restore();
  }

  function drawTrails(frames, upToIdx, box) {
    const start = Math.max(0, upToIdx - 22);
    ctx.save();
    ctx.lineCap = "round";
    for (const j of TRAIL_JOINTS) {
      const isLeft = [LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.LEFT_WRIST, LM.LEFT_ELBOW].includes(j);
      for (let i = start + 1; i <= upToIdx; i++) {
        const p0 = frames[i - 1].landmarks[j];
        const p1 = frames[i].landmarks[j];
        if ((p0[3] ?? 1) < 0.25 || (p1[3] ?? 1) < 0.25) continue;
        const alpha = ((i - start) / (upToIdx - start + 1)) * 0.72;
        ctx.strokeStyle = isLeft ? `rgba(56, 189, 248, ${alpha.toFixed(2)})` : `rgba(251, 146, 60, ${alpha.toFixed(2)})`;
        ctx.lineWidth = 1.5 + alpha * 3;
        ctx.beginPath();
        ctx.moveTo(box.x + p0[0] * box.w, box.y + p0[1] * box.h);
        ctx.lineTo(box.x + p1[0] * box.w, box.y + p1[1] * box.h);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  function drawCurrentFrame() {
    const rect = $("stage-frame").getBoundingClientRect();
    const vw = rect.width;
    const vh = rect.height;
    if (!vw || !vh) return;

    ctx.clearRect(0, 0, vw, vh);
    if (!state.report || !state.report.frames.length) return;

    const rep = state.report;
    const fd = rep.frames[state.frameIdx];
    const ex = rep.exercise;
    const box = getDrawBox(vw, vh, rep.meta.width || 1280, rep.meta.height || 720);

    // Fondo: vídeo real si está cargado o escenario limpio de laboratorio para simulación
    if (state.hasVideo && videoEl.readyState >= 2) {
      ctx.drawImage(videoEl, box.x, box.y, box.w, box.h);
      ctx.fillStyle = "rgba(9, 12, 17, 0.14)";
      ctx.fillRect(box.x, box.y, box.w, box.h);
    } else {
      const grad = ctx.createLinearGradient(0, 0, 0, vh);
      grad.addColorStop(0, "#10151d");
      grad.addColorStop(0.84, "#0b0e14");
      grad.addColorStop(1, "#080a0e");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, vw, vh);

      // Línea de suelo de referencia
      const floorY = box.y + box.h * 0.89;
      ctx.strokeStyle = "rgba(235, 241, 248, 0.16)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(box.x + box.w * 0.08, floorY);
      ctx.lineTo(box.x + box.w * 0.92, floorY);
      ctx.stroke();

      // Etiqueta sutil de plano
      ctx.fillStyle = "rgba(152, 163, 179, 0.45)";
      ctx.font = '500 11px "JetBrains Mono", monospace';
      ctx.textAlign = "left";
      ctx.fillText(`VISTA ${rep.meta.view_plane.toUpperCase()} · ${ex.name_es.toUpperCase()}`, box.x + 20, floorY + 20);
    }

    // Estela de movimiento de piernas y brazos
    if ($("opt-trails").checked && !state.videoModeAnnotated) {
      drawTrails(rep.frames, state.frameIdx, box);
    }

    // Silueta fantasma ideal para comparación visual directa (en simulación o cuando exista ref)
    if ($("opt-ghost").checked && !state.videoModeAnnotated && state.idealRefFrames && state.idealRefFrames.length && state.demoFaulty) {
      const refIdx = Math.min(state.idealRefFrames.length - 1, Math.round((state.frameIdx / Math.max(1, rep.frames.length - 1)) * (state.idealRefFrames.length - 1)));
      drawSkeleton(state.idealRefFrames[refIdx].landmarks, box, { ghost: true });
    }

    // Esqueleto principal
    if ($("opt-skeleton").checked && !state.videoModeAnnotated) {
      const faults = $("opt-color-fault").checked ? new Set(fd.fault_groups || []) : new Set();
      drawSkeleton(fd.landmarks, box, {
        faultGroups: faults,
        showAngles: $("opt-angles").checked,
        angles: fd.angles,
        exId: ex.id,
      });
    }

    // HUD dinámico
    $("hud-phase").textContent = fd.phase;
    $("hud-rep").textContent = fd.rep ? `Rep ${fd.rep}/${rep.summary.total_reps}` : `Reps ${rep.summary.total_reps}`;
    $("time-readout").textContent = `${fd.t.toFixed(2)} / ${rep.meta.duration_s.toFixed(2)} s`;

    const primVal = fd.angles[ex.primary_angle] ?? ex.ideal_start_angle;
    const span = ex.ideal_peak_angle - ex.ideal_start_angle;
    const prog = Math.abs(span) < 1e-4 ? 0 : Math.max(0, Math.min(1, (primVal - ex.ideal_start_angle) / span));
    const fill = $("depth-fill");
    fill.style.height = `${Math.round(prog * 100)}%`;
    fill.style.background = prog >= 0.85 ? COLORS.good : prog >= 0.55 ? COLORS.warn : COLORS.left;
    $("depth-live-label").textContent = `${Math.round(prog * 100)}%`;
  }

  function drawCurveChart() {
    if (!state.report) return;
    const rect = curveCanvas.parentElement.getBoundingClientRect();
    const w = rect.width;
    const h = 185;
    if (w < 80) return;

    cctx.clearRect(0, 0, w, h);
    const pad = { l: 42, r: 16, t: 16, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const ideal = state.report.curves.ideal_primary;
    const actual = state.report.curves.actual_primary;
    const allVals = [...ideal, ...actual];
    const minY = Math.floor((Math.min(...allVals) - 10) / 10) * 10;
    const maxY = Math.ceil((Math.max(...allVals) + 10) / 10) * 10;
    const rangeY = Math.max(20, maxY - minY);

    const xOf = (i) => pad.l + (i / (ideal.length - 1)) * pw;
    const yOf = (v) => pad.t + ph - ((v - minY) / rangeY) * ph;

    // Guías horizontales discretas
    cctx.strokeStyle = "rgba(235, 241, 248, 0.08)";
    cctx.lineWidth = 1;
    cctx.font = '400 10.5px "JetBrains Mono", monospace';
    cctx.fillStyle = "#6c7788";
    cctx.textAlign = "right";
    cctx.textBaseline = "middle";
    for (let k = 0; k <= 4; k++) {
      const val = minY + (rangeY * k) / 4;
      const y = yOf(val);
      cctx.beginPath();
      cctx.moveTo(pad.l, y);
      cctx.lineTo(w - pad.r, y);
      cctx.stroke();
      cctx.fillText(`${Math.round(val)}°`, pad.l - 6, y);
    }

    // Etiquetas eje X
    cctx.textAlign = "center";
    cctx.textBaseline = "top";
    [
      [0, "0% Inicio"],
      [25, "50% Fondo/Pico"],
      [50, "100% Retorno"],
    ].forEach(([idx, label]) => {
      cctx.fillText(label, xOf(idx), h - 18);
    });

    // Área sutil bajo curva real
    cctx.fillStyle = "rgba(56, 189, 248, 0.10)";
    cctx.beginPath();
    cctx.moveTo(xOf(0), yOf(minY));
    actual.forEach((v, i) => cctx.lineTo(xOf(i), yOf(v)));
    cctx.lineTo(xOf(actual.length - 1), yOf(minY));
    cctx.closePath();
    cctx.fill();

    // Curva ideal discontinua
    cctx.save();
    cctx.setLineDash([5, 5]);
    cctx.strokeStyle = "rgba(237, 241, 246, 0.62)";
    cctx.lineWidth = 1.8;
    cctx.beginPath();
    ideal.forEach((v, i) => (i === 0 ? cctx.moveTo(xOf(i), yOf(v)) : cctx.lineTo(xOf(i), yOf(v))));
    cctx.stroke();
    cctx.restore();

    // Curva real
    cctx.strokeStyle = COLORS.left;
    cctx.lineWidth = 2.4;
    cctx.beginPath();
    actual.forEach((v, i) => (i === 0 ? cctx.moveTo(xOf(i), yOf(v)) : cctx.lineTo(xOf(i), yOf(v))));
    cctx.stroke();

    // Cursor de la repetición actual
    const fd = state.report.frames[state.frameIdx];
    const activeRep = state.report.reps.find((r) => r.rep === fd.rep);
    if (activeRep) {
      const frac = Math.max(0, Math.min(1, (state.frameIdx - activeRep.start_idx) / Math.max(1, activeRep.end_idx - activeRep.start_idx)));
      const cx = pad.l + frac * pw;
      cctx.strokeStyle = "rgba(251, 146, 60, 0.72)";
      cctx.lineWidth = 1.2;
      cctx.beginPath();
      cctx.moveTo(cx, pad.t);
      cctx.lineTo(cx, pad.t + ph);
      cctx.stroke();
    }
  }

  // ---- Subida y análisis real de vídeo ----
  async function handleVideoUpload(file) {
    if (!file) return;
    $("loading-overlay").hidden = false;
    $("loading-title").textContent = `Analizando «${file.name}»...`;
    $("loading-sub").textContent = "MediaPipe Pose Landmarker + suavizado One-Euro + métricas biomecánicas";

    const form = new FormData();
    form.append("file", file);
    form.append("exercise", $("exercise-select").value);
    form.append("model", $("model-select").value);
    form.append("show_trails", $("opt-trails").checked ? "true" : "false");
    form.append("show_angles", $("opt-angles").checked ? "true" : "false");
    form.append("isolate_subject", $("opt-isolate").checked ? "true" : "false");

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "No se pudo procesar el vídeo");

      state.hasVideo = true;
      state.demoFaulty = false;
      state.idealRefFrames = null;
      state.videoModeAnnotated = false;
      $("demo-controls").hidden = false;
      $("btn-demo-ideal").parentElement.hidden = true;
      $("btn-view-mode").hidden = false;
      $("btn-view-mode").textContent = "Ver vídeo MP4 anotado";

      const dl = $("btn-download-video");
      if (data.meta.video_url) {
        dl.href = data.meta.video_url;
        dl.hidden = false;
      }

      const srcUrl = data.meta.original_url || data.meta.video_url;
      if (srcUrl) {
        videoEl.src = srcUrl;
        videoEl.playbackRate = state.speed;
        videoEl.hidden = true; // Lo pintamos en el canvas para poder activar/desactivar capas
        videoEl.load();
      }
      applyReport(data, false);
      setPlaying(true);
      showToast(`Análisis completado: ${data.exercise.name_es} (${Math.round(data.summary.form_score)}/100)`);
    } catch (err) {
      showToast("Error al analizar vídeo: " + err.message, 5000);
    } finally {
      $("loading-overlay").hidden = true;
    }
  }

  // ---- Bucle de animación ----
  function tick(ts) {
    if (!state.lastRafTs) state.lastRafTs = ts;
    const dt = Math.min(0.1, (ts - state.lastRafTs) / 1000);
    state.lastRafTs = ts;

    if (state.report && state.report.frames.length > 1) {
      if (state.hasVideo && videoEl.readyState >= 2) {
        if (!videoEl.paused) {
          const curT = videoEl.currentTime;
          const frames = state.report.frames;
          let lo = 0, hi = frames.length - 1;
          while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (frames[mid].t <= curT) lo = mid;
            else hi = mid - 1;
          }
          if (lo !== state.frameIdx) {
            state.frameIdx = lo;
            $("timeline-slider").value = String(lo);
          }
        }
        drawCurrentFrame();
        drawCurveChart();
      } else if (state.playing) {
        const fps = state.report.meta.fps || 25;
        state.accumS += dt * state.speed;
        const step = 1 / fps;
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

  // ---- Eventos de UI ----
  $("btn-upload-trigger").addEventListener("click", () => $("video-file-input").click());
  $("video-file-input").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleVideoUpload(e.target.files[0]);
    e.target.value = "";
  });

  $("exercise-select").addEventListener("change", (e) => {
    if (e.target.value !== "auto" && !state.hasVideo) {
      loadDemo(e.target.value, state.demoMode || "ideal");
    }
  });

  $("btn-demo-ideal").addEventListener("click", () => loadDemo(state.currentExercise, "ideal"));
  $("btn-demo-fault").addEventListener("click", () => loadDemo(state.currentExercise, "fault"));
  $("btn-demo-fatigue").addEventListener("click", () => loadDemo(state.currentExercise, "fatigue"));

  $("btn-view-mode").addEventListener("click", () => {
    if (!state.report || !state.report.meta.video_url) return;
    state.videoModeAnnotated = !state.videoModeAnnotated;
    videoEl.src = state.videoModeAnnotated ? state.report.meta.video_url : (state.report.meta.original_url || state.report.meta.video_url);
    $("btn-view-mode").textContent = state.videoModeAnnotated ? "Volver a capas interactivas" : "Ver vídeo MP4 anotado";
    videoEl.currentTime = state.report.frames[state.frameIdx].t;
    videoEl.play().catch(() => {});
  });

  $("btn-play").addEventListener("click", () => setPlaying(!state.playing));
  $("btn-prev-frame").addEventListener("click", () => { setPlaying(false); jumpToFrame(state.frameIdx - 1); });
  $("btn-next-frame").addEventListener("click", () => { setPlaying(false); jumpToFrame(state.frameIdx + 1); });

  $("timeline-slider").addEventListener("input", (e) => {
    setPlaying(false);
    jumpToFrame(Number(e.target.value));
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.speed = Number(btn.dataset.speed);
      videoEl.playbackRate = state.speed;
    });
  });

  ["opt-skeleton", "opt-trails", "opt-angles", "opt-ghost", "opt-color-fault"].forEach((id) => {
    $(id).addEventListener("change", drawCurrentFrame);
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  $("btn-snapshot").addEventListener("click", () => {
    const a = document.createElement("a");
    a.download = `kinetika_pose_${state.frameIdx}.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  });

  $("btn-export-json").addEventListener("click", () => {
    if (!state.report) return;
    const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `kinetika_${state.report.exercise.id}_report.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // Drag & drop sobre el escenario
  const stage = $("stage-frame");
  ["dragenter", "dragover"].forEach((evt) => {
    stage.addEventListener(evt, (e) => {
      e.preventDefault();
      stage.classList.add("dragover");
      $("dropzone-overlay").hidden = false;
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    stage.addEventListener(evt, (e) => {
      e.preventDefault();
      stage.classList.remove("dragover");
      $("dropzone-overlay").hidden = true;
    });
  });
  stage.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleVideoUpload(file);
  });

  // Atajos de teclado
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
    else if (e.code === "ArrowLeft") { e.preventDefault(); setPlaying(false); jumpToFrame(state.frameIdx - 1); }
    else if (e.code === "ArrowRight") { e.preventDefault(); setPlaying(false); jumpToFrame(state.frameIdx + 1); }
  });

  window.addEventListener("resize", resizeCanvases);
  resizeCanvases();
  loadDemo("squat", "ideal");
  requestAnimationFrame(tick);
})();
