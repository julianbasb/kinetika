// Kinétika Client-Side Biomechanics Engine (100% navegador, sin servidor)
// Port fiel del pipeline Python: One-Euro, aislamiento multi-persona, 65 ejercicios (VivaGym), auto-detección y RIR.
import {
  EXERCISES,
  EXERCISE_GROUPS,
  EXERCISE_PROTOTYPES,
  getExerciseCatalogList,
} from "./exercises_catalog.js?v=9";
export { EXERCISES, EXERCISE_GROUPS, getExerciseCatalogList };

export const LM = {
  NOSE: 0,
  LEFT_EYE_INNER: 1, LEFT_EYE: 2, LEFT_EYE_OUTER: 3,
  RIGHT_EYE_INNER: 4, RIGHT_EYE: 5, RIGHT_EYE_OUTER: 6,
  LEFT_EAR: 7, RIGHT_EAR: 8,
  MOUTH_LEFT: 9, MOUTH_RIGHT: 10,
  LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13, RIGHT_ELBOW: 14,
  LEFT_WRIST: 15, RIGHT_WRIST: 16,
  LEFT_PINKY: 17, RIGHT_PINKY: 18,
  LEFT_INDEX: 19, RIGHT_INDEX: 20,
  LEFT_THUMB: 21, RIGHT_THUMB: 22,
  LEFT_HIP: 23, RIGHT_HIP: 24,
  LEFT_KNEE: 25, RIGHT_KNEE: 26,
  LEFT_ANKLE: 27, RIGHT_ANKLE: 28,
  LEFT_HEEL: 29, RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31, RIGHT_FOOT_INDEX: 32,
};

export const CORE_JOINTS = [
  LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER,
  LM.LEFT_HIP, LM.RIGHT_HIP,
  LM.LEFT_KNEE, LM.RIGHT_KNEE,
  LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
  LM.LEFT_ELBOW, LM.RIGHT_ELBOW,
  LM.LEFT_WRIST, LM.RIGHT_WRIST,
];

export const KEY_JOINTS = [
  LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER,
  LM.LEFT_ELBOW, LM.RIGHT_ELBOW,
  LM.LEFT_WRIST, LM.RIGHT_WRIST,
  LM.LEFT_HIP, LM.RIGHT_HIP,
  LM.LEFT_KNEE, LM.RIGHT_KNEE,
  LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
  LM.LEFT_HEEL, LM.RIGHT_HEEL,
  LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX,
];

export const TRAIL_JOINTS = [
  LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
  LM.LEFT_WRIST, LM.RIGHT_WRIST, LM.LEFT_ELBOW, LM.RIGHT_ELBOW,
];

export const SKELETON_SEGMENTS = [
  { start: LM.LEFT_SHOULDER, end: LM.RIGHT_SHOULDER, side: "center", group: "tronco", w: 1.15 },
  { start: LM.LEFT_HIP, end: LM.RIGHT_HIP, side: "center", group: "tronco", w: 1.15 },
  { start: LM.LEFT_SHOULDER, end: LM.LEFT_HIP, side: "left", group: "tronco", w: 1.0 },
  { start: LM.RIGHT_SHOULDER, end: LM.RIGHT_HIP, side: "right", group: "tronco", w: 1.0 },
  // Brazo y antebrazo izquierdo
  { start: LM.LEFT_SHOULDER, end: LM.LEFT_ELBOW, side: "left", group: "brazo", w: 1.25 },
  { start: LM.LEFT_ELBOW, end: LM.LEFT_WRIST, side: "left", group: "antebrazo", w: 1.05 },
  { start: LM.LEFT_WRIST, end: LM.LEFT_INDEX, side: "left", group: "mano", w: 0.7 },
  // Brazo y antebrazo derecho
  { start: LM.RIGHT_SHOULDER, end: LM.RIGHT_ELBOW, side: "right", group: "brazo", w: 1.25 },
  { start: LM.RIGHT_ELBOW, end: LM.RIGHT_WRIST, side: "right", group: "antebrazo", w: 1.05 },
  { start: LM.RIGHT_WRIST, end: LM.RIGHT_INDEX, side: "right", group: "mano", w: 0.7 },
  // Pierna izquierda: muslo, pantorrilla, pie
  { start: LM.LEFT_HIP, end: LM.LEFT_KNEE, side: "left", group: "muslo", w: 1.35 },
  { start: LM.LEFT_KNEE, end: LM.LEFT_ANKLE, side: "left", group: "pantorrilla", w: 1.1 },
  { start: LM.LEFT_ANKLE, end: LM.LEFT_HEEL, side: "left", group: "pie", w: 0.85 },
  { start: LM.LEFT_HEEL, end: LM.LEFT_FOOT_INDEX, side: "left", group: "pie", w: 0.85 },
  { start: LM.LEFT_ANKLE, end: LM.LEFT_FOOT_INDEX, side: "left", group: "pie", w: 0.75 },
  // Pierna derecha: muslo, pantorrilla, pie
  { start: LM.RIGHT_HIP, end: LM.RIGHT_KNEE, side: "right", group: "muslo", w: 1.35 },
  { start: LM.RIGHT_KNEE, end: LM.RIGHT_ANKLE, side: "right", group: "pantorrilla", w: 1.1 },
  { start: LM.RIGHT_ANKLE, end: LM.RIGHT_HEEL, side: "right", group: "pie", w: 0.85 },
  { start: LM.RIGHT_HEEL, end: LM.RIGHT_FOOT_INDEX, side: "right", group: "pie", w: 0.85 },
  { start: LM.RIGHT_ANKLE, end: LM.RIGHT_FOOT_INDEX, side: "right", group: "pie", w: 0.75 },
];

// ---------- Utilidades estadísticas ----------
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const mean = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);
const median = (arr) => {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
};
const percentile = (arr, p) => {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const idx = clamp((p / 100) * (s.length - 1), 0, s.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return s[lo] + (s[hi] - s[lo]) * (idx - lo);
};
const movingAvg = (arr, win = 5) => {
  if (arr.length < 3) return [...arr];
  const half = Math.floor(win / 2);
  return arr.map((_, i) => {
    let sum = 0, cnt = 0;
    for (let k = i - half; k <= i + half; k++) {
      const idx = clamp(k, 0, arr.length - 1);
      sum += arr[idx];
      cnt++;
    }
    return sum / cnt;
  });
};

// ---------- Filtro One-Euro ----------
class OneEuroFilter1D {
  constructor(minCutoff = 1.6, beta = 0.04, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }
  _alpha(dt, cutoff) {
    const r = 2 * Math.PI * cutoff * Math.max(dt, 1e-6);
    return r / (r + 1);
  }
  filter(val, t) {
    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = val;
      this.tPrev = t;
      this.dxPrev = 0;
      return val;
    }
    const dt = t - this.tPrev;
    if (dt <= 1e-6) return this.xPrev;
    const ad = this._alpha(dt, this.dCutoff);
    const dx = (val - this.xPrev) / dt;
    const dxHat = ad * dx + (1 - ad) * this.dxPrev;
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = this._alpha(dt, cutoff);
    const xHat = a * val + (1 - a) * this.xPrev;
    this.xPrev = xHat;
    this.dxPrev = dxHat;
    this.tPrev = t;
    return xHat;
  }
}

export class PoseSmoother {
  constructor(minCutoff = 1.8, beta = 0.055, dCutoff = 1.0, minVis = 0.25) {
    this.minVis = minVis;
    this.filters = Array.from({ length: 33 }, () => [
      new OneEuroFilter1D(minCutoff, beta, dCutoff),
      new OneEuroFilter1D(minCutoff, beta, dCutoff),
      new OneEuroFilter1D(minCutoff, beta, dCutoff),
    ]);
  }
  smooth(pose, t) {
    return pose.map((pt, i) => {
      const v = pt[3] ?? 1;
      if (v < this.minVis && this.filters[i][0].xPrev !== null) {
        return [this.filters[i][0].xPrev, this.filters[i][1].xPrev, this.filters[i][2].xPrev, v];
      }
      return [
        this.filters[i][0].filter(pt[0], t),
        this.filters[i][1].filter(pt[1], t),
        this.filters[i][2].filter(pt[2] ?? 0, t),
        v,
      ];
    });
  }
}

// ---------- Aislamiento de la persona principal (multi-pose tracker) ----------
function poseMetrics(pose) {
  const pts = [];
  let visSum = 0;
  for (const j of CORE_JOINTS) {
    const p = pose[j];
    const v = p[3] ?? 1;
    visSum += v;
    if (v >= 0.25) pts.push([clamp(p[0], 0, 1), clamp(p[1], 0, 1)]);
  }
  if (pts.length < 4) return { valid: false, area: 0, cx: 0.5, cy: 0.5, vis: 0, centrality: 0, bbox: [0, 0, 0, 0] };
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const [x, y] of pts) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  const area = Math.max(0, maxX - minX) * Math.max(0, maxY - minY);
  const cx = 0.5 * (pose[LM.LEFT_HIP][0] + pose[LM.RIGHT_HIP][0]);
  const cy = 0.5 * (pose[LM.LEFT_HIP][1] + pose[LM.RIGHT_HIP][1]);
  const distC = Math.hypot(cx - 0.5, cy - 0.5);
  return {
    valid: true,
    area,
    cx,
    cy,
    vis: visSum / CORE_JOINTS.length,
    centrality: Math.max(0, 1 - distC / 0.72),
    bbox: [minX, minY, maxX, maxY],
  };
}

function iouBox(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const ub = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const u = ua + ub - inter;
  return u > 1e-6 ? inter / u : 0;
}

export function selectPrimarySubject(candidatesPerFrame, maxCenterDist = 0.24, maxGap = 18) {
  const nFrames = candidatesPerFrame.length;
  if (!nFrames) return { isolated: [], stats: { tracks_found: 0, distractor_people_count: 0, winner_persistence_pct: 0, isolation_confidence: 0 } };

  const tracks = [];
  let nextId = 0;
  let maxPeople = 0;

  for (let fi = 0; fi < nFrames; fi++) {
    const cands = candidatesPerFrame[fi] || [];
    if (cands.length > maxPeople) maxPeople = cands.length;
    if (!cands.length) continue;
    const used = new Set();
    const rawScored = cands
      .map((pose) => ({ pose, m: poseMetrics(pose) }))
      .filter((x) => x.m.valid && x.m.area >= 0.012)
      .sort((a, b) => b.m.area * (0.5 + b.m.vis) - a.m.area * (0.5 + a.m.vis));

    // Deduplicar posibles detecciones solapadas de la misma persona en el mismo fotograma
    const scored = [];
    for (const item of rawScored) {
      let dup = false;
      for (const prev of scored) {
        if (iouBox(item.m.bbox, prev.m.bbox) > 0.55) {
          dup = true;
          break;
        }
      }
      if (!dup) scored.push(item);
    }

    for (const { pose, m } of scored) {
      let bestT = null, bestAff = -1;
      for (const tr of tracks) {
        if (used.has(tr.id)) continue;
        const gap = fi - tr.lastFrame;
        if (gap <= 0 || gap > maxGap) continue;
        const dist = Math.hypot(m.cx - tr.cx, m.cy - tr.cy);
        if (dist > maxCenterDist * (1 + gap * 0.08)) continue;
        const stabBonus = Math.min(0.35, tr.obs.size / 45);
        const aff = iouBox(m.bbox, tr.bbox) * 1.4 + Math.max(0, 1 - dist / maxCenterDist) + stabBonus;
        if (aff > bestAff) {
          bestAff = aff;
          bestT = tr;
        }
      }
      if (!bestT) {
        bestT = { id: nextId++, obs: new Map(), lastFrame: -1, cx: m.cx, cy: m.cy, bbox: m.bbox };
        tracks.push(bestT);
      }
      bestT.obs.set(fi, pose);
      bestT.lastFrame = fi;
      bestT.cx = m.cx;
      bestT.cy = m.cy;
      bestT.bbox = m.bbox;
      used.add(bestT.id);
    }
  }

  if (!tracks.length) {
    return { isolated: new Array(nFrames).fill(null), stats: { tracks_found: 0, distractor_people_count: 0, max_people_in_frame: maxPeople, winner_persistence_pct: 0, isolation_confidence: 0 } };
  }

  const moveJoints = [LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_WRIST, LM.RIGHT_WRIST, LM.LEFT_ELBOW, LM.RIGHT_ELBOW];
  const metaTracks = tracks.map((tr) => {
    const idxs = [...tr.obs.keys()].sort((a, b) => a - b);
    const mets = idxs.map((i) => poseMetrics(tr.obs.get(i)));
    let diffSum = 0;
    for (let k = 1; k < idxs.length; k++) {
      const pa = tr.obs.get(idxs[k - 1]), pb = tr.obs.get(idxs[k]);
      let jd = 0;
      for (const j of moveJoints) jd += Math.hypot(pb[j][0] - pa[j][0], pb[j][1] - pa[j][1]);
      diffSum += jd / moveJoints.length;
    }
    return {
      tr,
      medArea: median(mets.map((x) => x.area)),
      medCent: median(mets.map((x) => x.centrality)),
      medVis: median(mets.map((x) => x.vis)),
      persistence: idxs.length / Math.max(nFrames, 1),
      energy: diffSum / Math.max(idxs.length, 1),
    };
  });

  const maxArea = Math.max(...metaTracks.map((x) => x.medArea), 1e-4);
  const maxEnergy = Math.max(...metaTracks.map((x) => x.energy), 1e-4);
  metaTracks.forEach((x) => {
    x.score = Math.min(1, x.medArea / maxArea) * 0.36
      + x.medCent * 0.22
      + x.persistence * 0.20
      + Math.min(1, x.energy / maxEnergy) * 0.14
      + x.medVis * 0.08;
  });
  metaTracks.sort((a, b) => b.score - a.score);

  const winner = metaTracks[0];
  // Unir fragmentos (tracklets) del mismo sujeto principal separados por oclusiones o paneos breves
  const stitchedObs = new Map(winner.tr.obs);
  const mergedIds = new Set([winner.tr.id]);
  let stitchedMore = true;
  while (stitchedMore) {
    stitchedMore = false;
    const curKeys = [...stitchedObs.keys()].sort((a, b) => a - b);
    for (const cand of metaTracks) {
      if (mergedIds.has(cand.tr.id)) continue;
      const areaRatio = cand.medArea / Math.max(winner.medArea, 1e-4);
      if (areaRatio < 0.45 || areaRatio > 2.2) continue;
      const cKeys = [...cand.tr.obs.keys()].sort((a, b) => a - b);
      let overlapCount = 0;
      for (const k of cKeys) if (stitchedObs.has(k)) overlapCount++;
      if (overlapCount > Math.min(3, Math.floor(cKeys.length * 0.15))) continue;

      // Comprobar continuidad espacial con el fotograma más cercano ya unido
      let minGap = Infinity;
      let pairA = null, pairB = null;
      for (const ck of [cKeys[0], cKeys[cKeys.length - 1]]) {
        for (const wk of curKeys) {
          const g = Math.abs(ck - wk);
          if (g < minGap) {
            minGap = g;
            pairA = cand.tr.obs.get(ck);
            pairB = stitchedObs.get(wk);
          }
        }
      }
      if (!pairA || !pairB || minGap > Math.max(48, maxGap * 3)) continue;
      const mA = poseMetrics(pairA), mB = poseMetrics(pairB);
      const dist = Math.hypot(mA.cx - mB.cx, mA.cy - mB.cy);
      const ov = iouBox(mA.bbox, mB.bbox);
      if (dist <= 0.30 || ov >= 0.22) {
        for (const [k, p] of cand.tr.obs.entries()) {
          if (!stitchedObs.has(k)) stitchedObs.set(k, p);
        }
        mergedIds.add(cand.tr.id);
        stitchedMore = true;
      }
    }
  }

  const remainingTracks = metaTracks.filter((x) => !mergedIds.has(x.tr.id));
  const second = remainingTracks[0] ? remainingTracks[0].score : 0;
  const conf = remainingTracks.length > 0 ? Math.min(0.99, 0.55 + Math.max(0, winner.score - second) * 0.9) : 0.98;
  const isolated = Array.from({ length: nFrames }, (_, i) => stitchedObs.get(i) || null);
  const finalPersistence = stitchedObs.size / Math.max(nFrames, 1);

  return {
    isolated,
    stats: {
      tracks_found: 1 + remainingTracks.length,
      max_people_in_frame: maxPeople,
      distractor_people_count: remainingTracks.length,
      winner_persistence_pct: Math.round(finalPersistence * 1000) / 10,
      winner_area_pct: Math.round(winner.medArea * 1000) / 10,
      isolation_confidence: Math.round(conf * 100) / 100,
    },
  };
}

export function interpolateMissing(rawSeq, maxGap = 8) {
  const out = rawSeq.map((p) => (p ? p.map((r) => [...r]) : null));
  const valid = [];
  for (let i = 0; i < out.length; i++) if (out[i]) valid.push(i);
  for (let k = 0; k < valid.length - 1; k++) {
    const i0 = valid[k], i1 = valid[k + 1], gap = i1 - i0 - 1;
    if (gap >= 1 && gap <= maxGap) {
      const p0 = out[i0], p1 = out[i1];
      for (let s = 1; s <= gap; s++) {
        const a = s / (gap + 1);
        out[i0 + s] = p0.map((pt, j) => [
          pt[0] * (1 - a) + p1[j][0] * a,
          pt[1] * (1 - a) + p1[j][1] * a,
          (pt[2] ?? 0) * (1 - a) + (p1[j][2] ?? 0) * a,
          ((pt[3] ?? 1) * (1 - a) + (p1[j][3] ?? 1) * a) * 0.85,
        ]);
      }
    }
  }
  return out;
}

// ---------- Refinamiento cinemático: longitudes óseas fijas y recuperación de oclusiones ----------
const BONE_CHAINS = [
  [LM.LEFT_SHOULDER, LM.LEFT_ELBOW, "upper_arm"],
  [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, "upper_arm"],
  [LM.LEFT_ELBOW, LM.LEFT_WRIST, "forearm"],
  [LM.RIGHT_ELBOW, LM.RIGHT_WRIST, "forearm"],
  [LM.LEFT_HIP, LM.LEFT_KNEE, "thigh"],
  [LM.RIGHT_HIP, LM.RIGHT_KNEE, "thigh"],
  [LM.LEFT_KNEE, LM.LEFT_ANKLE, "shin"],
  [LM.RIGHT_KNEE, LM.RIGHT_ANKLE, "shin"],
];

const MIRROR_PAIRS = [
  ["upper_arm", LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW],
  ["forearm", LM.LEFT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_ELBOW, LM.RIGHT_WRIST],
  ["thigh", LM.LEFT_HIP, LM.LEFT_KNEE, LM.RIGHT_HIP, LM.RIGHT_KNEE],
  ["shin", LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_KNEE, LM.RIGHT_ANKLE],
];

const REF_HIGH_VIS = 0.58;
const REF_LOW_VIS = 0.44;
const len2d = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
const segAngle2d = (parent, child) => Math.atan2(child[1] - parent[1], child[0] - parent[0]);
const round4 = (v) => Math.round(v * 10000) / 10000;

export function calibrateBoneLengths(poses) {
  const buckets = { upper_arm: [], forearm: [], thigh: [], shin: [], torso: [] };
  for (const p of poses) {
    for (const [par, ch, group] of BONE_CHAINS) {
      if ((p[par][3] ?? 1) >= REF_HIGH_VIS && (p[ch][3] ?? 1) >= REF_HIGH_VIS) {
        const d = len2d(p[par], p[ch]);
        if (d > 0.025 && d < 0.65) buckets[group].push(d);
      }
    }
    for (const [s, h] of [[LM.LEFT_SHOULDER, LM.LEFT_HIP], [LM.RIGHT_SHOULDER, LM.RIGHT_HIP]]) {
      if ((p[s][3] ?? 1) >= REF_HIGH_VIS && (p[h][3] ?? 1) >= REF_HIGH_VIS) {
        const d = len2d(p[s], p[h]);
        if (d > 0.08 && d < 0.70) buckets.torso.push(d);
      }
    }
  }
  const torsoEst = buckets.torso.length >= 4 ? percentile(buckets.torso, 72) : 0.25;
  // Ratios antropométricos de respaldo (Winter / Drillis-Contini)
  const defaults = {
    upper_arm: torsoEst * 0.56,
    forearm: torsoEst * 0.50,
    thigh: torsoEst * 0.85,
    shin: torsoEst * 0.82,
  };
  const calibrated = { torso: round4(torsoEst) };
  for (const [key, fallback] of Object.entries(defaults)) {
    const vals = buckets[key];
    calibrated[key] = round4(
      vals.length >= 4 ? clamp(percentile(vals, 72), fallback * 0.62, fallback * 1.42) : fallback
    );
  }
  return calibrated;
}

function rejectJointOutliers(poses, torsoLen, fps) {
  if (poses.length < 3) return 0;
  const maxStep = Math.max(0.08, torsoLen * 0.65) * (30 / Math.max(fps, 10));
  const joints = [
    LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST,
    LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
  ];
  let rejected = 0;
  for (let i = 1; i < poses.length - 1; i++) {
    const prev = poses[i - 1], cur = poses[i], next = poses[i + 1];
    for (const j of joints) {
      if ((cur[j][3] ?? 1) > 0.85) continue;
      const dPrev = len2d(prev[j], cur[j]);
      const dNext = len2d(cur[j], next[j]);
      const dBridge = len2d(prev[j], next[j]);
      if (dPrev > maxStep && dNext > maxStep && dBridge < maxStep * 1.25) {
        cur[j][3] = Math.min(cur[j][3] ?? 1, 0.15);
        rejected++;
      }
    }
  }
  return rejected;
}

function angularInterpolateChain(poses, par, ch, boneLen, reconstructed, maxGapFrames) {
  const n = poses.length;
  const good = [];
  for (let i = 0; i < n; i++) {
    if ((poses[i][ch][3] ?? 1) >= REF_LOW_VIS && (poses[i][par][3] ?? 1) >= 0.3) good.push(i);
  }
  if (!good.length) return 0;
  let fixed = 0;
  for (let k = 0; k < good.length - 1; k++) {
    const i0 = good[k], i1 = good[k + 1], gap = i1 - i0 - 1;
    if (gap >= 1 && gap <= maxGapFrames) {
      const a0 = segAngle2d(poses[i0][par], poses[i0][ch]);
      const a1 = segAngle2d(poses[i1][par], poses[i1][ch]);
      let diff = (a1 - a0 + Math.PI) % (2 * Math.PI);
      if (diff < 0) diff += 2 * Math.PI;
      diff -= Math.PI;
      const l0 = clamp(len2d(poses[i0][par], poses[i0][ch]), boneLen * 0.72, boneLen * 1.15);
      const l1 = clamp(len2d(poses[i1][par], poses[i1][ch]), boneLen * 0.72, boneLen * 1.15);
      for (let s = 1; s <= gap; s++) {
        const a = s / (gap + 1);
        const idx = i0 + s;
        const ang = a0 + diff * a;
        const rad = boneLen * 0.65 + (l0 * (1 - a) + l1 * a) * 0.35;
        poses[idx][ch][0] = poses[idx][par][0] + Math.cos(ang) * rad;
        poses[idx][ch][1] = poses[idx][par][1] + Math.sin(ang) * rad;
        poses[idx][ch][2] = (poses[i0][ch][2] ?? 0) * (1 - a) + (poses[i1][ch][2] ?? 0) * a;
        poses[idx][ch][3] = Math.max(poses[idx][ch][3] ?? 0, 0.50);
        reconstructed[idx].add(ch);
        fixed++;
      }
    }
  }
  const edgeCap = Math.min(6, Math.floor(maxGapFrames / 2));
  const first = good[0];
  if (first >= 1 && first <= edgeCap) {
    const ang = segAngle2d(poses[first][par], poses[first][ch]);
    for (let idx = 0; idx < first; idx++) {
      poses[idx][ch][0] = poses[idx][par][0] + Math.cos(ang) * boneLen;
      poses[idx][ch][1] = poses[idx][par][1] + Math.sin(ang) * boneLen;
      poses[idx][ch][2] = poses[first][ch][2] ?? 0;
      poses[idx][ch][3] = Math.max(poses[idx][ch][3] ?? 0, 0.48);
      reconstructed[idx].add(ch);
      fixed++;
    }
  }
  const last = good[good.length - 1];
  if (n - 1 - last >= 1 && n - 1 - last <= edgeCap) {
    const ang = segAngle2d(poses[last][par], poses[last][ch]);
    for (let idx = last + 1; idx < n; idx++) {
      poses[idx][ch][0] = poses[idx][par][0] + Math.cos(ang) * boneLen;
      poses[idx][ch][1] = poses[idx][par][1] + Math.sin(ang) * boneLen;
      poses[idx][ch][2] = poses[last][ch][2] ?? 0;
      poses[idx][ch][3] = Math.max(poses[idx][ch][3] ?? 0, 0.48);
      reconstructed[idx].add(ch);
      fixed++;
    }
  }
  return fixed;
}

function applyBilateralMirroring(poses, boneLengths, reconstructed) {
  let mirrored = 0;
  for (let i = 0; i < poses.length; i++) {
    const p = poses[i];
    const shDx = Math.abs(p[LM.LEFT_SHOULDER][0] - p[LM.RIGHT_SHOULDER][0]);
    if (shDx > boneLengths.torso * 0.52) continue;
    for (const [group, lp, lc, rp, rc] of MIRROR_PAIRS) {
      const blen = boneLengths[group];
      const vl = p[lc][3] ?? 1, vr = p[rc][3] ?? 1;
      if (vl < REF_LOW_VIS && vr >= REF_HIGH_VIS && (p[lp][3] ?? 1) >= 0.35) {
        const ang = segAngle2d(p[rp], p[rc]);
        p[lc][0] = p[lp][0] + Math.cos(ang) * blen;
        p[lc][1] = p[lp][1] + Math.sin(ang) * blen;
        p[lc][2] = -(p[rc][2] ?? 0);
        p[lc][3] = 0.49;
        reconstructed[i].add(lc);
        mirrored++;
      } else if (vr < REF_LOW_VIS && vl >= REF_HIGH_VIS && (p[rp][3] ?? 1) >= 0.35) {
        const ang = segAngle2d(p[lp], p[lc]);
        p[rc][0] = p[rp][0] + Math.cos(ang) * blen;
        p[rc][1] = p[rp][1] + Math.sin(ang) * blen;
        p[rc][2] = -(p[lc][2] ?? 0);
        p[rc][3] = 0.49;
        reconstructed[i].add(rc);
        mirrored++;
      }
    }
  }
  return mirrored;
}

function enforceBoneLengths(poses, boneLengths, reconstructed, tolerance = 0.16) {
  let projected = 0;
  for (let i = 0; i < poses.length; i++) {
    const p = poses[i];
    for (const [par, ch, group] of BONE_CHAINS) {
      const targetLen = boneLengths[group];
      const curLen = len2d(p[par], p[ch]);
      if (curLen < 1e-5) continue;
      const visC = p[ch][3] ?? 1;
      // Respetar detecciones de alta confianza frente a cambios de zoom de cámara o perspectiva oblicua
      const lo = visC >= 0.78 ? targetLen * 0.56 : targetLen * (1 - tolerance);
      const hi = visC >= 0.78 ? targetLen * 1.32 : targetLen * (1 + tolerance);
      if (curLen < lo || curLen > hi) {
        const clampedLen = curLen < lo ? lo : hi;
        const blend = visC < 0.65 ? 0.85 : 0.45;
        const finalLen = curLen * (1 - blend) + clampedLen * blend;
        const ang = segAngle2d(p[par], p[ch]);
        p[ch][0] = p[par][0] + Math.cos(ang) * finalLen;
        p[ch][1] = p[par][1] + Math.sin(ang) * finalLen;
        if (visC < 0.62) reconstructed[i].add(ch);
        projected++;
      }
    }
  }
  return projected;
}

function savgolSmooth1D(vals, win) {
  const n = vals.length;
  const m = Math.floor(win / 2);
  if (m < 2 || n < win) return vals;
  const denom = (2 * m - 1) * (2 * m + 1) * (2 * m + 3);
  const w = [];
  for (let k = -m; k <= m; k++) {
    w.push((3 * (3 * m * m + 3 * m - 1 - 5 * k * k)) / denom);
  }
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = -m; k <= m; k++) {
      // Reflexión en bordes para evitar caída de fase o encogimiento en extremos
      let idx = i + k;
      if (idx < 0) idx = -idx;
      else if (idx >= n) idx = 2 * n - 2 - idx;
      acc += vals[clamp(idx, 0, n - 1)] * w[k + m];
    }
    out[i] = acc;
  }
  return out;
}

function zeroPhaseSmoothPoses(poses, fps) {
  const n = poses.length;
  if (n < 7) return;
  let win = Math.max(5, Math.round(fps * 0.24) | 1);
  win = Math.min(win, n % 2 === 1 ? n : n - 1);
  if (win < 5) return;
  for (let j = 0; j < 33; j++) {
    for (let c = 0; c < 3; c++) {
      const col = poses.map((p) => p[j][c] ?? 0);
      const sm = savgolSmooth1D(col, win);
      for (let i = 0; i < n; i++) poses[i][j][c] = sm[i];
    }
  }
}

// ---------- Calibración de perspectiva y nivelado de suelo ----------
function wrapDeg90(angleDeg) {
  let a = ((angleDeg + 90) % 180 + 180) % 180 - 90;
  if (a <= -90) a += 180;
  return a;
}

export function toIsotropicXY(pt, aspect = 1.0) {
  return [(pt[0] - 0.5) * aspect, pt[1] - 0.5];
}

export function levelPoint2D(pt, aspect = 1.0, rollDeg = 0.0) {
  const [u, v] = toIsotropicXY(pt, aspect);
  if (Math.abs(rollDeg) < 1e-4) return [u, v];
  const rad = (rollDeg * Math.PI) / 180;
  const c = Math.cos(rad), s = Math.sin(rad);
  return [u * c + v * s, -u * s + v * c];
}

export function levelPose2D(pose, aspect = 1.0, rollDeg = 0.0) {
  const hasRoll = Math.abs(rollDeg) >= 1e-4;
  const rad = (rollDeg * Math.PI) / 180;
  const c = Math.cos(rad), s = Math.sin(rad);
  return pose.map((r) => {
    const u = (r[0] - 0.5) * aspect;
    const v = r[1] - 0.5;
    if (!hasRoll) return [u, v, r[2] ?? 0, r[3] ?? 1];
    return [u * c + v * s, -u * s + v * c, r[2] ?? 0, r[3] ?? 1];
  });
}

export function levelWorldPose3D(worldPose, rollDeg = 0.0, pitchDeg = 0.0) {
  if (!worldPose || worldPose.length < 33) return null;
  const hasRoll = Math.abs(rollDeg) >= 1e-4;
  const hasPitch = Math.abs(pitchDeg) >= 1e-4;
  const radR = (rollDeg * Math.PI) / 180;
  const cr = Math.cos(radR), sr = Math.sin(radR);
  const radP = (pitchDeg * Math.PI) / 180;
  const cp = Math.cos(radP), sp = Math.sin(radP);
  return worldPose.map((r) => {
    let x = r[0], y = r[1], z = r[2] ?? 0;
    if (hasRoll) {
      const nx = x * cr + y * sr;
      const ny = -x * sr + y * cr;
      x = nx; y = ny;
    }
    if (hasPitch) {
      const ny = y * cp - z * sp;
      const nz = y * sp + z * cp;
      y = ny; z = nz;
    }
    return [x, y, z, r[3] ?? 1];
  });
}

export function estimateRollFromImageDataList(imgDataList, maxAngleDeg = 22.0) {
  if (!imgDataList?.length) return { roll_deg: 0.0, conf: 0.0 };
  const binsPerDeg = 2;
  const nBins = Math.round(maxAngleDeg * 2 * binsPerDeg) + 1;
  const hist = new Float64Array(nBins);
  let nPatches = 0;
  const patch = 16;
  const stride = 8;

  for (const img of imgDataList) {
    if (!img || !img.data || img.width < 24 || img.height < 24) continue;
    const w = img.width, h = img.height, d = img.data;
    const nPix = w * h;
    const gray = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) {
      const o = i * 4;
      gray[i] = 0.299 * d[o] + 0.587 * d[o + 1] + 0.114 * d[o + 2];
    }
    const blur = new Float32Array(gray);
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const idx = row + x;
        blur[idx] = (
          gray[idx - w - 1] + 2 * gray[idx - w] + gray[idx - w + 1] +
          2 * gray[idx - 1] + 4 * gray[idx] + 2 * gray[idx + 1] +
          gray[idx + w - 1] + 2 * gray[idx + w] + gray[idx + w + 1]
        ) * 0.0625;
      }
    }
    const gxArr = new Float32Array(nPix);
    const gyArr = new Float32Array(nPix);
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const idx = row + x;
        gxArr[idx] = -3 * blur[idx - w - 1] + 3 * blur[idx - w + 1]
          - 10 * blur[idx - 1] + 10 * blur[idx + 1]
          - 3 * blur[idx + w - 1] + 3 * blur[idx + w + 1];
        gyArr[idx] = -3 * blur[idx - w - 1] - 10 * blur[idx - w] - 3 * blur[idx - w + 1]
          + 3 * blur[idx + w - 1] + 10 * blur[idx + w] + 3 * blur[idx + w + 1];
      }
    }
    const patchStats = [];
    const trVals = [];
    for (let py = 2; py + patch < h - 2; py += stride) {
      for (let px = 2; px + patch < w - 2; px += stride) {
        let jxx = 0, jyy = 0, jxy = 0;
        for (let y = py; y < py + patch; y++) {
          const row = y * w;
          for (let x = px; x < px + patch; x++) {
            const idx = row + x;
            const gx = gxArr[idx], gy = gyArr[idx];
            jxx += gx * gx; jyy += gy * gy; jxy += gx * gy;
          }
        }
        const tr = jxx + jyy;
        if (tr > 1e4) {
          trVals.push(tr);
          patchStats.push([jxx, jyy, jxy, tr]);
        }
      }
    }
    if (trVals.length < 4) continue;
    const trThresh = Math.max(1.8e5, percentile(trVals, 45));
    for (const [jxx, jyy, jxy, tr] of patchStats) {
      if (tr < trThresh) continue;
      const coh = Math.hypot(jxx - jyy, 2 * jxy) / Math.max(tr, 1e-6);
      if (coh < 0.72) continue;
      const ang = (0.5 * Math.atan2(2 * jxy, jxx - jyy) * 180) / Math.PI;
      if (Math.abs(ang) > maxAngleDeg) continue;
      const bi = clamp(Math.round((ang + maxAngleDeg) * binsPerDeg), 0, nBins - 1);
      hist[bi] += Math.sqrt(tr) * coh;
      nPatches++;
    }
  }

  let totalW = 0;
  for (let i = 0; i < nBins; i++) totalW += hist[i];
  if (nPatches < 6 || totalW <= 1e-6) return { roll_deg: 0.0, conf: 0.0 };

  const smooth = new Float64Array(nBins);
  let peakI = 0, peakV = -1, sumSmooth = 0;
  for (let i = 0; i < nBins; i++) {
    const v = 0.1 * hist[Math.max(0, i - 2)]
      + 0.2 * hist[Math.max(0, i - 1)]
      + 0.4 * hist[i]
      + 0.2 * hist[Math.min(nBins - 1, i + 1)]
      + 0.1 * hist[Math.min(nBins - 1, i + 2)];
    smooth[i] = v;
    sumSmooth += v;
    if (v > peakV) { peakV = v; peakI = i; }
  }
  const meanV = sumSmooth / nBins;
  const ratio = peakV / Math.max(meanV, 1e-6);
  let localW = 0;
  for (let i = Math.max(0, peakI - 3); i <= Math.min(nBins - 1, peakI + 3); i++) localW += hist[i];
  const conc = localW / totalW;
  if (ratio < 4.0 || conc < 0.28) return { roll_deg: 0.0, conf: 0.0 };

  let delta = 0;
  if (peakI > 0 && peakI < nBins - 1) {
    const y0 = smooth[peakI - 1], y1 = smooth[peakI], y2 = smooth[peakI + 1];
    const denom = y0 - 2 * y1 + y2;
    if (Math.abs(denom) > 1e-6) delta = clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5);
  }
  const rollDeg = (peakI + delta) / binsPerDeg - maxAngleDeg;
  const conf = clamp(
    0.45 * Math.min(1, conc / 0.65)
      + 0.35 * Math.min(1, Math.max(0, ratio - 3) / 10)
      + 0.20 * Math.min(1, nPatches / 30),
    0.30,
    0.96
  );
  return { roll_deg: Math.round(rollDeg * 100) / 100, conf: Math.round(conf * 100) / 100 };
}

function estimateRollFromFeet(poses, aspect = 1.0, maxAngleDeg = 22.0) {
  if (poses.length < 2) return { roll_deg: 0.0, conf: 0.0, floor_v_iso: null };
  const speeds = [0.0];
  for (let i = 1; i < poses.length; i++) {
    const dl = Math.hypot((poses[i][LM.LEFT_ANKLE][0] - poses[i - 1][LM.LEFT_ANKLE][0]) * aspect, poses[i][LM.LEFT_ANKLE][1] - poses[i - 1][LM.LEFT_ANKLE][1]);
    const dr = Math.hypot((poses[i][LM.RIGHT_ANKLE][0] - poses[i - 1][LM.RIGHT_ANKLE][0]) * aspect, poses[i][LM.RIGHT_ANKLE][1] - poses[i - 1][LM.RIGHT_ANKLE][1]);
    speeds.push(0.5 * (dl + dr));
  }
  const maxSpd = Math.max(0.012, percentile(speeds, 65));

  const angles = [];
  const floorYs = [];
  for (let i = 0; i < poses.length; i++) {
    if (speeds[i] > maxSpd) continue;
    const p = poses[i];
    const mShRaw = [0.5 * (p[LM.LEFT_SHOULDER][0] + p[LM.RIGHT_SHOULDER][0]), 0.5 * (p[LM.LEFT_SHOULDER][1] + p[LM.RIGHT_SHOULDER][1])];
    const mHipRaw = [0.5 * (p[LM.LEFT_HIP][0] + p[LM.RIGHT_HIP][0]), 0.5 * (p[LM.LEFT_HIP][1] + p[LM.RIGHT_HIP][1])];
    const midSh = toIsotropicXY(mShRaw, aspect);
    const midHip = toIsotropicXY(mHipRaw, aspect);
    const tLen = Math.hypot(midSh[0] - midHip[0], midSh[1] - midHip[1]);
    if (tLen < 0.05) continue;
    const torsoAng = (Math.acos(clamp((midHip[1] - midSh[1]) / tLen, -1, 1)) * 180) / Math.PI;
    if (torsoAng > 50.0) continue;

    if ((p[LM.LEFT_ANKLE][3] ?? 1) >= 0.55 && (p[LM.RIGHT_ANKLE][3] ?? 1) >= 0.55) {
      const al = toIsotropicXY(p[LM.LEFT_ANKLE], aspect);
      const ar = toIsotropicXY(p[LM.RIGHT_ANKLE], aspect);
      const dx = ar[0] - al[0], dy = ar[1] - al[1];
      if (Math.hypot(dx, dy) >= tLen * 0.25) {
        const ang = wrapDeg90((Math.atan2(dy, dx) * 180) / Math.PI);
        if (Math.abs(ang) <= maxAngleDeg) { angles.push(ang); floorYs.push(Math.max(al[1], ar[1])); }
      }
    }
    for (const [hI, tI] of [[LM.LEFT_HEEL, LM.LEFT_FOOT_INDEX], [LM.RIGHT_HEEL, LM.RIGHT_FOOT_INDEX]]) {
      if ((p[hI][3] ?? 1) >= 0.55 && (p[tI][3] ?? 1) >= 0.55) {
        const hp = toIsotropicXY(p[hI], aspect);
        const tp = toIsotropicXY(p[tI], aspect);
        const dx = tp[0] - hp[0], dy = tp[1] - hp[1];
        if (Math.hypot(dx, dy) >= tLen * 0.14) {
          const ang = wrapDeg90((Math.atan2(dy, dx) * 180) / Math.PI);
          if (Math.abs(ang) <= maxAngleDeg) { angles.push(ang); floorYs.push(Math.max(hp[1], tp[1])); }
        }
      }
    }
  }
  if (angles.length < 6) return { roll_deg: 0.0, conf: 0.0, floor_v_iso: null };
  const med = median(angles);
  const mad = median(angles.map((a) => Math.abs(a - med)));
  const conf = clamp((1 - mad / 9.0) * Math.min(1, angles.length / 24.0), 0.15, 0.85);
  const floorV = floorYs.length ? percentile(floorYs, 85) : null;
  return { roll_deg: Math.round(med * 100) / 100, conf: Math.round(conf * 100) / 100, floor_v_iso: floorV };
}

function estimateAzimuthAndPitch(poses, worldPoses, aspect = 1.0, rollDeg = 0.0) {
  const azs = [];
  const pitches = [];
  let hasW = false;

  for (let i = 0; i < poses.length; i++) {
    const p = poses[i];
    const wp = i < worldPoses.length ? worldPoses[i] : null;
    const lp = levelPose2D(p, aspect, rollDeg);
    const wlp = wp ? levelWorldPose3D(wp, rollDeg, 0.0) : null;

    if (wlp && Math.min(p[LM.LEFT_SHOULDER][3] ?? 1, p[LM.RIGHT_SHOULDER][3] ?? 1) >= 0.45) {
      hasW = true;
      const sx = wlp[LM.LEFT_SHOULDER][0] - wlp[LM.RIGHT_SHOULDER][0];
      const sz = wlp[LM.LEFT_SHOULDER][2] - wlp[LM.RIGHT_SHOULDER][2];
      const az = (Math.atan2(Math.abs(sz), Math.max(Math.abs(sx), 1e-5)) * 180) / Math.PI;
      azs.push(az);

      // Solo estimar pitch en posturas erguidas y vistas no frontales (evita confundir inclinación frontal con pitch)
      const kneeOk = Math.min(p[LM.LEFT_HIP][3] ?? 1, p[LM.LEFT_KNEE][3] ?? 1, p[LM.LEFT_ANKLE][3] ?? 1) >= 0.55;
      if (kneeOk && az >= 30.0) {
        const mSh = midpoint(lp[LM.LEFT_SHOULDER], lp[LM.RIGHT_SHOULDER]);
        const mHip = midpoint(lp[LM.LEFT_HIP], lp[LM.RIGHT_HIP]);
        const tLen = dist2d(mSh, mHip);
        if (tLen > 0.05) {
          const tAng = (Math.acos(clamp((mHip[1] - mSh[1]) / tLen, -1, 1)) * 180) / Math.PI;
          const kAng = angleDeg(wlp[LM.LEFT_HIP], wlp[LM.LEFT_KNEE], wlp[LM.LEFT_ANKLE], true);
          if (kAng >= 158.0 && tAng <= 16.0) {
            const wShZ = 0.5 * (wlp[LM.LEFT_SHOULDER][2] + wlp[LM.RIGHT_SHOULDER][2]);
            const wHipZ = 0.5 * (wlp[LM.LEFT_HIP][2] + wlp[LM.RIGHT_HIP][2]);
            const wShY = 0.5 * (wlp[LM.LEFT_SHOULDER][1] + wlp[LM.RIGHT_SHOULDER][1]);
            const wHipY = 0.5 * (wlp[LM.LEFT_HIP][1] + wlp[LM.RIGHT_HIP][1]);
            const dz = wShZ - wHipZ;
            const dyUp = wHipY - wShY;
            if (dyUp > 0.08) {
              const pt = (Math.atan2(dz, dyUp) * 180) / Math.PI;
              if (Math.abs(pt) <= 22.0) pitches.push(pt);
            }
          }
        }
      }
    } else {
      const mSh = midpoint(lp[LM.LEFT_SHOULDER], lp[LM.RIGHT_SHOULDER]);
      const mHip = midpoint(lp[LM.LEFT_HIP], lp[LM.RIGHT_HIP]);
      const tLen = Math.max(dist2d(mSh, mHip), 1e-5);
      const shW = Math.abs(lp[LM.LEFT_SHOULDER][0] - lp[LM.RIGHT_SHOULDER][0]);
      const cosAz = clamp((shW / tLen) / 0.68, 0, 1);
      azs.push((Math.acos(cosAz) * 180) / Math.PI);
    }
  }

  const azMed = azs.length ? median(azs) : 45.0;
  const viewPlane = azMed < 28.0 ? "frontal" : azMed > 62.0 ? "lateral" : "oblicua";
  const pitchMed = hasW && pitches.length >= 5 ? clamp(median(pitches), -18.0, 18.0) : 0.0;
  return {
    az_deg: Math.round(azMed * 10) / 10,
    pitch_deg: Math.round(pitchMed * 10) / 10,
    view_plane: viewPlane,
  };
}

export function estimateCameraContext(poses, worldPoses = [], opts = {}) {
  const {
    width = 1280,
    height = 720,
    wallRollDeg = null,
    wallConf = 0.0,
    manualRollDeg = null,
    coordsIsotropic = false,
  } = opts;
  const aspect = coordsIsotropic ? 1.0 : Math.max(width, 1) / Math.max(height, 1);
  const wps = Array.isArray(worldPoses) ? worldPoses : [];

  const feet = estimateRollFromFeet(poses, aspect);
  const wr = wallRollDeg === null || wallRollDeg === undefined ? 0.0 : Number(wallRollDeg);
  const wc = wallRollDeg === null || wallRollDeg === undefined ? 0.0 : Number(wallConf || 0);

  // En ejercicios predominantemente horizontales (hip thrust en máquina, press de banca, flexiones),
  // ignorar bordes de máquinas/fondos salvo que la confianza sea muy alta.
  const torsoTilts = [];
  for (let i = 0; i < poses.length; i++) {
    const p = poses[i];
    const mSh = toIsotropicXY([0.5 * (p[LM.LEFT_SHOULDER][0] + p[LM.RIGHT_SHOULDER][0]), 0.5 * (p[LM.LEFT_SHOULDER][1] + p[LM.RIGHT_SHOULDER][1])], aspect);
    const mHip = toIsotropicXY([0.5 * (p[LM.LEFT_HIP][0] + p[LM.RIGHT_HIP][0]), 0.5 * (p[LM.LEFT_HIP][1] + p[LM.RIGHT_HIP][1])], aspect);
    const tl = Math.hypot(mSh[0] - mHip[0], mSh[1] - mHip[1]);
    if (tl > 0.05) torsoTilts.push((Math.acos(clamp((mHip[1] - mSh[1]) / tl, -1, 1)) * 180) / Math.PI);
  }
  const isHorizontalExercise = torsoTilts.length >= 4 && median(torsoTilts) > 52.0;

  let rollDeg = 0.0, rollSource = "ninguna", rollConf = 0.0;
  if (manualRollDeg !== null && manualRollDeg !== undefined && Number.isFinite(Number(manualRollDeg))) {
    rollDeg = Number(manualRollDeg);
    rollSource = "manual";
    rollConf = 1.0;
  } else if (isHorizontalExercise && wc < 0.72) {
    rollDeg = 0.0;
    rollSource = "ninguna";
    rollConf = 0.0;
  } else if (wc >= 0.40 && feet.conf >= 0.35 && Math.abs(wr - feet.roll_deg) <= 8.0) {
    const totalW = wc * 0.72 + feet.conf * 0.28;
    rollDeg = (wr * wc * 0.72 + feet.roll_deg * feet.conf * 0.28) / Math.max(totalW, 1e-4);
    rollSource = "auto_pared_pies";
    rollConf = Math.min(0.98, 0.55 * wc + 0.45 * feet.conf + 0.12);
  } else if (wc >= 0.42) {
    rollDeg = wr;
    rollSource = "auto_paredes";
    rollConf = wc;
  } else if (feet.conf >= 0.40) {
    rollDeg = feet.roll_deg;
    rollSource = "auto_pies";
    rollConf = feet.conf;
  }

  rollDeg = Math.round(clamp(rollDeg, -22.0, 22.0) * 100) / 100;
  const orient = estimateAzimuthAndPitch(poses, wps, aspect, rollDeg);
  const floorYNorm = feet.floor_v_iso !== null ? Math.round(clamp(feet.floor_v_iso + 0.5, 0.1, 0.98) * 10000) / 10000 : null;

  return {
    aspect: Math.round(aspect * 10000) / 10000,
    roll_deg: rollDeg,
    roll_source: rollSource,
    roll_confidence: Math.round(rollConf * 100) / 100,
    wall_roll_deg: wallRollDeg !== null && wallRollDeg !== undefined ? Math.round(wr * 100) / 100 : null,
    wall_conf: Math.round(wc * 100) / 100,
    feet_roll_deg: feet.roll_deg,
    feet_conf: feet.conf,
    pitch_deg: orient.pitch_deg,
    azimuth_deg: orient.az_deg,
    view_plane: orient.view_plane,
    floor_y_norm: floorYNorm,
    manual_roll_deg: manualRollDeg !== null && manualRollDeg !== undefined && Number.isFinite(Number(manualRollDeg))
      ? Math.round(Number(manualRollDeg) * 100) / 100
      : null,
  };
}

export function refinePoseSequence(poses, fps = 25, aspect = 1.0) {
  if (!poses.length) return { poses: [], reconstructed: [], stats: {} };
  const asp = Math.max(Number(aspect) || 1.0, 1e-4);
  const work = poses.map((p) => p.map((r) => [r[0] * asp, r[1], r[2] ?? 0, r[3] ?? 1]));
  const reconstructed = work.map(() => new Set());

  const boneLengths = calibrateBoneLengths(work);
  const outliers = rejectJointOutliers(work, boneLengths.torso, fps);
  const maxGap = Math.max(8, Math.round(fps * 0.75));

  // 1. Interpolación angular primero en oclusiones cortas (conserva el arco propio de cada brazo)
  let interpolated = 0;
  for (const [par, ch, group] of BONE_CHAINS) {
    interpolated += angularInterpolateChain(work, par, ch, boneLengths[group], reconstructed, maxGap);
  }
  // 2. Espejado bilateral para oclusiones largas o totales del lado lejano en vistas laterales
  const mirrored = applyBilateralMirroring(work, boneLengths, reconstructed);
  // 3. Proyección de longitud ósea constante padre -> hijo
  const projected = enforceBoneLengths(work, boneLengths, reconstructed, 0.16);
  // 4. Suavizado bidireccional Savitzky-Golay (fase cero, sin lag)
  zeroPhaseSmoothPoses(work, fps);
  // 5. Re-proyección ligera final
  enforceBoneLengths(work, boneLengths, reconstructed, 0.14);

  // Devolver X normalizado al encuadre [0..1] para pintar exactamente sobre el vídeo
  if (Math.abs(asp - 1.0) > 1e-4) {
    for (const p of work) {
      for (const r of p) r[0] /= asp;
    }
  }

  return {
    poses: work,
    reconstructed: reconstructed.map((s) => [...s].sort((a, b) => a - b)),
    stats: {
      calibrated_lengths: boneLengths,
      outliers_rejected: outliers,
      limbs_mirrored: mirrored,
      joints_angularly_interpolated: interpolated,
      bone_projections: projected,
      reconstructed_frames: reconstructed.filter((s) => s.size > 0).length,
      aspect_used: Math.round(asp * 10000) / 10000,
    },
  };
}

// ---------- Geometría y ángulos ----------
function angleDeg(a, b, c, use3d = false) {
  const vax = a[0] - b[0], vay = a[1] - b[1], vaz = use3d ? (a[2] ?? 0) - (b[2] ?? 0) : 0;
  const vcx = c[0] - b[0], vcy = c[1] - b[1], vcz = use3d ? (c[2] ?? 0) - (b[2] ?? 0) : 0;
  const na = Math.hypot(vax, vay, vaz), nc = Math.hypot(vcx, vcy, vcz);
  if (na < 1e-8 || nc < 1e-8) return 0;
  return (Math.acos(clamp((vax * vcx + vay * vcy + vaz * vcz) / (na * nc), -1, 1)) * 180) / Math.PI;
}
function angleFromVertical(bot, top, use3d = false) {
  const dx = top[0] - bot[0], dy = bot[1] - top[1];
  const dz = use3d ? (top[2] ?? 0) - (bot[2] ?? 0) : 0;
  const n = Math.hypot(dx, dy, dz);
  return n < 1e-8 ? 0 : (Math.acos(clamp(dy / n, -1, 1)) * 180) / Math.PI;
}
const midpoint = (a, b) => [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
const dist2d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

export function computeViewPlane(pose, aspect = 1.0, rollDeg = 0.0, worldPose = null) {
  if (worldPose && worldPose.length >= 33) {
    if (Math.min(pose[LM.LEFT_SHOULDER][3] ?? 1, pose[LM.RIGHT_SHOULDER][3] ?? 1) >= 0.45) {
      const sx = worldPose[LM.LEFT_SHOULDER][0] - worldPose[LM.RIGHT_SHOULDER][0];
      const sz = (worldPose[LM.LEFT_SHOULDER][2] ?? 0) - (worldPose[LM.RIGHT_SHOULDER][2] ?? 0);
      const az = (Math.atan2(Math.abs(sz), Math.max(Math.abs(sx), 1e-5)) * 180) / Math.PI;
      if (az < 28.0) return "frontal";
      if (az > 62.0) return "lateral";
      return "oblicua";
    }
  }
  const lp = levelPose2D(pose, aspect, rollDeg);
  const shDx = Math.abs(lp[LM.LEFT_SHOULDER][0] - lp[LM.RIGHT_SHOULDER][0]);
  const torso = Math.max(
    dist2d(midpoint(lp[LM.LEFT_SHOULDER], lp[LM.RIGHT_SHOULDER]), midpoint(lp[LM.LEFT_HIP], lp[LM.RIGHT_HIP])),
    1e-5
  );
  const ratio = shDx / torso;
  if (ratio >= 0.48) return "frontal";
  if (ratio <= 0.24) return "lateral";
  return "oblicua";
}

export function computeFrameAngles(pose, worldPose = null, aspect = 1.0, rollDeg = 0.0, pitchDeg = 0.0) {
  const lp = levelPose2D(pose, aspect, rollDeg);
  const wlp = worldPose && worldPose.length >= 33 ? levelWorldPose3D(worldPose, rollDeg, pitchDeg) : null;

  const ls = lp[LM.LEFT_SHOULDER], rs = lp[LM.RIGHT_SHOULDER];
  const le = lp[LM.LEFT_ELBOW], re = lp[LM.RIGHT_ELBOW];
  const lw = lp[LM.LEFT_WRIST], rw = lp[LM.RIGHT_WRIST];
  const lh = lp[LM.LEFT_HIP], rh = lp[LM.RIGHT_HIP];
  const lk = lp[LM.LEFT_KNEE], rk = lp[LM.RIGHT_KNEE];
  const la = lp[LM.LEFT_ANKLE], ra = lp[LM.RIGHT_ANKLE];
  const lf = lp[LM.LEFT_FOOT_INDEX], rf = lp[LM.RIGHT_FOOT_INDEX];

  const midSh = midpoint(ls, rs);
  const midHip = midpoint(lh, rh);
  const torsoLen = Math.max(dist2d(midSh, midHip), 1e-4);
  const view = computeViewPlane(pose, aspect, rollDeg, wlp);
  const isOblique = view === "oblicua";

  const visL = mean([pose[LM.LEFT_SHOULDER][3], pose[LM.LEFT_HIP][3], pose[LM.LEFT_KNEE][3], pose[LM.LEFT_ANKLE][3]].map((x) => x ?? 1));
  const visR = mean([pose[LM.RIGHT_SHOULDER][3], pose[LM.RIGHT_HIP][3], pose[LM.RIGHT_KNEE][3], pose[LM.RIGHT_ANKLE][3]].map((x) => x ?? 1));
  const avgLR = (l, r) => (view === "lateral" && visL > visR + 0.25 ? l : view === "lateral" && visR > visL + 0.25 ? r : 0.5 * (l + r));

  const smartAngle = (iA, iB, iC) => {
    const a2d = angleDeg(lp[iA], lp[iB], lp[iC], false);
    if (!wlp) return a2d;
    const minV = Math.min(pose[iA][3] ?? 1, pose[iB][3] ?? 1, pose[iC][3] ?? 1);
    if (minV < 0.48) return a2d;
    const a3d = angleDeg(wlp[iA], wlp[iB], wlp[iC], true);
    const w3d = isOblique ? (minV >= 0.65 ? 0.86 : 0.65) : (minV >= 0.72 ? 0.72 : 0.45);
    return a3d * w3d + a2d * (1 - w3d);
  };

  const smartVertical = (iBot, iTop) => {
    const t2d = angleFromVertical(lp[iBot], lp[iTop], false);
    if (!wlp) return t2d;
    const minV = Math.min(pose[iBot][3] ?? 1, pose[iTop][3] ?? 1);
    if (minV < 0.55) return t2d;
    const t3d = angleFromVertical(wlp[iBot], wlp[iTop], true);
    const w3d = isOblique ? 0.72 : (view === "frontal" ? 0.50 : 0.35);
    return t3d * w3d + t2d * (1 - w3d);
  };

  const kneeL = smartAngle(LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE);
  const kneeR = smartAngle(LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE);
  const hipL = smartAngle(LM.LEFT_SHOULDER, LM.LEFT_HIP, LM.LEFT_KNEE);
  const hipR = smartAngle(LM.RIGHT_SHOULDER, LM.RIGHT_HIP, LM.RIGHT_KNEE);
  const elbowL = smartAngle(LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST);
  const elbowR = smartAngle(LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST);
  const shoulderL = smartAngle(LM.LEFT_HIP, LM.LEFT_SHOULDER, LM.LEFT_ELBOW);
  const shoulderR = smartAngle(LM.RIGHT_HIP, LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW);
  const plankL = angleDeg(ls, lh, la), plankR = angleDeg(rs, rh, ra);

  const torsoTilt2d = angleFromVertical(midHip, midSh, false);
  let torsoTilt = torsoTilt2d;
  if (wlp && Math.min(pose[LM.LEFT_SHOULDER][3] ?? 1, pose[LM.RIGHT_SHOULDER][3] ?? 1, pose[LM.LEFT_HIP][3] ?? 1, pose[LM.RIGHT_HIP][3] ?? 1) >= 0.52) {
    const wSh = [0.5 * (wlp[LM.LEFT_SHOULDER][0] + wlp[LM.RIGHT_SHOULDER][0]), 0.5 * (wlp[LM.LEFT_SHOULDER][1] + wlp[LM.RIGHT_SHOULDER][1]), 0.5 * (wlp[LM.LEFT_SHOULDER][2] + wlp[LM.RIGHT_SHOULDER][2])];
    const wHip = [0.5 * (wlp[LM.LEFT_HIP][0] + wlp[LM.RIGHT_HIP][0]), 0.5 * (wlp[LM.LEFT_HIP][1] + wlp[LM.RIGHT_HIP][1]), 0.5 * (wlp[LM.LEFT_HIP][2] + wlp[LM.RIGHT_HIP][2])];
    const torsoTilt3d = angleFromVertical(wHip, wSh, true);
    const w3dT = isOblique ? 0.72 : (view === "frontal" ? 0.55 : 0.35);
    torsoTilt = torsoTilt3d * w3dT + torsoTilt2d * (1 - w3dT);
  }

  const ankleW = Math.max(Math.abs(la[0] - ra[0]), 1e-4);
  const kneeW = Math.abs(lk[0] - rk[0]);
  const visArmL = mean([pose[LM.LEFT_SHOULDER][3], pose[LM.LEFT_ELBOW][3], pose[LM.LEFT_WRIST][3]].map((x) => x ?? 1));
  const visArmR = mean([pose[LM.RIGHT_SHOULDER][3], pose[LM.RIGHT_ELBOW][3], pose[LM.RIGHT_WRIST][3]].map((x) => x ?? 1));
  let elZL = 0, elZR = 0, wrZL = 0, wrZR = 0;
  if (wlp) {
    const wls = wlp[LM.LEFT_SHOULDER], wrs = wlp[LM.RIGHT_SHOULDER];
    const wlh = wlp[LM.LEFT_HIP], wrh = wlp[LM.RIGHT_HIP];
    const wMidSh = [0.5 * (wls[0] + wrs[0]), 0.5 * (wls[1] + wrs[1]), 0.5 * ((wls[2] ?? 0) + (wrs[2] ?? 0))];
    const wMidHip = [0.5 * (wlh[0] + wrh[0]), 0.5 * (wlh[1] + wrh[1]), 0.5 * ((wlh[2] ?? 0) + (wrh[2] ?? 0))];
    const wTorso = Math.max(Math.hypot(wMidSh[0] - wMidHip[0], wMidSh[1] - wMidHip[1], wMidSh[2] - wMidHip[2]), 1e-4);
    elZL = ((wlp[LM.LEFT_ELBOW][2] ?? 0) - (wls[2] ?? 0)) / wTorso;
    elZR = ((wlp[LM.RIGHT_ELBOW][2] ?? 0) - (wrs[2] ?? 0)) / wTorso;
    wrZL = ((wlp[LM.LEFT_WRIST][2] ?? 0) - (wls[2] ?? 0)) / wTorso;
    wrZR = ((wlp[LM.RIGHT_WRIST][2] ?? 0) - (wrs[2] ?? 0)) / wTorso;
  }

  return {
    knee_l: kneeL, knee_r: kneeR, knee: avgLR(kneeL, kneeR),
    hip_l: hipL, hip_r: hipR, hip: avgLR(hipL, hipR),
    elbow_l: elbowL, elbow_r: elbowR, elbow: avgLR(elbowL, elbowR),
    shoulder_l: shoulderL, shoulder_r: shoulderR, shoulder: avgLR(shoulderL, shoulderR),
    ankle_l: angleDeg(lk, la, lf), ankle_r: angleDeg(rk, ra, rf),
    ankle: avgLR(angleDeg(lk, la, lf), angleDeg(rk, ra, rf)),
    plank: avgLR(plankL, plankR),
    torso_tilt: torsoTilt,
    forearm_tilt: avgLR(smartVertical(LM.LEFT_ELBOW, LM.LEFT_WRIST), smartVertical(LM.RIGHT_ELBOW, LM.RIGHT_WRIST)),
    upper_arm_tilt: avgLR(smartVertical(LM.LEFT_ELBOW, LM.LEFT_SHOULDER), smartVertical(LM.RIGHT_ELBOW, LM.RIGHT_SHOULDER)),
    shin_tilt: avgLR(smartVertical(LM.LEFT_ANKLE, LM.LEFT_KNEE), smartVertical(LM.RIGHT_ANKLE, LM.RIGHT_KNEE)),
    knee_to_ankle_ratio: kneeW / ankleW,
    hip_depth_norm: (midHip[1] - 0.5 * (lk[1] + rk[1])) / torsoLen,
    mid_hip_x: midHip[0], mid_hip_y: midHip[1],
    mid_sh_x: midSh[0], mid_sh_y: midSh[1],
    wrist_y: avgLR(lw[1], rw[1]),
    wrist_x: avgLR(lw[0], rw[0]),
    knee_y: avgLR(lk[1], rk[1]),
    ankle_y: avgLR(la[1], ra[1]),
    torso_len: torsoLen,
    wrist_above_shoulder: avgLR(ls[1] - lw[1], rs[1] - rw[1]) / torsoLen,
    wrist_above_hip: avgLR(lh[1] - lw[1], rh[1] - rw[1]) / torsoLen,
    el_rel_sh_x_l: (le[0] - ls[0]) / torsoLen,
    el_rel_sh_y_l: (le[1] - ls[1]) / torsoLen,
    el_rel_sh_x_r: (re[0] - rs[0]) / torsoLen,
    el_rel_sh_y_r: (re[1] - rs[1]) / torsoLen,
    wr_rel_sh_x_l: (lw[0] - ls[0]) / torsoLen,
    wr_rel_sh_y_l: (lw[1] - ls[1]) / torsoLen,
    wr_rel_sh_x_r: (rw[0] - rs[0]) / torsoLen,
    wr_rel_sh_y_r: (rw[1] - rs[1]) / torsoLen,
    el_rel_sh_z_l: elZL,
    el_rel_sh_z_r: elZR,
    wr_rel_sh_z_l: wrZL,
    wr_rel_sh_z_r: wrZR,
    vis_arm_l: visArmL,
    vis_arm_r: visArmR,
    symmetry_knee: Math.max(0, 100 - Math.abs(kneeL - kneeR) * 2.2),
    symmetry_elbow: Math.max(0, 100 - Math.abs(elbowL - elbowR) * 2.2),
    symmetry_hip: Math.max(0, 100 - Math.abs(hipL - hipR) * 2.2),
    symmetry_shoulder: Math.max(0, 100 - Math.abs(shoulderL - shoulderR) * 2.2),
  };
}

// Catálogo completo de 65 ejercicios importado desde ./exercises_catalog.js
function smoothBell(p) {
  p = clamp(p, 0, 1);
  if (p < 0.48) return 0.5 * (1 - Math.cos(Math.PI * (p / 0.48)));
  if (p <= 0.56) return 1;
  return 0.5 * (1 + Math.cos(Math.PI * ((p - 0.56) / 0.44)));
}

// ---------- Clasificador biomecánico probabilístico (prototipos gaussianos + softmax) ----------
function pearsonCorr(a, b) {
  if (a.length < 4 || a.length !== b.length) return 0;
  const ma = mean(a), mb = mean(b);
  let num = 0, da2 = 0, db2 = 0;
  for (let i = 0; i < a.length; i++) {
    const da = a[i] - ma, db = b[i] - mb;
    num += da * db;
    da2 += da * da;
    db2 += db * db;
  }
  const den = Math.sqrt(da2) * Math.sqrt(db2);
  return den < 1e-6 ? 0 : clamp(num / den, -1, 1);
}

export function extractExerciseFeatures(frames) {
  const series = (k, def = 0) => movingAvg(frames.map((f) => f.angles[k] ?? def), 5);
  const rngS = (arr) => percentile(arr, 95) - percentile(arr, 5);

  const kneeS = series("knee", 170);
  const hipS = series("hip", 170);
  const elbowS = series("elbow", 160);
  const shS = series("shoulder", 15);
  const torsoS = series("torso_tilt", 10);
  const uaS = series("upper_arm_tilt", 15);
  const faS = series("forearm_tilt", 20);
  const wrAboveShS = series("wrist_above_shoulder", 0);
  const wrAboveHipS = series("wrist_above_hip", 0);
  const midHipYS = series("mid_hip_y", 0.5);
  const midShYS = series("mid_sh_y", 0.25);
  const torsoLen = Math.max(median(frames.map((f) => f.angles.torso_len ?? 0.25)), 0.08);

  const vl = median(frames.map((f) => f.angles.vis_arm_l ?? 0.5));
  const vr = median(frames.map((f) => f.angles.vis_arm_r ?? 0.5));
  const sd = vl >= vr ? "l" : "r";
  const elXS = series(`el_rel_sh_x_${sd}`, 0);
  const elYS = series(`el_rel_sh_y_${sd}`, 0);
  const elZS = series(`el_rel_sh_z_${sd}`, 0);
  const wrXS = series(`wr_rel_sh_x_${sd}`, 0);
  const wrYS = series(`wr_rel_sh_y_${sd}`, 0);
  const wrZS = series(`wr_rel_sh_z_${sd}`, 0);

  const elXR = rngS(elXS), elYR = rngS(elYS), elZR = rngS(elZS);
  const wrXR = rngS(wrXS), wrYR = rngS(wrYS), wrZR = rngS(wrZS);
  const has3d = elZR > 0.04 || wrZR > 0.04 ? 1 : 0;
  const hasArmRel = frames.some((f) => "el_rel_sh_x_l" in f.angles);

  let elToWrRatio = 0, wrHvRatio = 1, wrRelShYR;
  if (hasArmRel) {
    const wrHorizR = Math.hypot(wrXR, wrZR);
    const elRelShR = Math.hypot(elXR, elYR, elZR);
    const wrRelShR = Math.hypot(wrXR, wrYR, wrZR);
    elToWrRatio = elRelShR / Math.max(wrRelShR, 0.08);
    wrHvRatio = wrHorizR / Math.max(wrYR, 0.06);
    wrRelShYR = wrYR;
  } else {
    wrRelShYR = rngS(series("wrist_y", 0.5)) / torsoLen;
  }

  const kneeR = rngS(kneeS);
  const hipR = rngS(hipS);
  const elbowR = rngS(elbowS);
  const shR = rngS(shS);
  const isFrontal = frames.filter((f) => f.view_plane === "frontal").length / Math.max(frames.length, 1) >= 0.55;

  return {
    knee_r: kneeR,
    hip_r: hipR,
    elbow_r: elbowR,
    sh_r: shR,
    torso_med: median(torsoS),
    torso_max: percentile(torsoS, 92),
    knee_med: median(kneeS),
    knee_sym_gap: percentile(frames.map((f) => Math.abs(f.angles.knee_l - f.angles.knee_r)), 80),
    ua_med: median(uaS),
    ua_max: percentile(uaS, 90),
    fa_med: median(faS),
    wr_above_sh_max: percentile(wrAboveShS, 92),
    wr_above_hip_min: frames.some((f) => "wrist_above_hip" in f.angles) ? percentile(wrAboveHipS, 10) : -0.2,
    wr_rel_sh_y_r: wrRelShYR,
    wr_hv_ratio: Math.min(wrHvRatio, 4.5),
    el_to_wr_ratio: Math.min(elToWrRatio, 1.5),
    corr_elbow_sh: elbowR >= 12 && shR >= 8 ? pearsonCorr(elbowS, shS) : 0,
    hip_y_norm_r: rngS(midHipYS) / torsoLen,
    sh_y_norm_r: rngS(midShYS) / torsoLen,
    knee_hip_ratio: Math.min(kneeR / Math.max(hipR, 1), 3.0),
    use_hv: (!isFrontal || has3d) && hasArmRel ? 1 : 0,
    has_arm_rel: hasArmRel ? 1 : 0,
  };
}

function buildReasonsEs(exId, ft) {
  if (exId === "cable_row") {
    const rs = [
      `Codos y hombros se cierran sincronizados (r=${ft.corr_elbow_sh.toFixed(2)}, hombro ${Math.round(ft.sh_r)}°)`,
      `Codo con amplio recorrido respecto al hombro (${Math.round(ft.el_to_wr_ratio * 100)}% del de la muñeca)`,
    ];
    if (ft.use_hv && ft.wr_hv_ratio >= 1.15) rs.push(`Trayectoria horizontal dominante de muñecas (${ft.wr_hv_ratio.toFixed(1)}× frente a vertical)`);
    rs.push(`Postura ${ft.knee_med < 142 ? "sentada" : "erguida"} con tronco estable (~${Math.round(ft.torso_med)}°)`);
    return rs;
  }
  if (exId === "incline_db_press") return [`Tronco en ángulo inclinado (~${Math.round(ft.torso_med)}°) con empuje de codos (${Math.round(ft.elbow_r)}°)`, `Manos sobre los hombros con cadera y pies fijos en el banco`];
  if (exId === "leg_press") return [`Gran flexión/extensión de rodilla (${Math.round(ft.knee_r)}°) y cadera (${Math.round(ft.hip_r)}°) con tronco inclinado fijo (~${Math.round(ft.torso_med)}°)`, `Hombros y cadera inmóviles en el respaldo de la prensa`];
  if (exId === "leg_extension") return [`Extensión aislada de rodilla (${Math.round(ft.knee_r)}°) con cadera fija (${Math.round(ft.hip_r)}°) y postura sentada`];
  if (exId === "tricep_pushdown") return [`Extensión aislada de codo (${Math.round(ft.elbow_r)}°) con húmero pegado al costado (hombro ${Math.round(ft.sh_r)}°)`, `Manos operando por debajo del pecho con recorrido vertical`];
  if (exId === "hip_thrust") return [`Gran extensión de cadera (${Math.round(ft.hip_r)}°) con rodillas flexionadas (~${Math.round(ft.knee_med)}°)`, `Hombros estables en apoyo mientras la cadera sube/baja (${Math.round(ft.hip_y_norm_r * 100)}% del tronco)`];
  if (exId === "row") return [`Torso inclinado estable (~${Math.round(ft.torso_med)}°) con tirón de codos (${Math.round(ft.elbow_r)}°)`, `Hombros activos (${Math.round(ft.sh_r)}°) acompañando el tirón (r=${ft.corr_elbow_sh.toFixed(2)})`];
  if (exId === "bicep_curl") {
    const rs = [
      `Flexión aislada de codo (${Math.round(ft.elbow_r)}°) con húmero estable (hombro ${Math.round(ft.sh_r)}°)`,
      `Arco vertical de muñeca con codo fijo (ratio codo/muñeca ${Math.round(ft.el_to_wr_ratio * 100)}%)`,
    ];
    if (ft.corr_elbow_sh <= 0.25) rs.push(`El brazo no se retrae al cerrar el codo (r=${ft.corr_elbow_sh.toFixed(2)})`);
    return rs;
  }
  if (exId === "lateral_raise") return [`Abducción amplia de hombro (${Math.round(ft.sh_r)}°) con codo estable (${Math.round(ft.elbow_r)}°)`];
  if (exId === "overhead_press") return [`Manos sobre la cabeza (${Math.round(ft.elbow_r)}° de codo) con cadera estable`, `Antebrazos próximos a la vertical (~${Math.round(ft.fa_med)}°)`];
  if (exId === "pullup") return [`Manos elevadas sobre la cabeza con flexión de codos (${Math.round(ft.elbow_r)}°)`, `Desplazamiento vertical de cadera (${Math.round(ft.hip_y_norm_r * 100)}% del tronco)`];
  if (exId === "pushup") return [`Tronco horizontal (~${Math.round(ft.torso_med)}°) con flexión de codos (${Math.round(ft.elbow_r)}°)`, "Cadera y hombros se desplazan verticalmente en bloque"];
  if (exId === "bench_press") return [`Tronco horizontal estable (~${Math.round(ft.torso_med)}°) con empuje de codos (${Math.round(ft.elbow_r)}°)`, "Cadera fija en apoyo mientras las muñecas suben y bajan"];
  if (exId === "lunge") return [`Asimetría bilateral sostenida entre rodillas (${Math.round(ft.knee_sym_gap)}°) típica de zancada`];
  if (exId === "deadlift") return [`Bisagra de cadera dominante (${Math.round(ft.hip_r)}° vs ${Math.round(ft.knee_r)}° rodilla)`, `Inclinación pronunciada de tronco (máx. ${Math.round(ft.torso_max)}°)`];
  return [`Flexión simétrica de rodilla (${Math.round(ft.knee_r)}°) y cadera (${Math.round(ft.hip_r)}°)`, `Descenso vertical de la cadera (${Math.round(ft.hip_y_norm_r * 100)}% del tronco)`];
}

export function autoDetectExerciseDetailed(frames) {
  if (!frames.length) return { id: "squat", confidence: 0.25, candidates: [], reasons: ["Sin suficientes fotogramas."] };
  const ft = extractExerciseFeatures(frames);
  if (Math.max(ft.knee_r, ft.hip_r, ft.elbow_r, ft.sh_r) < 14) {
    return { id: "squat", confidence: 0.3, candidates: [], reasons: ["Movimiento ambiguo o estático; Sentadilla por defecto."] };
  }

  const dists = {};
  for (const [exId, proto] of Object.entries(EXERCISE_PROTOTYPES)) {
    let wSum = 0, errSum = 0;
    for (const [fkey, [mu, sigma, w]] of Object.entries(proto)) {
      if (fkey === "wr_hv_ratio" && !ft.use_hv) continue;
      if ((fkey === "el_to_wr_ratio" || fkey === "wr_above_hip_min") && !ft.has_arm_rel) continue;
      if (fkey === "knee_med" && exId === "cable_row" && ft.elbow_r < 20) continue;
      const z = Math.min(Math.abs(ft[fkey] - mu) / Math.max(sigma, 1e-4), 3.0);
      errSum += w * (z * z);
      wSum += w;
    }
    dists[exId] = errSum / Math.max(wSum, 1e-4);
  }

  const minD = Math.min(...Object.values(dists));
  const temp = 2.0;
  const exps = {};
  let totalE = 0;
  for (const [k, v] of Object.entries(dists)) {
    exps[k] = Math.exp(-(v - minD) * temp);
    totalE += exps[k];
  }
  const ordered = Object.entries(exps)
    .map(([k, v]) => [k, v / Math.max(totalE, 1e-6)])
    .sort((a, b) => b[1] - a[1]);

  const [bestId, bestProb] = ordered[0];
  const candidates = ordered
    .slice(0, 3)
    .filter(([, p]) => p >= 0.02)
    .map(([id, p]) => ({ id, name_es: EXERCISES[id].name_es, confidence: Math.round(clamp(p, 0.02, 0.98) * 100) / 100 }));
  const conf = Math.round(clamp(bestProb, 0.32, 0.97) * 100) / 100;
  const reasons = buildReasonsEs(bestId, ft);
  if (conf < 0.62) reasons.push("Confianza moderada: si no coincide, pulsa una alternativa o elige el ejercicio arriba.");
  return { id: bestId, confidence: conf, candidates, reasons };
}

// ---------- Segmentación de repeticiones ----------
function segmentReps(sig, ts, spec, fps) {
  if (spec.isometric) return [];
  const n = sig.length;
  if (n < 10) return [];
  const work = sig.map((v) => (spec.phase_direction === "increasing" ? v : -v));
  const prominence = spec.min_rom < 28 ? Math.max(0.12, spec.min_rom * 0.55) : Math.max(16, spec.min_rom * 0.58);
  const minDist = Math.max(8, Math.round(fps * 0.9));

  // Detección simple y robusta de máximos locales con prominencia
  const peaks = [];
  for (let i = 1; i < n - 1; i++) {
    if (work[i] >= work[i - 1] && work[i] >= work[i + 1]) {
      let lMin = work[i], rMin = work[i];
      for (let k = Math.max(0, i - Math.round(fps * 2.5)); k < i; k++) if (work[k] < lMin) lMin = work[k];
      for (let k = i + 1; k <= Math.min(n - 1, i + Math.round(fps * 2.5)); k++) if (work[k] < rMin) rMin = work[k];
      if (Math.min(work[i] - lMin, work[i] - rMin) >= prominence) {
        if (peaks.length && i - peaks[peaks.length - 1] < minDist) {
          if (work[i] > work[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
        } else {
          peaks.push(i);
        }
      }
    }
  }

  if (!peaks.length) {
    let gp = 0;
    for (let i = 1; i < n; i++) if (work[i] > work[gp]) gp = i;
    const lMin = Math.min(...work.slice(0, gp + 1));
    const rMin = Math.min(...work.slice(gp));
    if (Math.min(work[gp] - lMin, work[gp] - rMin) >= spec.min_rom) peaks.push(gp);
    else return [];
  }

  const reps = [];
  for (let i = 0; i < peaks.length; i++) {
    const pk = peaks[i];
    const left = i === 0 ? 0 : peaks[i - 1];
    const right = i === peaks.length - 1 ? n - 1 : peaks[i + 1];
    let s = left, e = pk;
    for (let k = left; k <= pk; k++) if (work[k] < work[s]) s = k;
    for (let k = pk; k <= right; k++) if (work[k] < work[e]) e = k;
    const romDown = Math.abs(sig[s] - sig[pk]), romUp = Math.abs(sig[e] - sig[pk]);
    const dur = ts[e] - ts[s];
    if (Math.min(romDown, romUp) >= spec.min_rom * 0.72 && Math.max(romDown, romUp) >= spec.min_rom && dur >= 0.75) {
      reps.push([s, pk, e]);
    }
  }
  return reps;
}

function resample(vals, len = 51) {
  if (!vals.length) return new Array(len).fill(0);
  if (vals.length === 1) return new Array(len).fill(Math.round(vals[0] * 100) / 100);
  const out = [];
  for (let i = 0; i < len; i++) {
    const pos = (i / (len - 1)) * (vals.length - 1);
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    out.push(Math.round((vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)) * 100) / 100);
  }
  return out;
}

// ---------- Estimación de RIR / Fallo muscular ----------
function hasStickingPoint(angles, ts, dir) {
  if (angles.length < 12) return false;
  const sm = movingAvg(angles, 5);
  const sign = dir === "decreasing" ? 1 : -1;
  const conVel = [];
  const midAng = [];
  for (let i = 1; i < sm.length; i++) {
    const dt = Math.max(ts[i] - ts[i - 1], 1e-4);
    conVel.push(((sm[i] - sm[i - 1]) / dt) * sign);
    midAng.push(0.5 * (sm[i] + sm[i - 1]));
  }
  const a0 = sm[0], a1 = sm[sm.length - 1], span = Math.abs(a1 - a0);
  if (span < 20) return false;
  const mid = conVel.filter((_, i) => {
    const p = Math.abs(midAng[i] - a0) / span;
    return p >= 0.28 && p <= 0.78;
  });
  const peakV = percentile(mid.length ? mid : conVel, 90);
  if (peakV < 24 || mid.length < 4) return false;
  const low = mid.map((v) => v < peakV * 0.2);
  for (let i = 1; i < low.length; i++) if (low[i] && low[i - 1]) return true;
  return false;
}

function estimateFatigue(reps, frames, spec) {
  const disclaimer = "Estimación basada en pérdida de velocidad concéntrica (proxy VBT), caída de profundidad y degradación técnica en el vídeo. No mide carga externa (%1RM) ni esfuerzo percibido real.";
  if (!reps.length) {
    return {
      rir_estimate: null, rir_range_label: "Sin repeticiones suficientes", zone: "unknown", confidence: "baja",
      failure_probability_pct: 0, velocity_loss_pct: 0, depth_drop_pct: 0, sticking_point_detected: false,
      sticking_point_rep: null, per_rep_fatigue: [],
      explanation_es: "Se necesitan al menos 2 repeticiones completas para estimar la cercanía al fallo.",
      disclaimer_es: disclaimer,
    };
  }
  const raw = reps.map((r) => {
    const conS = Math.max(r.concentric_s, 0.15);
    const seg = spec.phase_direction === "decreasing" ? frames.slice(r.peak_idx, r.end_idx + 1) : frames.slice(r.start_idx, r.peak_idx + 1);
    const stick = hasStickingPoint(seg.map((f) => f.angles[spec.primary_angle]), seg.map((f) => f.t), spec.phase_direction);
    // Velocidad lineal normalizada por largo de tronco (invariante al zoom)
    const torsoL = Math.max(median(seg.map((f) => f.angles.torso_len)), 0.08);
    let linDisp = 0;
    if (seg.length >= 2) {
      const vt = spec.vel_track || "wrist_y";
      if (vt === "hip_y") {
        linDisp = Math.abs(seg[seg.length - 1].angles.mid_hip_y - seg[0].angles.mid_hip_y) / torsoL;
      } else if (vt === "sh_y") {
        linDisp = Math.abs(seg[seg.length - 1].angles.mid_sh_y - seg[0].angles.mid_sh_y) / torsoL;
      } else if (vt === "knee_y") {
        linDisp = Math.abs((seg[seg.length - 1].angles.knee_y ?? 0.5) - (seg[0].angles.knee_y ?? 0.5)) / torsoL;
      } else if (vt === "ankle_y") {
        linDisp = Math.abs((seg[seg.length - 1].angles.ankle_y ?? 0.8) - (seg[0].angles.ankle_y ?? 0.8)) / torsoL;
      } else if (vt === "wrist_xy") {
        const dx = seg[seg.length - 1].angles.wrist_x - seg[0].angles.wrist_x;
        const dy = seg[seg.length - 1].angles.wrist_y - seg[0].angles.wrist_y;
        linDisp = Math.hypot(dx, dy) / torsoL;
      } else {
        linDisp = Math.abs(seg[seg.length - 1].angles.wrist_y - seg[0].angles.wrist_y) / torsoL;
      }
    }
    const linVel = linDisp / conS;
    const endA = frames[r.end_idx].angles[spec.primary_angle], startA = frames[r.start_idx].angles[spec.primary_angle];
    const failed = spec.phase_direction === "decreasing"
      ? endA < spec.start_angle_ideal - 28 && endA < startA - 18
      : endA > spec.start_angle_ideal + 28 && endA > startA + 18;
    return { rep: r.rep, vel: r.rom_deg / conS, linVel, conS, depth: r.depth_pct, form: r.form_score, stick, failed };
  });

  const ref = raw.slice(0, Math.min(2, raw.length));
  const bestVel = Math.max(...ref.map((x) => x.vel), 1e-4);
  const bestLin = Math.max(...ref.map((x) => x.linVel), 1e-4);
  const fastCon = Math.min(...ref.map((x) => x.conS), 0.15);
  const bestDepth = Math.max(...ref.map((x) => x.depth));
  const bestForm = Math.max(...ref.map((x) => x.form));

  const perRep = raw.map((x, idx) => {
    const angLoss = Math.max(0, (1 - x.vel / bestVel) * 100);
    const linLoss = Math.max(0, (1 - x.linVel / bestLin) * 100);
    const vLoss = bestLin > 0.12 ? angLoss * 0.6 + linLoss * 0.4 : angLoss;
    const slow = Math.max(0, (x.conS / fastCon - 1) * 100);
    const dDrop = Math.max(0, bestDepth - x.depth);
    const fDrop = Math.max(0, bestForm - x.form);
    let rirV = vLoss >= 42 ? 0.5 : vLoss >= 32 ? 1.2 : vLoss >= 22 ? 2.0 : vLoss >= 14 ? 3.0 : vLoss >= 8 ? 4.0 : 5.0;
    if (x.failed && idx === raw.length - 1) rirV = 0;
    else {
      if (slow >= 45) rirV -= 0.8; else if (slow >= 25) rirV -= 0.4;
      if (dDrop >= 18) rirV -= 0.8; else if (dDrop >= 10) rirV -= 0.4;
      if (fDrop >= 22) rirV -= 0.7; else if (fDrop >= 12) rirV -= 0.35;
      if (x.stick) rirV -= 0.6;
    }
    const rir = clamp(rirV, 0, 6);
    const grind = clamp(vLoss * 1.45 + dDrop * 1.1 + fDrop * 0.8 + (x.stick ? 18 : 0), 0, 100);
    return {
      rep: x.rep, con_vel_deg_s: Math.round(x.vel * 10) / 10,
      lin_vel_torso_s: Math.round(x.linVel * 100) / 100,
      velocity_loss_pct: Math.round(vLoss * 10) / 10, concentric_s: Math.round(x.conS * 100) / 100,
      slowdown_pct: Math.round(slow * 10) / 10, depth_pct: Math.round(x.depth * 10) / 10,
      form_score: Math.round(x.form * 10) / 10, sticking_point: x.stick,
      grind_score: Math.round(grind * 10) / 10, estimated_rir: Math.round(rir * 10) / 10,
    };
  });

  const last = perRep[perRep.length - 1];
  const stickReps = perRep.filter((p) => p.sticking_point).map((p) => p.rep);
  const depthDropLast = Math.round(Math.max(0, bestDepth - raw[raw.length - 1].depth) * 10) / 10;
  const formDropLast = Math.round(Math.max(0, bestForm - raw[raw.length - 1].form) * 10) / 10;

  let rirEst = reps.length === 1 ? (raw[0].stick || raw[0].depth < 72 ? 1.5 : 3.5) : last.estimated_rir;
  if (rirEst > 2.5 && raw[raw.length - 1].form < 62 && raw[raw.length - 1].depth < 68) rirEst = 2.0;

  const [lbl, zone] = rirEst <= 0.5 ? ["0–1 reps (al límite)", "failure"]
    : rirEst <= 1.5 ? ["~1–2 reps del fallo", "near_failure"]
    : rirEst <= 2.7 ? ["~2–3 reps del fallo", "near_failure"]
    : rirEst <= 3.8 ? ["~3–4 reps del fallo", "moderate"]
    : ["≥ 4–5 reps en recámara", "fresh"];

  const conf = reps.length === 1 ? "baja" : reps.length >= 4 ? "alta" : "media";
  let expl;
  if (reps.length === 1) {
    expl = "Solo se detectó 1 repetición: no es posible medir caída de velocidad comparativa (confianza baja).";
  } else {
    const reasons = [];
    if (last.velocity_loss_pct >= 28) reasons.push(`la velocidad concéntrica cayó un ${Math.round(last.velocity_loss_pct)}%`);
    else if (last.velocity_loss_pct >= 14) reasons.push(`la velocidad bajó un ${Math.round(last.velocity_loss_pct)}%`);
    else reasons.push(`la velocidad se mantuvo estable (-${Math.round(last.velocity_loss_pct)}%)`);
    if (depthDropLast >= 10) reasons.push(`la profundidad se redujo ${Math.round(depthDropLast)} pts`);
    if (formDropLast >= 12) reasons.push(`la técnica perdió ${Math.round(formDropLast)} pts`);
    if (stickReps.length) reasons.push(`se detectó estancamiento (grind) en rep(s) ${stickReps.join(", ")}`);
    expl = `En la última repetición (#${last.rep}), ${reasons.join(", ")}. Estimación: ${lbl.toLowerCase()}.`;
  }

  return {
    rir_estimate: Math.round(rirEst * 10) / 10,
    rir_range_label: lbl,
    zone,
    confidence: conf,
    failure_probability_pct: clamp(Math.round((1 - rirEst / 5) * 100), 8, 96),
    velocity_loss_pct: last.velocity_loss_pct,
    depth_drop_pct: depthDropLast,
    form_drop_pts: formDropLast,
    sticking_point_detected: stickReps.length > 0,
    sticking_point_rep: stickReps.length ? stickReps[stickReps.length - 1] : null,
    per_rep_fatigue: perRep,
    explanation_es: expl,
    disclaimer_es: disclaimer,
  };
}

// ---------- Analizador principal ----------
export function analyzePoseSequence(poses, timestamps, fps, exerciseId = "auto", videoMeta = {}) {
  if (!poses.length) throw new Error("No se detectaron poses válidas.");
  const worldPoses = videoMeta.world_poses || [];
  const reconList = videoMeta.reconstructed_joints || [];
  const isDemo = Boolean(videoMeta.is_demo);
  const width = Number(videoMeta.width) || 1280;
  const height = Number(videoMeta.height) || 720;
  const hasDims = Boolean(videoMeta.width && videoMeta.height && !isDemo);
  const coordsIso = videoMeta.coords_isotropic !== undefined ? Boolean(videoMeta.coords_isotropic) : !hasDims;

  const camCtx = estimateCameraContext(poses, worldPoses, {
    width,
    height,
    wallRollDeg: videoMeta.wall_roll_deg ?? null,
    wallConf: Number(videoMeta.wall_conf || 0),
    manualRollDeg: videoMeta.manual_roll_deg ?? null,
    coordsIsotropic: coordsIso,
  });
  const asp = camCtx.aspect;
  const rollDeg = camCtx.roll_deg;
  const pitchDeg = camCtx.pitch_deg;

  const frames = poses.map((pose, idx) => {
    const wp = idx < worldPoses.length ? worldPoses[idx] : null;
    const wlp = wp ? levelWorldPose3D(wp, rollDeg, pitchDeg) : null;
    const angles = computeFrameAngles(pose, wp, asp, rollDeg, pitchDeg);
    const view = computeViewPlane(pose, asp, rollDeg, wlp);
    const sym = view === "lateral" ? null : mean([angles.symmetry_knee, angles.symmetry_elbow, angles.symmetry_hip, angles.symmetry_shoulder]);
    return {
      idx, t: Math.round(timestamps[idx] * 10000) / 10000, view_plane: view,
      symmetry: sym === null ? null : Math.round(sym * 10) / 10, angles, landmarks: pose,
      reconstructed_joints: idx < reconList.length && Array.isArray(reconList[idx]) ? reconList[idx] : [],
      phase: "Preparación", rep: null, fault_groups: [],
    };
  });

  let spec, wasAuto = false, detConf = 1.0, candidates = [], reasons = [];
  if (exerciseId === "auto" || !EXERCISES[exerciseId]) {
    const det = autoDetectExerciseDetailed(frames);
    spec = EXERCISES[det.id];
    wasAuto = true;
    detConf = det.confidence;
    candidates = det.candidates;
    reasons = det.reasons;
  } else {
    spec = EXERCISES[exerciseId];
    reasons = [`Ejercicio seleccionado manualmente: ${spec.name_es}.`];
  }

  const tsArr = frames.map((f) => f.t);
  const rawPrimary = frames.map((f) => f.angles[spec.primary_angle]);
  const smoothPrimary = movingAvg(rawPrimary, Math.max(5, Math.round(fps * 0.24) | 1));
  const repTuples = spec.isometric ? [] : segmentReps(smoothPrimary, tsArr, spec, fps);

  const targetRom = spec.isometric ? 1 : Math.max(Math.abs(spec.peak_angle_ideal - spec.start_angle_ideal), 1e-4);
  const repsOut = [];
  const allFaults = [];
  const curvesPrim = [];
  const faultGroupsByFrame = new Map();

  repTuples.forEach(([s, p, e], idx) => {
    const repNum = idx + 1;
    const sub = frames.slice(s, e + 1);
    const peakAngle = rawPrimary[p];
    const startAngle = spec.phase_direction === "decreasing" ? Math.max(rawPrimary[s], rawPrimary[e]) : Math.min(rawPrimary[s], rawPrimary[e]);
    const rom = Math.abs(startAngle - peakAngle);
    const actualRom = spec.phase_direction === "decreasing" ? Math.max(0, startAngle - peakAngle) : Math.max(0, peakAngle - startAngle);
    const depthPct = clamp((actualRom / targetRom) * 100, 0, 118);
    const eccS = Math.max(0.1, spec.phase_direction === "decreasing" ? tsArr[p] - tsArr[s] : tsArr[e] - tsArr[p]);
    const conS = Math.max(0.1, spec.phase_direction === "decreasing" ? tsArr[e] - tsArr[p] : tsArr[p] - tsArr[s]);
    const syms = sub.map((x) => x.symmetry).filter((x) => x !== null);

    const rStat = {
      rep: repNum, start_idx: s, peak_idx: p, end_idx: e, peak_local_idx: p - s,
      start_t: Math.round(tsArr[s] * 100) / 100, peak_t: Math.round(tsArr[p] * 100) / 100, end_t: Math.round(tsArr[e] * 100) / 100,
      duration_s: Math.round((tsArr[e] - tsArr[s]) * 100) / 100,
      eccentric_s: Math.round(eccS * 100) / 100, concentric_s: Math.round(conS * 100) / 100,
      start_angle: Math.round(startAngle * 10) / 10, peak_angle: Math.round(peakAngle * 10) / 10,
      rom_deg: Math.round(rom * 10) / 10, depth_pct: Math.round(depthPct * 10) / 10,
      symmetry_pct: syms.length ? Math.round(mean(syms) * 10) / 10 : null,
    };

    const repFaults = spec.check ? spec.check(rStat, sub) : [];
    const pen = repFaults.reduce((a, b) => a + b.penalty, 0);
    rStat.form_score = Math.round(clamp(100 - pen, 18, 100) * 10) / 10;
    rStat.valid = rStat.form_score >= 70 && rStat.depth_pct >= 72;
    rStat.faults = repFaults.map((fl) => ({ ...fl, t: rStat.peak_t, rep: repNum }));

    const badG = new Set();
    repFaults.forEach((fl) => (fl.body_groups || []).forEach((g) => badG.add(g)));
    if (badG.size) {
      const lo = Math.max(s, p - Math.max(2, Math.floor((p - s) * 0.45)));
      const hi = Math.min(e, p + Math.max(2, Math.floor((e - p) * 0.45)));
      for (let fi = lo; fi <= hi; fi++) {
        if (!faultGroupsByFrame.has(fi)) faultGroupsByFrame.set(fi, new Set());
        badG.forEach((g) => faultGroupsByFrame.get(fi).add(g));
      }
    }

    curvesPrim.push(resample(rawPrimary.slice(s, e + 1), 51));
    repsOut.push(rStat);
    allFaults.push(...repFaults);
  });

  // Etiquetar fase/rep en cada frame
  for (let i = 0; i < frames.length; i++) {
    for (let r = 0; r < repTuples.length; r++) {
      const [s, p, e] = repTuples[r];
      if (i >= s && i <= e) {
        frames[i].rep = r + 1;
        const margin = Math.max(1, Math.round(Math.min(p - s, e - p) * 0.14));
        if (Math.abs(i - p) <= margin) frames[i].phase = spec.phase_direction === "decreasing" ? "Fondo / Pausa" : "Pico";
        else if (i < p) frames[i].phase = spec.phase_direction === "decreasing" ? "Excéntrica (bajada)" : "Concéntrica (subida)";
        else frames[i].phase = spec.phase_direction === "decreasing" ? "Concéntrica (subida)" : "Excéntrica (bajada)";
        break;
      }
    }
    if (faultGroupsByFrame.has(i)) frames[i].fault_groups = [...faultGroupsByFrame.get(i)];
  }

  const viewCounts = { frontal: 0, oblicua: 0, lateral: 0 };
  frames.forEach((f) => { viewCounts[f.view_plane] = (viewCounts[f.view_plane] || 0) + 1; });
  const domView = camCtx.view_plane;
  const allSyms = domView === "lateral" ? [] : frames.map((f) => f.symmetry).filter((x) => x !== null);

  const avgDevIso = spec.isometric ? mean(frames.map((f) => Math.abs(178 - (f.angles.plank ?? 175)))) : 0;
  const avgForm = repsOut.length
    ? mean(repsOut.map((r) => r.form_score))
    : spec.isometric
      ? clamp(100 - Math.max(0, avgDevIso - 5) * 2.5, 25, 100)
      : 62;
  const avgDepth = repsOut.length
    ? mean(repsOut.map((r) => r.depth_pct))
    : spec.isometric
      ? 100
      : clamp((Math.abs(Math.max(...rawPrimary) - Math.min(...rawPrimary)) / targetRom) * 100, 0, 118);
  const avgRom = repsOut.length ? mean(repsOut.map((r) => r.rom_deg)) : Math.max(...rawPrimary) - Math.min(...rawPrimary);
  const actualMean = repsOut.length ? Array.from({ length: 51 }, (_, i) => Math.round(mean(curvesPrim.map((c) => c[i])) * 100) / 100) : resample(rawPrimary, 51);
  const idealCurve = Array.from({ length: 51 }, (_, i) => Math.round((spec.start_angle_ideal + (spec.peak_angle_ideal - spec.start_angle_ideal) * smoothBell(i / 50)) * 100) / 100);
  const rmse = Math.sqrt(mean(actualMean.map((v, i) => (v - idealCurve[i]) ** 2)));

  // Músculos estimados
  const compMap = {};
  allFaults.forEach((fl) => Object.entries(fl.comp || {}).forEach(([k, v]) => { compMap[k] = (compMap[k] || 0) + v; }));
  const mNames = { lower_back: "Zona lumbar / Erectores", front_delt: "Deltoides anterior", traps: "Trapecio superior", glutes: "Glúteo mayor" };
  const depthFactor = clamp(avgDepth / 100, 0.25, 1.05);
  const qualFactor = clamp(0.55 + (avgForm / 100) * 0.45, 0.45, 1.0);
  const seen = new Set();
  const muscles = spec.muscles.map((m) => {
    seen.add(m.muscle_id);
    let act = m.w * 100 * depthFactor * qualFactor;
    const cd = compMap[m.muscle_id] || 0;
    let status = "optimal";
    if (cd > 0) { act = Math.min(100, act + cd * 45); status = cd >= 0.3 ? "overload" : "active"; }
    else if (cd < 0) { act = Math.max(15, act + cd * 40); status = "under"; }
    else status = act >= (m.role === "primary" ? 68 : 42) ? "optimal" : "under";
    return { muscle_id: m.muscle_id, name_es: m.name_es, role: m.role, activation_pct: Math.round(clamp(act, 0, 100) * 10) / 10, status, is_compensatory: cd >= 0.2 };
  });
  Object.entries(compMap).forEach(([id, v]) => {
    if (!seen.has(id) && v > 0.05) muscles.push({ muscle_id: id, name_es: mNames[id] || id, role: "compensatory", activation_pct: Math.round(clamp(v * 95, 10, 95) * 10) / 10, status: v >= 0.28 ? "overload" : "active", is_compensatory: true });
  });

  // Agrupar incidencias
  const gFaults = new Map();
  repsOut.forEach((r) => r.faults.forEach((fl) => {
    if (!gFaults.has(fl.code)) gFaults.set(fl.code, { ...fl, count: 1, reps: [r.rep], timestamps: [fl.t] });
    else { const item = gFaults.get(fl.code); item.count++; item.reps.push(r.rep); item.timestamps.push(fl.t); }
  }));
  const issues = [...gFaults.values()].sort((a, b) => (a.severity === "error" ? 0 : 1) - (b.severity === "error" ? 0 : 1) || b.count - a.count);

  const fatigue = estimateFatigue(repsOut, frames, spec);
  const verdict = avgForm >= 85 ? ["Forma excelente", "good"] : avgForm >= 70 ? ["Forma aceptable (con ajustes)", "warning"] : ["Forma a corregir", "error"];

  // Plantilla personal "VS tu mejor repetición"
  let bestRepNum = null;
  let bestRepCurve = [];
  let consistencyPct = null;
  if (repsOut.length && curvesPrim.length === repsOut.length) {
    let bestIdx = 0;
    for (let i = 1; i < repsOut.length; i++) {
      if (repsOut[i].form_score > repsOut[bestIdx].form_score ||
          (repsOut[i].form_score === repsOut[bestIdx].form_score && repsOut[i].depth_pct > repsOut[bestIdx].depth_pct)) {
        bestIdx = i;
      }
    }
    bestRepNum = repsOut[bestIdx].rep;
    bestRepCurve = curvesPrim[bestIdx];
    if (repsOut.length >= 2) {
      const rmses = curvesPrim
        .filter((_, i) => i !== bestIdx)
        .map((c) => Math.sqrt(mean(c.map((v, k) => (v - bestRepCurve[k]) ** 2))));
      consistencyPct = Math.round(clamp(100 - mean(rmses) * 1.6, 0, 100) * 10) / 10;
    } else {
      consistencyPct = 100.0;
    }
  }

  return {
    schema_version: "1.2-web",
    meta: {
      fps: Math.round(fps * 100) / 100,
      frame_count: frames.length,
      duration_s: Math.round((tsArr[tsArr.length - 1] - tsArr[0]) * 100) / 100,
      view_plane: domView,
      width,
      height,
      filename: videoMeta.filename || "video.mp4",
      is_demo: isDemo,
      detection_rate: videoMeta.detection_rate ?? 100,
      isolation: videoMeta.isolation || null,
      refinement: videoMeta.refinement || null,
      camera: camCtx,
      engine_label: videoMeta.engine_label || null,
    },
    exercise: {
      id: spec.id, name_es: spec.name_es, group_es: spec.group_es || "General", category: spec.category,
      overlay_mode: spec.overlay_mode || "upper", isometric: Boolean(spec.isometric),
      auto_detected: wasAuto, confidence: detConf, candidates, detection_reasons_es: reasons,
      primary_angle: spec.primary_angle, primary_label_es: spec.primary_label_es,
      ideal_peak_angle: spec.peak_angle_ideal, ideal_start_angle: spec.start_angle_ideal,
      description_es: spec.description_es,
    },
    summary: {
      form_score: Math.round(avgForm * 10) / 10, verdict_label: verdict[0], verdict_tone: verdict[1],
      total_reps: repsOut.length, valid_reps: repsOut.filter((r) => r.valid).length,
      depth_pct: Math.round(avgDepth * 10) / 10, rom_deg: Math.round(avgRom * 10) / 10,
      symmetry_pct: allSyms.length ? Math.round(mean(allSyms) * 10) / 10 : null,
      avg_eccentric_s: repsOut.length ? Math.round(mean(repsOut.map((r) => r.eccentric_s)) * 100) / 100 : 0,
      avg_concentric_s: repsOut.length ? Math.round(mean(repsOut.map((r) => r.concentric_s)) * 100) / 100 : 0,
      curve_match_pct: Math.round(clamp(100 - rmse * 1.45, 0, 100) * 10) / 10,
      rmse_deg: Math.round(rmse * 10) / 10,
      best_rep_num: bestRepNum,
      consistency_pct: consistencyPct,
      rir_estimate: fatigue.rir_estimate, rir_range_label: fatigue.rir_range_label,
      disclaimer_es: "Estimación biomecánica geométrica basada en vídeo. Los porcentajes musculares no sustituyen una medición EMG clínica.",
    },
    fatigue,
    curves: { ideal_primary: idealCurve, actual_primary: actualMean, best_rep_primary: bestRepCurve },
    muscles,
    reps: repsOut,
    issues,
    frames,
  };
}

// ---------- Generador de demostración ----------
const placeBone = (o, len, deg) => {
  const r = (deg * Math.PI) / 180;
  return [o[0] + Math.sin(r) * len, o[1] - Math.cos(r) * len, 0, 0.96];
};
const emptyPose = () => Array.from({ length: 33 }, () => [0, 0, 0, 0.96]);

function buildDemoPose(ex, s, faulty) {
  const p = emptyPose();
  if (ex === "deadlift") {
    const ar = [0.49, 0.86, 0, 0.98], al = [0.46, 0.86, 0, 0.92];
    const kr = placeBone(ar, 0.21, 4 + 10 * s), kl = placeBone(al, 0.21, 4 + 10 * s);
    const hr = placeBone(kr, 0.22, -3 - 38 * s), hl = placeBone(kl, 0.22, -3 - 38 * s);
    const ta = 6 + (faulty ? 76 : 58) * s;
    const sr = placeBone(hr, 0.26, ta), sl = placeBone(hl, 0.26, ta);
    const er = placeBone(sr, 0.145, 178), el = placeBone(sl, 0.145, 178);
    const wr = placeBone(er, 0.135, 179), wl = placeBone(el, 0.135, 179);
    p[LM.LEFT_SHOULDER] = sl; p[LM.RIGHT_SHOULDER] = sr; p[LM.LEFT_ELBOW] = el; p[LM.RIGHT_ELBOW] = er;
    p[LM.LEFT_WRIST] = wl; p[LM.RIGHT_WRIST] = wr; p[LM.LEFT_INDEX] = placeBone(wl, 0.03, 180); p[LM.RIGHT_INDEX] = placeBone(wr, 0.03, 180);
    p[LM.LEFT_HIP] = hl; p[LM.RIGHT_HIP] = hr; p[LM.LEFT_KNEE] = kl; p[LM.RIGHT_KNEE] = kr;
    p[LM.LEFT_ANKLE] = al; p[LM.RIGHT_ANKLE] = ar;
    p[LM.LEFT_HEEL] = [al[0] - 0.03, 0.885, 0, 0.9]; p[LM.RIGHT_HEEL] = [ar[0] - 0.03, 0.885, 0, 0.96];
    p[LM.LEFT_FOOT_INDEX] = [al[0] + 0.068, 0.885, 0, 0.9]; p[LM.RIGHT_FOOT_INDEX] = [ar[0] + 0.068, 0.885, 0, 0.96];
    p[LM.NOSE] = placeBone(sr, 0.095, ta * 0.82);
  } else if (ex === "bicep_curl") {
    const ar = [0.49, 0.87, 0, 0.98], al = [0.46, 0.87, 0, 0.92];
    const kr = placeBone(ar, 0.21, 2), kl = placeBone(al, 0.21, 2);
    const hr = placeBone(kr, 0.22, -2), hl = placeBone(kl, 0.22, -2);
    const ta = 4 - (faulty ? 18 : 2.5) * s, ua = 175 - (faulty ? 34 : 8) * s, fa = 172 - (faulty ? 118 : 142) * s;
    const sr = placeBone(hr, 0.26, ta), sl = placeBone(hl, 0.26, ta);
    const er = placeBone(sr, 0.145, ua), el = placeBone(sl, 0.145, ua);
    const wr = placeBone(er, 0.138, fa), wl = placeBone(el, 0.138, fa);
    p[LM.LEFT_SHOULDER] = sl; p[LM.RIGHT_SHOULDER] = sr; p[LM.LEFT_ELBOW] = el; p[LM.RIGHT_ELBOW] = er;
    p[LM.LEFT_WRIST] = wl; p[LM.RIGHT_WRIST] = wr; p[LM.LEFT_INDEX] = placeBone(wl, 0.03, fa); p[LM.RIGHT_INDEX] = placeBone(wr, 0.03, fa);
    p[LM.LEFT_HIP] = hl; p[LM.RIGHT_HIP] = hr; p[LM.LEFT_KNEE] = kl; p[LM.RIGHT_KNEE] = kr;
    p[LM.LEFT_ANKLE] = al; p[LM.RIGHT_ANKLE] = ar;
    p[LM.LEFT_HEEL] = [al[0] - 0.03, 0.89, 0, 0.9]; p[LM.RIGHT_HEEL] = [ar[0] - 0.03, 0.89, 0, 0.96];
    p[LM.LEFT_FOOT_INDEX] = [al[0] + 0.068, 0.89, 0, 0.9]; p[LM.RIGHT_FOOT_INDEX] = [ar[0] + 0.068, 0.89, 0, 0.96];
    p[LM.NOSE] = placeBone(sr, 0.095, ta * 0.4); p[LM.NOSE][0] += 0.015;
  } else if (ex === "pushup") {
    const elev = (1 - s * (faulty ? 0.45 : 0.85)) * 0.24, sag = faulty ? 0.095 * s : 0;
    p[LM.RIGHT_FOOT_INDEX] = [0.20, 0.74, 0, 0.98]; p[LM.LEFT_FOOT_INDEX] = [0.20, 0.73, 0, 0.9];
    p[LM.RIGHT_ANKLE] = [0.22, 0.69, 0, 0.98]; p[LM.LEFT_ANKLE] = [0.22, 0.68, 0, 0.9];
    p[LM.RIGHT_HEEL] = [0.19, 0.69, 0, 0.95]; p[LM.LEFT_HEEL] = [0.19, 0.68, 0, 0.9];
    p[LM.RIGHT_KNEE] = [0.40, 0.69 - elev * 0.36, 0, 0.98]; p[LM.LEFT_KNEE] = [0.40, 0.68 - elev * 0.36, 0, 0.9];
    p[LM.RIGHT_HIP] = [0.56, 0.67 - elev * 0.62 + sag, 0, 0.98]; p[LM.LEFT_HIP] = [0.56, 0.66 - elev * 0.62 + sag, 0, 0.9];
    p[LM.RIGHT_SHOULDER] = [0.74, 0.65 - elev * 0.96, 0, 0.98]; p[LM.LEFT_SHOULDER] = [0.74, 0.64 - elev * 0.96, 0, 0.9];
    p[LM.RIGHT_WRIST] = [0.76, 0.76, 0, 0.98]; p[LM.LEFT_WRIST] = [0.76, 0.75, 0, 0.9];
    p[LM.RIGHT_INDEX] = [0.79, 0.76, 0, 0.95]; p[LM.LEFT_INDEX] = [0.79, 0.75, 0, 0.9];
    const eb = faulty ? 0.055 : 0.105;
    p[LM.RIGHT_ELBOW] = [0.72 - eb * s, 0.5 * (p[LM.RIGHT_SHOULDER][1] + p[LM.RIGHT_WRIST][1]), 0, 0.98];
    p[LM.LEFT_ELBOW] = [p[LM.RIGHT_ELBOW][0], p[LM.RIGHT_ELBOW][1] - 0.01, 0, 0.9];
    p[LM.NOSE] = [p[LM.RIGHT_SHOULDER][0] + 0.085, p[LM.RIGHT_SHOULDER][1] - 0.02, 0, 0.98];
  } else if (ex === "hip_thrust") {
    const sr = [0.32, 0.62, 0, 0.98], sl = [0.32, 0.61, 0, 0.90];
    const tLen = 0.25, thLen = 0.22, shLen = 0.22;
    const deg = 136 - (faulty ? 30 : 46) * s;
    const hr = placeBone(sr, tLen, deg), hl = placeBone(sl, tLen, deg);
    const ar = [faulty ? 0.89 : 0.79, 0.84, 0, 0.98], al = [faulty ? 0.88 : 0.78, 0.83, 0, 0.90];
    const ikKnee = (hip, ankle) => {
      const dx = ankle[0] - hip[0], dy = ankle[1] - hip[1];
      const d = Math.max(1e-4, Math.min(thLen + shLen - 1e-4, Math.hypot(dx, dy)));
      const a = (thLen * thLen - shLen * shLen + d * d) / (2 * d);
      const h = Math.sqrt(Math.max(0, thLen * thLen - a * a));
      let nx = dy / d, ny = -dx / d;
      if (ny > 0) { nx = -nx; ny = -ny; }
      return [hip[0] + (a / d) * dx + h * nx, hip[1] + (a / d) * dy + h * ny, 0, hip[3]];
    };
    const kr = ikKnee(hr, ar), kl = ikKnee(hl, al);
    const wr = [hr[0] + 0.015, hr[1] - 0.025, 0, 0.98], wl = [hl[0] + 0.015, hl[1] - 0.025, 0, 0.90];
    const er = [0.5 * (sr[0] + wr[0]), 0.5 * (sr[1] + wr[1]) + 0.055, 0, 0.98];
    const el = [0.5 * (sl[0] + wl[0]), 0.5 * (sl[1] + wl[1]) + 0.055, 0, 0.90];
    p[LM.LEFT_SHOULDER] = sl; p[LM.RIGHT_SHOULDER] = sr; p[LM.LEFT_ELBOW] = el; p[LM.RIGHT_ELBOW] = er;
    p[LM.LEFT_WRIST] = wl; p[LM.RIGHT_WRIST] = wr; p[LM.LEFT_INDEX] = [wl[0] + 0.025, wl[1] - 0.01, 0, 0.9]; p[LM.RIGHT_INDEX] = [wr[0] + 0.025, wr[1] - 0.01, 0, 0.95];
    p[LM.LEFT_HIP] = hl; p[LM.RIGHT_HIP] = hr; p[LM.LEFT_KNEE] = kl; p[LM.RIGHT_KNEE] = kr;
    p[LM.LEFT_ANKLE] = al; p[LM.RIGHT_ANKLE] = ar;
    p[LM.LEFT_HEEL] = [al[0] - 0.025, al[1] + 0.02, 0, 0.9]; p[LM.RIGHT_HEEL] = [ar[0] - 0.025, ar[1] + 0.02, 0, 0.96];
    p[LM.LEFT_FOOT_INDEX] = [al[0] + 0.068, al[1] + 0.022, 0, 0.9]; p[LM.RIGHT_FOOT_INDEX] = [ar[0] + 0.068, ar[1] + 0.022, 0, 0.96];
    p[LM.NOSE] = [sr[0] - 0.055, sr[1] - 0.075, 0, 0.98];
  } else {
    // Sentadilla por defecto
    const b = s * (faulty ? 0.54 : 1);
    const ar = [0.50, 0.86, 0, 0.98], al = [0.47, 0.86, 0, 0.92];
    const shin = 5 + 17 * b, thigh = -4 - 68 * b, ta = 7 + (faulty ? 48 * s : 25 * b);
    const kr = placeBone(ar, 0.21, shin), kl = placeBone(al, 0.21, shin);
    const hr = placeBone(kr, 0.22, thigh), hl = placeBone(kl, 0.22, thigh);
    const sr = placeBone(hr, 0.26, ta), sl = placeBone(hl, 0.26, ta);
    const er = placeBone(sr, 0.14, 175 - ta * 0.25), el = placeBone(sl, 0.14, 175 - ta * 0.25);
    const wr = placeBone(er, 0.13, 18), wl = placeBone(el, 0.13, 18);
    p[LM.LEFT_SHOULDER] = sl; p[LM.RIGHT_SHOULDER] = sr; p[LM.LEFT_ELBOW] = el; p[LM.RIGHT_ELBOW] = er;
    p[LM.LEFT_WRIST] = wl; p[LM.RIGHT_WRIST] = wr; p[LM.LEFT_INDEX] = placeBone(wl, 0.032, 18); p[LM.RIGHT_INDEX] = placeBone(wr, 0.032, 18);
    p[LM.LEFT_HIP] = hl; p[LM.RIGHT_HIP] = hr; p[LM.LEFT_KNEE] = kl; p[LM.RIGHT_KNEE] = kr;
    p[LM.LEFT_ANKLE] = al; p[LM.RIGHT_ANKLE] = ar;
    p[LM.LEFT_HEEL] = [al[0] - 0.03, 0.885, 0, 0.9]; p[LM.RIGHT_HEEL] = [ar[0] - 0.03, 0.885, 0, 0.96];
    p[LM.LEFT_FOOT_INDEX] = [al[0] + 0.068, 0.885, 0, 0.9]; p[LM.RIGHT_FOOT_INDEX] = [ar[0] + 0.068, 0.885, 0, 0.96];
    p[LM.NOSE] = placeBone(sr, 0.095, ta * 0.55); p[LM.NOSE][0] += 0.015;
  }
  return p;
}

export function generateDemoReport(exerciseId = "squat", mode = "ideal", fps = 25) {
  const ex = ["squat", "deadlift", "bicep_curl", "pushup", "hip_thrust"].includes(exerciseId) ? exerciseId : "squat";
  const isFat = mode === "fatigue", isErr = mode === "fault";
  const reps = isFat ? 4 : 3;
  const poses = [], ts = [];
  let t = 0;
  const dt = 1 / fps;
  for (let i = 0; i < 8; i++) { poses.push(buildDemoPose(ex, 0, isErr)); ts.push(t); t += dt; }
  for (let r = 0; r < reps; r++) {
    const ecc = isFat ? 1.35 + r * 0.08 : isErr ? 1.0 : 1.3;
    const con = isFat ? 0.85 * (1 + r * 0.34) : isErr ? 1.0 : 1.3;
    const nE = Math.round(ecc * fps), nC = Math.round(con * fps);
    const amp = isFat ? Math.max(0.68, 1 - r * 0.095) : 1;
    const useErr = isErr || (isFat && r >= 3);
    for (let k = 0; k < nE; k++) {
      const u = k / Math.max(1, nE - 1);
      poses.push(buildDemoPose(ex, 0.5 * (1 - Math.cos(Math.PI * u)) * amp, useErr)); ts.push(t); t += dt;
    }
    for (let k = 0; k < nC; k++) {
      const u = k / Math.max(1, nC - 1);
      let eased = 0.5 * (1 - Math.cos(Math.PI * u));
      if (isFat && r === reps - 1) eased = clamp(u - 0.14 * Math.sin(2 * Math.PI * u) * Math.exp(-((u - 0.45) ** 2) / 0.04), 0, 1);
      poses.push(buildDemoPose(ex, (1 - eased) * amp, useErr)); ts.push(t); t += dt;
    }
    for (let i = 0; i < 4; i++) { poses.push(buildDemoPose(ex, 0, false)); ts.push(t); t += dt; }
  }
  return analyzePoseSequence(poses, ts, fps, ex, {
    filename: `simulacion_${ex}_${mode}.mp4`,
    width: 1280, height: 720, is_demo: true,
    isolation: { distractor_people_count: 1, winner_persistence_pct: 100, isolation_confidence: 0.96 },
  });
}

export function renderMarkdownSummary(report) {
  const ex = report.exercise, sm = report.summary, ft = report.fatigue || {};
  const lines = [
    `# Informe Biomecánico — ${ex.name_es}`,
    "",
    `- **Archivo:** ${report.meta.filename} (${report.meta.duration_s}s, vista ${report.meta.view_plane})`,
    `- **Veredicto:** ${sm.verdict_label} (${sm.form_score}/100)`,
    `- **Reps válidas / totales:** ${sm.valid_reps} / ${sm.total_reps}`,
    `- **Profundidad / ROM:** ${sm.depth_pct}% (${sm.rom_deg}°)`,
    `- **Cercanía al fallo (RIR est.):** ${ft.rir_range_label || "N/A"} (conf. ${ft.confidence || "baja"})`,
    "",
    ft.explanation_es || "",
    "",
    `> ${sm.disclaimer_es}`,
  ];
  return lines.join("\n");
}
