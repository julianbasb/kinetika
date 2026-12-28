// Kinétika — Detector de pose YOLO26-Pose (ONNX Runtime Web: WebGPU + WASM)
// Detección multi-persona en una sola pasada (sin recorte ROI que pierda piernas en ejercicios
// horizontales/reclinados como hip thrust, press de banca o flexiones).

import { LM } from "./engine.js?v=10";

const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.all.min.mjs";
const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "kinetika-onnx-models-v2";

export const YOLO_MODEL_URLS = {
  yolo26n: "https://huggingface.co/onnx-community/yolo26n-pose-ONNX/resolve/main/onnx/model.onnx",
  yolo26s: "https://huggingface.co/onnx-community/yolo26s-pose-ONNX/resolve/main/onnx/model.onnx",
  yolo26m: "https://huggingface.co/onnx-community/yolo26m-pose-ONNX/resolve/main/onnx/model.onnx",
};

export const VITPOSE_MODEL_URLS = {
  vitpose_s: {
    url: "https://huggingface.co/onnx-community/vitpose-plus-small-ONNX/resolve/main/onnx/model_fp16.onnx",
    label: "ViTPose+ S",
    sizeMb: 66.6,
    epPrefer: "webgpu",
  },
  vitpose_s_q4f16: {
    url: "https://huggingface.co/onnx-community/vitpose-plus-small-ONNX/resolve/main/onnx/model_q4f16.onnx",
    label: "ViTPose+ S Q4F16",
    sizeMb: 23.4,
    epPrefer: "webgpu",
  },
  vitpose_s_q4: {
    url: "https://huggingface.co/onnx-community/vitpose-plus-small-ONNX/resolve/main/onnx/model_q4.onnx",
    label: "ViTPose+ S Q4",
    sizeMb: 31.4,
    epPrefer: "wasm",
  },
  vitpose_b_q4: {
    url: "https://huggingface.co/onnx-community/vitpose-base-simple/resolve/main/onnx/model_q4f16.onnx",
    label: "ViTPose Base Q4",
    sizeMb: 50.0,
    epPrefer: "webgpu",
  },
  vitpose_b_fp16: {
    url: "https://huggingface.co/onnx-community/vitpose-base-simple/resolve/main/onnx/model_fp16.onnx",
    label: "ViTPose Base FP16",
    sizeMb: 172.1,
    epPrefer: "webgpu",
  },
};

const INPUT_SIZE = 640;
const VIT_W = 192;
const VIT_H = 256;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

// Tiny 12-byte WASM module validating v128 SIMD support
const WASM_SIMD_PROBE = new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,10,1,8,0,65,0,253,15,253,98,11]);

let ortPromise = null;
let capsPromise = null;
const sessionCache = {};

export function isIosWebKit() {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  return /iPad|iPhone|iPod/.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
}

export function isMobileDevice() {
  if (typeof navigator === "undefined") return false;
  return /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent || "");
}

export async function detectDeviceCapabilities() {
  if (!capsPromise) {
    capsPromise = (async () => {
      const ios = isIosWebKit();
      const mobile = isMobileDevice();
      const cores = typeof navigator !== "undefined" ? (navigator.hardwareConcurrency || 2) : 2;
      const isolated = Boolean(typeof globalThis !== "undefined" && globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined");
      let wasmSimd = false;
      try {
        wasmSimd = typeof WebAssembly !== "undefined" && WebAssembly.validate(WASM_SIMD_PROBE);
      } catch {
        wasmSimd = false;
      }

      let webgpu = false;
      let webgpuFp16 = false;
      try {
        if (typeof navigator !== "undefined" && navigator.gpu) {
          const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
          if (adapter) {
            webgpu = true;
            webgpuFp16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
          }
        }
      } catch {
        webgpu = false;
      }

      // En arquitecturas big.LITTLE (móviles de 8 núcleos), limitar a 4 hilos evita contención en los núcleos lentos.
      // En iOS/Safari se fija 1 hilo para evitar bloqueos conocidos de Emscripten pthread en ORT.
      const recommendedThreads = (!isolated || ios) ? 1 : Math.max(1, Math.min(4, Math.floor(cores)));
      const webnn = Boolean(typeof navigator !== "undefined" && navigator.ml);

      let summary = "";
      if (webgpu) {
        summary = `WebGPU${webgpuFp16 ? " · FP16" : ""}${mobile ? " · Móvil" : ""}`;
      } else if (recommendedThreads > 1) {
        summary = `WASM · ${recommendedThreads} hilos${wasmSimd ? " · SIMD" : ""}`;
      } else {
        summary = `WASM · 1 hilo${wasmSimd ? " · SIMD" : ""}${ios ? " (iOS)" : ""}`;
      }

      return {
        ios,
        mobile,
        cores,
        isolated,
        wasmSimd,
        webgpu,
        webgpuFp16,
        webnn,
        recommendedThreads,
        summary,
      };
    })();
  }
  return capsPromise;
}

async function getOrt() {
  if (!ortPromise) {
    ortPromise = (async () => {
      const caps = await detectDeviceCapabilities();
      const mod = await import(ORT_CDN);
      const ort = mod.default || mod;
      ort.env.wasm.wasmPaths = ORT_WASM_PATHS;
      ort.env.wasm.simd = caps.wasmSimd;
      ort.env.wasm.numThreads = caps.recommendedThreads;
      ort.env.wasm.proxy = false;
      return ort;
    })();
  }
  return ortPromise;
}

export async function hasWebGPU() {
  const caps = await detectDeviceCapabilities();
  return caps.webgpu;
}

async function fetchModelBytes(url, onProgress) {
  // 1. Intentar leer desde Cache API del navegador (instantáneo tras la primera descarga)
  let cache = null;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        if (onProgress) onProgress("Cargando modelo desde caché local...");
        return new Uint8Array(await hit.arrayBuffer());
      }
    }
  } catch {
    cache = null;
  }

  // 2. Descargar con progreso visible
  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) throw new Error(`No se pudo descargar el modelo (${resp.status}).`);

  const total = Number(resp.headers.get("content-length") || 0);
  let bytes;
  if (resp.body && total > 0 && onProgress) {
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      const mb = (received / 1e6).toFixed(1);
      const totMb = (total / 1e6).toFixed(1);
      onProgress(`Descargando modelo (${mb} / ${totMb} MB)... Solo la primera vez.`);
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.length;
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
  }

  // 3. Guardar en caché para futuras sesiones
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch {}
  }
  return bytes;
}

export async function getYoloPoseDetector(requestedKey = "yolo_auto", onProgress = null) {
  const caps = await detectDeviceCapabilities();
  const gpuOk = caps.webgpu;
  let modelKey = requestedKey;
  if (requestedKey === "yolo_auto") {
    // WebGPU -> YOLO26m; CPU WASM -> YOLO26n (con 4 hilos baja de 318 a ~101 ms/f)
    modelKey = gpuOk ? "yolo26m" : "yolo26n";
  }
  if (!YOLO_MODEL_URLS[modelKey]) modelKey = "yolo26s";

  const cacheKey = `${modelKey}:${gpuOk ? "webgpu" : `wasm-${caps.recommendedThreads}`}`;
  if (sessionCache[cacheKey]) return sessionCache[cacheKey];

  const ort = await getOrt();
  const url = YOLO_MODEL_URLS[modelKey];
  const bytes = await fetchModelBytes(url, onProgress);

  const providers = gpuOk ? ["webgpu", "wasm"] : ["wasm"];
  let session = null;
  let usedEp = "wasm";
  let lastErr = null;
  for (const ep of providers) {
    try {
      if (onProgress) onProgress(`Inicializando ${modelKey.toUpperCase()} (${ep.toUpperCase()}${ep === "wasm" ? ` ${caps.recommendedThreads}H` : ""})...`);
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
        enableCpuMemArena: true,
        enableMemPattern: true,
      });
      usedEp = ep;
      break;
    } catch (err) {
      console.warn(`ONNX ${ep} falló para ${modelKey}:`, err);
      lastErr = err;
    }
  }
  if (!session) throw lastErr || new Error("No se pudo iniciar el motor ONNX.");

  // Canvas y buffer reutilizables para evitar asignaciones por fotograma
  const prepCanvas = document.createElement("canvas");
  prepCanvas.width = INPUT_SIZE;
  prepCanvas.height = INPUT_SIZE;
  const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });
  const inputBuf = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const inName = session.inputNames[0];
  const outName = session.outputNames[0];
  const epLabel = usedEp === "webgpu"
    ? "WEBGPU"
    : `WASM ${caps.recommendedThreads}H${caps.wasmSimd ? " · SIMD" : ""}`;

  const detector = {
    modelKey,
    delegate: epLabel,
    isGpu: usedEp === "webgpu",
    threads: usedEp === "webgpu" ? 1 : caps.recommendedThreads,
    async detect(sourceCanvas, confThresh = 0.22) {
      const sw = sourceCanvas.width || INPUT_SIZE;
      const sh = sourceCanvas.height || INPUT_SIZE;
      const aspect = sw / Math.max(sh, 1);

      // Letterbox 640x640 preservando relación de aspecto (color estándar YOLO 114)
      prepCtx.fillStyle = "rgb(114,114,114)";
      prepCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
      const r = Math.min(INPUT_SIZE / sw, INPUT_SIZE / sh);
      const nw = Math.max(1, Math.round(sw * r));
      const nh = Math.max(1, Math.round(sh * r));
      const padX = Math.floor((INPUT_SIZE - nw) / 2);
      const padY = Math.floor((INPUT_SIZE - nh) / 2);
      prepCtx.drawImage(sourceCanvas, 0, 0, sw, sh, padX, padY, nw, nh);

      const rgba = prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
      const hw = INPUT_SIZE * INPUT_SIZE;
      const inv255 = 1 / 255;
      for (let i = 0; i < hw; i++) {
        const o = i << 2;
        inputBuf[i] = rgba[o] * inv255;
        inputBuf[hw + i] = rgba[o + 1] * inv255;
        inputBuf[2 * hw + i] = rgba[o + 2] * inv255;
      }

      const tensor = new ort.Tensor("float32", inputBuf, [1, 3, INPUT_SIZE, INPUT_SIZE]);
      const outputs = await session.run({ [inName]: tensor });
      const out = outputs[outName];
      const rawPeople = parseYolo26Pose(out, padX, padY, nw, nh, confThresh);

      // Convertir cada persona COCO-17 -> topología MediaPipe-33 compatible con engine.js
      return rawPeople.map((person) => coco17ToMediaPipe33(person.kpts, aspect));
    },
    async detectRaw(sourceCanvas, confThresh = 0.22) {
      const sw = sourceCanvas.width || INPUT_SIZE;
      const sh = sourceCanvas.height || INPUT_SIZE;
      const aspect = sw / Math.max(sh, 1);

      prepCtx.fillStyle = "rgb(114,114,114)";
      prepCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
      const r = Math.min(INPUT_SIZE / sw, INPUT_SIZE / sh);
      const nw = Math.max(1, Math.round(sw * r));
      const nh = Math.max(1, Math.round(sh * r));
      const padX = Math.floor((INPUT_SIZE - nw) / 2);
      const padY = Math.floor((INPUT_SIZE - nh) / 2);
      prepCtx.drawImage(sourceCanvas, 0, 0, sw, sh, padX, padY, nw, nh);

      const rgba = prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
      const hw = INPUT_SIZE * INPUT_SIZE;
      const inv255 = 1 / 255;
      for (let i = 0; i < hw; i++) {
        const o = i << 2;
        inputBuf[i] = rgba[o] * inv255;
        inputBuf[hw + i] = rgba[o + 1] * inv255;
        inputBuf[2 * hw + i] = rgba[o + 2] * inv255;
      }

      const tensor = new ort.Tensor("float32", inputBuf, [1, 3, INPUT_SIZE, INPUT_SIZE]);
      const outputs = await session.run({ [inName]: tensor });
      const out = outputs[outName];
      const rawPeople = parseYolo26Pose(out, padX, padY, nw, nh, confThresh);
      return rawPeople.map((person) => ({
        score: person.score,
        bbox: person.bbox,
        pose: coco17ToMediaPipe33(person.kpts, aspect),
      }));
    },
  };

  sessionCache[cacheKey] = detector;
  return detector;
}

export async function getTopDownVitPoseDetector(requestedKey = "vitpose_auto", onProgress = null) {
  const caps = await detectDeviceCapabilities();
  const gpuOk = caps.webgpu;

  let vitKey = requestedKey;
  if (requestedKey === "vitpose_auto") {
    if (gpuOk && caps.webgpuFp16) {
      // Móvil con WebGPU -> Q4F16 (23.4 MB, 35 ms/f, ~1.8° error cadera); Escritorio -> FP16 (66.6 MB, 95.2% PCK)
      vitKey = caps.mobile ? "vitpose_s_q4f16" : "vitpose_s";
    } else if (caps.recommendedThreads >= 2) {
      // Sin WebGPU pero con WASM multi-hilo (Android Chrome/Edge/Firefox): Q4 (31.4 MB, ~296 ms/f, ~1.7° error cadera!)
      vitKey = "vitpose_s_q4";
    } else {
      // Mono-hilo (p.ej. iOS sin WebGPU): YOLO26n directo para no bloquear el teléfono
      return getYoloPoseDetector("yolo26n", onProgress);
    }
  }
  if (!VITPOSE_MODEL_URLS[vitKey]) vitKey = "vitpose_s";
  const spec = VITPOSE_MODEL_URLS[vitKey];
  const useGpuForVit = gpuOk && spec.epPrefer === "webgpu";

  const cacheKey = `topdown:${vitKey}:${useGpuForVit ? "webgpu" : `wasm-${caps.recommendedThreads}`}`;
  if (sessionCache[cacheKey]) return sessionCache[cacheKey];

  // Etapa 1: detector rápido de cajas de persona (YOLO26n, 12.1 MB)
  const boxDetector = await getYoloPoseDetector("yolo26n", (msg) => {
    if (onProgress) onProgress(`[1/2 Detector] ${msg}`);
  });

  // Etapa 2: refinador de articulaciones de alta precisión (ViTPose)
  const ort = await getOrt();
  const bytes = await fetchModelBytes(spec.url, (msg) => {
    if (onProgress) onProgress(`[2/2 ${spec.label}] ${msg}`);
  });

  const providers = useGpuForVit ? ["webgpu", "wasm"] : ["wasm"];
  let session = null;
  let usedEp = "wasm";
  let lastErr = null;
  for (const ep of providers) {
    try {
      if (onProgress) onProgress(`Inicializando ${spec.label} (${ep.toUpperCase()}${ep === "wasm" ? ` ${caps.recommendedThreads}H` : ""})...`);
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
        enableCpuMemArena: true,
        enableMemPattern: true,
      });
      usedEp = ep;
      break;
    } catch (err) {
      console.warn(`ONNX ${ep} falló para ${vitKey}:`, err);
      lastErr = err;
    }
  }
  if (!session) throw lastErr || new Error(`No se pudo iniciar ${spec.label}.`);

  const cropCanvas = document.createElement("canvas");
  cropCanvas.width = VIT_W;
  cropCanvas.height = VIT_H;
  const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });
  const vitBuf = new Float32Array(3 * VIT_H * VIT_W);
  const inNames = session.inputNames;
  const outName = session.outputNames[0];
  const needsDatasetIdx = inNames.includes("dataset_index");

  let prevBox = null;
  const iou = (a, b) => {
    const ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
    const ix2 = Math.min(a[2], b[2]), iy2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    const aa = Math.max(1e-6, (a[2] - a[0]) * (a[3] - a[1]));
    const ab = Math.max(1e-6, (b[2] - b[0]) * (b[3] - b[1]));
    return inter / Math.max(1e-6, aa + ab - inter);
  };

  async function runVitPoseOnBox(sourceCanvas, bboxNorm) {
    const sw = sourceCanvas.width || 1;
    const sh = sourceCanvas.height || 1;
    const aspect = sw / Math.max(sh, 1);

    const x1 = Math.max(0, bboxNorm[0]) * sw;
    const y1 = Math.max(0, bboxNorm[1]) * sh;
    const x2 = Math.min(1, bboxNorm[2]) * sw;
    const y2 = Math.min(1, bboxNorm[3]) * sh;
    const cx = 0.5 * (x1 + x2);
    const cy = 0.5 * (y1 + y2);
    let bw = Math.max(16, (x2 - x1) * 1.25);
    let bh = Math.max(16, (y2 - y1) * 1.25);
    const ar = VIT_W / VIT_H;
    if (bw > bh * ar) bh = bw / ar;
    else bw = bh * ar;
    const rx1 = cx - bw / 2;
    const ry1 = cy - bh / 2;

    cropCtx.fillStyle = "rgb(123,116,103)";
    cropCtx.fillRect(0, 0, VIT_W, VIT_H);
    const sx = VIT_W / bw;
    const sy = VIT_H / bh;
    cropCtx.drawImage(sourceCanvas, -rx1 * sx, -ry1 * sy, sw * sx, sh * sy);

    const rgba = cropCtx.getImageData(0, 0, VIT_W, VIT_H).data;
    const hw = VIT_W * VIT_H;
    const inv255 = 1 / 255;
    for (let i = 0; i < hw; i++) {
      const o = i << 2;
      vitBuf[i] = (rgba[o] * inv255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      vitBuf[hw + i] = (rgba[o + 1] * inv255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      vitBuf[2 * hw + i] = (rgba[o + 2] * inv255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }

    const feeds = { [inNames[0]]: new ort.Tensor("float32", vitBuf, [1, 3, VIT_H, VIT_W]) };
    if (needsDatasetIdx) {
      feeds["dataset_index"] = new ort.Tensor("int64", BigInt64Array.from([0n]), [1]);
    }
    const res = await session.run(feeds);
    const hm = res[outName];
    const [, K, H, W] = hm.dims;
    const data = hm.data;
    const kpts = new Array(K);
    let confSum = 0;
    for (let k = 0; k < K; k++) {
      const base = k * H * W;
      let maxV = -1e9, maxIdx = 0;
      for (let i = 0; i < H * W; i++) {
        const val = data[base + i];
        if (val > maxV) {
          maxV = val;
          maxIdx = i;
        }
      }
      const iy = Math.floor(maxIdx / W);
      const ix = maxIdx % W;
      let fx = ix, fy = iy;
      if (ix > 0 && ix < W - 1) {
        fx += Math.sign(data[base + iy * W + ix + 1] - data[base + iy * W + ix - 1]) * 0.25;
      }
      if (iy > 0 && iy < H - 1) {
        fy += Math.sign(data[base + (iy + 1) * W + ix] - data[base + (iy - 1) * W + ix]) * 0.25;
      }
      const ox = (rx1 + ((fx + 0.5) / W) * bw) / sw;
      const oy = (ry1 + ((fy + 0.5) / H) * bh) / sh;
      const rawC = Math.max(0, Math.min(1, maxV));
      confSum += rawC;
      // En heatmaps gaussianos de ViTPose un pico de 0.55–0.70 (típico bajo colchoneta/máquina)
      // indica localización fiable; re-escalamos suavemente para evitar que el clamp óseo lo deforme.
      const vis = rawC >= 0.28 ? Math.min(0.99, rawC * 1.32) : rawC;
      kpts[k] = [ox, oy, vis];
    }
    return {
      pose: coco17ToMediaPipe33(kpts, aspect),
      meanConf: confSum / Math.max(K, 1),
    };
  }

  const vitEpLabel = usedEp === "webgpu"
    ? `WEBGPU${caps.webgpuFp16 ? " FP16" : ""}`
    : `WASM ${caps.recommendedThreads}H${caps.wasmSimd ? " · SIMD" : ""}`;

  const detector = {
    modelKey: vitKey,
    delegate: vitEpLabel,
    label: `YOLO26N + ${spec.label.toUpperCase()}`,
    isGpu: usedEp === "webgpu",
    threads: usedEp === "webgpu" ? 1 : caps.recommendedThreads,
    isTopDown: true,
    resetTracking() {
      prevBox = null;
    },
    async detect(sourceCanvas, confThresh = 0.22) {
      const dets = await boxDetector.detectRaw(sourceCanvas, confThresh);
      if (!dets.length) return [];

      // Elegir la persona principal (tamaño, centralidad y continuidad con el frame anterior)
      let bestIdx = 0;
      let bestScore = -1;
      let maxArea = 1e-4;
      const areas = dets.map((d) => Math.max(0, d.bbox[2] - d.bbox[0]) * Math.max(0, d.bbox[3] - d.bbox[1]));
      for (const a of areas) if (a > maxArea) maxArea = a;

      for (let i = 0; i < dets.length; i++) {
        const b = dets[i].bbox;
        const areaNorm = areas[i] / maxArea;
        const cx = 0.5 * (b[0] + b[2]), cy = 0.5 * (b[1] + b[3]);
        const cent = Math.max(0, 1 - Math.hypot(cx - 0.5, cy - 0.5) / 0.72);
        const cont = prevBox ? iou(b, prevBox) : 0.5;
        const sc = areaNorm * 0.48 + cent * 0.22 + cont * 0.30;
        if (sc > bestScore) {
          bestScore = sc;
          bestIdx = i;
        }
      }

      const target = dets[bestIdx];
      // Suavizado ligero EMA del recorte para estabilizar los heatmaps de ViTPose sin retardo
      let box = target.bbox;
      if (prevBox && iou(box, prevBox) > 0.35) {
        const a = 0.65;
        box = [
          prevBox[0] * (1 - a) + box[0] * a,
          prevBox[1] * (1 - a) + box[1] * a,
          prevBox[2] * (1 - a) + box[2] * a,
          prevBox[3] * (1 - a) + box[3] * a,
        ];
      }
      prevBox = box;

      const refined = await runVitPoseOnBox(sourceCanvas, box);
      const outPoses = [];
      for (let i = 0; i < dets.length; i++) {
        if (i === bestIdx && refined.meanConf >= 0.25) {
          outPoses.push(refined.pose);
        } else {
          outPoses.push(dets[i].pose);
        }
      }
      return outPoses;
    },
  };

  sessionCache[cacheKey] = detector;
  return detector;
}

function parseYolo26Pose(outTensor, padX, padY, nw, nh, confThresh = 0.22) {
  const dims = outTensor.dims;
  const data = outTensor.data;
  if (!dims || dims.length !== 3) return [];

  const people = [];
  if (dims[2] === 57) {
    // YOLO26 end-to-end NMS-free: [1, N, 57] -> [x1, y1, x2, y2, score, cls, 17*(x, y, conf)]
    const N = dims[1];
    let maxCoord = 0;
    let maxKptConf = 0;
    for (let i = 0; i < Math.min(N, 25); i++) {
      const o = i * 57;
      if (data[o + 4] > 0.1) {
        maxCoord = Math.max(maxCoord, data[o + 2], data[o + 3]);
        for (let k = 0; k < 17; k++) {
          maxKptConf = Math.max(maxKptConf, data[o + 6 + k * 3 + 2]);
        }
      }
    }
    const scaleCoord = maxCoord <= 2.0 ? INPUT_SIZE : 1.0;
    // onnx-community/yolo26*-pose-ONNX normaliza (x, y, conf) dividiendo por 640 -> re-escalar conf a [0..1]
    const scaleConf = maxKptConf > 0 && maxKptConf <= 0.01 ? INPUT_SIZE : 1.0;

    for (let i = 0; i < N; i++) {
      const o = i * 57;
      const score = data[o + 4];
      if (score < confThresh) continue;
      const bx1 = (data[o] * scaleCoord - padX) / nw;
      const by1 = (data[o + 1] * scaleCoord - padY) / nh;
      const bx2 = (data[o + 2] * scaleCoord - padX) / nw;
      const by2 = (data[o + 3] * scaleCoord - padY) / nh;
      if (bx2 - bx1 < 0.02 || by2 - by1 < 0.02) continue;

      const kpts = new Array(17);
      for (let k = 0; k < 17; k++) {
        const ko = o + 6 + k * 3;
        const kx = (data[ko] * scaleCoord - padX) / nw;
        const ky = (data[ko + 1] * scaleCoord - padY) / nh;
        const kc = Math.max(0, Math.min(1, data[ko + 2] * scaleConf));
        kpts[k] = [kx, ky, kc];
      }
      people.push({ score, bbox: [bx1, by1, bx2, by2], kpts });
    }
  }

  // NMS ligero para eliminar cajas duplicadas de queries secundarias sobre la misma persona
  people.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const cand of people) {
    let dup = false;
    for (const prev of kept) {
      const ix1 = Math.max(cand.bbox[0], prev.bbox[0]);
      const iy1 = Math.max(cand.bbox[1], prev.bbox[1]);
      const ix2 = Math.min(cand.bbox[2], prev.bbox[2]);
      const iy2 = Math.min(cand.bbox[3], prev.bbox[3]);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      const a1 = Math.max(1e-6, (cand.bbox[2] - cand.bbox[0]) * (cand.bbox[3] - cand.bbox[1]));
      const a2 = Math.max(1e-6, (prev.bbox[2] - prev.bbox[0]) * (prev.bbox[3] - prev.bbox[1]));
      const iou = inter / Math.max(1e-6, a1 + a2 - inter);
      const minOverlap = inter / Math.min(a1, a2);
      if (iou > 0.48 || minOverlap > 0.78) {
        dup = true;
        break;
      }
    }
    if (!dup) kept.push(cand);
  }
  return kept;
}

// Mapeo COCO-17 -> MediaPipe-33 preservando coordenadas reales y sintetizando
// extremos distales (manos y pies) con visibilidad < 0.50 para no distorsionar calibración de suelo.
export function coco17ToMediaPipe33(kpts, aspect = 1.0) {
  const pose = Array.from({ length: 33 }, () => [0, 0, 0, 0]);
  const set = (mpIdx, cocoIdx) => {
    const p = kpts[cocoIdx];
    pose[mpIdx] = [p[0], p[1], 0, p[2]];
  };

  set(LM.NOSE, 0);
  set(LM.LEFT_EYE, 1);
  set(LM.RIGHT_EYE, 2);
  set(LM.LEFT_EAR, 3);
  set(LM.RIGHT_EAR, 4);
  set(LM.LEFT_SHOULDER, 5);
  set(LM.RIGHT_SHOULDER, 6);
  set(LM.LEFT_ELBOW, 7);
  set(LM.RIGHT_ELBOW, 8);
  set(LM.LEFT_WRIST, 9);
  set(LM.RIGHT_WRIST, 10);
  set(LM.LEFT_HIP, 11);
  set(LM.RIGHT_HIP, 12);
  set(LM.LEFT_KNEE, 13);
  set(LM.RIGHT_KNEE, 14);
  set(LM.LEFT_ANKLE, 15);
  set(LM.RIGHT_ANKLE, 16);

  // Ojos internos/externos auxiliares
  pose[LM.LEFT_EYE_INNER] = [...pose[LM.LEFT_EYE]];
  pose[LM.LEFT_EYE_OUTER] = [...pose[LM.LEFT_EYE]];
  pose[LM.RIGHT_EYE_INNER] = [...pose[LM.RIGHT_EYE]];
  pose[LM.RIGHT_EYE_OUTER] = [...pose[LM.RIGHT_EYE]];

  // Extremos de manos (índice) proyectados 20% a lo largo del antebrazo
  for (const [elI, wrI, idxI] of [
    [LM.LEFT_ELBOW, LM.LEFT_WRIST, LM.LEFT_INDEX],
    [LM.RIGHT_ELBOW, LM.RIGHT_WRIST, LM.RIGHT_INDEX],
  ]) {
    const el = pose[elI], wr = pose[wrI];
    const vis = Math.min(el[3], wr[3], 0.45);
    pose[idxI] = [wr[0] + (wr[0] - el[0]) * 0.20, wr[1] + (wr[1] - el[1]) * 0.20, 0, vis];
  }

  // Dirección frontal de cabeza (respaldo para orientar pies cuando las piernas están rectas)
  const nose = pose[LM.NOSE];
  const midShX = 0.5 * (pose[LM.LEFT_SHOULDER][0] + pose[LM.RIGHT_SHOULDER][0]);
  const midShY = 0.5 * (pose[LM.LEFT_SHOULDER][1] + pose[LM.RIGHT_SHOULDER][1]);
  const headFwdU = (nose[0] - midShX) * aspect;
  const headFwdV = nose[1] - midShY;

  // Pies anatómicos (talón y punta) en espacio isotrópico; vis <= 0.42 (< 0.55 de estimateRollFromFeet)
  const asp = Math.max(aspect, 1e-4);
  for (const [hipI, kneeI, ankI, heelI, toeI] of [
    [LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.LEFT_HEEL, LM.LEFT_FOOT_INDEX],
    [LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE, LM.RIGHT_HEEL, LM.RIGHT_FOOT_INDEX],
  ]) {
    const hip = pose[hipI], knee = pose[kneeI], ank = pose[ankI];
    const su = (ank[0] - knee[0]) * asp;
    const sv = ank[1] - knee[1];
    const sLen = Math.hypot(su, sv);
    if (sLen < 1e-4) continue;
    const du = su / sLen, dv = sv / sLen;

    // Proyectar dirección muslo (cadera -> rodilla) perpendicular a la tibia para conocer hacia dónde apuntan los dedos
    const tu = (knee[0] - hip[0]) * asp;
    const tv = knee[1] - hip[1];
    const dotT = tu * du + tv * dv;
    let fu = tu - dotT * du;
    let fv = tv - dotT * dv;
    let fNorm = Math.hypot(fu, fv);
    if (fNorm < sLen * 0.18) {
      // Pierna casi recta: usar dirección de cabeza perpendicular a la tibia
      const dotH = headFwdU * du + headFwdV * dv;
      fu = headFwdU - dotH * du;
      fv = headFwdV - dotH * dv;
      fNorm = Math.hypot(fu, fv);
    }
    if (fNorm > 1e-5) {
      fu /= fNorm;
      fv /= fNorm;
    } else {
      fu = 1;
      fv = 0;
    }

    const vis = Math.min(ank[3] * 0.85, 0.42);
    const heelU = du * (sLen * 0.11) - fu * (sLen * 0.08);
    const heelV = dv * (sLen * 0.11) - fv * (sLen * 0.08);
    const toeU = du * (sLen * 0.14) + fu * (sLen * 0.34);
    const toeV = dv * (sLen * 0.14) + fv * (sLen * 0.34);

    pose[heelI] = [ank[0] + heelU / asp, ank[1] + heelV, 0, vis];
    pose[toeI] = [ank[0] + toeU / asp, ank[1] + toeV, 0, vis];
  }

  return pose;
}
