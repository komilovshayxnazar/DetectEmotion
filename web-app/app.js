// Detect Emotion — inference that runs in the browser.
// Two models; the labels.json in each model's folder sets its preprocessing:
//  - models/ (default, "v6"): the ConvNeXt ensemble trained in the notebook; grayscale, shrunk to 48 px, 112x112.
//  - models/emotiefflib/: EmotiEffLib enet_b2_7, trained on AffectNet; color, 260x260, ImageNet normalization.
// Face detection: YuNet (OpenCV's small face detector). If YuNet fails to load, the browser's FaceDetector API
// is used (if available); otherwise the whole image is analyzed.
// With the camera on, live mode runs: the face is found in every frame, the box and the probabilities are
// smoothed over time, and the shown class changes only on a clear lead, so the result does not flicker.

const MODELS = {
  v6: { onnx: "models/emotion_model.onnx", labels: "models/labels.json", title: "DetectEmotion V6 (ConvNeXt ensemble)" },
  emotiefflib: { onnx: "models/emotiefflib/enet_b2_7.onnx", labels: "models/emotiefflib/labels.json", title: "EmotiEffLib" },
};
const MODEL_KEY = new URLSearchParams(location.search).get("model") === "emotiefflib" ? "emotiefflib" : "v6";
const MODEL_URL = MODELS[MODEL_KEY].onnx;
const LABELS_URL = MODELS[MODEL_KEY].labels;
const YUNET_URL = "models/face_detection_yunet_2023mar.onnx";
const YUNET_SIZE = 640;       // model input is 640x640 (BGR, 0-255)
const YUNET_SCORE = 0.7;      // confidence threshold, as in the notebook
const YUNET_NMS = 0.3;
const MIN_FACE_PX = 24;       // smaller "faces" are skipped: too little detail for the model, and often false detections

// Live mode settings
const LIVE_MAX_SIDE = 960;    // frames are scaled down to this size (enough for the face crop, faster)
const PROB_TAU_MS = 500;      // time constant of probability smoothing: larger = steadier but slower to react
const BOX_KEEP = 0.6;         // face box smoothing: the new box gets weight 1 - BOX_KEEP
const SWITCH_MARGIN = 0.08;   // the shown class changes only when the new class leads by this much
const FACE_LOST_MS = 500;     // the result is cleared when no face is seen for this long (short gaps are detector misses)

const $ = (id) => document.getElementById(id);
const statusEl = $("status");
const previewEl = $("preview");
const videoEl = $("video");
let overlayEl = $("overlay");   // the YouTube mode draws on #ytOverlay instead
const liveWrap = $("liveWrap");
const pctx = previewEl.getContext("2d");
let octx = overlayEl.getContext("2d");

let session = null;
let yunet = null;       // face detector session (null if it failed to load)
let classes = [];
let stream = null;
let lowres = 48;       // the face is shrunk to this size ("lowres" in labels.json; 0 = no shrinking)
let faceScale = 0.9;   // side of the square crop = longer side of the face box x faceScale
let imgSize = 112;     // model input size ("img_size" in labels.json)
let grayscale = true;  // grayscale (V6) or color (EmotiEffLib)
let mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5];
let outputIsLogProb = false;  // V6 returns log-probabilities, EmotiEffLib logits; both go through softmax

// onnxruntime-web does not allow two runs of one session at the same time (e.g. a live frame still running
// when "Analyze this frame" is pressed), so all model runs go through one queue.
let runQueue = Promise.resolve();
function runExclusive(sess, feeds) {
  const job = runQueue.then(() => sess.run(feeds));
  runQueue = job.catch(() => {});
  return job;
}

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle("error", isError);
}

// With WebGPU the model runs on the graphics card (much faster), otherwise in WebAssembly.
// Multi-threaded WebAssembly needs a cross-origin isolated page (serve.py provides that).
function providers() {
  if (window.crossOriginIsolated) ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
  return "gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"];
}

async function loadModel() {
  $("modelSel").value = MODEL_KEY;
  try {
    const eps = providers();
    const [labels, sess] = await Promise.all([
      fetch(LABELS_URL).then((r) => {
        if (!r.ok) throw new Error(`labels.json not found (${r.status})`);
        return r.json();
      }),
      ort.InferenceSession.create(MODEL_URL, { executionProviders: eps }).catch(() =>
        ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] })),
    ]);
    classes = labels.classes;
    Creative.setClasses(classes);
    lowres = labels.lowres ?? 48;
    faceScale = labels.face_scale ?? 0.9;
    imgSize = labels.img_size ?? 112;
    grayscale = labels.grayscale ?? true;
    mean = labels.mean ?? mean;
    std = labels.std ?? std;
    outputIsLogProb = /log/i.test(labels.output ?? "");
    session = sess;
    try {
      yunet = await ort.InferenceSession.create(YUNET_URL, { executionProviders: eps }).catch(() =>
        ort.InferenceSession.create(YUNET_URL, { executionProviders: ["wasm"] }));
    } catch (e) {
      console.warn("YuNet failed to load, using the FaceDetector API:", e);
    }
    // The first run (especially on WebGPU) takes a few seconds: do it before the user turns on the camera,
    // so live mode is fast from the first frame.
    setStatus("Preparing the model...");
    const warm = makeCanvas(320, 240);
    for (let k = 0; k < 2; k++) {
      await classify(warm, null);
      if (yunet) await yunetFaces(warm);
    }
    setStatus(`Ready (${MODELS[MODEL_KEY].title}). Upload a photo or turn on the camera.`);
  } catch (e) {
    console.error(e);
    setStatus(
      `The model did not load: put ${MODEL_URL} and ${LABELS_URL} in place (see README.md).`,
      true
    );
  }
}

// Overlap of two boxes (IoU), for NMS and tracking.
function iou(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width), y2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.width * a.height + b.width * b.height - inter);
}

// Sanity check of the 5 YuNet landmarks: eyes above the nose, nose above the mouth, the eyes apart,
// and all points inside the box. Real faces in wild_test/ all pass; it removes detections that only
// look face-like (patterns, cartoon blobs) and would otherwise be classified.
function plausibleFace(b) {
  const [le, re, nose, ml, mr] = b.kps;
  const eyeY = (le[1] + re[1]) / 2, mouthY = (ml[1] + mr[1]) / 2;
  if (!(eyeY < nose[1] && nose[1] < mouthY)) return false;
  if (Math.abs(re[0] - le[0]) < 0.1 * b.width) return false;
  const mx = 0.1 * b.width, my = 0.1 * b.height;
  return b.kps.every(([x, y]) => x >= b.x - mx && x <= b.x + b.width + mx && y >= b.y - my && y <= b.y + b.height + my);
}

// YuNet: the image is fitted into 640x640 (top-left corner, the rest black) and the outputs are decoded
// like OpenCV's FaceDetectorYN. Returns the faces that pass the checks, in image coordinates.
async function yunetFaces(source) {
  const N = YUNET_SIZE;
  const sc = N / Math.max(source.width, source.height);
  const c = makeCanvas(N, N);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, N, N);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, Math.round(source.width * sc), Math.round(source.height * sc));
  const { data } = ctx.getImageData(0, 0, N, N);
  const plane = N * N;
  const input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {           // RGBA -> BGR, 0..255, channel-first (CHW)
    input[i] = data[i * 4 + 2];
    input[plane + i] = data[i * 4 + 1];
    input[2 * plane + i] = data[i * 4];
  }
  const out = await runExclusive(yunet, { [yunet.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, N, N]) });

  const cands = [];
  for (const s of [8, 16, 32]) {
    const cols = N / s;
    const cls = out[`cls_${s}`].data, obj = out[`obj_${s}`].data, bb = out[`bbox_${s}`].data, kp = out[`kps_${s}`].data;
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
      if (score < YUNET_SCORE) continue;
      const r = Math.floor(i / cols), col = i % cols;
      const cx = (col + bb[i * 4]) * s, cy = (r + bb[i * 4 + 1]) * s;
      const w = Math.exp(bb[i * 4 + 2]) * s, h = Math.exp(bb[i * 4 + 3]) * s;
      const kps = [0, 1, 2, 3, 4].map((j) => [(col + kp[i * 10 + 2 * j]) * s / sc, (r + kp[i * 10 + 2 * j + 1]) * s / sc]);
      const face = { x: (cx - w / 2) / sc, y: (cy - h / 2) / sc, width: w / sc, height: h / sc, score, kps };
      if (Math.min(face.width, face.height) >= MIN_FACE_PX && plausibleFace(face)) cands.push(face);
    }
  }
  cands.sort((a, b) => b.score - a.score);    // NMS: start from the most confident box, drop the ones overlapping it
  const keep = [];
  for (const b of cands) if (keep.every((k) => iou(k, b) <= YUNET_NMS)) keep.push(b);
  return keep;
}

// All faces (in image coordinates), or an empty list.
async function detectFaces(source) {
  if (yunet) {
    try {
      return await yunetFaces(source);
    } catch (e) {
      console.warn("YuNet error:", e);
    }
  }
  if (!("FaceDetector" in window)) return [];
  try {
    const detector = new FaceDetector({ fastMode: true, maxDetectedFaces: 5 });
    return (await detector.detect(source)).map((f) => {
      const b = f.boundingBox;
      return { x: b.x, y: b.y, width: b.width, height: b.height };
    });
  } catch {
    return [];
  }
}

const biggest = (faces) => faces.reduce((a, b) => (b.width * b.height > a.width * a.height ? b : a));

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

// Square crop around the face. Parts outside the image are black.
// faceScale matches the training framing: FER2013 faces are cropped tightly (~0.8-0.9 x the YuNet box);
// with a wider crop the model sees the face smaller than in training and makes many more mistakes.
function cropSquare(source, box) {
  const side = Math.max(1, Math.round(Math.max(box.width, box.height) * faceScale));
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  const c = makeCanvas(side, side);
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, side, side);
  ctx.drawImage(source, Math.round(side / 2 - cx), Math.round(side / 2 - cy));
  return c;
}

// LowRes from the notebook: shrink until the shorter side is `size` px (aspect ratio kept).
// The model was trained mostly on 48x48 images, so camera images are brought to the same level of detail.
function shrink(source, size) {
  const w = source.width, h = source.height, m = Math.min(w, h);
  if (!size || m <= size) return source;
  const r = size / m;
  const c = makeCanvas(Math.max(1, Math.round(w * r)), Math.max(1, Math.round(h * r)));
  const ctx = c.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, c.width, c.height);
  return c;
}

// ---- Grayscale models (V6): the same pixel operations as the Python/OpenCV pipeline ----
// Canvas resizing ("high" smoothing) is not the same filter as OpenCV, and the 48 px step makes the model
// sensitive to it (22/36 vs 25/36 on wild_test). So for grayscale models the crop is computed by hand:
// cvtColor(BGR2GRAY) -> warpAffine (bilinear, black border) -> resize INTER_AREA to `lowres` -> INTER_LINEAR to imgSize,
// rounding to 0..255 after each step like OpenCV's uint8 images.

const grayCanvas = makeCanvas(1, 1);
const grayCtx = grayCanvas.getContext("2d", { willReadFrequently: true });

// Grayscale pixels of a rectangle of the source at its native resolution (outside the image = 0).
function readGray(source, x0, y0, w, h) {
  const sw = source.videoWidth || source.naturalWidth || source.width;
  const sh = source.videoHeight || source.naturalHeight || source.height;
  const ix0 = Math.max(0, x0), iy0 = Math.max(0, y0);
  const ix1 = Math.min(sw, x0 + w), iy1 = Math.min(sh, y0 + h);
  const g = new Float32Array(w * h);
  if (ix1 <= ix0 || iy1 <= iy0) return g;
  const rw = ix1 - ix0, rh = iy1 - iy0;
  let data;
  if (source instanceof HTMLCanvasElement) {
    data = source.getContext("2d", { willReadFrequently: true }).getImageData(ix0, iy0, rw, rh).data;
  } else {
    if (grayCanvas.width !== rw || grayCanvas.height !== rh) { grayCanvas.width = rw; grayCanvas.height = rh; }
    grayCtx.drawImage(source, ix0, iy0, rw, rh, 0, 0, rw, rh);
    data = grayCtx.getImageData(0, 0, rw, rh).data;
  }
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const k = (y * rw + x) * 4;   // OpenCV's fixed-point BGR2GRAY
      g[(y + iy0 - y0) * w + (x + ix0 - x0)] = (data[k] * 4899 + data[k + 1] * 9617 + data[k + 2] * 1868 + 8192) >> 14;
    }
  }
  return g;
}

// INTER_AREA downscale along one axis: each output pixel is the coverage-weighted mean of the input pixels.
function areaAxis(src, n, m, count, stride, step) {
  // src: `count` lines of length n (element i of line j at j*stride + i*step); returns lines of length m
  const out = new Float32Array(count * m), scale = n / m;
  for (let j = 0; j < count; j++) {
    for (let d = 0; d < m; d++) {
      const f0 = d * scale, f1 = f0 + scale;
      let acc = 0;
      for (let i = Math.floor(f0); i < Math.min(n, Math.ceil(f1)); i++) {
        acc += src[j * stride + i * step] * (Math.min(i + 1, f1) - Math.max(i, f0));
      }
      out[j * m + d] = acc / scale;
    }
  }
  return out;
}

// INTER_LINEAR resize of a square n x n image to m x m (half-pixel centers, edge pixels repeated).
function bilinearSquare(src, n, m) {
  const out = new Float32Array(m * m), r = n / m;
  const idx = new Int32Array(m), frac = new Float32Array(m);
  for (let d = 0; d < m; d++) {
    let f = (d + 0.5) * r - 0.5, i = Math.floor(f);
    f -= i;
    if (i < 0) { i = 0; f = 0; }
    if (i >= n - 1) { i = n - 1; f = 0; }
    idx[d] = i; frac[d] = f;
  }
  for (let y = 0; y < m; y++) {
    const y0 = idx[y], y1 = Math.min(n - 1, y0 + 1), fy = frac[y];
    for (let x = 0; x < m; x++) {
      const x0 = idx[x], x1 = Math.min(n - 1, x0 + 1), fx = frac[x];
      const top = src[y0 * n + x0] * (1 - fx) + src[y0 * n + x1] * fx;
      const bot = src[y1 * n + x0] * (1 - fx) + src[y1 * n + x1] * fx;
      out[y * m + x] = Math.round(top * (1 - fy) + bot * fy);
    }
  }
  return out;
}

function grayFaceTensor(source, box) {
  const side = Math.max(box.width, box.height) * faceScale;
  const S = Math.max(1, Math.round(side));
  const ox = box.x + box.width / 2 - side / 2, oy = box.y + box.height / 2 - side / 2;   // crop origin in the source
  const rx = Math.floor(ox) - 1, ry = Math.floor(oy) - 1, R = S + 3;
  const g = readGray(source, rx, ry, R, R);
  const sample = (x, y) => (x < 0 || y < 0 || x >= R || y >= R ? 0 : g[y * R + x]);
  // warpAffine: crop pixel (u, v) = source (u + ox, v + oy), bilinear
  let crop = new Float32Array(S * S);
  for (let v = 0; v < S; v++) {
    const sy = v + oy - ry, y0 = Math.floor(sy), fy = sy - y0;
    for (let u = 0; u < S; u++) {
      const sx = u + ox - rx, x0 = Math.floor(sx), fx = sx - x0;
      const val = (sample(x0, y0) * (1 - fx) + sample(x0 + 1, y0) * fx) * (1 - fy)
                + (sample(x0, y0 + 1) * (1 - fx) + sample(x0 + 1, y0 + 1) * fx) * fy;
      crop[v * S + u] = Math.round(val);
    }
  }
  let n = S;
  if (lowres && S > lowres) {   // shrink to lowres x lowres (rows, then columns), as resize(INTER_AREA)
    const rows = areaAxis(crop, S, lowres, S, S, 1);          // S lines (rows) -> width lowres
    const cols = areaAxis(rows, S, lowres, lowres, 1, lowres); // lowres columns -> height lowres (transposed)
    crop = new Float32Array(lowres * lowres);
    for (let x = 0; x < lowres; x++) for (let y = 0; y < lowres; y++) crop[y * lowres + x] = Math.round(cols[x * lowres + y]);
    n = lowres;
  }
  const img = bilinearSquare(crop, n, imgSize);
  const plane = imgSize * imgSize, out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const v = img[i] / 255;
    for (let k = 0; k < 3; k++) out[k * plane + i] = (v - mean[k]) / std[k];
  }
  return new ort.Tensor("float32", out, [1, 3, imgSize, imgSize]);
}

// Prepare the image for the model: crop (if a face was found), shrink (if lowres > 0),
// grayscale or color, imgSize x imgSize, normalize — all as set in labels.json.
function toTensor(source, box) {
  if (box && grayscale) return grayFaceTensor(source, box);
  const small = shrink(box ? cropSquare(source, box) : source, lowres);
  const c = makeCanvas(imgSize, imgSize);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(small, 0, 0, imgSize, imgSize);
  const { data } = ctx.getImageData(0, 0, imgSize, imgSize);

  const plane = imgSize * imgSize;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] / 255, g = data[i * 4 + 1] / 255, b = data[i * 4 + 2] / 255;
    if (grayscale) {
      const gray = 0.299 * r + 0.587 * g + 0.114 * b;   // ITU-R 601 luma (same as torchvision Grayscale)
      for (let k = 0; k < 3; k++) out[k * plane + i] = (gray - mean[k]) / std[k];
    } else {
      out[i] = (r - mean[0]) / std[0];
      out[plane + i] = (g - mean[1]) / std[1];
      out[2 * plane + i] = (b - mean[2]) / std[2];
    }
  }
  return new ort.Tensor("float32", out, [1, 3, imgSize, imgSize]);
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / sum);
}

async function classify(source, box) {
  const result = await runExclusive(session, { [session.inputNames[0]]: toTensor(source, box) });
  return softmax(Array.from(result[session.outputNames[0]].data));
}

// Result panel. In live mode the class order stays fixed (so the bars do not jump around)
// and the heading shows the smoothed, stable class.
function renderResult(probs, shown = null) {
  const order = probs.map((p, i) => i);
  if (shown === null) order.sort((a, b) => probs[b] - probs[a]);
  const top = shown ?? order[0];
  const d = Creative.describe(probs, top);
  $("topLabel").textContent = `${d.emoji} ${d.text}`;
  $("topLabel").className = d.kind;
  Creative.drawMood($("mood"), probs, live.on);

  const bars = $("bars");
  if (bars.children.length !== order.length || shown === null) {
    bars.innerHTML = "";
    for (const i of order) {
      const li = document.createElement("li");
      li.innerHTML = `
        <div class="bar-row">
          <span>${classes[i]}</span>
          <div class="bar-track"><div class="bar-fill"></div></div>
          <span class="bar-value"></span>
        </div>`;
      li.dataset.cls = i;
      li.querySelector(".bar-fill").style.background = Creative.COLORS[classes[i]];
      bars.appendChild(li);
    }
  }
  for (const li of bars.children) {
    const i = +li.dataset.cls, pct = probs[i] * 100;
    li.querySelector(".bar-fill").style.width = `${pct.toFixed(1)}%`;
    li.querySelector(".bar-value").textContent = `${pct.toFixed(1)}%`;
    li.classList.toggle("top", i === top);
  }
  $("result").hidden = false;
}

// ---------------- Single image ----------------

function markFace(source, box) {
  if (previewEl.hidden || !previewEl.width) return;
  const k = previewEl.width / source.width;
  pctx.strokeStyle = "#22c55e";
  pctx.lineWidth = Math.max(2, Math.round(previewEl.width / 200));
  pctx.strokeRect(box.x * k, box.y * k, box.width * k, box.height * k);
}

async function predict(source) {
  if (!session) {
    setStatus("The model has not loaded yet.", true);
    return;
  }
  setStatus("Analyzing...");
  const faces = await detectFaces(source);
  if (!faces.length) {
    // No face, no answer: classifying a whole image without a face would only produce a meaningless emotion.
    $("result").hidden = true;
    setStatus("No face found in this image, so there is nothing to analyze. Use a photo where a face is clearly visible.");
    return;
  }
  const box = biggest(faces);
  renderResult(await classify(source, box));
  markFace(source, box);
  setStatus(faces.length > 1
    ? `Done. ${faces.length} faces found, the largest one was analyzed.`
    : "Done. A face was found and analyzed.");
}

function drawPreview(source) {
  const scale = Math.min(1, 800 / Math.max(source.width, source.height));
  previewEl.width = Math.round(source.width * scale);
  previewEl.height = Math.round(source.height * scale);
  pctx.drawImage(source, 0, 0, previewEl.width, previewEl.height);
  previewEl.hidden = false;
}

$("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    stopCamera();
    $("summary").hidden = true;
    drawPreview(img);
    await predict(img);
    URL.revokeObjectURL(url);
  };
  img.onerror = () => setStatus("Could not read the image.", true);
  img.src = url;
});

// ---------------- Live mode (camera or uploaded video) ----------------

// mode: "camera" (mirrored, game available), "video" (an uploaded file, analyzed while it plays)
// or "youtube" (an embedded YouTube player, read through tab capture)
const live = { on: false, mode: "camera", box: null, probs: null, shown: null, lastT: 0, lastFace: 0, fps: 0, lastVideoTime: -1 };
let videoUrl = null;
const frameCanvas = makeCanvas(1, 1);
const fctx = frameCanvas.getContext("2d", { willReadFrequently: true });

function grabFrame() {
  const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
  const k = Math.min(1, LIVE_MAX_SIDE / Math.max(vw, vh));
  const w = Math.round(vw * k), h = Math.round(vh * k);
  if (frameCanvas.width !== w || frameCanvas.height !== h) {
    frameCanvas.width = w;
    frameCanvas.height = h;
  }
  fctx.drawImage(videoEl, 0, 0, w, h);
  return frameCanvas;
}

// Track the person from the previous frame: pick the face that best matches the previous box,
// so someone else stepping into the frame does not get mixed into the result.
function pickFace(faces) {
  if (!faces.length) return null;
  if (live.box) {
    const best = faces.reduce((a, b) => (iou(b, live.box) > iou(a, live.box) ? b : a));
    if (iou(best, live.box) > 0.3) {
      const k = BOX_KEEP, p = live.box;
      return {
        x: p.x * k + best.x * (1 - k), y: p.y * k + best.y * (1 - k),
        width: p.width * k + best.width * (1 - k), height: p.height * k + best.height * (1 - k),
      };
    }
  }
  return biggest(faces);
}

function drawOverlay(frame, box) {
  if (overlayEl.width !== frame.width || overlayEl.height !== frame.height) {
    overlayEl.width = frame.width;
    overlayEl.height = frame.height;
  }
  octx.clearRect(0, 0, overlayEl.width, overlayEl.height);
  if (!box || (live.mode === "youtube" && !live.cropped)) return;   // without cropping the box would not line up with the player
  octx.strokeStyle = "#22c55e";
  octx.lineWidth = Math.max(2, Math.round(frame.width / 250));
  octx.strokeRect(box.x, box.y, box.width, box.height);
}

// Emoji of the shown emotion above the face. For the camera the overlay is mirrored with CSS (like the video),
// so the emoji is drawn mirrored back to read normally.
function drawBadge(box, emoji) {
  if (live.mode === "youtube") return;   // that overlay is inside the captured area: an emoji could be taken for a face
  const size = Math.max(24, Math.round(box.width * 0.35));
  octx.save();
  octx.translate(box.x + box.width / 2, box.y - size * 0.25);
  if (live.mode === "camera") octx.scale(-1, 1);
  octx.font = `${size}px system-ui, sans-serif`;
  octx.textAlign = "center";
  octx.fillText(emoji, 0, 0);
  octx.restore();
}

async function liveStep(now) {
  const frame = grabFrame();
  const faces = await detectFaces(frame);
  if (!live.on) return;   // stopped while the detector was running
  const box = pickFace(faces);
  drawOverlay(frame, box);
  if (!box) {
    live.box = null;
    Creative.faceLost();
    Creative.gameFrame(now, null);
    if (now - live.lastFace > FACE_LOST_MS) {
      live.probs = null;
      live.shown = null;
      $("result").hidden = true;
    }
    setStatus(live.mode === "camera"
      ? "Live: no face found. Look straight at the camera and make sure your face is well lit."
      : live.mode === "youtube"
        ? "YouTube: no face in view right now (play the video; faces should be large enough)."
        : `Video ${fmtTime(videoEl.currentTime)}: no face in this part of the video.`);
    return;
  }
  live.box = box;
  live.lastFace = now;

  const p = await classify(frame, box);
  if (!live.on) return;
  // Time-based exponential smoothing: the same steadiness at any frame rate.
  const a = live.probs ? 1 - Math.exp(-(now - live.lastT) / PROB_TAU_MS) : 1;
  live.probs = live.probs ? live.probs.map((q, i) => q * (1 - a) + p[i] * a) : p;
  live.lastT = now;

  const top = live.probs.indexOf(Math.max(...live.probs));
  if (live.shown === null || (top !== live.shown && live.probs[top] - live.probs[live.shown] > SWITCH_MARGIN)) {
    live.shown = top;
  }
  renderResult(live.probs, live.shown);
  drawBadge(box, Creative.describe(live.probs, live.shown).emoji);
  Creative.record(now, live.probs, live.shown);
  Creative.drawTimeline($("timeline"));
  Creative.gameFrame(now, live.probs);
}

async function liveLoop() {
  let last = performance.now();
  while (live.on) {
    // A paused or finished video shows the same frame: analyze it once, not again and again.
    const still = live.mode === "video" && (videoEl.paused || videoEl.ended) && videoEl.currentTime === live.lastVideoTime;
    if (!still && videoEl.readyState >= 2 && videoEl.videoWidth && session) {
      live.lastVideoTime = videoEl.currentTime;
      try {
        await liveStep(performance.now());
      } catch (e) {
        console.warn("Live frame error:", e);
      }
      if (!live.on) break;   // do not overwrite the message shown on stop
      const now = performance.now();
      live.fps = live.fps ? live.fps * 0.9 + (1000 / (now - last)) * 0.1 : 1000 / (now - last);
      last = now;
      if (live.box && !(live.mode === "video" && videoEl.ended)) {   // keep the "Video finished" message
        setStatus(live.mode === "camera"
          ? `Live: ${live.fps.toFixed(1)} frames/s. The result is averaged over several frames.`
          : live.mode === "youtube"
            ? `YouTube: ${live.fps.toFixed(1)} frames/s analyzed${live.cropped ? "" : " (whole tab: this browser cannot crop to the player)"}.`
            : `Video ${fmtTime(videoEl.currentTime)} / ${fmtTime(videoEl.duration)}: ${live.fps.toFixed(1)} frames/s analyzed.`
            + (videoEl.paused ? " Paused." : ""));
      }
    }
    await new Promise((r) => requestAnimationFrame(r));   // let the browser paint a frame
  }
}

const fmtTime = (t) => (isFinite(t) ? `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}` : "–");

// Stops the camera or the uploaded video (the name is kept from when only the camera existed).
function stopCamera() {
  const wasLive = live.on;
  live.on = false;
  Creative.stopGame();
  $("liveExtras").hidden = true;
  $("gameBtn").hidden = true;
  if (wasLive) Creative.renderSummary($("summary"));
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  videoEl.pause();
  videoEl.srcObject = null;
  videoEl.removeAttribute("src");
  videoEl.controls = false;
  videoEl.load();
  if (videoUrl) {
    URL.revokeObjectURL(videoUrl);
    videoUrl = null;
  }
  liveWrap.hidden = true;
  liveWrap.classList.remove("sink");
  $("ytWrap").hidden = true;
  $("ytFrameHost").innerHTML = "";   // removing the player stops it
  overlayEl = $("overlay");
  octx = overlayEl.getContext("2d");
  $("snapBtn").hidden = true;
  $("camBtn").textContent = "Turn on camera (live)";
  $("stopVideoBtn").hidden = true;
}

$("camBtn").addEventListener("click", async () => {
  if (live.on && live.mode === "camera") {
    stopCamera();
    return;
  }
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    await startLive(stream);
  } catch (e) {
    stream = null;
    setStatus("Camera access was denied or no camera was found.", true);
  }
});

// Starts live analysis of a camera stream ({ stream }) or of an uploaded video file ({ file }).
async function startSource({ stream: mediaStream = null, file = null, mode = null }) {
  live.mode = mode ?? (file ? "video" : "camera");
  liveWrap.classList.toggle("mirror", live.mode === "camera");
  // YouTube: the player itself is on the page, so the captured stream is only a hidden source of frames.
  liveWrap.classList.toggle("sink", live.mode === "youtube");
  overlayEl = live.mode === "youtube" ? $("ytOverlay") : $("overlay");
  octx = overlayEl.getContext("2d");
  if (file) {
    videoUrl = URL.createObjectURL(file);
    videoEl.src = videoUrl;
    videoEl.controls = true;
  } else {
    videoEl.srcObject = mediaStream;
  }
  liveWrap.hidden = false;
  previewEl.hidden = true;
  $("snapBtn").hidden = false;
  $("gameBtn").hidden = live.mode !== "camera";
  $("stopVideoBtn").hidden = live.mode === "camera";
  $("stopVideoBtn").textContent = live.mode === "youtube" ? "Stop YouTube analysis" : "Close video";
  $("liveExtras").hidden = false;
  $("summary").hidden = true;
  $("result").hidden = true;
  Creative.resetSession();
  if (live.mode === "camera") $("camBtn").textContent = "Turn off camera";
  Object.assign(live, { on: true, box: null, probs: null, shown: null, lastT: 0, lastFace: 0, fps: 0, lastVideoTime: -1 });
  setStatus(live.mode === "camera" ? "Starting live mode..." : live.mode === "youtube"
    ? "Analyzing the YouTube player. Press play in the player if it has not started."
    : "Analyzing the video while it plays...");
  await videoEl.play().catch(() => {});
  liveLoop();
}
const startLive = (mediaStream) => startSource({ stream: mediaStream });

// Video upload: the video plays with its own controls and every frame that can be analyzed in time is.
// The result is smoothed exactly like the camera; at the end the session summary covers the whole video.
$("videoInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";   // the same file can be chosen again
  if (!file) return;
  stopCamera();
  await startSource({ file });
});

videoEl.addEventListener("ended", () => {
  if (live.on && live.mode === "video") {
    Creative.renderSummary($("summary"));
    setStatus(`Video finished (${fmtTime(videoEl.duration)}). The summary below covers the whole video; press play to watch it again.`);
  }
});

videoEl.addEventListener("play", () => {
  // Replaying a finished video starts a new summary.
  if (live.on && live.mode === "video" && videoEl.currentTime < 0.5 && !$("summary").hidden) {
    $("summary").hidden = true;
    Creative.resetSession();
  }
});

videoEl.addEventListener("error", () => {
  if (live.mode === "video" && videoUrl) setStatus("This video cannot be played by the browser (try MP4/H.264 or WebM).", true);
});

$("stopVideoBtn").addEventListener("click", () => {
  const yt = live.on && live.mode === "youtube";
  stopCamera();
  if (yt) setStatus("YouTube analysis stopped.");
});

// ---------------- YouTube link ----------------
// A YouTube player is a cross-origin iframe, so the page cannot read its pixels directly, and downloading the
// video would break YouTube's terms. Instead the player is embedded here and this tab is captured with
// getDisplayMedia (the user confirms with "Share"); Region Capture crops the capture to the player, and the
// frames go through the same live pipeline as the camera. Nothing is downloaded or sent anywhere.

function youtubeId(text) {
  const t = text.trim();
  if (/^[\w-]{11}$/.test(t)) return t;
  try {
    const u = new URL(t.startsWith("http") ? t : `https://${t}`);
    const host = u.hostname.replace(/^www\.|^m\./, "");
    if (host === "youtu.be") return u.pathname.slice(1, 12) || null;
    if (host.endsWith("youtube.com") || host.endsWith("youtube-nocookie.com")) {
      if (u.searchParams.get("v")) return u.searchParams.get("v").slice(0, 11);
      const m = u.pathname.match(/\/(?:embed|shorts|live|v)\/([\w-]{11})/);
      if (m) return m[1];
    }
  } catch {}
  return null;
}

$("ytForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const id = youtubeId($("ytUrl").value);
  if (!id) {
    setStatus("This does not look like a YouTube link (e.g. https://www.youtube.com/watch?v=..., youtu.be/..., /shorts/...).", true);
    return;
  }
  if (!navigator.mediaDevices?.getDisplayMedia) {
    setStatus("This browser cannot capture a tab, so YouTube videos cannot be analyzed here. Use Chrome or Edge on a computer.", true);
    return;
  }
  stopCamera();
  $("summary").hidden = true;
  $("result").hidden = true;
  // `credentialless` lets the YouTube iframe load in this cross-origin isolated page (see serve.py).
  $("ytFrameHost").innerHTML = `<iframe credentialless allow="autoplay; encrypted-media; picture-in-picture; fullscreen"
    src="https://www.youtube-nocookie.com/embed/${id}?autoplay=1&mute=1&playsinline=1&rel=0" title="YouTube video"></iframe>`;
  $("ytWrap").hidden = false;
  previewEl.hidden = true;
  setStatus('Choose "This tab" (Detect Emotion) in the browser dialog and press "Share" to analyze the player.');
  let capture;
  try {
    // Must run straight from the click (user gesture), before any other await.
    capture = await navigator.mediaDevices.getDisplayMedia({
      video: { displaySurface: "browser", frameRate: 30 },
      audio: false,
      preferCurrentTab: true,
      selfBrowserSurface: "include",
    });
  } catch {
    setStatus('Tab sharing was cancelled. The player stays here; press "Analyze" again and choose "Share" to start.', true);
    return;
  }
  const [track] = capture.getVideoTracks();
  live.cropped = false;
  if ("CropTarget" in window && track.cropTo) {
    try {
      await track.cropTo(await CropTarget.fromElement($("ytCrop")));
      live.cropped = true;
    } catch (err) {
      console.warn("Region Capture failed, analyzing the whole tab:", err);
    }
  }
  track.addEventListener("ended", () => {   // the browser's own "Stop sharing" button
    if (live.on && live.mode === "youtube") {
      Creative.renderSummary($("summary"));
      stopCamera();
      setStatus("Tab sharing stopped. The summary below covers the analyzed part of the video.");
    }
  });
  stream = capture;
  await startSource({ stream: capture, mode: "youtube" });
});

// Freeze the current frame and analyze it on its own (no smoothing).
$("snapBtn").addEventListener("click", async () => {
  if (!videoEl.videoWidth) return;
  const frame = makeCanvas(videoEl.videoWidth, videoEl.videoHeight);
  frame.getContext("2d").drawImage(videoEl, 0, 0);
  stopCamera();
  drawPreview(frame);
  await predict(frame);
});

$("gameBtn").addEventListener("click", () => {
  Creative.startGame({ panel: $("game"), target: $("gameTarget"), info: $("gameInfo"), bar: $("gameBar"),
    hold: $("gameHold"), flash: $("gameFlash") });
});

$("modelSel").addEventListener("change", (e) => {
  const url = new URL(location.href);
  url.searchParams.set("model", e.target.value);
  location.href = url.toString();
});

window.startLive = startLive;       // for testing: any MediaStream instead of the camera (e.g. canvas.captureStream())
window.startSource = startSource;   // for testing: startSource({ file: someBlob })

loadModel();
