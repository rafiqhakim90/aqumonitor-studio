// Web worker that runs the fish model, on the graphics chip if the browser allows it, otherwise on the CPU.
const SIZE = 640, KEEP = 0.1;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const canvas = new OffscreenCanvas(SIZE, SIZE);
const ctx = canvas.getContext("2d", { willReadFrequently: true });
let ort, session, model, device, check;

async function download(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`The fish model could not be downloaded (${res.status}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  const parts = [];
  let got = 0;
  for (const reader = res.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) onProgress(Math.min(1, got / total));
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function start(kind) {
  ort = await import(kind === "GPU" ? "./vendor/ort.webgpu.min.mjs" : "./vendor/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./vendor/", self.location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, Math.max(1, navigator.hardwareConcurrency - 1 || 1)) : 1;
  session = await ort.InferenceSession.create(model, { executionProviders: [kind === "GPU" ? "webgpu" : "wasm"] });
  device = kind;
  // Some graphics drivers calculate wrongly without an error, so compare with the answer from build.py.
  const { labels } = await run(Float32Array.from({ length: 3 * SIZE * SIZE }, (_, i) => 2 * Math.sin(i * 0.001)));
  const got = [...labels].sort((a, b) => b - a);
  const off = got.reduce((sum, v, i) => sum + Math.abs(v - check[i]), 0) / got.length;
  if (!(off < 0.1)) throw new Error(`wrong results on this device (${off})`);
}

async function run(input) {
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  return { dets: out.dets.data, labels: out.labels.data };
}

async function detect(bitmap) {
  ctx.drawImage(bitmap, 0, 0, SIZE, SIZE);
  bitmap.close();
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = (px[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  const { dets, labels } = await run(x);
  const boxes = [];
  for (let i = 0; i < labels.length; i++) {
    const score = 1 / (1 + Math.exp(-labels[i]));
    if (score < KEEP) continue;
    const [cx, cy, w, h] = dets.slice(i * 4, i * 4 + 4);
    boxes.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score]);
  }
  return boxes;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      check = await (await fetch(data.check)).json();
      model = await download(data.url, (value) => self.postMessage({ type: "progress", value }));
      self.postMessage({ type: "progress", value: 1 });
      const gpu = !data.cpu && (await navigator.gpu?.requestAdapter().catch(() => null));
      try { await start(gpu ? "GPU" : "CPU"); }
      catch (e) {
        if (!gpu) throw e;
        console.warn("The graphics chip cannot run the model, using the CPU:", e);
        await start("CPU");
      }
      model = null;
      self.postMessage({ type: "ready", device });
    } else {
      const started = performance.now();
      const boxes = await detect(data.bitmap);
      self.postMessage({ type: "boxes", boxes, ms: performance.now() - started });
    }
  } catch (e) {
    self.postMessage({ type: "error", message: e.message || String(e) });
  }
};
