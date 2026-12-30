import {
  ALL_FORMATS, BlobSource, BufferTarget, Conversion, Input, Mp4OutputFormat, Output, QUALITY_HIGH,
  VideoSampleSink, getFirstEncodableVideoCodec,
} from "./vendor/mediabunny.min.mjs";
import { boxesAt, buildTracks, dedupe, mostAtOnce } from "./tracks.js";

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay");

let worker = null, ready = null, device = "";
let job = 0;          // goes up when a new video is chosen or the work is cancelled
let conversion = null;
let clip = null;      // { file, input, width, height, duration, step, frames, tracks }

function show(state) { document.body.dataset.state = state; }

function status(text, value) {
  $("status").textContent = text;
  $("bar").hidden = value === undefined;
  if (value !== undefined) $("bar").value = value;
}

function fail(message) {
  show(clip?.tracks ? "done" : "start");
  $("error").textContent = message;
  $("error").hidden = !message;
}

const minutes = (s) => (s < 60 ? `${Math.max(5, Math.ceil(s / 5) * 5)} seconds` : `${Math.ceil(s / 60)} min`);

// ---- model ---------------------------------------------------------------

function loadModel() {
  return ready ??= new Promise((resolve, reject) => {
    worker = new Worker("./detector.js", { type: "module" });
    worker.onmessage = ({ data }) => {
      if (data.type === "progress") {
        status(data.value < 1 ? "Downloading the fish model. This happens once." : "Starting the fish model", data.value);
      } else if (data.type === "ready") { device = data.device; resolve(); }
      else if (data.type === "error") reject(new Error(data.message));
    };
    worker.onerror = (e) => reject(new Error(e.message || "The fish model could not start."));
    const at = (name) => new URL(`./model/${name}`, location.href).href;
    worker.postMessage({ type: "load", url: at("fish.onnx"), check: at("check.json"), cpu: location.hash === "#cpu" });
  }).catch((e) => { worker?.terminate(); ready = null; throw e; });
}

function detect(bitmap) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.type === "error" ? reject(new Error(data.message)) : resolve(data));
    worker.postMessage({ type: "detect", bitmap }, [bitmap]);
  });
}

// ---- drawing -------------------------------------------------------------

function drawBoxes(ctx, w, h, found) {
  const line = Math.max(2, Math.round(Math.max(w, h) / 640));
  const font = Math.max(12, Math.round(Math.max(w, h) / 75));
  ctx.lineWidth = line;
  ctx.font = `600 ${font}px system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  for (const { id, box, score } of found) {
    const [x1, y1, x2, y2] = [box[0] * w, box[1] * h, box[2] * w, box[3] * h];
    ctx.strokeStyle = "#22d3ee";
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (!$("labels").checked) continue;
    const text = `#${id}  ${score.toFixed(2)}`, tw = ctx.measureText(text).width + font * 0.7, th = font * 1.4;
    const top = y1 - th < 0 ? y1 : y1 - th;
    ctx.fillStyle = "#2563eb";
    ctx.fillRect(x1 - line / 2, top, tw, th);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x1 + font * 0.35 - line / 2, top + th / 2);
  }
}

function preview() {
  if (document.body.dataset.state === "done" && clip?.tracks) {
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    drawBoxes(ctx, overlay.width, overlay.height, boxesAt(clip.tracks, video.currentTime, clip.step));
  }
  requestAnimationFrame(preview);
}

function retrack() {
  $("confValue").textContent = Number($("conf").value).toFixed(2);
  if (!clip?.frames) return;
  clip.tracks = buildTracks(clip.frames, Number($("conf").value));
  $("count").textContent = mostAtOnce(clip.frames, clip.tracks, clip.step);
}

// ---- find the fish -------------------------------------------------------

async function open(file) {
  const mine = ++job;
  conversion?.cancel();
  clip = null;
  fail("");
  show("busy");
  status("Opening the video");
  $("name").textContent = file.name;
  try {
    const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
    const track = await input.getPrimaryVideoTrack().catch(() => null);
    if (!track) throw new Error("This file could not be read as a video. MP4, MOV and WebM work.");
    if (!(await track.canDecode())) {
      const codec = (await track.getCodec()) === "hevc" ? "HEVC (H.265)" : "this video's format";
      throw new Error(`This browser cannot play ${codec}. Try Safari or Chrome on a newer device, or save the video as H.264 MP4 first.`);
    }
    const width = await track.getDisplayWidth(), height = await track.getDisplayHeight();
    const first = await track.getFirstTimestamp(), end = await track.computeDuration();
    overlay.width = width; overlay.height = height;
    $("stage").style.aspectRatio = `${width} / ${height}`;
    $("stage").style.setProperty("--ratio", width / height);

    await loadModel();
    if (mine !== job) return;
    await findFish(mine, { file, input, track, width, height, first, duration: end - first });
  } catch (e) {
    if (mine === job) { console.error(e); fail(e.message); }
  }
}

async function findFish(mine, next) {
  const sink = new VideoSampleSink(next.track), ctx = overlay.getContext("2d");
  const small = new OffscreenCanvas(640, 640), sctx = small.getContext("2d");
  sctx.imageSmoothingQuality = "low"; // the same plain resize that the model was checked with
  async function analyse(t) {
    const sample = await sink.getSample(t);
    if (!sample) return null;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    sample.draw(ctx, 0, 0, overlay.width, overlay.height);
    sample.draw(sctx, 0, 0, 640, 640);
    const at = sample.timestamp;
    sample.close();
    const { boxes, ms } = await detect(small.transferToImageBitmap());
    const kept = dedupe(boxes);
    drawBoxes(ctx, overlay.width, overlay.height, kept.filter((b) => b[4] >= Number($("conf").value))
      .map((b, i) => ({ id: i + 1, box: b, score: b[4] })));
    return { t: at, boxes: kept, ms };
  }

  status("Finding fish", 0);
  const trial = await analyse(next.first);
  if (!trial) throw new Error("The video has no readable frames.");
  // Boxes glide between the analysed frames, so a slow device can look less often.
  next.step = trial.ms * next.duration * 10 > 240_000 ? 0.2 : 0.1;
  next.frames = [trial];
  const started = performance.now(), total = Math.max(1, Math.floor(next.duration / next.step));
  for (let i = 1; i <= total; i++) {
    if (mine !== job) return;
    const frame = await analyse(next.first + i * next.step);
    if (frame && frame.t > next.frames.at(-1).t) next.frames.push(frame);
    const left = ((performance.now() - started) / i) * (total - i) / 1000;
    status(`Finding fish on the ${device}. About ${minutes(left)} left.`, i / total);
  }
  if (mine !== job) return;

  clip = next;
  retrack();
  URL.revokeObjectURL(video.src);
  video.src = URL.createObjectURL(next.file);
  $("savedNote").hidden = true;
  status("");
  show("done");
  video.play().catch(() => {});
}

// ---- save ----------------------------------------------------------------

async function save() {
  const mine = job, { file, input, width, height, step } = clip;
  fail("");
  video.pause();
  show("saving");
  status("Saving the video", 0);
  try {
    // H.264 needs even sizes, and phones struggle with anything above 4K.
    const scale = Math.min(1, 3840 / Math.max(width, height));
    const w = Math.round((width * scale) / 2) * 2, h = Math.round((height * scale) / 2) * 2;
    const codec = await getFirstEncodableVideoCodec(["avc", "hevc", "vp9", "av1"], { width: w, height: h });
    if (!codec) throw new Error("This browser cannot save video. Use a recent Chrome, Edge or Safari.");
    // The saved video starts at 0. The boxes use the times in the original file.
    const start = Math.max(0, await input.getFirstTimestamp());
    const canvas = new OffscreenCanvas(w, h), ctx = canvas.getContext("2d");
    const output = new Output({ format: new Mp4OutputFormat({ fastStart: "in-memory" }), target: new BufferTarget() });
    conversion = await Conversion.init({
      input, output, showWarnings: false, trim: { start },
      video: {
        codec, quality: QUALITY_HIGH, width: w, height: h, fit: "fill",
        forceTranscode: true, allowTransformationMetadata: false, processedWidth: w, processedHeight: h,
        process(sample) {
          sample.draw(ctx, 0, 0, w, h);
          drawBoxes(ctx, w, h, boxesAt(clip.tracks, sample.timestamp + start, step));
          return canvas;
        },
      },
    });
    if (!conversion.isValid) throw new Error("This video cannot be saved in this browser. Try Chrome or Safari.");
    const lostSound = conversion.discardedTracks.some((d) => d.track.type === "audio");
    conversion.onProgress = (value) => status("Saving the video", value);
    await conversion.execute();
    if (mine !== job) return;
    const link = $("download");
    URL.revokeObjectURL(link.href);
    link.href = URL.createObjectURL(new Blob([output.target.buffer], { type: "video/mp4" }));
    link.download = `${file.name.replace(/\.[^.]+$/, "")}_fish.mp4`;
    link.click();
    $("savedText").textContent = lostSound ? "Saved to your Downloads folder, without sound." : "Saved to your Downloads folder.";
    $("savedNote").hidden = false;
    status("");
    show("done");
  } catch (e) {
    if (mine === job) { console.error(e); fail(e.message); }
  } finally {
    conversion = null;
  }
}

// ---- controls ------------------------------------------------------------

function cancel() {
  job++;
  conversion?.cancel();
  status("");
  show(clip?.tracks ? "done" : "start");
}

const pick = (files) => { if (files?.[0]) open(files[0]); };
$("choose").onclick = $("another").onclick = () => $("file").click();
$("file").onchange = () => { pick($("file").files); $("file").value = ""; };
$("cancel").onclick = cancel;
$("save").onclick = save;
$("conf").oninput = () => { retrack(); $("savedNote").hidden = true; };
$("labels").onchange = () => { $("savedNote").hidden = true; };
addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("drag"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("drag"); });
addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("drag");
  pick(e.dataTransfer.files);
});
addEventListener("beforeunload", (e) => {
  if (["busy", "saving"].includes(document.body.dataset.state)) e.preventDefault();
});
if (!("VideoDecoder" in window)) {
  $("choose").disabled = true;
  fail("This browser is too old for this page. Use a recent Chrome, Edge or Safari.");
}
retrack();
requestAnimationFrame(preview);
document.body.dataset.loaded = "1";
