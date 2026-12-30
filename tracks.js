// Turns the fish found in single frames into smooth, numbered tracks. All positions are 0 to 1.
// The whole video is known in advance, so short gaps are filled and one-off false boxes are dropped.

const MAX_LOST = 1.0;    // seconds a fish may be missing before its number is retired
const MAX_FILL = 0.6;    // longest gap, in seconds, that is drawn over
const MIN_SIGHTINGS = 3; // a fish seen fewer times than this is treated as a mistake

const center = (b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];

const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);

function shared(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  return w > 0 && h > 0 ? w * h : 0;
}

const iou = (a, b) => shared(a, b) / (area(a) + area(b) - shared(a, b));

/** True if two boxes are on the same fish: they match, or one lies almost entirely inside the other. */
const same = (a, b) => iou(a, b) > 0.5 || shared(a, b) > 0.75 * Math.min(area(a), area(b));

/** Drops the weaker of two boxes that cover the same fish. */
export function dedupe(boxes) {
  const kept = [];
  for (const b of [...boxes].sort((x, y) => y[4] - x[4])) {
    if (kept.every((k) => !same(k, b))) kept.push(b);
  }
  return kept;
}

/** frames: [{ t, boxes: [[x1, y1, x2, y2, score], ...] }] in time order. */
export function buildTracks(frames, conf) {
  const weak = 0.6 * conf;
  const all = [];
  let open = [];
  for (const { t, boxes } of frames) {
    open = open.filter((k) => t - k.last.t <= MAX_LOST);
    const guess = new Map(open.map((k) => {
      const dt = Math.min(t - k.last.t, 0.3);
      const move = [k.vx * dt, k.vy * dt];
      return [k, k.last.box.map((v, i) => v + move[i % 2])];
    }));
    const usedTracks = new Set(), usedBoxes = new Set();
    // Sure fish first, then faint ones, which may only continue a fish that is already known.
    for (const pass of [(s) => s >= conf, (s) => s < conf && s >= weak]) {
      const pairs = [];
      boxes.forEach((b, i) => {
        if (!pass(b[4]) || usedBoxes.has(i)) return;
        for (const k of open) {
          if (usedTracks.has(k)) continue;
          const g = guess.get(k), [ax, ay] = center(g), [bx, by] = center(b);
          const w = Math.max(g[2] - g[0], b[2] - b[0]), h = Math.max(g[3] - g[1], b[3] - b[1]);
          const far = Math.hypot((ax - bx) / w, (ay - by) / h);
          const overlap = iou(g, b);
          if (far < 1 || overlap > 0.1) pairs.push([far - overlap, k, i]);
        }
      });
      for (const [, k, i] of pairs.sort((a, b) => a[0] - b[0])) {
        if (usedTracks.has(k) || usedBoxes.has(i)) continue;
        usedTracks.add(k); usedBoxes.add(i);
        const dt = t - k.last.t, [ax, ay] = center(k.last.box), [bx, by] = center(boxes[i]);
        k.vx = 0.5 * k.vx + 0.5 * (bx - ax) / dt;
        k.vy = 0.5 * k.vy + 0.5 * (by - ay) / dt;
        k.last = { t, box: boxes[i].slice(0, 4), score: boxes[i][4] };
        k.points.push(k.last);
      }
    }
    boxes.forEach((b, i) => {
      if (usedBoxes.has(i) || b[4] < conf) return;
      const last = { t, box: b.slice(0, 4), score: b[4] };
      const k = { points: [last], last, vx: 0, vy: 0 };
      open.push(k); all.push(k);
    });
  }
  const need = Math.min(MIN_SIGHTINGS, frames.length);
  const score = (k) => k.points.reduce((sum, p) => sum + p.score, 0) / k.points.length;
  return all.filter((k) => k.points.length >= need && score(k) >= conf)
    .map((k, i) => ({ id: i + 1, score: score(k), points: k.points }));
}

/** The fish to draw at time t. step: seconds between two analysed frames. */
export function boxesAt(tracks, t, step) {
  const found = [];
  for (const { id, points, score: sure } of tracks) {
    if (t < points[0].t || t > points.at(-1).t + step) continue;
    let lo = 0, hi = points.length - 1;  // last point at or before t
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (points[m].t <= t) lo = m; else hi = m - 1; }
    const a = points[lo], b = points[lo + 1];
    if (!b) { found.push({ id, box: a.box, score: a.score, sure }); continue; }
    if (b.t - a.t > Math.max(MAX_FILL, step * 1.5)) {
      if (t - a.t <= step) found.push({ id, box: a.box, score: a.score, sure });
      continue;
    }
    const f = (t - a.t) / (b.t - a.t);
    found.push({ id, box: a.box.map((v, i) => v + (b.box[i] - v) * f), score: a.score, sure });
  }
  // Two tracks can drift onto one fish. The surer one wins.
  const kept = [];
  for (const f of found.sort((a, b) => b.sure - a.sure)) {
    if (kept.every((k) => !same(k.box, f.box))) kept.push(f);
  }
  return kept;
}

/** Most fish at once, ignoring spikes in fewer than 3 of 5 analysed frames. */
export function mostAtOnce(frames, tracks, step) {
  const n = frames.map(({ t }) => boxesAt(tracks, t, step).length);
  if (n.length < 5) return Math.max(0, ...n);
  let best = 0;
  for (let i = 4; i < n.length; i++) best = Math.max(best, n.slice(i - 4, i + 1).sort((a, b) => a - b)[2]);
  return best;
}
