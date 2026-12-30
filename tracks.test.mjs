// node --test studio/tracks.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { boxesAt, buildTracks, dedupe, mostAtOnce } from "./tracks.js";

const box = (x, y, score = 0.8) => [x, y, x + 0.1, y + 0.05, score];
const video = (n, boxes) => Array.from({ length: n }, (_, i) => ({ t: i / 10, boxes: boxes(i) }));

test("two fish keep their numbers while they swim past each other", () => {
  const frames = video(20, (i) => [box(0.1 + i * 0.03, 0.3), box(0.7 - i * 0.03, 0.42)]);
  const tracks = buildTracks(frames, 0.25);
  assert.equal(tracks.length, 2);
  assert.equal(mostAtOnce(frames, tracks, 0.1), 2);
  const [a] = boxesAt(tracks, 0.55, 0.1).filter((f) => f.id === 1); // halfway between two frames
  assert.ok(Math.abs(a.box[0] - 0.265) < 1e-6);
});

test("short gaps are filled, one-off and faint boxes are dropped", () => {
  const frames = video(20, (i) => [
    ...(i === 8 || i === 9 ? [] : [box(0.2 + i * 0.01, 0.3)]),
    ...(i === 5 ? [box(0.8, 0.8)] : []),
    box(0.5, 0.6, 0.2),
  ]);
  const tracks = buildTracks(frames, 0.25);
  assert.equal(tracks.length, 1);
  assert.equal(boxesAt(tracks, 0.85, 0.1).length, 1);
  assert.equal(boxesAt(tracks, 3, 0.1).length, 0);
});

test("two boxes on one fish become one", () => {
  assert.deepEqual(dedupe([box(0.1, 0.1, 0.5), [0.08, 0.08, 0.25, 0.2, 0.4], box(0.5, 0.5, 0.9)]).map((b) => b[4]), [0.9, 0.5]);
});
