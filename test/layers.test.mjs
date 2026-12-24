import assert from 'node:assert/strict';
import { colorLabels, depthLabels, masks } from '../layers.js';

// 64x64 image: left half red (big), right top blue, right bottom white.
const w = 64, n = w * w, rgba = new Uint8ClampedArray(n * 4);
for (let i = 0; i < n; i++) {
  const x = i % w, y = (i / w) | 0;
  const c = x < 40 ? [220, 20, 20] : y < 32 ? [20, 20, 220] : [250, 250, 250];
  rgba.set([...c, 255], i * 4);
}
const a = colorLabels(rgba, 3);
assert.equal(a.length, n);
assert.deepEqual(a, colorLabels(rgba, 3), 'same seed gives the same split');
assert.equal(a[0], 0, 'largest cluster (red) is the back layer');
assert.equal(new Set(a).size, 3, 'three flat colors give three layers');
assert.notEqual(a[63], a[63 + 63 * w], 'blue and white land in different layers');

// Depth gradient → equal-area bands, 0 = far.
const depth = Float32Array.from({ length: 1000 }, (_, i) => i);
const b = depthLabels(depth, 5);
const counts = [0, 0, 0, 0, 0];
b.forEach(v => counts[v]++);
assert.deepEqual(counts, [200, 200, 200, 200, 200]);
assert.equal(b[0], 0); assert.equal(b[999], 4);

// Masks partition every pixel exactly once.
const m = masks(a, 3);
for (let i = 0; i < n; i++) assert.equal(m.reduce((s, x) => s + x[i * 4 + 3], 0), 255);
console.log('layers tests passed');

// ---------- Photo-Layer-3 AI LAYERS ----------
const { resize, toPlanar, toRGBA, blur, windows, keepPass, decompose, shrink, normalizeDepth, features } = await import('../layers.js');
// align_corners=False: a 2x2 checker upscaled to 4x4 keeps corner values and blends the middle.
const r = resize(Float32Array.from([0, 1, 1, 0]), 1, 2, 2, 4, 4);
assert.equal(r[0], 0); assert.equal(r[3], 1); assert.ok(Math.abs(r[5] - 0.375) < 1e-6);
assert.deepEqual(Array.from(resize(Float32Array.from([0.2, 0.4]), 2, 1, 1, 3, 3)).slice(0, 2).map(v => +v.toFixed(3)), [0.2, 0.2]);
assert.deepEqual(Array.from(toRGBA(toPlanar(Uint8ClampedArray.from([10, 20, 30, 255])))), [10, 20, 30, 255]);

// Area shrink: 3 to 2 pixels weighs the shared middle pixel by half, and a whole number of pixels is a plain mean.
assert.deepEqual(Array.from(shrink(Float32Array.from([0, 3, 6]), 1, 3, 1, 2, 1)), [1, 5]);
assert.deepEqual(Array.from(shrink(Float32Array.from([1, 3, 5, 7]), 1, 2, 2, 1, 1)), [4]);

// Depth: percentiles become 0 and 1, whatever the scale, and a constant map stays finite.
const ramp = normalizeDepth(Float32Array.from({ length: 101 }, (_, i) => 500 + 3 * i));
assert.equal(ramp[0], 0); assert.equal(ramp[100], 1); assert.ok(Math.abs(ramp[50] - 0.5) < 1e-5);
assert.ok(normalizeDepth(new Float32Array(9).fill(4)).every(v => v === 0));

// Depth sits in the last two channels: plain, then relative to the background around it. No depth means zeros.
{
  const n = 128 * 128, a = new Float32Array(n), rgb = new Float32Array(3 * n).fill(0.5), near = new Float32Array(n);
  a[64 * 128 + 64] = near[64 * 128 + 64] = 1;
  const x = features(rgb, a, rgb, near, 128, 128);
  assert.equal(x.length, 18 * n);
  assert.equal(x[16 * n + 64 * 128 + 64], 1); assert.ok(x[17 * n + 64 * 128 + 64] > 0.99, 'the subject stands in front');
  assert.ok(features(rgb, a, rgb, new Float32Array(n), 128, 128).subarray(16 * n).every(v => v === 0));
}

// Windows at 1024 px: three per axis, the last one clipped to 320 px, cores tile the axis exactly.
assert.deepEqual(windows(1024, 80), [[0, 0, 432], [352, 432, 784], [704, 784, 1024]]);
assert.deepEqual(windows(400, 80), [[0, 0, 400]]);

// cv2.blur mirrors without repeating the edge: a 3-wide mean of [1, 0, 0] is [1/3, 1/3, 0].
assert.deepEqual(Array.from(blur(Float32Array.from([1, 0, 0]), 1, 3, 1, 3)).map(v => +v.toFixed(4)), [0.3333, 0.3333, 0]);

// Stop rules: no subject stops, a new subject grows the support, the same subject twice stops.
const blob = new Float32Array(100); blob.fill(1, 40, 60);
assert.equal(keepPass(new Float32Array(100), false, null), null);
const first = keepPass(blob, false, null);
assert.equal(first.reduce((s, v) => s + v, 0), 20);
assert.equal(keepPass(blob, false, first), null, 'the same subject twice stops the loop');
assert.equal(keepPass(Float32Array.from({ length: 100 }, (_, i) => i < 2 ? 1 : 0), true, null), null, 'a flat pass needs 3 inked pixels');

// decompose with stand-in models: every pixel must recompose to the input, alpha * fg + (1 - alpha) * bg.
const recomposes = ({ alpha, fg, bg }, rgb, N) => {
  let worst = 0;
  for (let c = 0; c < 3; c++) for (let i = 0; i < N; i++) worst = Math.max(worst, Math.abs(alpha[i] * fg[c * N + i] + (1 - alpha[i]) * bg[c * N + i] - rgb[c * N + i]));
  return worst;
};
const W = 64, N = W * W, photo = new Float32Array(3 * N), flatImg = new Float32Array(3 * N).fill(0.9);
for (let i = 0; i < N; i++) {
  const x = i % W, y = (i / W) | 0, inside = (x - 32) ** 2 + (y - 32) ** 2 < 200;
  for (let c = 0; c < 3; c++) photo[c * N + i] = inside ? [0.9, 0.2, 0.1][c] : 0.2 + 0.5 * x / W + 0.1 * c;
  if (x > 20 && x < 40 && y > 20 && y < 40) for (let c = 0; c < 3; c++) flatImg[c * N + i] = 0.1;
}
let patches = 0;
const stubs = {
  async coarse(rgb) {
    const s = 16, n = s * s, small = resize(rgb, 3, W, W, s, s), alpha = new Float32Array(n), bg = new Float32Array(3 * n).fill(0.4);
    for (let i = 0; i < n; i++) alpha[i] = small[i] > 0.8 ? 0.95 : 0.05;
    return { rgb: small, alpha, bg, w: s, h: s };
  },
  async depth() { return null; },
  async correct(x) { assert.equal(x.length, 18 * 256 * 256); return { shift: new Float32Array(256 * 256), tint: new Float32Array(3 * 256 * 256) }; },
  async patch(x) {
    patches++;
    const T = 512 * 512;
    return { alpha: x.slice(0, T).map(v => 1 / (1 + Math.exp(-4 * v))), fill: x.slice(7 * T, 10 * T) };
  },
  async graphic(rgb, color) { return Float32Array.from({ length: N }, (_, i) => Math.abs(rgb[i] - color[0]) > 0.1 ? 1 : 0); },
};
const p = await decompose(photo, W, W, stubs);
assert.equal(p.flat, false); assert.equal(patches, 1, 'one padded window for a small image');
assert.ok(p.alpha[32 * W + 32] > 0.8 && p.alpha[2 * W + 2] < 0.2, 'subject in, corner out');
assert.ok(recomposes(p, photo, N) < 2e-3, 'photo layers recompose to the input');
const raised = await decompose(photo, W, W, { ...stubs, depth: async () => new Float32Array(N).fill(0.5), patch: async x => { assert.equal(x[16 * 512 * 512], 0.5); return stubs.patch(x); } });
assert.deepEqual(raised.alpha, p.alpha, 'depth reaches the refiner, and a stand-in that ignores it gives the same layers');
const lifted = await decompose(photo, W, W, { ...stubs, correct: async () => ({ shift: new Float32Array(256 * 256).fill(9), tint: new Float32Array(3 * 256 * 256) }) });
assert.ok(lifted.alpha[2 * W + 2] > 0.8, 'the guide correction can add a missed subject');
patches = 1;
const f = await decompose(flatImg, W, W, stubs);
assert.equal(f.flat, true); assert.equal(patches, 1, 'a flat backdrop skips the refiner');
assert.ok(recomposes(f, flatImg, N) < 2e-3, 'flat layers recompose to the input');
console.log('peel tests passed');

// ---------- LaMa fill ----------
const { fillPlan, fillInput, fillPaste, FILL } = await import('../layers.js');
{
  const W = 1000, H = 700, N = W * H, alpha = new Float32Array(N);
  assert.equal(fillPlan(alpha, W, H), null, 'no subject, nothing to fill');
  for (let y = 300; y < 400; y++) alpha.fill(1, y * W + 450, y * W + 550);
  const cur = Float32Array.from({ length: 3 * N }, (_, i) => (i % 7) / 7);
  const plan = fillPlan(alpha, W, H);
  assert.deepEqual([plan.x, plan.y, plan.w, plan.h], [243, 93, 512, 512], 'same crop as separate.py');
  const { image, mask } = fillInput(cur, plan, W, H);
  assert.equal(image.length, 3 * FILL * FILL);
  const holes = mask.reduce((s, v) => s + v, 0);
  assert.ok(holes > 0 && holes < FILL * FILL / 2, 'mask covers the hole, not the crop');
  for (let i = 0; i < mask.length; i++) if (mask[i]) assert.equal(image[i], 0, 'hole blanked');
  const out = fillPaste(cur, new Float32Array(3 * FILL * FILL).fill(127.5), plan, W, H);
  assert.ok(Math.abs(out[350 * W + 500] - 0.5) < 1e-6 && Math.abs(out[2 * N + 350 * W + 500] - 0.5) < 1e-6, 'hole repainted');
  assert.equal(out[10 * W + 10], cur[10 * W + 10], 'far pixels untouched');
  assert.equal(out[600 * W + 100], cur[600 * W + 100], 'far pixels untouched');
}
console.log('fill tests passed');
