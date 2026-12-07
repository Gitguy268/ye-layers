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

// ---------- Photo-Layer-2 peeling ----------
const { resize, toPlanar, toRGBA, peelStep, graphicLayer } = await import('../layers.js');
// align_corners=False: a 2x2 checker upscaled to 4x4 keeps corner values and blends the middle.
const r = resize(Float32Array.from([0, 1, 1, 0]), 1, 2, 2, 4, 4);
assert.equal(r[0], 0); assert.equal(r[3], 1); assert.ok(Math.abs(r[5] - 0.375) < 1e-6);
assert.deepEqual(Array.from(resize(Float32Array.from([0.2, 0.4]), 2, 1, 1, 3, 3)).slice(0, 2).map(v => +v.toFixed(3)), [0.2, 0.2]);
assert.deepEqual(Array.from(toRGBA(toPlanar(Uint8ClampedArray.from([10, 20, 30, 255])))), [10, 20, 30, 255]);

// A 4x4 model output with a confident 2x2 subject in the middle on a 8x8 image.
const S = 4, nS = S * S, logits = new Float32Array(nS).fill(-9);
for (const i of [5, 6, 9, 10]) logits[i] = 9;
const rgbS = new Float32Array(3 * nS).fill(0.5), bgS = new Float32Array(3 * nS).fill(0.2);
const out = { rgb: rgbS, logits, foreground: rgbS, background: bgS, size: S };
const step1 = peelStep(out, new Float32Array(3 * 64).fill(0.5), 8, 8, null);
assert.ok(step1, 'a confident subject is peeled');
assert.equal(step1.layer[(4 * 8 + 4) * 4 + 3], 255, 'subject is opaque in the layer');
assert.equal(step1.layer[3], 0, 'corner is transparent');
assert.ok(Math.abs(step1.current[4 * 8 + 4] - 0.2) < 0.01, 'hole is filled with the background guess');
assert.equal(peelStep(out, step1.current, 8, 8, step1.previous), null, 'the same subject twice stops the loop');
assert.equal(peelStep({ ...out, logits: new Float32Array(nS).fill(-9) }, step1.current, 8, 8, null), null, 'no subject stops');

// Flat backdrop: empty alpha gives nothing, an inked alpha gives a layer on the plate color.
const zero = new Float32Array(16);
assert.equal(graphicLayer(zero, new Float32Array(48), [1, 1, 1], 4, 4), null);
const ink = zero.slice(); ink.fill(1, 0, 4);
const g = graphicLayer(ink, new Float32Array(48), [1, 0, 0], 4, 4);
assert.equal(g.layer[3], 255); assert.equal(g.layer[16 * 4 - 1], 0); assert.equal(g.current[0], 1); assert.equal(g.current[16], 0);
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
