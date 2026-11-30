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
