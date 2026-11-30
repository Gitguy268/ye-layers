// Pure pixel functions: split an image into k layers by color or by depth.
// Every function returns labels (one layer index per pixel, 0 = back) so the viewer can build masks.

const lin = v => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
const f = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;

// sRGB RGBA bytes → Float32Array of L, a, b triples (D65).
export function toLab(rgba) {
  const n = rgba.length / 4, out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const r = lin(rgba[i * 4]), g = lin(rgba[i * 4 + 1]), b = lin(rgba[i * 4 + 2]);
    const x = f((r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047);
    const y = f(r * 0.2126 + g * 0.7152 + b * 0.0722);
    const z = f((r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883);
    out[i * 3] = 116 * y - 16; out[i * 3 + 1] = 500 * (x - y); out[i * 3 + 2] = 200 * (y - z);
  }
  return out;
}

// Small seeded PRNG so the same cover always splits the same way.
function rng(seed) {
  return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
}

const dist2 = (p, i, c, j) => {
  const d0 = p[i * 3] - c[j * 3], d1 = p[i * 3 + 1] - c[j * 3 + 1], d2 = p[i * 3 + 2] - c[j * 3 + 2];
  return d0 * d0 + d1 * d1 + d2 * d2;
};

function nearest(p, i, c, k) {
  let best = 0, bd = Infinity;
  for (let j = 0; j < k; j++) { const d = dist2(p, i, c, j); if (d < bd) { bd = d; best = j; } }
  return best;
}

// k-means (k-means++ seeding) on Lab. Returns labels ordered so 0 = largest cluster (the back plate),
// then by area descending. Fits on every `step`-th pixel, assigns all pixels.
export function colorLabels(rgba, k, seed = 7, iters = 12, step = 7) {
  const lab = toLab(rgba), n = lab.length / 3, rand = rng(seed);
  const sample = [];
  for (let i = 0; i < n; i += step) sample.push(i);
  const c = new Float32Array(k * 3);
  const copy = (j, i) => { c[j * 3] = lab[i * 3]; c[j * 3 + 1] = lab[i * 3 + 1]; c[j * 3 + 2] = lab[i * 3 + 2]; };
  copy(0, sample[Math.floor(rand() * sample.length)]);
  const d = new Float32Array(sample.length);
  for (let j = 1; j < k; j++) {
    let sum = 0;
    sample.forEach((i, s) => { let m = Infinity; for (let q = 0; q < j; q++) m = Math.min(m, dist2(lab, i, c, q)); d[s] = m; sum += m; });
    let r = rand() * sum, s = 0;
    while (s < sample.length - 1 && (r -= d[s]) > 0) s++;
    copy(j, sample[s]);
  }
  for (let it = 0; it < iters; it++) {
    const acc = new Float64Array(k * 4);
    for (const i of sample) {
      const j = nearest(lab, i, c, k);
      acc[j * 4] += lab[i * 3]; acc[j * 4 + 1] += lab[i * 3 + 1]; acc[j * 4 + 2] += lab[i * 3 + 2]; acc[j * 4 + 3]++;
    }
    for (let j = 0; j < k; j++) if (acc[j * 4 + 3]) for (let t = 0; t < 3; t++) c[j * 3 + t] = acc[j * 4 + t] / acc[j * 4 + 3];
  }
  const raw = new Uint8Array(n), area = new Array(k).fill(0);
  for (let i = 0; i < n; i++) area[raw[i] = nearest(lab, i, c, k)]++;
  const order = [...area.keys()].sort((a, b) => area[b] - area[a]);
  const rank = new Uint8Array(k);
  order.forEach((j, r) => { rank[j] = r; });
  for (let i = 0; i < n; i++) raw[i] = rank[raw[i]];
  return raw;
}

// Depth map (larger = closer, as Depth Anything outputs) → k equal-area bands, 0 = farthest.
export function depthLabels(depth, k) {
  const sorted = Float32Array.from(depth).sort();
  const cuts = [];
  for (let j = 1; j < k; j++) cuts.push(sorted[Math.floor((sorted.length * j) / k)]);
  const out = new Uint8Array(depth.length);
  for (let i = 0; i < depth.length; i++) {
    let j = 0;
    while (j < cuts.length && depth[i] >= cuts[j]) j++;
    out[i] = j;
  }
  return out;
}

// Labels → one alpha mask per layer (0 or 255), as RGBA bytes ready for ImageData.
export function masks(labels, k) {
  return Array.from({ length: k }, (_, j) => {
    const m = new Uint8ClampedArray(labels.length * 4);
    for (let i = 0; i < labels.length; i++) if (labels[i] === j) m[i * 4 + 3] = 255;
    return m;
  });
}
