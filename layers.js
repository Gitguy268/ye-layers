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

// ---------- Photo-Layer-2 peeling (port of separate.py) ----------
// Images are planar Float32Arrays in 0..1: channel c of pixel i is at c * w * h + i.

// Bilinear resize of a planar c-channel image, like torch interpolate(align_corners=False).
export function resize(src, c, w, h, W, H) {
  const out = new Float32Array(c * W * H), sx = w / W, sy = h / H;
  for (let y = 0; y < H; y++) {
    const fy = Math.min(Math.max((y + 0.5) * sy - 0.5, 0), h - 1), y0 = Math.floor(fy), y1 = Math.min(y0 + 1, h - 1), ty = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.min(Math.max((x + 0.5) * sx - 0.5, 0), w - 1), x0 = Math.floor(fx), x1 = Math.min(x0 + 1, w - 1), tx = fx - x0;
      for (let k = 0; k < c; k++) {
        const o = k * w * h;
        const top = src[o + y0 * w + x0] * (1 - tx) + src[o + y0 * w + x1] * tx;
        const bot = src[o + y1 * w + x0] * (1 - tx) + src[o + y1 * w + x1] * tx;
        out[k * W * H + y * W + x] = top * (1 - ty) + bot * ty;
      }
    }
  }
  return out;
}

const clamp01 = v => v < 0 ? 0 : v > 1 ? 1 : v;

// RGBA bytes → planar RGB floats, and planar RGB (+ optional alpha) → RGBA bytes.
export function toPlanar(rgba) {
  const n = rgba.length / 4, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = rgba[i * 4 + c] / 255;
  return out;
}
export function toRGBA(rgb, alpha) {
  const n = rgb.length / 3, out = new Uint8ClampedArray(4 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.round(clamp01(rgb[c * n + i]) * 255);
    out[i * 4 + 3] = alpha ? Math.round(clamp01(alpha[i]) * 255) : 255;
  }
  return out;
}

// One subject from the model's 224px outputs, lifted onto the full-size image `full` (W × H).
// Returns null when separate.py would stop: too little subject, or mostly already peeled.
export function peelStep({ rgb, logits, foreground, background, size }, full, W, H, previous) {
  const n = size * size, matte = new Float32Array(n);
  let strong = 0, count = 0, exposed = 0;
  const support = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const m = matte[i] = 1 / (1 + Math.exp(-logits[i]));
    if (m > 0.65) strong++;
    if (m > 0.5) { support[i] = 1; count++; if (!previous || !previous[i]) exposed++; }
  }
  if (strong / n < 0.008) return null;
  if (previous && exposed / Math.max(1, count) < 0.28) return null;
  if (previous) for (let i = 0; i < n; i++) support[i] |= previous[i];
  // Recover the inferred hidden color before lifting alpha to source size.
  const fill = new Float32Array(3 * n), delta = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) {
    const j = c * n + i, m = matte[i];
    fill[j] = clamp01((background[j] - rgb[j] * (1 - m)) / Math.max(m, 0.001));
    delta[j] = foreground[j] - rgb[j];
  }
  const N = W * H, alpha = resize(matte, 1, size, size, W, H);
  const bigFill = resize(fill, 3, size, size, W, H), bigDelta = resize(delta, 3, size, size, W, H);
  const layer = new Float32Array(3 * N), current = new Float32Array(3 * N);
  for (let c = 0; c < 3; c++) for (let i = 0; i < N; i++) {
    const j = c * N + i, a = alpha[i];
    layer[j] = clamp01(full[j] + bigDelta[j]);
    current[j] = full[j] + (bigFill[j] - full[j]) * a;
  }
  return { layer: toRGBA(layer, alpha), current, previous: support, alpha };
}

// Flat-backdrop artwork: one layer from graphic.onnx's full-size alpha and color, or null if empty.
export function graphicLayer(alpha, color, plate, W, H) {
  const N = W * H;
  let active = 0, peak = 0;
  for (let i = 0; i < N; i++) { if (alpha[i] > 0.08) active++; if (alpha[i] > peak) peak = alpha[i]; }
  if (active < 3 || peak <= 0.12) return null;
  const current = new Float32Array(3 * N);
  for (let c = 0; c < 3; c++) current.fill(Math.round(plate[c] * 255) / 255, c * N, (c + 1) * N);
  return { layer: toRGBA(color, alpha), current };
}

// ---------- LaMa fill behind a lifted subject (port of separate.py lama_fill) ----------
// LaMa (Carve/LaMa-ONNX lama_fp32.onnx) is fixed at 512 x 512: image 0..1, mask 1 = hole, output 0..255.
export const FILL = 512;

// Square max filter of radius r, done as a row pass and a column pass.
function grow(src, W, H, r) {
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let m = 0;
    for (let k = Math.max(0, x - r), e = Math.min(W - 1, x + r); k <= e; k++) if (src[y * W + k] > m) m = src[y * W + k];
    tmp[y * W + x] = m;
  }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let m = 0;
    for (let k = Math.max(0, y - r), e = Math.min(H - 1, y + r); k <= e; k++) if (tmp[k * W + x] > m) m = tmp[k * W + x];
    out[y * W + x] = m;
  }
  return out;
}

function cut(src, c, W, H, { x, y, w, h }) {
  const out = new Float32Array(c * w * h);
  for (let k = 0; k < c; k++) for (let r = 0; r < h; r++)
    out.set(src.subarray(k * W * H + (y + r) * W + x, k * W * H + (y + r) * W + x + w), k * w * h + r * w);
  return out;
}

// Where to repaint: alpha ramped from .3 to .7, grown by 1% of the long edge so the halo goes too,
// and a crop of at least 512 px around it. Null when nothing is covered.
export function fillPlan(alpha, W, H) {
  const weight = grow(alpha.map(a => clamp01((a - 0.3) / 0.4)), W, H, Math.max(1, Math.round(0.01 * Math.max(W, H))));
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let i = 0; i < W * H; i++) if (weight[i] > 0) {
    const x = i % W, y = (i / W) | 0;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  const side = Math.max(FILL, Math.round(1.5 * Math.max(x1 - x0, y1 - y0)));
  const w = Math.min(side, W), h = Math.min(side, H);
  const x = Math.min(Math.max(0, ((x0 + x1) >> 1) - (w >> 1)), W - w);
  const y = Math.min(Math.max(0, ((y0 + y1) >> 1) - (h >> 1)), H - h);
  return { weight, x, y, w, h };
}

// LaMa's inputs: the crop at 512 with the hole blanked, and the hole mask.
export function fillInput(current, plan, W, H) {
  const { w, h } = plan, n = FILL * FILL;
  const hole = cut(plan.weight, 1, W, H, plan).map(v => v > 0 ? 1 : 0);
  const mask = resize(hole, 1, w, h, FILL, FILL).map(v => v > 0 ? 1 : 0);
  const image = resize(cut(current, 3, W, H, plan), 3, w, h, FILL, FILL);
  for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) image[c * n + i] *= 1 - mask[i];
  return { image, mask };
}

// LaMa's 512 output back at crop size, blended into `current` by the plan's weight.
export function fillPaste(current, output, plan, W, H) {
  const { x, y, w, h, weight } = plan, N = W * H, filled = resize(output, 3, FILL, FILL, w, h), out = current.slice();
  for (let c = 0; c < 3; c++) for (let r = 0; r < h; r++) for (let q = 0; q < w; q++) {
    const i = (y + r) * W + x + q, j = c * N + i;
    out[j] += (clamp01(filled[c * w * h + r * w + q] / 255) - out[j]) * weight[i];
  }
  return out;
}
