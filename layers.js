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

// ---------- Planar float images shared by AI LAYERS and FILL ----------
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

// Shrink a planar c-channel image by averaging the area under each new pixel (cv2 INTER_AREA).
export function shrink(src, c, w, h, W, H) {
  const pass = (from, n, N, lines, stride, step, to, toStride, toStep) => {
    const f = n / N;
    for (let i = 0; i < N; i++) {
      const a = i * f, b = Math.min(n, a + f);
      for (let l = 0; l < lines; l++) {
        let sum = 0;
        for (let k = Math.floor(a); k < b; k++) sum += from[l * step + k * stride] * (Math.min(b, k + 1) - Math.max(a, k));
        to[l * toStep + i * toStride] = sum / f;
      }
    }
  };
  const out = new Float32Array(c * W * H), tmp = new Float32Array(W * h);
  for (let ch = 0; ch < c; ch++) {
    pass(src.subarray(ch * w * h), w, W, h, 1, w, tmp, 1, W);
    pass(tmp, h, H, W, W, 1, out.subarray(ch * W * H), W, 1);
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

// ---------- Photo-Layer-3-TileRefine (port of tiles.py + separate.py) ----------
// Arrays are planar float32 (channel, row, column). cv2 border rules are kept so the result matches the CLI:
// blur and pyrDown mirror without repeating the edge (REFLECT_101), dilate and erode ignore outside pixels.
export const TILE = 512;
export const GUIDE = 256;
export const CHANNELS = 18;

const mirror = (i, n) => {
  if (n === 1) return 0;
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
  return i;
};

// Mean over a k x k square (cv2.blur), each channel separately.
export function blur(src, c, W, H, k) {
  const r = k >> 1, tmp = new Float32Array(W * H), out = new Float32Array(c * W * H);
  for (let ch = 0; ch < c; ch++) {
    const s = src.subarray(ch * W * H), o = out.subarray(ch * W * H);
    for (let y = 0; y < H; y++) {
      let sum = 0;
      for (let j = -r; j <= r; j++) sum += s[y * W + mirror(j, W)];
      for (let x = 0; x < W; x++) {
        tmp[y * W + x] = sum;
        sum += s[y * W + mirror(x + r + 1, W)] - s[y * W + mirror(x - r, W)];
      }
    }
    for (let x = 0; x < W; x++) {
      let sum = 0;
      for (let j = -r; j <= r; j++) sum += tmp[mirror(j, H) * W + x];
      for (let y = 0; y < H; y++) {
        o[y * W + x] = sum / (k * k);
        sum += tmp[mirror(y + r + 1, H) * W + x] - tmp[mirror(y - r, H) * W + x];
      }
    }
  }
  return out;
}

// Square max (dilate) or min (erode) filter of radius r, one channel.
function morph(src, W, H, r, max) {
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  const pass = (from, to, n, stride, lines, step) => {
    for (let l = 0; l < lines; l++) for (let i = 0; i < n; i++) {
      let m = max ? -Infinity : Infinity;
      for (let k = Math.max(0, i - r), e = Math.min(n - 1, i + r); k <= e; k++) {
        const v = from[l * step + k * stride];
        if (max ? v > m : v < m) m = v;
      }
      to[l * step + i * stride] = m;
    }
  };
  pass(src, tmp, W, 1, H, W);
  pass(tmp, out, H, W, W, 1);
  return out;
}

// cv2.pyrDown: 1-4-6-4-1 smoothing, then every second pixel.
function pyrDown(src, c, W, H) {
  const w = (W + 1) >> 1, h = (H + 1) >> 1, g = [1, 4, 6, 4, 1], tmp = new Float32Array(w * H), out = new Float32Array(c * w * h);
  for (let ch = 0; ch < c; ch++) {
    const s = src.subarray(ch * W * H), o = out.subarray(ch * w * h);
    for (let y = 0; y < H; y++) for (let x = 0; x < w; x++) {
      let v = 0;
      for (let k = 0; k < 5; k++) v += g[k] * s[y * W + mirror(2 * x + k - 2, W)];
      tmp[y * w + x] = v;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = 0;
      for (let k = 0; k < 5; k++) v += g[k] * tmp[mirror(2 * y + k - 2, H) * w + x];
      o[y * w + x] = v / 256;
    }
  }
  return { data: out, w, h };
}

// Crop [x, x+w) x [y, y+h), mirrored (numpy 'reflect') wherever it runs past W x H.
function crop(src, c, W, H, x, y, w, h) {
  const out = new Float32Array(c * w * h);
  for (let ch = 0; ch < c; ch++) for (let r = 0; r < h; r++) {
    const row = ch * W * H + mirror(y + r, H) * W;
    for (let q = 0; q < w; q++) out[ch * w * h + r * w + q] = src[row + mirror(x + q, W)];
  }
  return out;
}

// Relative depth has no fixed scale: put the 2nd to 98th percentile on 0 (far) to 1 (near), as depth.py does.
export function normalizeDepth(d) {
  const sorted = Float32Array.from(d).sort();
  const at = q => { const p = q * (sorted.length - 1), i = Math.floor(p); return sorted[i] + (p - i) * (sorted[Math.min(i + 1, sorted.length - 1)] - sorted[i]); };
  const low = at(0.02), span = Math.max(at(0.98) - low, 1e-6);
  return Float32Array.from(d, v => clamp01((v - low) / span));
}

// The 18 input channels both networks read: opacity, RGB, fill, then local background and foreground colors
// estimated from confident pixels on each side, how close each pixel is to them, and depth, plain and
// relative to the local background.
export function features(rgb, alpha, fill, depth, W, H) {
  const N = W * H;
  const endpoint = (weight, fallback) => {
    const stack = new Float32Array(4 * N);
    for (let i = 0; i < N; i++) { for (let c = 0; c < 3; c++) stack[c * N + i] = rgb[c * N + i] * weight[i]; stack[3 * N + i] = weight[i]; }
    const t = blur(stack, 4, W, H, 97), out = new Float32Array(3 * N);
    for (let c = 0; c < 3; c++) for (let i = 0; i < N; i++) out[c * N + i] = (t[c * N + i] + 0.003 * fallback[c * N + i]) / (t[3 * N + i] + 0.003);
    return out;
  };
  const behind = alpha.map(a => (1 - a) ** 6), bg = endpoint(behind, fill), fg = endpoint(alpha.map(a => a ** 6), rgb);
  const far = blur(depth.map((d, i) => d * behind[i]), 1, W, H, 97), seen = blur(behind, 1, W, H, 97);
  const x = new Float32Array(CHANNELS * N);
  for (let i = 0; i < N; i++) {
    let db = 0, df = 0, dot = 0, len = 0;
    x[i] = alpha[i] - 0.5;
    for (let c = 0; c < 3; c++) {
      const j = c * N + i, d = fg[j] - bg[j];
      x[(1 + c) * N + i] = rgb[j]; x[(4 + c) * N + i] = fill[j]; x[(7 + c) * N + i] = bg[j]; x[(10 + c) * N + i] = fg[j];
      db += Math.abs(rgb[j] - bg[j]); df += Math.abs(rgb[j] - fg[j]); dot += (rgb[j] - bg[j]) * d; len += d * d;
    }
    x[13 * N + i] = db / 3; x[14 * N + i] = df / 3;
    x[15 * N + i] = Math.min(2, Math.max(-1, dot / (len + 0.005)));
    x[16 * N + i] = depth[i]; x[17 * N + i] = depth[i] - (far[i] + 0.003 * depth[i]) / (seen[i] + 0.003);
  }
  return x;
}

// 512 px windows along one axis: [box start, core start, core end]. Halos are discarded at inner joins.
export function windows(n, halo) {
  const out = [];
  for (let start = 0; start < n;) {
    const left = Math.max(0, start - halo), end = left + TILE >= n ? n : left + TILE - halo;
    out.push([left, start, end]);
    start = end;
  }
  return out;
}

// tiles.guides: enlarge the 224 px matte and fill, after a whole-picture pass at 256 px corrects them with depth.
async function guides(rgb, depth, g, W, H, correct) {
  const S = GUIDE, x = features(shrink(rgb, 3, W, H, S, S), resize(g.alpha, 1, g.w, g.h, S, S), resize(g.fill, 3, g.w, g.h, S, S), shrink(depth, 1, W, H, S, S), S, S);
  const { shift, tint } = await correct(x), up = (v, c, w, h) => resize(v, c, w, h, W, H);
  const move = up(shift, 1, S, S), color = up(tint, 3, S, S);
  const alpha = up(g.alpha, 1, g.w, g.h).map((v, i) => {
    const o = Math.min(0.999, Math.max(0.001, v));
    return 1 / (1 + (1 - o) / o * Math.exp(-move[i]));
  });
  return { alpha, fill: up(g.fill, 3, g.w, g.h).map((v, i) => clamp01(v + color[i])) };
}

// tiles.refine: run the refiner on windows that touch the uncertain band and blend it in.
async function refine(rgb, a, fill, depth, W, H, patch, progress) {
  const N = W * H, region = new Float32Array(N), binary = a.map(v => v >= 0.5 ? 1 : 0);
  const up = morph(binary, W, H, 1, true), down = morph(binary, W, H, 1, false);
  for (let i = 0; i < N; i++) region[i] = (a[i] > 0.06 && a[i] < 0.94) || up[i] !== down[i] ? 1 : 0;
  const band = blur(morph(region, W, H, 48, true), 1, W, H, 33).map(clamp01);
  const floor = morph(a, W, H, 8, false).map(v => clamp01((v - 0.65) / 0.25));
  const alpha = a.slice(), plate = fill.slice(), tiles = [];
  for (const [y, y0, y1] of windows(H, 80)) for (const [x, x0, x1] of windows(W, 80)) {
    let any = false;
    for (let r = y0; r < y1 && !any; r++) for (let q = x0; q < x1; q++) if (band[r * W + q]) { any = true; break; }
    if (any) tiles.push({ x, y, x0, x1, y0, y1 });
  }
  for (const [n, { x, y, x0, x1, y0, y1 }] of tiles.entries()) {
    progress?.(n + 1, tiles.length);
    const w = Math.min(TILE, W - x), h = Math.min(TILE, H - y);
    const f = features(crop(rgb, 3, W, H, x, y, w, h), crop(a, 1, W, H, x, y, w, h), crop(fill, 3, W, H, x, y, w, h), crop(depth, 1, W, H, x, y, w, h), w, h);
    const out = await patch(w === TILE && h === TILE ? f : crop(f, CHANNELS, w, h, 0, 0, TILE, TILE));
    const T = TILE * TILE;
    for (let r = y0; r < y1; r++) for (let q = x0; q < x1; q++) {
      const i = r * W + q, t = (r - y) * TILE + q - x, mix = band[i];
      alpha[i] += mix * (out.alpha[t] - a[i]);
      for (let c = 0; c < 3; c++) plate[c * N + i] += mix * (out.fill[c * T + t] - fill[c * N + i]);
    }
  }
  // Where the input matches the inferred plate, keep gaps between strands open.
  for (let i = 0; i < N; i++) {
    let d = 0;
    for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(rgb[c * N + i] - plate[c * N + i]));
    alpha[i] = clamp01(Math.max(alpha[i], floor[i] * clamp01((d - 0.08) / 0.10)));
  }
  return { alpha, plate: plate.map(clamp01) };
}

// tiles.complete: carry visible colors into the holes, coarse to fine, then borrow nearby texture.
function complete(rgb, alpha, fill, W, H) {
  const N = W * H, weight = morph(alpha, W, H, 2, true).map(v => (1 - v) ** 8);
  let s = { data: new Float32Array(4 * N), w: W, h: H };
  for (let i = 0; i < N; i++) { for (let c = 0; c < 3; c++) s.data[c * N + i] = rgb[c * N + i] * weight[i]; s.data[3 * N + i] = weight[i]; }
  const levels = [];
  while (Math.min(s.w, s.h) > 2) { s = pyrDown(s.data, 4, s.w, s.h); levels.push(s); }
  if (!levels.length) return fill;
  let color = resize(fill, 3, W, H, s.w, s.h), cw = s.w, ch = s.h;
  for (const l of levels.reverse()) {
    color = resize(color, 3, cw, ch, l.w, l.h); cw = l.w; ch = l.h;
    const n = cw * ch;
    for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) color[c * n + i] = (l.data[c * n + i] + 0.04 * color[c * n + i]) / (l.data[3 * n + i] + 0.04);
  }
  const big = resize(color, 3, cw, ch, W, H), plate = new Float32Array(3 * N);
  for (let j = 0; j < 3 * N; j++) plate[j] = 0.3 * fill[j] + 0.7 * big[j];
  const smooth = blur(rgb, 3, W, H, 11), strength = morph(weight, W, H, 5, false);
  for (const [axis, offset] of [[1, 64], [0, -64], [1, -128], [0, 128]]) {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const sx = axis ? x - offset : x, sy = axis ? y : y - offset;
      if (sx < 0 || sx >= W || sy < 0 || sy >= H) continue;
      const i = y * W + x, k = sy * W + sx;
      let d = 0;
      for (let c = 0; c < 3; c++) d += Math.abs(plate[c * N + i] - smooth[c * N + k]);
      const m = clamp01(1 - 5 * d / 3) * strength[k] * 0.5;
      if (m) for (let c = 0; c < 3; c++) plate[c * N + i] += m * Math.min(0.12, Math.max(-0.12, rgb[c * N + k] - smooth[c * N + k]));
    }
  }
  return plate.map(clamp01);
}

// Median of each channel along the image's edge, as numpy does it (even count: mean of the middle two).
function borderColor(rgb, W, H) {
  const N = W * H, idx = [];
  for (let x = 0; x < W; x++) idx.push(x, (H - 1) * W + x);
  for (let y = 0; y < H; y++) idx.push(y * W, y * W + W - 1);
  const color = [0, 1, 2].map(c => {
    const v = idx.map(i => rgb[c * N + i]).sort((p, q) => p - q), m = v.length >> 1;
    return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  });
  const near = i => Math.max(...[0, 1, 2].map(c => Math.abs(rgb[c * N + i] - color[c]))) < 0.025;
  let inBorder = 0, inImage = 0;
  for (const i of idx) inBorder += near(i);
  for (let i = 0; i < N; i++) inImage += near(i);
  return { color, flat: inBorder / idx.length >= 0.98 && inImage / N >= 0.55 };
}

// tiles.decompose: one foreground (straight alpha) and what lies behind it, at full size.
// coarse(rgb) → { rgb, alpha, bg, w, h } from the 224 px pass; depth(rgb) → normalized depth map, or null without one;
// correct(18-channel 256² features) → { shift, tint }; patch(18-channel 512² features) → { alpha, fill };
// graphic(rgb, color) → alpha for nearly flat backdrops.
export async function decompose(rgb, W, H, { coarse, depth, correct, patch, graphic, progress }) {
  const N = W * H, { color, flat } = borderColor(rgb, W, H);
  let a, fill;
  if (flat) {
    a = Float32Array.from(await graphic(rgb, color));
    fill = new Float32Array(3 * N);
    for (let c = 0; c < 3; c++) fill.fill(color[c], c * N, (c + 1) * N);
  } else {
    const g = await coarse(rgb), n = g.w * g.h, small = new Float32Array(3 * n);
    for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++)
      small[c * n + i] = clamp01(g.rgb[c * n + i] + (g.bg[c * n + i] - g.rgb[c * n + i]) / Math.max(g.alpha[i], 0.001));
    const near = await depth(rgb) ?? new Float32Array(N);
    const start = await guides(rgb, near, { ...g, fill: small }, W, H, correct);
    ({ alpha: a, plate: fill } = await refine(rgb, start.alpha, start.fill, near, W, H, patch, progress));
    fill = complete(rgb, a, fill, W, H);
    // Raise opacity where the estimated background cannot explain a source channel.
    for (let i = 0; i < N; i++) {
      let lower = 0;
      for (let c = 0; c < 3; c++) {
        const p = rgb[c * N + i], f = fill[c * N + i];
        lower = Math.max(lower, (p - f) / Math.max(1 - f, 0.001), (f - p) / Math.max(f, 0.001));
      }
      a[i] = Math.max(a[i], lower * Math.min(1, a[i] * 3));
    }
  }
  // Enforce a feasible straight-alpha pair even when the predicted fill is wrong.
  const fg = new Float32Array(3 * N), bg = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    const t = a[i];
    for (let c = 0; c < 3; c++) {
      const j = c * N + i, p = rgb[j];
      let b = flat ? fill[j] : p + Math.min(1, 4 * t) * (fill[j] - p);
      fg[j] = clamp01(b + (p - b) / Math.max(t, 1e-6));
      if (t < 0.99999) b = (p - t * fg[j]) / Math.max(1 - t, 1e-6);
      bg[j] = clamp01(b);
    }
  }
  return { alpha: a, fg, bg, flat };
}

// separate.py's stop rules for one pass. Returns the grown support, or null to stop.
export function keepPass(alpha, flat, previous) {
  const N = alpha.length, support = new Uint8Array(N);
  let strong = 0, faint = 0, peak = 0, count = 0, exposed = 0;
  for (let i = 0; i < N; i++) {
    const v = alpha[i];
    if (v > 0.65) strong++;
    if (v > 0.08) faint++;
    if (v > peak) peak = v;
    if (v > 0.5) { support[i] = 1; count++; if (!previous || !previous[i]) exposed++; }
  }
  if (flat ? faint < 3 || peak <= 0.12 : strong / N < 0.008) return null;
  if (previous && exposed < 0.28 * count) return null;
  if (previous) for (let i = 0; i < N; i++) support[i] |= previous[i];
  return support;
}

// ---------- LaMa fill behind a lifted subject (port of separate.py lama_fill) ----------
// LaMa (Carve/LaMa-ONNX lama_fp32.onnx) is fixed at 512 x 512: image 0..1, mask 1 = hole, output 0..255.
export const FILL = 512;

function cut(src, c, W, H, { x, y, w, h }) {
  const out = new Float32Array(c * w * h);
  for (let k = 0; k < c; k++) for (let r = 0; r < h; r++)
    out.set(src.subarray(k * W * H + (y + r) * W + x, k * W * H + (y + r) * W + x + w), k * w * h + r * w);
  return out;
}

// Where to repaint: alpha ramped from .3 to .7, grown by 1% of the long edge so the halo goes too,
// and a crop of at least 512 px around it. Null when nothing is covered.
export function fillPlan(alpha, W, H) {
  const weight = morph(alpha.map(a => clamp01((a - 0.3) / 0.4)), W, H, Math.max(1, Math.round(0.01 * Math.max(W, H))), true);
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
