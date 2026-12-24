import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ALBUMS, SINGLES } from './catalog.js';
import { colorLabels, depthLabels, masks, toPlanar, toRGBA, decompose, keepPass, shrink, resize as scale, normalizeDepth, TILE, GUIDE, CHANNELS, fillPlan, fillInput, fillPaste, FILL } from './layers.js';

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm';
const MODEL = 'onnx-community/depth-anything-v2-small';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const PEEL = 'https://huggingface.co/Lucasgitguy-co/Photo-Layer-2/resolve/ff7a5135347f8b187d703a2fe9f6570fba00dd2e/onnx/';
// Photo-Layer-3-TileRefine 2.0 (Apache-2.0): Photo-Layer-2 above finds the subject, GUIDE_NET corrects it with depth, REFINE redraws the edges.
const GUIDE_NET = new URL('./models/photo-layer-3-guide.onnx', import.meta.url).href;
const REFINE = new URL('./models/photo-layer-3-tile.onnx', import.meta.url).href;
// LaMa big-lama (Apache-2.0), Carve-Photos' ONNX export, pinned. 208 MB, only loaded when FILL is on.
const LAMA = 'https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx';
// LvW-CoverSR (BSD-3-Clause, from Real-ESRGAN): UPSCALE redraws the cover from 300 px at 1200 px before the split.
const COVERSR = new URL('./models/lvw-coversr-x4-fp16.onnx', import.meta.url).href;
const SIZE = 1024; // texture size of every plane
const $ = s => document.querySelector(s);
const art = (url, px) => url.replace(/\/\d+x\d+bb\.(jpg|png)$/, `/${px}x${px}bb.jpg`);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

const lists = { albums: ALBUMS, singles: SINGLES };
const info = new Map(); // id → { url, year }
let tab = 'albums';

// ---------- index ----------
async function loadCatalog() {
  const ids = [...ALBUMS, ...SINGLES].map(([id]) => id).join(',');
  try {
    const res = await fetch(`https://itunes.apple.com/lookup?id=${ids}&country=us`);
    for (const r of (await res.json()).results) {
      if (r.artworkUrl100) info.set(r.collectionId, { url: r.artworkUrl100, year: r.releaseDate.slice(0, 4) });
    }
  } catch {
    $('#note').textContent = "COULD NOT REACH APPLE'S CATALOG. CHECK YOUR CONNECTION AND RELOAD.";
  }
  renderGrid();
  route();
}

const visible = () => lists[tab].filter(([id]) => info.has(id));

function renderGrid() {
  $('#grid').replaceChildren(...visible().map(([id, name]) => {
    const li = document.createElement('li');
    li.innerHTML = `<button><div class="cover"><img loading="lazy" alt=""></div><div class="meta"><span></span><span></span></div></button>`;
    const img = li.querySelector('img');
    img.src = art(info.get(id).url, 600);
    img.alt = `Cover of ${name}`;
    li.querySelectorAll('.meta span')[0].textContent = name;
    li.querySelectorAll('.meta span')[1].textContent = info.get(id).year;
    li.querySelector('button').onclick = () => { location.hash = id; };
    return li;
  }));
}

document.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => {
  tab = b.dataset.tab;
  document.querySelectorAll('[data-tab]').forEach(x => x.setAttribute('aria-selected', x === b));
  renderGrid();
});

// ---------- viewer ----------
const canvas = $('#stage');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.enablePan = false;
controls.minDistance = 1.6;
controls.maxDistance = 7;
const stack = new THREE.Group();
scene.add(stack);

const FRONT = new THREE.Vector3(0, 0, 4.4), ANGLE = new THREE.Vector3(2.3, 0.85, 3.6);
const state = { id: 0, name: '', mode: 'depth', fill: false, upscale: false, k: 5, spread: 0.55, shown: 0, glide: false, token: 0, img: null, cover: null };
const labelCache = new Map(); // `${src}|${mode}|${k}` → { labels, w, h }
const depthCache = new Map(); // src → { data, w, h }
const peelCache = new Map(); // `${src}|${k}|${fill}` → [canvas]
const upCache = new Map(); // id → upscaled canvas
let depthPipe = null, peelModels = null, fillModel = null, coverSR = null;
const src = () => `${state.id}${state.upscale ? 'u' : ''}`; // cache key of the picture being split

const status = t => { $('#status').textContent = t; };

function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  // keep the whole cover in frame on tall phone screens
  camera.fov = w < h ? 32 * Math.min(1.9, h / w * 0.85) : 32;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);

function loadImage(src) {
  return new Promise((ok, fail) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => ok(img);
    img.onerror = () => fail(new Error('image failed'));
    img.src = src;
  });
}

function pixels(img, size) {
  const c = new OffscreenCanvas(size, size), ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, size, size);
  return ctx.getImageData(0, 0, size, size).data;
}

const toCanvas = rgba => {
  const c = document.createElement('canvas');
  c.width = c.height = Math.sqrt(rgba.length / 4);
  c.getContext('2d').putImageData(new ImageData(rgba, c.width, c.height), 0, 0);
  return c;
};

async function depthModel() {
  depthPipe ??= (async () => {
    const { pipeline } = await import(TRANSFORMERS);
    const progress_callback = p => {
      if (p.status === 'progress' && p.file?.endsWith('.onnx') && state.mode !== 'color') status(`LOADING DEPTH ${Math.round(p.progress)}%`);
    };
    if (navigator.gpu) {
      try { return await pipeline('depth-estimation', MODEL, { device: 'webgpu', dtype: 'fp16', progress_callback }); } catch {}
    }
    return pipeline('depth-estimation', MODEL, { device: 'wasm', dtype: 'q8', progress_callback });
  })();
  try { return await depthPipe; } catch (e) { depthPipe = null; throw e; }
}

async function depthMap(id, input) {
  if (depthCache.has(id)) return depthCache.get(id);
  const pipe = await depthModel();
  if (state.mode === 'depth') status('READING DEPTH');
  const { depth } = await pipe(input);
  const d = { data: depth.data, w: depth.width, h: depth.height };
  depthCache.set(id, d);
  return d;
}

// Model files are fetched with progress; Photo-Layer-2 is 33 MB.
async function download(url, size, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model ${res.status}`);
  const total = Number(res.headers.get('content-length')) || size, parts = [];
  let got = 0;
  for (const reader = res.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (state.mode === 'peel') status(`LOADING ${label} ${Math.min(99, Math.round(got / total * 100))}%`);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function loadPeel() {
  const ort = await import(ORT + 'ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = ORT;
  // A worker keeps the page responsive during LaMa (~10 s a layer). It takes over input buffers, so arrays used again go in as copies.
  ort.env.wasm.proxy = true;
  const bytes = await download(PEEL + 'model.onnx', 33148856, 'AI LAYERS');
  const [model, graphic, guide, tile] = await Promise.all([bytes, PEEL + 'graphic.onnx', GUIDE_NET, REFINE].map(m => ort.InferenceSession.create(m)));
  return { ort, model, graphic, guide, tile };
}

async function loadFill(ort) {
  fillModel ??= download(LAMA, 208044816, 'FILL').then(bytes => ort.InferenceSession.create(bytes));
  try { return await fillModel; } catch (e) { fillModel = null; throw e; }
}

// UPSCALE: the cover drawn at 300 px goes through LvW-CoverSR and comes back at 1200 px with JPEG blocks and
// noise gone, so COLOR finds cleaner flat areas. WebGPU when there is one, else WebAssembly.
async function upscaled(img) {
  if (upCache.has(state.id)) return upCache.get(state.id);
  coverSR ??= (async () => {
    const ort = await import(ORT + 'ort.webgpu.min.mjs');
    ort.env.wasm.wasmPaths = ORT;
    return { ort, s: await ort.InferenceSession.create(COVERSR, { executionProviders: navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'] }) };
  })();
  let m;
  try { m = await coverSR; } catch (e) { coverSR = null; throw e; }
  const n = 300, input = toPlanar(pixels(img, n));
  const { output } = await m.s.run({ input: new m.ort.Tensor('float32', input, [1, 3, n, n]) });
  const out = toCanvas(toRGBA(output.data));
  upCache.set(state.id, out);
  return out;
}

async function setSource() {
  state.img = state.upscale ? await upscaled(state.cover) : state.cover;
}

// Photo-Layer-3's separate.py: peel up to `most` subjects off the cover, back plate first.
// With `fill`, LaMa repaints the hole each subject leaves before the next one is peeled.
async function peelLayers(img, most, fill) {
  peelModels ??= loadPeel();
  let m;
  try { m = await peelModels; } catch (e) { peelModels = null; throw e; }
  if (state.mode === 'peel') status('PEELING');
  const { ort, model, graphic, guide, tile } = m;
  const tensor = (data, dims) => new ort.Tensor('float32', data, dims);
  const parts = {
    async coarse(rgb) {
      const small = shrink(rgb, 3, SIZE, SIZE, 224, 224);
      const out = await model.run({ image: tensor(small.slice(), [1, 3, 224, 224]) });
      return { rgb: small, alpha: out.logits.data.map(z => 1 / (1 + Math.exp(-z))), bg: out.background.data, w: 224, h: 224 };
    },
    // Each pass reads the depth of what is left. The networks also trained without depth, so a failed download only costs quality.
    async depth(rgb) {
      try {
        const { predicted_depth: d } = await (await depthModel())(toCanvas(toRGBA(rgb))), [h, w] = d.dims.slice(-2);
        return scale(normalizeDepth(d.data), 1, w, h, SIZE, SIZE);
      } catch (e) {
        console.warn('AI LAYERS without depth', e);
        return null;
      }
    },
    async correct(x) {
      const out = await guide.run({ features: tensor(x, [1, CHANNELS, GUIDE, GUIDE]) });
      return { shift: out.shift.data, tint: out.tint.data };
    },
    async patch(x) {
      const out = await tile.run({ features: tensor(x, [1, CHANNELS, TILE, TILE]) });
      return { alpha: out.alpha.data, fill: out.fill.data };
    },
    async graphic(rgb, color) {
      return (await graphic.run({ tile: tensor(rgb.slice(), [1, 3, SIZE, SIZE]), plate: tensor(Float32Array.from(color), [1, 3, 1, 1]) })).alpha.data;
    },
    progress: (i, n) => { if (state.mode === 'peel') status(`REFINING ${i}/${n}`); },
  };
  let current = toPlanar(pixels(img, SIZE)), previous = null;
  const fronts = [];
  for (let i = 0; i < most; i++) {
    const { alpha, fg, bg, flat } = await decompose(current, SIZE, SIZE, parts);
    previous = keepPass(alpha, flat, previous);
    if (!previous) break;
    fronts.push(toRGBA(fg, alpha));
    current = toPlanar(toRGBA(bg)); // the CLI saves each plate as 8-bit before the next pass
    if (flat) break;
    const plan = fill && fillPlan(alpha, SIZE, SIZE);
    if (plan) {
      const lama = await loadFill(ort);
      if (state.mode === 'peel') status('FILLING');
      const { image, mask } = fillInput(current, plan, SIZE, SIZE);
      const out = await lama.run({ image: tensor(image, [1, 3, FILL, FILL]), mask: tensor(mask, [1, 1, FILL, FILL]) });
      current = fillPaste(current, out.output.data, plan, SIZE, SIZE);
    }
  }
  return [toRGBA(current), ...fronts.reverse()].map(toCanvas);
}

const peelKey = () => `${src()}|${Math.min(4, state.k - 1)}|${state.fill}`; // at most 4 subjects, so k > 5 is the same stack

async function peelFor() {
  const key = peelKey(), img = state.img;
  if (!peelCache.has(key)) peelCache.set(key, await peelLayers(img, Math.min(4, state.k - 1), state.fill));
  return peelCache.get(key);
}

async function labelsFor(mode) {
  const key = `${src()}|${mode}|${state.k}`;
  if (labelCache.has(key)) return labelCache.get(key);
  let out;
  if (mode === 'color') {
    out = { labels: colorLabels(pixels(state.img, 384), state.k), w: 384, h: 384 };
  } else {
    const d = await depthMap(src(), state.upscale ? state.img : art(info.get(state.id).url, 512));
    out = { labels: depthLabels(d.data, state.k), w: d.w, h: d.h };
  }
  labelCache.set(key, out);
  return out;
}

function clearStack() {
  for (const o of [...stack.children]) {
    stack.remove(o);
    o.traverse(m => { m.geometry?.dispose(); m.material?.map?.dispose(); m.material?.dispose(); });
  }
}

// Label masks cut out of the cover → one canvas per layer.
function maskCanvases({ labels, w, h }) {
  return masks(labels, state.k).map(rgba => {
    const m = new OffscreenCanvas(w, h);
    m.getContext('2d').putImageData(new ImageData(rgba, w, h), 0, 0);
    const c = document.createElement('canvas');
    c.width = c.height = SIZE;
    const ctx = c.getContext('2d');
    ctx.drawImage(state.img, 0, 0, SIZE, SIZE);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.filter = 'blur(1.2px)'; // feather mask edges
    ctx.drawImage(m, 0, 0, SIZE, SIZE);
    return c;
  });
}

function buildStack(canvases) {
  clearStack();
  const line = getComputedStyle(document.body).color;
  canvases.forEach((c, i) => {
    const map = new THREE.CanvasTexture(c);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const geo = new THREE.PlaneGeometry(1.4, 1.4);
    const plane = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
    plane.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: line, transparent: true, opacity: 0.22 })));
    plane.userData.i = i;
    stack.add(plane);
  });
  $('#count').textContent = canvases.length;
}

async function show() {
  const token = ++state.token;
  const want = state.mode;
  const name = want === 'peel' ? (state.fill ? 'AI LAYERS + FILL' : 'AI LAYERS') : want.toUpperCase();
  const ready = want === 'peel' ? peelCache.has(peelKey()) : labelCache.has(`${src()}|${want}|${state.k}`);
  if (want !== 'color' && !ready) {
    buildStack(maskCanvases(await labelsFor('color'))); // instant preview while the model works
    status('COLOR PREVIEW');
  }
  try {
    const canvases = want === 'peel' ? await peelFor() : maskCanvases(await labelsFor(want));
    if (token !== state.token) return;
    buildStack(canvases);
    status(`${name} · ${canvases.length} LAYERS`);
  } catch (e) {
    if (token !== state.token) return;
    console.warn(e);
    status(`${name} UNAVAILABLE HERE · SHOWING COLOR`);
  }
}

async function open(id) {
  const item = [...ALBUMS, ...SINGLES].find(([x]) => x === id);
  if (!item || !info.has(id)) return close();
  tab = ALBUMS.includes(item) ? 'albums' : 'singles';
  Object.assign(state, { id, name: item[1], shown: 0, glide: !reduced });
  $('#viewer').hidden = false;
  document.body.style.overflow = 'hidden';
  $('#title').textContent = `${item[1]} — ${info.get(id).year}`;
  status('LOADING');
  clearStack();
  renderer.setClearColor(getComputedStyle(document.body).backgroundColor);
  camera.position.copy(reduced ? ANGLE : FRONT);
  controls.target.set(0, 0, 0);
  resize();
  renderer.setAnimationLoop(frame);
  const token = ++state.token;
  try {
    const img = await loadImage(art(info.get(id).url, 1200));
    if (token !== state.token) return;
    state.cover = img;
    if (state.upscale) status('UPSCALING');
    await setSource();
    if (token !== state.token) return;
    await show();
  } catch {
    if (token === state.token) status('COVER FAILED TO LOAD');
  }
}

function close() {
  $('#viewer').hidden = true;
  document.body.style.overflow = '';
  renderer.setAnimationLoop(null);
  clearStack();
  state.id = 0;
  state.token++;
}

function frame() {
  state.shown += (state.spread - state.shown) * (reduced ? 1 : 0.06);
  const n = stack.children.length, depth = state.shown * 1.3;
  for (const p of stack.children) p.position.z = n > 1 ? (p.userData.i / (n - 1) - 0.5) * depth : 0;
  if (state.glide) {
    camera.position.lerp(ANGLE, 0.035);
    if (camera.position.distanceTo(ANGLE) < 0.01) state.glide = false;
  }
  controls.update();
  renderer.render(scene, camera);
}
controls.addEventListener('start', () => { state.glide = false; });

function step(dir) {
  const list = visible(), i = list.findIndex(([id]) => id === state.id);
  location.hash = list[(i + dir + list.length) % list.length][0];
}

function route() {
  const id = Number(location.hash.slice(1));
  if (id && info.size) open(id); else if (state.id) close();
}
addEventListener('hashchange', route);

document.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => {
  state.mode = b.dataset.mode;
  document.querySelectorAll('[data-mode]').forEach(x => x.setAttribute('aria-pressed', x === b));
  $('#fill').hidden = state.mode !== 'peel';
  if (state.img) show();
});
$('#fill').onclick = () => {
  state.fill = !state.fill;
  $('#fill').setAttribute('aria-pressed', state.fill);
  if (state.img) show();
};
$('#upscale').onclick = async () => {
  state.upscale = !state.upscale;
  $('#upscale').setAttribute('aria-pressed', state.upscale);
  if (!state.cover) return;
  const token = ++state.token;
  if (state.upscale) status('UPSCALING');
  try {
    await setSource();
  } catch (e) {
    console.warn(e);
    state.upscale = false;
    $('#upscale').setAttribute('aria-pressed', false);
    await setSource();
    if (token === state.token) status('UPSCALE UNAVAILABLE HERE');
    return;
  }
  if (token === state.token) show();
};
const setK = k => { state.k = Math.max(2, Math.min(8, k)); if (state.img) show(); };
$('#less').onclick = () => setK(state.k - 1);
$('#more').onclick = () => setK(state.k + 1);
$('#spread').oninput = e => { state.spread = Number(e.target.value); };
$('#close').onclick = () => { location.hash = ''; };
$('#prev').onclick = () => step(-1);
$('#next').onclick = () => step(1);
addEventListener('keydown', e => {
  if ($('#viewer').hidden || e.target.tagName === 'INPUT') return;
  if (e.key === 'Escape') location.hash = '';
  if (e.key === 'ArrowLeft') step(-1);
  if (e.key === 'ArrowRight') step(1);
});

loadCatalog();
