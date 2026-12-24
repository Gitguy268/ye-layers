<div align="center">

# YE LAYERS

Pick a Kanye West / Ye album or single and its cover splits apart into a 3D stack of layers.

[Live site](https://gitguy268.github.io/ye-layers/) · [Vercel mirror](https://gitguy268-ye-layers.vercel.app) · [How it works](#how-it-works) · [Install](#install) · [Tested](#tested)

![MIT](https://img.shields.io/badge/license-MIT-black) ![no build step](https://img.shields.io/badge/build-none-black) ![three.js 0.187](https://img.shields.io/badge/three.js-0.187-black) ![runs in the browser](https://img.shields.io/badge/runs-in%20the%20browser-black)

<img src="docs/viewer.jpg" alt="A test picture split into five depth layers, shown at an angle with thin frames around each layer" width="900">

</div>

The covers in these screenshots are an original test picture. The real site shows the actual album art, which is loaded from Apple's iTunes CDN while you browse and is never stored in this repository.

## What it does

- A grid of 16 albums (The College Dropout to Bully) and 18 solo singles, in a plain, quiet layout inspired by yeezy.com.
- Click a cover: it opens flat, then pulls apart into layers while the camera turns to a three-quarter view. Drag to orbit, scroll to zoom.
- DEPTH splits by distance from the camera, using Depth Anything V2 Small running in your browser (WebGPU, or WebAssembly as a fallback). The model is 25 to 50 MB depending on the backend and downloads once. A color split shows in the meantime.
- COLOR splits by color like a screen print (k-means in Lab space). It is instant.
- AI LAYERS lifts subjects off the cover one at a time with [Photo-Layer-3-TileRefine](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine): [Photo-Layer-2](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2) finds each subject, a small network corrects that mask with the depth map, and a refiner redraws its edges at full size, so hair, strands and lettering keep their gaps. It fills in the background behind them, so each layer is a whole picture instead of a cut-out. It runs in your browser on WebAssembly and downloads 38 MB once, plus the depth model that DEPTH uses. If the depth model cannot load, AI LAYERS works without it. It stops when there is no new subject (up to 4 subjects plus the background). Covers with a flat backdrop come out as one artwork layer on that color.
- FILL appears next to AI LAYERS. Turn it on and [LaMa](https://github.com/advimman/lama) repaints the hole behind each lifted subject, so the layers behind are sharper than the model's own 224 px fill. It downloads 208 MB the first time a subject is lifted and takes about 10 s per layer in a background worker.
- UPSCALE redraws the cover before it is split: it is shrunk to 300 px and grown back to 1200 px by [LvW-CoverSR](https://huggingface.co/Lucasgitguy-co/LvW-CoverSR), a 1.1 MB model in `models/`, so JPEG blocks and noise in the cover do not turn into ragged layer edges. It is off by default and takes under a second on WebGPU (WebAssembly is the fallback). It works with DEPTH, COLOR and AI LAYERS.
- 2 to 8 layers, a spread slider, arrow keys to step through covers, Esc to close. Each cover has its own link (`#<itunes id>`).
- Follows the system light or dark setting, works on phones, and does not animate when reduced motion is on.

<p align="center"><img src="docs/phone.jpg" alt="The grid on a phone, two columns" width="260"></p>

## How it works

<details>
<summary>The split</summary>

1. The cover is drawn to a canvas and read back as pixels. Apple's CDN sends `Access-Control-Allow-Origin: *`, so that is allowed. With UPSCALE on, that canvas is first scaled to 300 px and run through `models/lvw-coversr-x4-fp16.onnx` (onnxruntime-web, WebGPU or WebAssembly), and the 1200 px result is what the next steps split.
2. COLOR: k-means++ with a fixed seed, so a cover always splits the same way. The largest cluster becomes the back layer.
3. DEPTH: the depth map is cut into bands of equal area, so every layer gets about the same number of pixels. The farthest band is at the back.
4. AI LAYERS follows Photo-Layer-3's `separate.py` and `tiles.py`. The cover goes into Photo-Layer-2 at 224 px. The depth map is made from the same picture, again for every subject. `models/photo-layer-3-guide.onnx` (3.9 MB) looks at the whole cover at 256 px with its depth and corrects the matte and the guessed hidden colors, which are then scaled to 1024 px. The refiner (`models/photo-layer-3-tile.onnx`, 0.8 MB) runs on 512 px windows that touch the uncertain edge, up to 9 per pass, and the hole is filled from nearby visible color and texture. The subject becomes a layer. This repeats until less than 0.8% of the picture is subject, or until a new matte is mostly area that is already peeled. If the cover's edge is one flat color, its full-size artwork matte (`graphic.onnx`) gives one layer instead. With FILL on, each hole also goes to LaMa: a crop of at least 512 px around the matte, grown by 1% so the halo goes too, then blended back in. This is the same step as `separate.py --fill lama` in Photo-Layer-2.
5. COLOR and DEPTH layers are the full cover with a mask applied, the mask edge blurred by about a pixel, on a plane in three.js with a hairline frame.

All pixel code is in `layers.js`, with tests in `test/layers.test.mjs`.

</details>

<details>
<summary>The catalog</summary>

`catalog.js` lists iTunes collection IDs. One call to the iTunes lookup API returns the artwork URL and year for all of them. Singles that reuse an album cover (Hurricane, Life of the Party) are left out. An ID that stops resolving is hidden, so you never see a broken tile.

</details>

## Install

There is no build step. On macOS, double-click `start.command`, which serves the folder on http://localhost:8794 and opens it. Anywhere else:

```sh
git clone https://github.com/Gitguy268/ye-layers
cd ye-layers
python3 -m http.server 8794 --bind 127.0.0.1
```

Opening `index.html` straight from the file browser does not work, because browsers block module scripts on `file://`. The page says so when you try.

Run the tests with `node test/layers.test.mjs`.

## Tested

| What | Result |
|---|---|
| `node test/layers.test.mjs` | passes |
| Chromium 1440×900: grid shows 16 albums and 18 singles | yes |
| DEPTH on WebGPU, two covers and the test picture | 5 layers each, no console errors |
| COLOR | 5 layers, instant |
| Photo-Layer-2 ONNX against PyTorch | largest difference 5e-5 |
| Photo-Layer-3 guide correction and refiner ONNX against PyTorch | largest difference 2e-5 and 3e-6 |
| AI LAYERS port against Photo-Layer-3's `tiles.decompose` (640×640 photo, same guide, depth and network outputs) | mean alpha difference 4e-10, largest color difference 4e-3 |
| AI LAYERS, headless Brave, the model's strand and lettering examples | 2 layers each in 15 s and 16 s including the depth download, against 9 s each with Photo-Layer-3 v1.0; no console errors |
| AI LAYERS on a close-up photo of a lion | 3 layers in 21 s; the lion comes out partly see-through |
| AI LAYERS with the depth model blocked, strand example | 3 layers, a warning in the console, no page errors |
| AI LAYERS + FILL, strand example | 3 layers in 58 s including the LaMa download, no console errors |
| AI LAYERS + UPSCALE, strand example | 2 layers, no console errors |
| AI LAYERS on a flat test picture | 2 layers in 4 s, refiner not run |
| AI LAYERS + FILL on a flat test picture | 2 layers in 1 s, LaMa not downloaded |
| UPSCALE on a synthetic test cover, Playwright Chromium WebGPU | COLOR 5 layers in 0.7 to 0.9 s, DEPTH 5 layers in 2.3 to 3.2 s, AI LAYERS 2 layers in 5.2 s, turns off cleanly, no console errors |
| Phone 390×844 | two columns, no sideways scroll, viewer fits |
| Esc, arrow keys, links per cover | work |

Not tested: UPSCALE on the WebAssembly fallback, Safari, Firefox, the WebAssembly fallback for depth on a machine without WebGPU, and real phones.

## Credits

[three.js](https://github.com/mrdoob/three.js) (MIT), [transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0) and [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) (Apache-2.0), [ONNX Runtime Web](https://onnxruntime.ai) (MIT) and [Photo-Layer-2](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2) (Apache-2.0, with parts of Depth Anything 3 Small), [Photo-Layer-3-TileRefine](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine) (Apache-2.0, guide correction and refiner bundled in `models/`), [LvW-CoverSR](https://huggingface.co/Lucasgitguy-co/LvW-CoverSR) (BSD-3-Clause, bundled in `models/`) and [LaMa](https://huggingface.co/Carve/LaMa-ONNX) (Apache-2.0). Details in [NOTICE](NOTICE).

## License

The code is MIT, see [LICENSE](LICENSE). Cover art belongs to its owners and is not covered by that licence. This is a fan project and is not affiliated with Ye, YEEZY or Apple.
