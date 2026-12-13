# Unlimited-SVG (`unlimitedsvg`)

The first **vectorizer** backend: one raster image in, one SVG out, no prompt. Served by
`POST /images/vectorizations` (see [API.md](../API.md)); listed only for `GET /backends?media=vector|all`.

- Model: [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG), revision
  `b639846504cd82058351bd2db65da17c4a848b6c`, **MIT**. A DeepSeek-OCR fine-tune: SAM ViT-B + CLIP-L vision
  tower, MoE language model (64 routed experts, top-6), 3.34B parameters, one 6.7 GB bf16 safetensors.
- Backend id / class: `unlimitedsvg` in `app/backends/vector/unlimitedsvg.py`; runtime in
  `app/backends/vector/unlimited_svg/` (vendored, patched; see its `PATCHES.md`).
- Weights go in `models/unlimited-svg/` (gitignored): `config.json`, `tokenizer.json`, `model*.safetensors`.
  Fetch them with `.venv/bin/python scripts/download_unlimitedsvg.py` (pinned revision, ~6.7 GB). The repo's own
  `*.py` files are not downloaded: the backend only runs the vendored copy. Loading from exactly the files the script
  fetches was checked.
- bf16 only (no GGUF exists; the user accepted bf16 for this model, 4-bit is the project default otherwise).

## Behaviour

- The prompt is fixed (`<image> SVG:`). The image is EXIF-rotated, flattened onto white, padded to 2048x2048
  (gray 127) and decoded greedily by default. The model writes a 1024x1024 viewBox of the *padded square* with
  a full-canvas white background path; the backend crops the viewBox back to the source aspect ratio and sets
  `width`/`height` to the source size (1000x600 becomes `viewBox="0 205 1024 614.5"`). Transparent inputs come
  back on white.
- Output is **untrusted model output**: `svgtools.sanitize_svg` (allowlist, no script/foreignObject/images/
  animation/event handlers/external refs/DOCTYPE) runs in the backend, and the route sanitizes again before
  responding. The PNG preview is rendered with `resvg-py` (a self-contained wheel; new dependency).
- Limits (config `backends.unlimitedsvg`): `max_new_tokens` (256..30000), `max_seconds`, `temperature` (0..1).
  A reply cut off by either limit is a 422, never a partial SVG. Cancellation and progress work per token
  (progress is an upper bound: decoding stops when the SVG closes).
- **Do not set it as the top-level `backend:`**: it cannot generate images. If someone does, only the UI's
  "default" label is affected (image routes answer 400 with a pointer to the right route).
- `extract_svg` takes the first `<svg>...</svg>`; a nested `<svg>` is cut at the inner close and fails cleanly as
  malformed XML (422).

## Measured (RTX 4090, greedy, one run per image, my own synthetic inputs)

| Input          | Time  | Tokens | Result                                                                  |
| -------------- | ----- | ------ | ----------------------------------------------------------------------- |
| logo           | 7 s   | 617    | near-perfect, text kept as `<text>`                                     |
| icon           | 2.4 s |        | near-perfect                                                            |
| diagram        | 6 s   |        | right structure and labels, 20-60 px geometry drift                     |
| chart          | 5.6 s |        | right structure and labels, baseline off                                |
| UI screenshot  | 21 s  | 2.2k   | roughly right, text misplaced                                           |
| photograph     | 113 s | 12k    | stylized reinterpretation, not faithful                                 |

Peak VRAM is a fixed **12.67 GiB** (the 2048x2048 vision pass does not depend on the input), decode ~107 tokens/s,
load ~4 s from page cache. Expect logos/icons to be good and photographs to be poor and slow.

## Why the model code is vendored and patched

The upstream remote code needs transformers 4.46.3; this project pins 5.17. Instead of a second venv or child
process, the code is vendored and ported. Every change is listed in `PATCHES.md`; the hazards worth knowing for
any similar port (all of them silent or misleading, not import errors):

1. Config subclasses become dataclasses in 5.x: an empty subclass loses all parent defaults.
2. Models are built on the meta device: buffers missing from the checkpoint come back as uninitialised memory.
3. `generate()` passes full-length `position_ids` and an empty `DynamicCache` is falsy.
4. `get_max_length()` needs an index on an empty `DynamicCache` (`get_max_length(0)`; -1 = unbounded).
5. RoPE `inv_freq` must be computed on the CPU: CUDA `pow` differs by one ulp and MoE routing amplified that to
   ~3% token disagreement.
6. Upstream `infer()` called `disable_torch_init()` (a process-wide monkeypatch; removed) and `eval()`ed model
   output on the `save_results` path (deleted).

`tests/test_unlimitedsvg_runtime.py` guards these on tiny CPU models. After any transformers bump, re-check on a GPU:
raw output of the six reference images against an older stack. Teacher-forced agreement must count only strict
disagreements (forced-token logit below the max): bf16 logits tie exactly often.

## Unverified

- Quality on real-world inputs, sampling (`temperature > 0`), and any comparison with vtracer/potrace: not done.
- The unit/API tests use fakes. The real model was verified through `runtime.load` and `execute()` on a GPU; see the
  smoke-test status in the project notes for the real HTTP route.
- The web UI (vectorize form, inline SVG result, compare, zoom, copy, SVG download) was driven in headless Chrome, with the vectorization response mocked in the final run; it has jsdom component tests but no browser test suite.

## Live preview while it generates

The progress endpoint carries `partial_svg`, the SVG drawn so far. `ProgressTracker` (a logits processor) decodes the
generated tokens every 32 steps; `svgtools.close_partial_svg` cuts the text at the last complete tag (quote-aware, so a
`>` inside an attribute value is safe), closes the open elements, and the usual sanitizer and viewBox crop run on the
result. The UI polls every 400 ms and `LiveSvg` draws the latest snapshot in the generating panel. Measured on the
real model: ~50 snapshots for a 2.2k-token screenshot, every one well-formed, no measurable slowdown (21.3 s vs 21 s
without). It is also a good reason to cancel early: a photograph takes ~2 minutes and often goes off track.
The model paints in document order, so early frames are mostly the white background.

## Web UI: the result is an inline `<svg>`

`ResultGrid` renders the SVG as a real `<svg>` element (not the PNG preview), so it stays sharp at any zoom. Inline
SVG shares the page, so `frontend/src/lib/svg-inline.js` prepares it first, as defense in depth behind the
server's sanitizer: it refuses any SVG containing `<style>` (a global leak; the UI falls back to the PNG preview
`<img>`), strips scripts/handlers/non-fragment links, scopes every `id` and its references per result, and clips
the content to the viewBox (browsers clip to the element box, so out-of-picture content would otherwise show in the
letterbox bands). Holding `z` still shows the original; `copy` / Ctrl+C rasterizes the original SVG to a canvas at the
current zoom and writes a PNG to the clipboard.
