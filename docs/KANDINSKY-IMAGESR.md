# Kandinsky-ImageSR-2.0 (`kandinskyimagesr`)

The first **upscaler** backend: one image in, one larger (or cleaner) image out, no
prompt. Served by `POST /images/upscales`; see the README for the request shape.

- Model: [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0),
  pinned to revision `3dd0e6aefb1e86b2af95f01f0599195d68e610cd`.
- Licence: transformer and runtime **MIT**; bundled VAE **Apache-2.0** (it is FLUX.1-schnell's).
  No territory or hosting restrictions were found on the model card.
- Backend id / class: `kandinskyimagesr` in `app/backends/upscale/kandinskyimagesr.py`.

## How it works

One-step flow correction, not iterative sampling. Each tile is bicubic-resized to
1024 px, VAE-encoded, the baked DiT predicts a correction applied once at a fixed
timestep (`latent - t * prediction`), and the VAE decodes it. Tiles overlap 25% and
are blended with a Hann window. The text conditioning is baked into the weights
(zero text), so there is no prompt, CFG, scheduler, seed or step count; output is
deterministic. `upscale_factor` picks the tile geometry (x4 uses 256 px source
tiles, so ~16x the tiles of x1 per pixel of source) and `creativity` 0-8 picks
one of nine calibrated timesteps per factor (higher = more invented detail, less
fidelity). Presets and defaults match the model card (x1 0.05, x2 0.15, x4 0.244 at
creativity 4).

## Runtime is vendored, not installed

Upstream ships the pipeline as a wheel (`kandinsky-image-sr`) hosted in the GGUF
repo. We do **not** install it: it requires `transformers>=5.20` (this project
pins 5.17) and we would rather own ~550 lines than bump a core dependency for every
backend. `app/backends/upscale/kandinsky_sr/`:

| File | Origin |
| ---- | ------ |
| `transformer.py`, `tiling.py`, `imageio.py` | Unmodified from wheel 1.1.1 (header notes the one relative-import edit) |
| `pipeline.py` | Trimmed rewrite of upstream's pipeline: same numerics, but a plain class that loads from a local bundle, reports per-tile progress/cancellation, and drops the multi-GPU, `torch.compile` and legacy-x1 paths |
| `LICENSE` | Upstream MIT licence |

It builds on `Kandinsky5*` classes in the pinned Diffusers source (`transformer_kandinsky.py`).
If the Diffusers pin moves, re-run the smoke test below. Upstream updates are not
tracked; diff against a newer wheel by hand if you want them.

## Weights

```bash
.venv/bin/python scripts/download_kandinsky_imagesr.py   # -> models/kandinsky-imagesr-2.0 (7.9 GB transformer + 160 MB VAE)
```

Only `model_index.json`, `SOURCE.json`, `transformer/` and `vae/` are fetched (not the
promo video). The backend loads that directory with `local_files_only=True` and
refuses URLs and incomplete bundles before touching the GPU.

**Not quantized, deliberately.** ADDING-MODELS.md prefers 4-bit GGUF. Here bf16 is
7.5 GiB resident, fits the 24 GB card with room to spare, and a 4-bit one-step SR
transformer would likely cost fine detail for little gain. The only upstream GGUF is
`Kandinsky-ImageSR-2.0-x1-Q8_0.gguf`; whether it covers x2/x4 is unverified and it
needs upstream's wheel loader (`quantization.py`), which we did not vendor. If
VRAM sharing with `llama-server` ever forces it, that is the starting point.

## Config

```yaml
backends:
    kandinskyimagesr:
        model: "models/kandinsky-imagesr-2.0" # local dir; relative to the server's cwd
        upscale_factor: 2                     # default when a request omits it: 1, 2 or 4
        creativity: 4                         # default 0-8
        max_output_edge: 8192                 # longest output edge accepted (400 above it)
```

Values are validated at load. The whole model stays resident on the GPU (no CPU
offload, so `fast_offload`/`cpu_mirror` do not apply).

## Measured (2026-11-29, RTX 4090 24 GB)

GPU otherwise idle (only Firefox, ~0.65 GB; `llama-server` was not running). Eager
bf16, native attention, no `torch.compile`. Source: a 512x307 photo. Times include
PNG encode/write and the first-call warmup where noted.

| Run | Time | Notes |
| --- | ---- | ----- |
| Load | 5.2 s | 7.54 GiB allocated |
| x1, creativity 4 (first call) | 1.28 s | includes warmup |
| x2, creativity 4 | 0.88 s | 1 tile, 1024x614 out |
| x4, creativity 4 | 4.95 s | 6 tiles, 2048x1228 out |
| x2, creativity 0 / 8 | 0.91 s / 0.86 s | |
| Peak PyTorch allocation | 10.95 GiB | resident weights + tile activations |
| HTTP, cold (load + x2) | 7.8 s | through `/images/upscales` |
| HTTP, warm x4 creativity 6 | 5.0 s | |
| Process VRAM in `nvidia-smi` | 12.2 GiB | includes CUDA context and allocator cache |

A 2048x1024 source at x4 is 55 tiles (~0.75 s each, extrapolated from a cancelled
run: 11 tiles in ~8 s, not a completed measurement). Budget roughly a minute for it.

## Verified, and not

Verified on the real model: load; x1/x2/x4 at several creativity levels; output sizes,
RGB mode and PNG metadata (`backend`, `upscale_factor`, `creativity`, `timestep`,
`source_size`, `width`, `height`); through the running server, `GET /backends?media=upscale`,
`POST /images/upscales` (200, 400 oversize, 422 bad factor), the `/images/generations`
refusal, per-tile progress and cancellation (409 mid-job). A 6-tile x4 output was
inspected at full frame (no visible seams) and against bicubic x4 in a crop (clearly
more detail, plausible rather than faithful: it invents texture).

**Not verified:**

- Quality across many images or kinds of content (one photo only). Notably untested:
  line art/anime, text, faces, noisy or JPEG-damaged sources, and large inputs.
  Creativity is a fidelity trade, and nothing here measures hallucination.
- Completed runs of large jobs (only ever cancelled ones): memory for the full-size
  accumulator at 8192 px (~1 GB for the float32 output plus weights) is estimated, not measured.
- Offline start with the network disabled (the loader passes `local_files_only=True`,
  but it was not run that way).
- Behaviour while `llama-server` holds ~22 GB: it would not fit (needs ~11 GB).
  `single_model` evicts other backends but cannot evict the external LLM.
- Upstream's `torch.compile` / FlashAttention paths (the card claims ~2x on an H100).
- Alpha input: the model works on sRGB RGB, so transparency is dropped; ICC
  profiles are converted to sRGB and EXIF orientation is applied.

## Tests

`tests/test_kandinskyimagesr.py` covers timestep presets, tiling plan, size limit,
backend contract (stub pipeline), and the HTTP route. They do not load the model; they
are not evidence of image quality.
