# ircawp Media Server

OpenAI-compatible image generation service. Strictly prompt-in → image-out (no LLM logic).

## Endpoints

- `POST /images/generations` — text-to-image generation
- `POST /images/edits` — image editing with input images plus a text prompt
- `POST /videos/generations` — text- or keyframe-to-video with generated audio (MP4, served by URL)
- `GET /health` — health check

### `POST /images/generations`

| Field     | Type   | Description                                                |
| --------- | ------ | ---------------------------------------------------------- |
| `prompt`  | string | Text description of the desired image (required)           |
| `model`   | string | Backend to use, e.g. `flux2klein` (optional, uses default) |
| `n`       | int    | Number of images (1-4, default 1)                          |
| `size`    | string | Output size as `WIDTHxHEIGHT`, e.g. `1024x1024`            |
| `quality` | string | `standard`, `hd`, `low`, `medium`, `high`, `auto`          |
| `user`    | string | End-user identifier (ignored)                              |

### `POST /images/edits`

All fields from `/images/generations`, plus:

| Field            | Type              | Description                                |
| ---------------- | ----------------- | ------------------------------------------ |
| `images`         | array of ImageRef | Input image(s) to edit (required)          |
| `input_fidelity` | string            | `high` or `low` fidelity to original input |
| `mask`           | ImageRef          | Mask image for inpainting                  |

Each `ImageRef` accepts `image_url` (base64 data URL).

### Response Format

Both endpoints return the same `ImagesResponse`:

```json
{
    "created": 1717689600,
    "data": [
        {
            "b64_json": "iVBORw0KGgoAAAANS...",
            "revised_prompt": "..."
        }
    ]
}
```

| Field                   | Type   | Description                                            |
| ----------------------- | ------ | ------------------------------------------------------ |
| `created`               | int    | Unix timestamp (seconds) when the response was created |
| `data`                  | array  | List of generated images                               |
| `data[].b64_json`       | string | Base64-encoded image data                              |
| `data[].revised_prompt` | string | Revised prompt used (optional, backend-dependent)      |

### `POST /videos/generations`

| Field        | Type              | Description                                                                              |
| ------------ | ----------------- | ---------------------------------------------------------------------------------------- |
| `prompt`     | string            | Text description of the video, including any sound you want (required)                   |
| `model`      | string            | Video backend, e.g. `minimaxh3video` (optional when exactly one is configured)            |
| `frames`     | int               | Frame count, 5-362 at 24 fps; snapped up to the model's 17k+5 grid                        |
| `seconds`    | float             | Length in seconds (max 15); alternative to `frames`                                      |
| `size`       | string            | `WIDTHxHEIGHT`; snapped up to multiples of 32. Omit it with a keyframe to match the source |
| `output_size`| int               | Longest edge (256-4096, default 640) of a match-source canvas; ignored when `size` is given |
| `steps`      | int               | Inference steps (1-100)                                                                  |
| `seed`       | int               | Deterministic seed                                                                       |
| `images`     | array of ImageRef | Optional first, then last, keyframe (base64 data URLs; at most 2)                         |
| `request_id` | string            | Lets you poll `GET /videos/progress/{id}` and cancel via `POST /videos/cancellations/{id}` |

The request is held open for the whole generation (minutes at full size), like the image routes. The response
carries a URL, not inline data:

```json
{
    "created": 1717689600,
    "data": [{ "url": "/videos/files/vid_1717689600123456789.mp4", "mime_type": "video/mp4", "fps": 24, "revised_prompt": "..." }]
}
```

`GET` that URL for the H.264/AAC MP4. Only the newest 20 videos are kept. Video backends are not listed by
`GET /backends` unless asked (`?media=video` or `?media=all`), and are rejected by the `/images/*` routes.
The web UI drives this too: picking a video model in the model list swaps in size and length
controls and a first/last-frame tray (see [docs/MINIMAXH3VIDEO.md](docs/MINIMAXH3VIDEO.md)).

## Backends

Available backends (set via `model` field or `config.yml`):

- `minimaxh3video` — **video** (served by `/videos/generations`): MiniMax-H3 text/keyframe-to-video with stereo audio, local Q4_K GGUF run through a stable-diffusion.cpp `sd-server` child process; needs ~16 GB of VRAM resident (about 19 GB in use at peak); community license restricts territory and hosted use (see [docs/MINIMAXH3VIDEO.md](docs/MINIMAXH3VIDEO.md))
- `minimaxh3flashvideo` — **video**: the few-step HyperFlow H3 Flash variant of the above (13.7B distilled FL2VA GGUF, 4/6/8-step preset chosen in config, default 6); ~1:33 vs ~1:54 for a 5 s 960x544 clip on an RTX 4090, ~17 GiB peak VRAM; same MiniMax H3 community license (see [docs/MINIMAXH3VIDEO.md](docs/MINIMAXH3VIDEO.md#hyperflow-h3-flash-variant-minimaxh3flashvideo))

- `qwenimage21` (default) — Qwen-Image-2.1, GGUF 4-bit transformer + 4-bit text encoder, max 1024px (see [docs/QWENIMAGE21.md](docs/QWENIMAGE21.md))
- `qwenimage21turbo` — Qwen-Image-2.1-Turbo, local Q4_K_S GGUF, eight-step sampling (see [docs/QWENIMAGE21-TURBO.md](docs/QWENIMAGE21-TURBO.md))
- `mossimage` — MOSS-Image-SFT (text-to-image only), local Q4_K_S GGUF + 4-bit text encoder, 50 steps, CFG 3 (see [docs/MOSSIMAGE.md](docs/MOSSIMAGE.md))
- `mossimage8` — MOSS-Image-SFT 8-step DMD distillation (same Q4_K_S GGUF plus unmerged LoRA), up to 8 steps, no CFG (see [docs/MOSSIMAGE.md](docs/MOSSIMAGE.md))
- `minimaxh3image` — MiniMax-H3-Image (text-to-image and multi-reference editing up to 16 images; editing not yet run on the real model), local Q4_K_S GGUF + 4-bit text encoder, fixed 6-step distilled sampling, no CFG, 2048px default; community license restricts territory and hosted use (see [docs/MINIMAXH3IMAGE.md](docs/MINIMAXH3IMAGE.md))
- `ming_design` — Ming-Image-0.1-Design (text-to-image and single-image editing; RGBA/transparent output, strong text rendering), local Q4_K_M GGUFs, 12 steps, CFG 1.0; needs `just ming-setup` (see [docs/MING-IMAGE-DESIGN.md](docs/MING-IMAGE-DESIGN.md))
- `flux3klein` — FLUX.3 Klein, local Q5_K_M GGUF transformer, fixed 16-step distilled sampling, max 1024px
- `fibo2` — Fibo 2.0 Dev (Bria; text-to-image and up to 5-image editing), gated official weights with on-load 4-bit transformer, 30 steps, CFG 5, non-commercial license (see [docs/FIBO2.md](docs/FIBO2.md))
- `fibo2editturbo` — Fibo 2.0 Edit Turbo, edit-only, fixed 4 steps, no CFG (see [docs/FIBO2.md](docs/FIBO2.md))
- `flux2klein` — max 1024px
- `hyper_sdxl` — max 1024px
- `sd15` — max 512px
- `sdxs` — max 512px
- `zimageturbo` — max 1280px

## Run

```bash
cd media-server
uv run -m uvicorn app.main:app --reload --port 8100
```

Or via just:

```bash
just media-server
```

## Config

See config.example.yml.

Startup fails if `backend` is missing, null, blank, or not a string. There is no implicit backend fallback.

Generated images are stored in an OS-managed temporary directory and deleted immediately after encoding into the response. Generated videos are too large to inline, so they stay in that directory (newest 20) and are served from `/videos/files/`. Per-backend settings under `backends.<id>` (e.g. `max_output_size`, `steps`, `gguf`) are passed to the backend at load time and with every request; request parameters (`size`, `quality`) override them.
