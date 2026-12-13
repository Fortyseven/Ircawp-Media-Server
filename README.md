# ircawp Media Server

OpenAI-compatible image generation service. Strictly prompt-in → image-out (no LLM logic).

## Endpoints

- `POST /images/generations` — text-to-image generation
- `POST /images/edits` — image editing with input images plus a text prompt
- `POST /images/upscales` — upscale/enhance one image (no prompt)
- `POST /images/vectorizations` — convert one image to an SVG (no prompt)
- `POST /videos/generations` — text- or keyframe-to-video with generated audio (MP4, served by URL)
- `POST /audio/speech` — text-to-speech, mirroring OpenAI's `createSpeech` (raw audio bytes; also at `/v1/audio/speech`)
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

### `POST /images/upscales`

Upscales or enhances **one** image; there is no prompt. Returns the same `ImagesResponse` as the other image
routes, always as an RGB PNG (alpha is dropped). The request is held open for the whole job.

| Field            | Type     | Description                                                                                       |
| ---------------- | -------- | ------------------------------------------------------------------------------------------------- |
| `image`          | ImageRef | Input image as a base64 data URL (required)                                                       |
| `model`          | string   | Upscaler backend, e.g. `kandinskyimagesr` (optional when exactly one is configured)               |
| `upscale_factor` | int      | `1` (enhance at native size), `2` or `4`; defaults to the backend's configured factor (2)         |
| `creativity`     | int      | `0` (faithful) to `8` (more generated detail); defaults to the backend's configured level (4)     |
| `request_id`     | string   | Poll `GET /images/progress/{id}` (progress is per tile) and cancel via `POST /images/cancellations/{id}` |

A request whose longest output edge would exceed the backend's `max_output_edge` (default 8192) is rejected with
400 before the model loads. Upscalers are not listed by `GET /backends` unless asked (`?media=upscale` or
`?media=all`), advertise `upscale.factors` and `upscale.creativity` in their capabilities, and are rejected by
the other `/images/*` routes. There is no web UI for this yet.

### `POST /images/vectorizations`

Converts **one** image into an SVG; there is no prompt. Held open for the whole job.

| Field         | Type     | Description                                                                                       |
| ------------- | -------- | ------------------------------------------------------------------------------------------------- |
| `image`       | ImageRef | Input image as a base64 data URL (required)                                                       |
| `model`       | string   | Vectorizer backend, e.g. `unlimitedsvg` (optional when exactly one is configured)                 |
| `temperature` | float    | `0` (greedy) to `1`; defaults to the backend's configured value (0)                               |
| `request_id`  | string   | Poll `GET /images/progress/{id}` (counts tokens, an upper bound) and cancel via `POST /images/cancellations/{id}` |

Returns `{"created", "data": [{"svg", "b64_json", "width", "height"}]}`: the sanitized SVG text (canvas cropped to
the source aspect ratio), a PNG preview (longest edge 1024) and the source size. 422 means the model's output
could not be turned into an SVG. Vectorizers are listed by `GET /backends` only with `?media=vector` or
`?media=all` and are rejected by the other `/images/*` routes. While it runs, `GET /images/progress/{id}` carries a `partial_svg` live preview that the web UI draws as it grows. In the web UI, picking the vectorizer gives a single-image form (temperature slider, SVG download on the result). Full details in
[API.md](API.md).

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

### `POST /audio/speech`

Mirrors OpenAI's [`createSpeech`](https://platform.openai.com/docs/api-reference/audio/createSpeech): a JSON
body in, the **audio itself** out (no JSON envelope), so the OpenAI SDK works by pointing `base_url` at
`http://host:8100/v1`. Unknown fields are ignored.

| Field            | Type             | Description                                                                              |
| ---------------- | ---------------- | ---------------------------------------------------------------------------------------- |
| `input`          | string           | Text to speak, max 4096 characters (required)                                            |
| `model`          | string           | Audio backend, e.g. `pockettts` (optional when exactly one is configured)                |
| `voice`          | string or object | Voice name or `{"id": name}`; defaults to the backend's configured voice. See `GET /audio/voices` |
| `response_format`| string           | `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm` (raw 16-bit LE mono)                |
| `speed`          | float            | 0.25-4.0 (default 1.0); pitch is preserved                                               |
| `seed`           | int              | Deterministic seed (extension)                                                           |
| `request_id`     | string           | Lets you poll `GET /audio/progress/{id}` and cancel via `POST /audio/cancellations/{id}` (extension) |
| `instructions`   | string           | Accepted and ignored                                                                     |
| `stream_format`  | string           | Only `audio`; `sse` is rejected                                                          |

The response `Content-Type` matches the format (`audio/mpeg`, `audio/opus`, `audio/aac`, `audio/flac`,
`audio/wav`, `audio/pcm`). Nothing is stored server-side. `GET /audio/voices[?model=]` lists voices as
`{"object": "list", "default": ..., "data": [{"id": ...}]}`.

**Cloning a voice** (extension, shaped after OpenAI's custom voices): `POST /audio/voices` with
`{"audio": "data:audio/wav;base64,...", "name": "me"}` (any common audio format; 1-30 s used, 5-30 s of clean speech
works best) returns `{"id": "voice_...", "name": ...}`, and that id goes in `voice` (as a string or `{"id": ...}`).
The id is a hash of the sample, so uploading the same clip again is instant and returns the same id. Cloned voices
live in server memory only (the newest 16 are kept; unloading the model or restarting forgets them), so register right
before use rather than storing the id. `GET /audio/voices` lists them with `"custom": true`. A request can only name
a voice; it can never pass a file path or URL.

The web UI drives all of this: pick a speech model and the form becomes text, voice, speed and format (no templates,
images or sizing). Audio files dropped into the media bin become voices to clone, chosen from the voice list or dragged
onto the voice field; a generated clip can be copied back into the bin from history to use as a sample. Audio backends are not listed by `GET /backends`
unless asked (`?media=audio` or `?media=all`) and are rejected by the `/images/*` routes. `mp3`, `opus`, `aac`,
`flac` and any `speed` other than 1 need `ffmpeg` on the server.

```bash
curl http://localhost:8100/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello from the media server.", "voice": "alba", "response_format": "mp3"}' -o hello.mp3
```

## Backends

Available backends (set via `model` field or `config.yml`):

- `minimaxh3video` — **video** (served by `/videos/generations`): MiniMax-H3 text/keyframe-to-video with stereo audio, local Q4_K GGUF run through a stable-diffusion.cpp `sd-server` child process; needs ~16 GB of VRAM resident (about 19 GB in use at peak); community license restricts territory and hosted use (see [docs/MINIMAXH3VIDEO.md](docs/MINIMAXH3VIDEO.md))
- `minimaxh3flashvideo` — **video**: the few-step HyperFlow H3 Flash variant of the above (13.7B distilled FL2VA GGUF, 4/6/8-step preset chosen in config, default 6); ~1:33 vs ~1:54 for a 5 s 960x544 clip on an RTX 4090, ~17 GiB peak VRAM; same MiniMax H3 community license (see [docs/MINIMAXH3VIDEO.md](docs/MINIMAXH3VIDEO.md#hyperflow-h3-flash-variant-minimaxh3flashvideo))

- `kandinskyimagesr` — **upscaler** (served by `/images/upscales`): Kandinsky-ImageSR-2.0, one-step tiled super-resolution (x1 enhance, x2, x4, creativity 0-8), bf16 from a local bundle (~7.5 GiB resident, ~11 GiB peak on an RTX 4090); MIT-licensed model with an Apache-2.0 VAE; needs `scripts/download_kandinsky_imagesr.py` (see [docs/KANDINSKY-IMAGESR.md](docs/KANDINSKY-IMAGESR.md))

- `unlimitedsvg` — **vectorizer** (served by `/images/vectorizations`): baidu/Unlimited-SVG, a DeepSeek-OCR-based image-to-SVG model, bf16 from a local directory (~12.7 GiB VRAM, ~107 tokens/s on an RTX 4090); MIT-licensed; runs on a vendored, patched copy of the model code; needs `scripts/download_unlimitedsvg.py` (see [docs/UNLIMITEDSVG.md](docs/UNLIMITEDSVG.md))

- `pockettts` — **audio** (served by `/audio/speech`): Kyutai Pocket TTS, 100M parameters, CPU-only (never competes for VRAM, never evicts or is evicted by a GPU model), ~3x realtime, 24 kHz mono; eight built-in English voices plus optional cloned voices from `voices:` in config. Voice licences vary per voice (see the [voice catalogue](https://huggingface.co/kyutai/tts-voices))

- `qwenimage21` (default) — Qwen-Image-2.1, GGUF 4-bit transformer + 4-bit text encoder, max 1024px (see [docs/QWENIMAGE21.md](docs/QWENIMAGE21.md))
- `qwenimage21turbo` — Qwen-Image-2.1-Turbo, local Q4_K_S GGUF, eight-step sampling (see [docs/QWENIMAGE21-TURBO.md](docs/QWENIMAGE21-TURBO.md))
- `mossimage` — MOSS-Image-SFT (text-to-image only), local Q4_K_S GGUF + 4-bit text encoder, 50 steps, CFG 3 (see [docs/MOSSIMAGE.md](docs/MOSSIMAGE.md))
- `mossimage8` — MOSS-Image-SFT 8-step DMD distillation (same Q4_K_S GGUF plus unmerged LoRA), up to 8 steps, no CFG (see [docs/MOSSIMAGE.md](docs/MOSSIMAGE.md))
- `krea2turbo` — Krea-2-Turbo (text-to-image only), local Q4_K_S GGUF 13B transformer + 4-bit text encoder, 8-step distilled sampling, no CFG; gated weights, Krea 2 Community License (see [docs/KREA2TURBO.md](docs/KREA2TURBO.md))
- `sensenovau16` — SenseNova-U1.6 8B-MoT (text-to-image only), official Q4_0 GGUF run by the vendored SenseNova-U1 runtime, 50 steps, CFG 4, pixel-space (no VAE), sizes snap to multiples of 32; Apache-2.0 (see [docs/SENSENOVAU16.md](docs/SENSENOVAU16.md))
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
