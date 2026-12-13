# Media Server API

OpenAI-compatible media generation service: images, video, and speech. JSON in, media out.
No authentication; CORS is open. Default port **8100**.

- Base URL: `http://host:8100`
- OpenAI SDKs work for speech by pointing `base_url` at `http://host:8100/v1`
- All generation routes hold the request open for the whole job (images: seconds; video: minutes)

## Endpoints

| Method | Path                                                | Purpose                                                   |
| ------ | --------------------------------------------------- | --------------------------------------------------------- |
| `POST` | `/images/generations`                               | Text-to-image                                             |
| `POST` | `/images/edits`                                     | Image editing (input image(s) + prompt)                   |
| `POST` | `/images/upscales`                                  | Upscale/enhance one image (no prompt)                     |
| `POST` | `/images/vectorizations`                            | Convert one image to an SVG (no prompt)                   |
| `POST` | `/videos/generations`                               | Text/keyframe-to-video, MP4 served by URL                 |
| `POST` | `/audio/speech`                                     | Text-to-speech, raw audio bytes (also `/v1/audio/speech`) |
| `GET`  | `/audio/voices`                                     | Voices an audio backend offers (`?model=`)                |
| `POST` | `/audio/voices`                                     | Clone a voice from an uploaded sample                     |
| `POST` | `/prompt/rewrite`                                   | LLM proxy: rewrite a prompt or describe images            |
| `GET`  | `/backends`                                         | Configured backends and capabilities (`?media=`)          |
| `POST` | `/backends/unload`                                  | Unload all loaded models, free memory                     |
| `GET`  | `/health`                                           | Health check                                              |
| `GET`  | `/videos/files/{name}`                              | Download a generated MP4                                  |
| `GET`  | `/{images,videos,audio}/progress/{request_id}`      | Poll an in-flight job                                     |
| `POST` | `/{images,videos,audio}/cancellations/{request_id}` | Cancel an in-flight job (202)                             |

## Common request options

Every generation route accepts these (a table lists only what applies):

| Field        | Type   | Description                                                                                                                               |
| ------------ | ------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `model`      | string | Backend id, e.g. `qwenimage21`. Defaults to the server default for the route's media kind (or the only configured one — 400 if ambiguous) |
| `request_id` | string | Optional. Lets you poll progress and cancel this job                                                                                      |
| `verbose`    | bool   | Log the full prompt/input text on the server (default `false`)                                                                            |
| `user`       | string | End-user identifier (accepted, ignored)                                                                                                   |

**`model` and media kinds.** Backends are typed `image`, `video`, `audio`, `upscale`, or `vector`. The wrong kind for a route is rejected with 400 and a pointer to the right route. List what's configured with `GET /backends?media=...` (default `image`; use `all` to see everything).

**Progress and cancellation.** With a `request_id`:

- `GET /images/progress/{id}` (and `/videos/`, `/audio/`) → `{"request_id", "n", "image_index", "step", "total_steps"}` (404 when unknown)
- `POST /.../cancellations/{id}` → 202 `{"request_id", "status": "cancelling"}`; the generation request itself then ends with 409

**Errors.** FastAPI style: `{"detail": "..."}`. Codes: **400** invalid request / wrong backend kind / oversized output, **404** unknown `request_id`, **409** another backend is busy (single-model mode) or the job was cancelled, **500** backend failure, **502/503** LLM proxy (for `/prompt/rewrite`).

## POST /images/generations

| Field             | Type   | Description                                                                               |
| ----------------- | ------ | ----------------------------------------------------------------------------------------- |
| `prompt`          | string | **Required.** Text description (max 32000 chars)                                          |
| `n`               | int    | 1–4 images (default 1)                                                                    |
| `size`            | string | `WIDTHxHEIGHT`, e.g. `1024x1024` (rounded to a multiple of 16)                            |
| `output_size`     | int    | Max output edge 256–4096, preserving the aspect ratio (default from backend config)       |
| `steps`           | int    | Inference steps 1–100 (only on backends with `steps: true`)                               |
| `true_cfg_scale`  | float  | Guidance scale (only on `cfg` backends; `cfg_experimental` = untested there)              |
| `seed`            | int    | 0–4294967295 (only on `seed` backends)                                                    |
| `quality`         | string | `standard`, `hd`, `low`, `medium`, `high`, `auto` — `high`/`low` map to the remaster flag |
| `lora`            | string | LoRA adapter name defined in config; `"none"` disables the backend's default              |
| `lora_scale`      | float  | Overrides the adapter's configured scale                                                  |
| `scheduler`       | string | Scheduler name from `/backends` capabilities (`"default"` = the model's own)              |
| `negative_prompt` | string | Only on `negative_prompt` backends; ignored elsewhere                                     |
| `response_format` | string | `url` or `b64_json` — always `b64_json` in practice                                       |

## POST /images/edits

All fields from `/images/generations`, plus:

| Field                 | Type                   | Description                                                           |
| --------------------- | ---------------------- | --------------------------------------------------------------------- |
| `images`              | array of `{image_url}` | **Required.** Input image(s) as base64 data URLs                      |
| `resize_input_images` | bool                   | Downsize inputs to the backend's max edge (default `true`)            |
| `output_size`         | int                    | Defaults to the input image's longest edge when omitted               |
| `input_fidelity`      | string                 | `high` / `low` — accepted for OpenAI compatibility, currently ignored |
| `mask`                | `{image_url}`          | Accepted for compatibility, currently ignored                         |

## POST /images/upscales

Upscales or enhances **one** image; no prompt. Returns the same image response as the other image routes, always as RGB PNG (alpha dropped). Requests whose longest output edge would exceed the backend's `max_output_edge` (default 8192) are rejected with 400 before the model loads.

| Field            | Type          | Description                                                            |
| ---------------- | ------------- | ---------------------------------------------------------------------- |
| `image`          | `{image_url}` | **Required.** Input image (base64 data URL)                            |
| `upscale_factor` | int           | `1` (enhance at native size), `2` or `4` (default from backend config) |
| `creativity`     | int           | 0 (faithful) – 8 (more generated detail) (default from backend config) |

## POST /images/vectorizations

Converts **one** raster image into an SVG; no prompt. The request is held open for the whole job (seconds for logos and icons, minutes for photographs).

| Field         | Type          | Description                                                                        |
| ------------- | ------------- | ---------------------------------------------------------------------------------- |
| `image`       | `{image_url}` | **Required.** Input image (base64 data URL)                                        |
| `model`       | string        | Vectorizer backend, e.g. `unlimitedsvg` (optional when exactly one is configured)  |
| `temperature` | float         | 0 (greedy, deterministic) – 1; defaults to the backend's configured value (0)      |
| `request_id`  | string        | Poll `GET /images/progress/{id}`, cancel via `POST /images/cancellations/{id}`     |

```json
{
    "created": 1717689600,
    "data": [{ "svg": "<svg ...>...</svg>", "b64_json": "iVBORw0KGgo...", "width": 1000, "height": 600 }]
}
```

- `svg` — the SVG document text. Its canvas is cropped to the source image's aspect ratio (`viewBox` covers the picture, not the model's padded square) and `width`/`height` are the source size (after EXIF rotation). A full-canvas white background path is kept.
- `b64_json` — PNG preview of the SVG, longest edge 1024.
- `width`, `height` — source image size in pixels.
- The SVG is model output and is **sanitized** before it is returned: no scripts, `foreignObject`, embedded images, animation, event handlers, external references (only `#fragment` links and `url(#id)` are kept), DOCTYPE or entities. Render it as an `<img>` or inline it only after your own checks if your threat model requires more.
- Progress counts generated tokens against `max_new_tokens`; generation stops as soon as the SVG is complete, so the bar is an upper bound and may never reach 100%.
- **Live preview:** while the job runs, `GET /images/progress/{id}` also carries `partial_svg` — the SVG drawn so far, cut at the last complete tag, closed, sanitized and cropped exactly like the final `svg` (same canvas and size). It is refreshed about every 32 tokens, absent until something is drawable, and only replaced by a newer string (a poll may omit it). Snapshots are best-effort: a failure to build one never affects the job.
- Errors: **400** unreadable image (not valid base64 or not an image) or a backend that is not a vectorizer (a missing `image` field is a FastAPI validation 422); **409** cancelled or another backend busy; **422** the model's output could not be turned into an SVG (truncated by `max_new_tokens`/`max_seconds`, malformed) — also FastAPI's validation 422 for bad field types; **500** backend failure.
- Vectorizers are listed by `GET /backends` only with `?media=vector` or `?media=all` and advertise `vector.temperature`, `vector.default_temperature`, `vector.max_new_tokens`, `vector.max_seconds`. They are rejected by the other `/images/*` routes, and must not be the top-level `backend:`.

## POST /videos/generations

| Field         | Type                   | Description                                                                                                              |
| ------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `prompt`      | string                 | **Required.** Describes the video _and_ any audio you want                                                               |
| `size`        | string                 | `WIDTHxHEIGHT`, snapped up to multiples of 32                                                                            |
| `output_size` | int                    | Longest edge 256–4096 (default 640) of a match-source canvas — used when `size` is omitted and a first keyframe is given |
| `frames`      | int                    | 5–362 at 24 fps; snapped up to the model's 17k+5 grid                                                                    |
| `seconds`     | float                  | Length up to 15 s (alternative to `frames`; give one or the other, not both)                                             |
| `steps`       | int                    | Inference steps 1–100 (only on backends with `steps: true`)                                                              |
| `seed`        | int                    | 0–4294967295                                                                                                             |
| `images`      | array of `{image_url}` | Optional keyframes, base64 data URLs: first frame, then optionally last (max 2)                                          |

The response carries a URL, not inline data: `data[0].url` is `GET`-able (H.264/AAC MP4, `fps` included). Only the newest 20 videos are kept server-side.

## POST /audio/speech

Mirrors OpenAI's `createSpeech`: JSON in, **the audio itself** out (no JSON envelope), `Content-Type` matching the format.

| Field             | Type               | Description                                                                     |
| ----------------- | ------------------ | ------------------------------------------------------------------------------- |
| `input`           | string             | **Required.** Text to speak (max 4096 chars)                                    |
| `voice`           | string or `{"id"}` | Voice name; defaults to the backend's configured voice. See `GET /audio/voices` |
| `response_format` | string             | `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm` (raw 16-bit LE mono)       |
| `speed`           | float              | 0.25–4.0 (default 1.0); pitch preserved                                         |
| `seed`            | int                | 0–4294967295                                                                    |
| `instructions`    | string             | Accepted for compatibility, ignored                                             |
| `stream_format`   | string             | Only `audio`; `sse` is rejected                                                 |

`mp3`, `opus`, `aac`, `flac`, and any `speed` other than 1 need `ffmpeg` on the server. Nothing is stored server-side.

```bash
curl http://localhost:8100/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello.", "voice": "alba", "response_format": "mp3"}' -o hello.mp3
```

### GET /audio/voices

`?model=` optional. Returns `{"object": "list", "model", "default", "data": [{"id", ...}]}`; cloned voices carry `"custom": true` and a `"name"`.

### POST /audio/voices

Clone a voice from a sample: `{"audio": "data:audio/wav;base64,...", "name": "me"}` (any common audio format, max 25 MB; 5–30 s of clean speech works best). Returns `{"object": "voice", "id": "voice_...", "name", "model"}` — the `id` goes in `voice` on speech requests. The id is a hash of the sample, so re-uploading the same clip is instant and returns the same id. Cloned voices live in server memory only (the newest few are kept; reloading the model or restarting forgets them), so register right before use.

## POST /prompt/rewrite

LLM proxy for prompt work — the server talks to the configured LLM (`llm` section of `config.yml`), so clients never hold LLM credentials.

| Field    | Type                   | Description                                                                                                                             |
| -------- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `mode`   | string                 | `generate` (rewrite a text-to-image prompt), `edit` (rewrite an edit instruction), `describe` (write a prompt from the attached images) |
| `prompt` | string                 | User prompt text. Required for `generate`/`edit`, unused for `describe`                                                                 |
| `images` | array of `{image_url}` | Required for `edit` and `describe`                                                                                                      |

Returns `{"prompt": "..."}` — the LLM's completion text. 503 if no LLM is configured; 502 on upstream failures.

## GET /backends

`?media=` `image` (default), `video`, `audio`, `upscale`, `vector`, or `all`.

```json
{
    "default": "qwenimage21",
    "backends": ["qwenimage21", "flux2klein", "..."],
    "capabilities": {
        "qwenimage21": {
            "media": "image",
            "cfg": true,
            "cfg_experimental": false,
            "seed": true,
            "steps": true,
            "negative_prompt": true,
            "schedulers": ["euler_a"]
        },
        "kandinskyimagesr": {
            "media": "upscale",
            "cfg": false,
            "seed": false,
            "steps": false,
            "negative_prompt": false,
            "schedulers": [],
            "upscale": {
                "factors": [1, 2, 4],
                "creativity": [0, 8],
                "default_factor": 2,
                "default_creativity": 4,
                "max_output_edge": 8192
            }
        }
    }
}
```

Use `capabilities` to know which knobs a model honors before sending them.

## POST /backends/unload

Frees all loaded models from memory (the next request lazily re-loads). Returns `{"unloaded": ["..."]}`; 409 while a generation is in flight — cancel it first.

## Image response format

All image routes (`/images/generations`, `/images/edits`, `/images/upscales`) return the following (`/images/vectorizations` has its own shape, above):

```json
{
    "created": 1717689600,
    "data": [{ "b64_json": "iVBORw0KGgo...", "revised_prompt": "..." }]
}
```

`data[].revised_prompt` is optional and backend-dependent.

## Input images

`{image_url}` accepts a base64 data URL (`data:image/png;base64,...`) or raw base64. **External URLs are rejected** (400) — inputs must be inlined.

## Notes

- **Single-model mode** (default): only one GPU model is resident at a time; loading another unloads the current one. If the current one is mid-generation the switch is rejected with 409. CPU-only audio backends are exempt — they neither evict nor get evicted.
- Per-backend settings in `config.yml` (`backends.<id>`) are the base; request parameters override them.
- Generated images are deleted after encoding; generated videos persist (newest 20) and are served from `/videos/files/`.
