# MiniMax-H3 video (`minimaxh3video`)

Text-to-video and first/last-keyframe-to-video with jointly generated 32 kHz
stereo audio, from [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
(20B). This is the first **video** backend; it is served by
`POST /videos/generations`, not `/images/*` (see the README).

## Why stable-diffusion.cpp, not diffusers

The community GGUFs (`unsloth/MiniMax-H3-GGUF`) are _pruned_ checkpoints: they
carry an `adaln_t_table` tensor and a rank-8 `adaln_proj`. The pinned diffusers
has an H3 video pipeline, but its single-file converter raises on exactly that
tensor (`diffusers/loaders/single_file_utils.py`,
`convert_minimax_h3_transformer_checkpoint_to_diffusers`), and the files have no
GGUF metadata (532 bare ComfyUI-layout tensors). The text encoder and VAEs also
have no ready diffusers loader. stable-diffusion.cpp (sd.cpp) runs these files
as-is, so the backend drives an sd.cpp `sd-server` **child process**
(`app/backends/sdserver.py`) over its async job API, and
`app/backends/minimaxh3video.py` adapts requests to it.

## Installing from scratch

Everything here was run for real on 2026-11-16 (RTX 4090, Ubuntu 24.04), including
a clean-room build of sd.cpp from the pinned commit in an empty directory and a
checksum comparison of the downloaded files against Hugging Face. Nothing is
downloaded at run time, so once installed the backend works offline.

### What you need

- **GPU:** an NVIDIA card with about **19 GB of VRAM free** when the backend
  starts (see [VRAM must be free](#vram-must-be-free-or-it-silently-runs-on-the-cpu)).
  Only an RTX 4090 (24 GB) has been tried.
- **CUDA:** the NVIDIA driver and CUDA toolkit (`nvcc` on `PATH`). Tested: CUDA 13.5.
- **Build tools:** `cmake`, `ninja`, `gcc`/`g++`, `git`. Tested: cmake 3.28.3,
  ninja 1.11.1, gcc 13.3, git 2.43.
- **ffmpeg** with the `libx264` and `aac` encoders (stock Ubuntu builds have both;
  check with `ffmpeg -encoders | grep -E 'libx264|aac'`), plus `ffprobe` for the
  tests, and `curl`.
- **Disk and RAM:** 28.3 GiB (30.3 GB) for the weights plus about 1 GiB for the
  build tree. The text encoder lives in RAM: peak resident memory was 15 GB.
- The app's own Python environment, set up as for the rest of the app.

### 1. Build stable-diffusion.cpp

Pin the exact commit that was tested (the upstream repository moves quickly;
newer commits probably work but were not tried). Run this from the repository
root:

```bash
SHA=532d2c15c430a785a712b2d94281f04e733008a4
git init -q vendor/stable-diffusion.cpp
cd vendor/stable-diffusion.cpp
git remote add origin https://github.com/leejet/stable-diffusion.cpp
git fetch --depth 1 origin "$SHA"
git checkout -q FETCH_HEAD
git submodule update --init --recursive --depth 1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release -j
cd ../..
vendor/stable-diffusion.cpp/build/bin/sd-server --help 2>&1 | head -2
```

The last line should print a `commit 532d2c1` banner and the usage text.

- `89` is the RTX 4090's compute capability (8.9). Find yours with
  `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` and drop the dot.
  Other cards were not tried.
- If `nvcc` is not on `PATH`, add `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` to the
  configure step (a standard CMake option; adjust the path).
- By default the build also bundles sd.cpp's own web UI using `pnpm` when it is
  installed, which needs network access. This app never uses that UI.
  `-DSD_SERVER_BUILD_FRONTEND=OFF` skips it; that variant built, started and
  accepted a job here, but a full GPU generation with it was **not verified**
  (the GPU was occupied by another process at the time).

### 2. Download the model files

The repositories are public: no Hugging Face account or token was needed (checked
2026-11-16), though the weights' licence still applies (see [License](#license)).
`-C -` resumes an interrupted download.

```bash
mkdir -p models/minimax-h3-video && cd models/minimax-h3-video
H3=https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/main
VAE=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae

curl -fL -C - --retry 5 --retry-delay 5 -o minimax_h3_fl2va_pruned-Q4_K.gguf        "$H3/minimax_h3_fl2va_pruned-Q4_K.gguf"
curl -fL -C - --retry 5 --retry-delay 5 -o qwen3vl_32b_minimax_h3-Q2_K_M.gguf       "$H3/qwen3vl_32b_minimax_h3-Q2_K_M.gguf"
curl -fL -C - --retry 5 --retry-delay 5 -o minimax_h3_video_vae_fp16.safetensors    "$VAE/minimax_h3_video_vae_fp16.safetensors"
curl -fL -C - --retry 5 --retry-delay 5 -o minimax_h3_audio_vae_fp32.safetensors    "$VAE/minimax_h3_audio_vae_fp32.safetensors"
cd ../..
```

| Config key        | File                                         | Size      | Repository                |
| ----------------- | -------------------------------------------- | --------- | ------------------------- |
| `diffusion_model` | `minimax_h3_fl2va_pruned-Q4_K.gguf`          | 11.4 GB   | `unsloth/MiniMax-H3-GGUF` |
| `llm`             | `qwen3vl_32b_minimax_h3-Q2_K_M.gguf`         | 13.1 GB   | `unsloth/MiniMax-H3-GGUF` |
| `vae`             | `minimax_h3_video_vae_fp16.safetensors`      | 5.2 GB    | `Comfy-Org/MiniMax-H3` (`vae/`) |
| `audio_vae`       | `minimax_h3_audio_vae_fp32.safetensors`      | 0.6 GB    | `Comfy-Org/MiniMax-H3` (`vae/`) |

The `huggingface` CLI works for the two GGUFs too (`hf download
unsloth/MiniMax-H3-GGUF <file> --local-dir models/minimax-h3-video`; the syntax
was checked on a small file with `hf` 2.2.0). Use the `curl` lines for the VAEs.

Only the Q4_K denoiser and the Q2_K_M text encoder were evaluated. The same
repository has other quantizations (Q2_K 6.3 GiB through Q8_0 20 GiB, and a
Q4_K_M text encoder); point `diffusion_model` or `llm` at one to try it.

The `fl2va` denoiser covers text-to-video and first/last keyframes. The `ref2va`
(reference image/video/audio) denoiser is a different checkpoint and is **not**
wired up; it would be its own backend id.

### 3. Verify the downloads

These are the SHA-256 sums Hugging Face publishes for the files; the copies on the
development machine match them. Run from the repository root:

```bash
cd models/minimax-h3-video && sha256sum -c <<'EOF'
dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10  minimax_h3_fl2va_pruned-Q4_K.gguf
a8ccadccd57ef34c838ffb8a7da8368bb554721b2760274a1d3b0df63960b997  qwen3vl_32b_minimax_h3-Q2_K_M.gguf
7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522  minimax_h3_video_vae_fp16.safetensors
8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48  minimax_h3_audio_vae_fp32.safetensors
EOF
cd ../..
```

All four lines must end in `OK`; hashing 30 GB takes a minute or two. `vendor/`
and `models/` are git-ignored. To back up or move an install, copy
`models/minimax-h3-video/` and the built `sd-server`.

### 4. Configure

Copy the `minimaxh3video` block from [config.example.yml](../config.example.yml)
into `config.yml` (its default paths match the layout above) and restart the
server, since config is read at startup. `width`, `height`, `frames` and `steps`
are defaults a request may override. Optional `server_args` appends raw
`sd-server` arguments (for example `["--offload-to-cpu"]`, documented by sd.cpp
but not tried here); `startup_timeout` (seconds) bounds server start.

### 5. Smoke test

Make sure the GPU is free first (`nvidia-smi`), start the app, then (adjusting host,
port and scheme to your `server:` config):

```bash
curl -s http://127.0.0.1:8100/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimaxh3video","prompt":"A silver tabby kitten surfs a tropical wave, cinematic, upbeat surf-rock music","size":"640x384","frames":25,"steps":4,"seed":11}'
# -> {"created":...,"data":[{"url":"/videos/files/vid_<n>.mp4","mime_type":"video/mp4","fps":24,...}]}

curl -s -o clip.mp4 http://127.0.0.1:8100/videos/files/vid_<n>.mp4
ffprobe -v error -show_entries stream=codec_name,width,height:format=duration -of default=nw=1 clip.mp4
```

Expect an H.264 video stream at 640x384, an AAC audio stream and a duration of
about 1.6 s (25 frames snap up to 39). The request took 15.6 s on an idle 4090
and 34 s on the same machine while a build and a checksum job were running; a
cold first load from disk was not measured. In the web UI the same thing is:
pick `minimaxh3video` in the model list and press *generate video*.

### VRAM must be free, or it silently runs on the CPU

sd.cpp decides where to put the model when its server starts, using whatever VRAM
is free at that moment (`--auto-fit`, on by default). It does **not** fail when
the card is nearly full: it places the model in system RAM and carries on. Observed
here with a `llama-server` already holding about 21.5 GiB: the server logged
`CUDA0 free 208 MiB, budget 0 MiB`, then `VRAM 0.00MB, RAM 29031.05MB`, and a
4-step job was still on step 1 after 154 s (about one second per step on the GPU).
There was no error.

If generation takes minutes per step, check `nvidia-smi`, stop whatever else holds
VRAM (the app's `POST /backends/unload` only releases *its own* backends, not an
external `llama-server`), and unload this backend so the next request starts a
fresh server that sees the free memory.

Other first-run problems: a `FileNotFoundError` names the missing `sd_server`,
model file or `ffmpeg`; an `sd-server exited during startup` error includes the
tail of the server's own log.

## How a request runs

1. The backend validates paths, keyframes and the prompt before any server work.
2. On first use it spawns `sd-server` on a free loopback port with
   `--backend te=cpu --flash-attn off,diffusion=on --rng cpu --cfg-scale 1.0`
   (the text encoder stays in RAM; the model is distilled and CFG-free).
   The server starts in about a second: weights load lazily on the first job.
3. It submits `POST /sdcpp/v1/vid_gen`, polls the job, and maps the server's
   stages onto the existing progress fields: `queued`, `encoding prompt`,
   `denoising` (with `step`/`total_steps`), `decoding`, `encoding video`.
4. The server returns a WebM (VP8 + PCM audio). PCM-in-WebM is not a browser
   format, so ffmpeg transcodes to MP4 (H.264 CRF 18 + AAC 192k, `+faststart`)
   and embeds the generation record (prompt, seed, steps, size, frames) in the
   file's `comment` tag.

Model rules the backend applies: width/height snap **up** to multiples of 32;
frames snap **up** to the 17k+5 grid (5, 22, 39, 56, ..., 124, ...; maximum 362);
fps is fixed at 24; guidance is fixed at 1.0 (no CFG, no negative prompt).
`seconds` converts at 24 fps then snaps, so 5 s becomes 124 frames. One keyframe
is the first frame; two are first and last.

### Canvas size: match source and the pixel cap

sd.cpp does not aspect-fit keyframes: it stretches each one to the canvas
(`sd_image_to_tensor`), so a 4:3 photo on an 864x480 canvas comes out squashed.
To avoid that, **a request with a keyframe and no `size` matches the first
keyframe's shape**, with its longest edge set by `output_size` (default 640,
deliberately below the image default of 1024; a backend can set another default
with `max_output_size`). Both sides snap to the *nearest* multiple of 32, not
up, so 16:9 at 640 is 640x352 rather than a slightly squashed 640x384. An
explicit `size` always wins, and `output_size` does nothing without a keyframe.
The decision is made in the route (`_match_source_size`), because the request
config already carries the backend's configured `width`/`height` as defaults.

With two keyframes the **first one sets the canvas**; the last is still
stretched to fit, so give both the same shape.

Cost scales with pixels x frames, not with the longest edge (a 960 edge is
522k pixels at 16:9 but 921k for a square), so the backend also enforces
`max_pixels` (default 960x544 = 522,240, the largest size measured on a 24 GB
card). Anything larger is shrunk, keeping its shape on the 32 grid, rather than
risking an out-of-memory crash in the long-lived sd-server. Set `max_pixels: 0`
in the backend config to disable the cap. The MP4's embedded record and the
UI's result line report the size that was really rendered.

### Lifecycle and VRAM

- The server keeps the weights resident after a job (about 16 GiB of VRAM: 18,501
  MiB used at idle versus ~2,135 MiB before it started) so the
  next request starts fast. `POST /backends/unload`, loading another backend in
  `single_model` mode, or API shutdown **kills the server**, which frees all VRAM
  and RAM.
- `nvidia-smi` showed 19,086-19,356 MiB (18.6-18.9 GiB) in use at peak on the 4090,
  of which ~2,135 MiB is the desktop. Sampling 960x544 inside the long-lived
  server reached **23,105 MiB (22.6 GiB) of 24,564 MiB**, so headroom there is
  thin. A resident `llama-server` (it has held ~22 GiB) cannot coexist.
- If the server dies between requests, the next request restarts it.
- Placement (GPU versus RAM) is decided each time the server starts, so start it
  while the GPU is free; see the section above.
- The child cannot outlive the API. A normal stop (Ctrl-C, `SIGTERM`) closes it,
  and on Linux the kernel also kills it when the API dies any other way
  (`SIGKILL`, `SIGHUP` from a closed terminal, `SIGQUIT`, an OOM kill, a crash):
  it is started with `PR_SET_PDEATHSIG` from one long-lived spawner thread, since
  the signal follows the spawning thread, not the process. Verified for `SIGKILL`,
  `SIGHUP` and `SIGQUIT` against the real server; before this, those three left
  the child alive and holding its VRAM. Elsewhere only the graceful paths apply;
  if one is ever left behind, `pgrep sd-server` finds it.
- Cancellation takes effect at a step boundary: about 9 s at 960x544.

## Measurements

RTX 4090 24 GB, driver 620.70, 125 GiB RAM, 2026-11-16. Q4_K denoiser, Q2_K_M text
encoder on CPU, `llama-server` not running. Weights were already in the page
cache, so these are **warm** numbers, not cold-disk loads.

| Run                                                  | Wall time | Notes                                                   |
| ---------------------------------------------------- | --------- | ------------------------------------------------------- |
| 640x384, 25 requested -> 39 frames, 4 steps          | 14.9 s    | sd-cli direct; sampling 5.4 s, VAE decode 4.2 s         |
| same, through `/videos/generations`                  | 15.6 s    | peak 19,206 MiB used (18.8 GiB) total; MP4 878 KB       |
| same + one keyframe through the API                  | 26.5 s    | prompt encoding ~15 s (text encoder also reads the image) |
| 960x544, 124 frames (5.1 s), 8 steps                 | 1 min 54 s | sd-cli direct; sampling 73 s (~9 s/step), VAE decode 30 s |

The 960x544 clip showed a coherent subject, lighting and motion with audible
audio. Quality at 4 steps / 640x384 is visibly soft. Output of the keyframe run
started on the supplied image and continued its motion.

## HyperFlow H3 Flash variant (`minimaxh3flashvideo`)

[HyperFlow H3 Flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)
(Video Rebirth) is a compressed, few-step version of MiniMax-H3: a 13.7B FL2VA
transformer (less than half of H3's ~31B) distilled onto a short sigma grid. It
is a **separate backend** because the denoiser GGUF is fixed when `sd-server`
starts and the checkpoint owns its schedule, the same split as
`qwenimage21turbo`. It reuses the original's text encoder, video VAE and audio
VAE, so only one file is new.

It is supported by the pinned sd.cpp build as is (`--sampling-method euler
--cfg-scale 1 --sigmas hyperflow-h3-flash-{4,6,8}`). The backend sends the same
grids as `sample_params.custom_sigmas`; they already include flow shift 12, and a
test checks them against sd.cpp's `common.cpp`.

**Install:** one extra download into `models/minimax-h3-video/`
(sha256 `ee251661dffdebfa4a8c2555d2967b642f0efe9f2e350830a6e5c691935e23c3`,
9,053,456,480 bytes):

```bash
curl -fL -C - --retry 5 --retry-delay 5 \
  -o minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf \
  "https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/main/fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
```

**Configure:** copy the `minimaxh3flashvideo` block from
[config.example.yml](../config.example.yml). `steps` must be `4`, `6` (default) or
`8` and is chosen in config, never per request (a request's `steps` is ignored,
and the Web UI hides the control); any other value fails at startup. Frames,
size, keyframes, progress, cancel and the MP4 output are the original's.

**Measured** on the same machine, prompt, seed (11), 960x544, 124 frames and
warm cache as the table above, 2026-11-25, through sd-cli:

| Run                              | Wall time  | Sampling | VAE decode | Peak VRAM (nvidia-smi) |
| -------------------------------- | ---------- | -------- | ---------- | ---------------------- |
| original, 8 steps (for reference) | 1 min 54 s | 73.0 s   | 30.5 s     | 19,356 MiB             |
| HyperFlow, 4 steps               | 1 min 16 s | 33.0 s   | 31.8 s     | 16,988 MiB             |
| HyperFlow, 6 steps               | 1 min 33 s | 48.6 s   | 31.8 s     | 17,161 MiB             |
| HyperFlow, 8 steps               | 1 min 47 s | 64.0 s   | 32.4 s     | 16,836 MiB             |

The VAE decode does not shrink with fewer steps, so it is ~46% of the 4-step
run. Visually, from one prompt and one seed: 6 steps was sharp and detailed, 4
steps a little softer (flatter face), and 8 steps gave a different, wider
framing rather than an evidently better picture, at about the original's
runtime. Different weights and grids compose differently under the same seed, so
this is not a like-for-like quality test.

**Not verified on these weights:** first/last keyframe conditioning through the
backend, audio quality, clips over ~5 s, and other quants (Q3_K_M to Q8_0 exist).
The Ref2VA checkpoint is not supported.

**License:** the same MiniMax H3 Community License Agreement as the original
weights (the GGUF is a Model Derivative of MiniMax-H3). Per the Hugging Face
card it is licensed worldwide **excluding the EU, the UK, South Korea and the
United States**, where prior authorization from MiniMax is required before
downloading, and it carries an Acceptable Use Policy, an AI-generated-content
disclosure duty for publicly distributed output, and extra terms for hosted
services and for products above $20M annual revenue. Read the repository's
`LICENSE` and `NOTICE` before use.

## Web UI

The frontend needs no mode switch: `GET /backends?media=all` returns image and
video backends, and the model dropdown groups them. Selecting a video model
reshapes the form from the server's `capabilities.media`:

- **Shown:** size presets (all multiples of 32; 960x544 is labelled as tight on
  24 GB), plus **Match source** when a keyframe is queued (selected automatically
  when the first keyframe is added, with an `output` longest-edge field, default
  640; dropping back to no keyframes returns to the default preset), length in seconds (0.5-15) with a live "73 frames . 3.04 s" hint that
  mirrors the server's snapping, steps, seed, and a keyframe tray capped at two
  (labelled first / last frame; a third image reads "unused").
- **Hidden:** image count, aspect, CFG, rewrite prompt (the
  rewrite prompts are written for images) and resize media.
- **Progress:** the step bar is only meaningful while denoising. Every other
  phase (prompt encoding, decoding, MP4 encoding) shows a sweeping indeterminate
  bar with the phase name and elapsed time instead of a percentage that sits
  still. Esc cancels through `/videos/cancellations/`.
- **History:** the server keeps only the newest 20 files and loses them on
  restart, so the finished MP4 is copied into IndexedDB as a Blob together with a
  320 px poster captured in the browser. Only the newest 10 videos keep their
  file; older entries stay in the filmstrip, badged "expired", with prompt and
  seed. Video entries are marked with a play glyph.

The Vite dev proxy forwards `/videos` to the API. `frontend/dist/` is committed,
so rebuild it with `just media-server-build` after frontend changes.

## Verified and not verified

Verified on the real model through the real API: text-to-video; one keyframe
and first+last keyframes (the output's first and last frames match the two
inputs); progress phases and steps; cancellation (409, progress cleaned up);
unload (18,026 -> 2,283 MiB, process gone); API shutdown (no orphan, VRAM
freed); MP4 streams (H.264 640x384 24 fps 39 frames + AAC 32 kHz stereo) and
embedded metadata; the `--flash-attn off,diffusion=on` flag.

Verified for installation: sd.cpp built from an empty directory at the pinned
commit with exactly the commands above (both binaries produced, `sd-server`
reports `commit 532d2c1`); anonymous downloads (HTTP 200, no token); the four
files' sizes and SHA-256 sums match Hugging Face's published values; the
`sha256sum -c` snippet reports OK and FAILED correctly; the smoke-test commands
return a valid H.264/AAC clip.

Verified in headless Google Chrome 157 against the real stack (a scripted
DevTools session): the form switches modes; the progress label moves through
indeterminate and determinate phases; the MP4 decodes and plays (readyState 4,
looping, autoplay allowed, audio bytes decoded); a poster is captured; the clip
survives a page reload from IndexedDB and plays again; Esc returns the UI in
about 0.3 s with no error and no history entry; keyframes imported through the
media bin's file input and dragged into the tray; no console errors.

**Not verified:** audible output (decoding was checked, not listening); Firefox
or Safari playback; a cold-disk first load; quality of the Q4_K_M text encoder
versus Q2_K_M; durations beyond ~5 s through the API; 960x544 through the API
(only measured with `sd-cli` and a cancelled API run); a GPU
generation with the `-DSD_SERVER_BUILD_FRONTEND=OFF` build; very narrow or touch
layouts for the new controls.

**Observed, not designed for:** when VRAM is short sd.cpp does not error; it falls
back to the CPU and becomes very slow (see above). The backend does not currently
check free VRAM before starting the server.

## Tests

GPU-free: `tests/test_sdserver.py` (process and job client),
`tests/test_minimaxh3video.py` (backend), `tests/test_video_api.py` (routes),
all against `tests/fake_sd_server.py`, a stand-in speaking the server's job API
with real process spawning and a real tiny WebM. They need `ffmpeg`/`ffprobe`
(the backend tests skip without them).

```bash
.venv/bin/python -m unittest discover -s tests
```

Frontend (vitest; logic tests run in node, component tests in jsdom):
`src/lib/{video-options,api,db,video}.test.js`,
`src/components/{PromptForm,ResultGrid,History}.test.js` and `src/App.test.js`.

```bash
cd frontend && npm test
```

## License

The weights are under the MiniMax H3 Community License Agreement, which defines
an Applicable Territory that excludes some jurisdictions and restricts hosted
use; the GGUFs are quantized Model Derivatives that are not endorsed by MiniMax.
Read the `LICENSE` and `NOTICE` in the Hugging Face repository before use.
