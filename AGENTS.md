# AGENTS.md — Media Server

OpenAI-compatible media generation server (images, video, speech) plus a Svelte web UI.
Python 3.11+ / FastAPI backend, managed with `uv`. This file is a **map** of where things
live; the detailed contracts are in `docs/` and `API.md`.

## Layout

```
app/
  main.py            The whole HTTP server (large file, ~1500 lines):
                     config loading, backend cache + single-model eviction,
                     BACKEND_CAPABILITIES table, ALL route handlers,
                     progress/cancellation, LLM proxy, video file serving,
                     static frontend mount, uvicorn entry point
  models.py          Pydantic request/response schemas + size parsing helpers
  prompt_prompts.py  System prompts for the /prompt/rewrite LLM proxy
  backends/
    MediaBackend.py      Base class: execute() contract, cancellation, progress,
                         scheduler install, PNG metadata, dispose()
    schedulers.py        Scheduler families ("flow", "sd") + build_scheduler
    cpu_mirror.py        Fast CPU offload (install_fast_offload, FastOffload, CpuMirror)
    image/<id>.py        One file per image backend; module name == class name == backend id
    video/<id>.py        Video backends; sdserver.py = sd-server child process, sizing.py
    audio/<id>.py        Audio backends; encoding.py = shared audio encode (mp3/opus/...)
    upscale/<id>.py      Upscalers; __init__.py holds shared limits + output-size validation
    vector/<id>.py       Vectorizers (image -> SVG); svgtools.py = sanitizer/crop/preview,
                         unlimited_svg/ = vendored patched model runtime
config.example.yml   Committed config template (all supported keys, with comments)
config.yml           Local active config (gitignored; ${VAR} and ${VAR:-default} expansion)
frontend/            Svelte 5 + Vite SPA (npm, not uv)
  src/App.svelte           Shell/layout + top-level app state wiring
  src/components/          PromptForm (the big form), ResultGrid, History, MediaBin,
                           CropDialog, TemplateCombobox, PromptTemplates, KindFilter,
                           EditingImages, AudioThumb, ImageSizeCaption, MediaFrame
  src/lib/api.js           All fetch calls to the API (snake_case field mapping lives here)
  src/lib/*.js             Feature modules: db.js (IndexedDB), media-bin.svelte.js,
                           draft.js, video.js, crop.js, size-options.js, video-options.js,
                           upscale-options.js, audio-options.js, prompt-templates.js,
                           selection.js, sounds.js, clipboard-images.js, storage.js, zoom.js
  dist/                  Built SPA — served at "/" by the Python server (mounted after
                         all API routes so API routes win)
tests/               Backend tests (unittest-based; fake_sd_server.py = test double)
docs/                Per-model docs (QWENIMAGE21.md, MINIMAXH3VIDEO.md, ...) +
                     ADDING-MODELS.md — the integration contract for new models
scripts/             Reproducible model download/conversion scripts (committed)
models/              Model weights (GGUF + component dirs) — gitignored, huge
vendor/              Pinned third-party code: ming-image (pinned commit),
                     SenseNova-U1 (pinned commit, see docs/SENSENOVAU16.md),
                     stable-diffusion.cpp (build/bin/sd-server)
_untracked/, tmp/    Local scratch (gitignored) — put throwaway work in tmp/
plans/               Working design notes for in-flight features
Justfile             Task runner: run, media-server-dev/build, push-to-wheeljack, ...
```

## Where to make changes

| Task                                        | Where                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Add / change a backend model                | **Read `docs/ADDING-MODELS.md` first** — it is the integration contract. Backend file in `app/backends/<kind>/<id>.py` (no import registry: `get_backend()` in `app/main.py` imports `app/backends/<kind>/<id>` and looks up the identically named class), then the four registration points: `BACKEND_CAPABILITIES` in `app/main.py`, `backends.<id>` in `config.example.yml` (and local `config.yml`), the backend list in `README.md`, and a per-model doc in `docs/` when conversion/deployment needs notes. |
| API request fields / response shape         | `app/models.py` (schemas) + handler in `app/main.py`. A new request parameter also needs forwarding in `_build_backend_config()` / `_request_extra()` in `app/main.py` and the client mapping in `frontend/src/lib/api.js`.                                                                                                                                                                                                                                                                                      |
| New HTTP endpoint                           | Handler in `app/main.py`; document it in **`API.md`** and in `README.md`'s endpoint list; add a client call in `frontend/src/lib/api.js` if the UI uses it.                                                                                                                                                                                                                                                                                                                                                      |
| LLM proxy (prompt rewrite / describe)       | System prompts in `app/prompt_prompts.py`, route + `llm:` config handling in `app/main.py`. All LLM inference is server-side by design; never move it to the browser.                                                                                                                                                                                                                                                                                                                                            |
| Backend config keys                         | `config.example.yml` (template + docs) and the code that reads them; restart required after config changes.                                                                                                                                                                                                                                                                                                                                                                                                      |
| Cancellation / progress / single-model mode | `app/main.py`: `_register_cancellation`, `_active_progress`, `_acquire_backend`/`_release_backend`, `_unload_backends`, `get_backend` (single-model eviction), `MAX_STORED_VIDEOS`, `_TEMP_DIR`.                                                                                                                                                                                                                                                                                                                 |
| Schedulers                                  | `app/backends/schedulers.py` (families) + `scheduler_family` on the backend class + `BACKEND_CAPABILITIES`; see "Scheduler Selection" in `docs/ADDING-MODELS.md`.                                                                                                                                                                                                                                                                                                                                                |
| CPU offload performance                     | `app/backends/cpu_mirror.py`; see "Offload speed" in `docs/ADDING-MODELS.md`.                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Web UI form / controls                      | `frontend/src/components/PromptForm.svelte` (controls are capability-driven from `GET /backends` — never hardcode a model menu entry).                                                                                                                                                                                                                                                                                                                                                                           |
| Web UI layout / panels                      | `frontend/src/App.svelte` + the components listed above; shared logic in `frontend/src/lib/`.                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Video/audio/upscale specifics               | `app/backends/video/` (sd-server child process in `sdserver.py`), `app/backends/audio/encoding.py`, `app/backends/upscale/__init__.py` (shared limits).                                                                                                                                                                                                                                                                                                                                                          |

## Commands

```bash
just run                          # uv run -m app.main  (port 8100; or uvicorn app.main:app)
just media-server-build           # build frontend into frontend/dist (rebuild after UI changes!)
.venv/bin/python -m unittest discover -s tests   # backend tests (no GPU needed for most)
cd frontend && npm test           # frontend tests (vitest; node env, jsdom per file)
cd frontend && npm run build      # = just media-server-build
```

There are others, but they are off-limits.

Notes:

- The server serves the **built** frontend from `frontend/dist`; after UI changes that should
  be visible on :8100, rebuild (`just media-server-build`).
- The vite dev proxy forwards `/images`, `/videos`, `/health`, `/backends`, `/prompt` but
  **not** `/audio` — test audio features against :8100 (or fix the proxy first).
- Python deps are in `pyproject.toml` (`uv`); note `diffusers` is pinned to a git revision in
  `[tool.uv.sources]`. Frontend deps are in `frontend/package.json` (npm).
- Tests are `unittest` (not pytest-style) — extend nearby tests, don't start a parallel framework.

## Conventions and gotchas

- **Keep `API.md` up to date whenever anything changes that is related to the API** — new
  endpoints, request fields, response shapes, status codes, error semantics, or
  progress/cancellation behavior. `README.md` carries a shorter mirror of the endpoint docs;
  keep the two consistent.
- The top-level `backend:` in `config.yml` is required and there is **no implicit fallback**;
  don't change it unless asked.
- Backends are cached by id and stay in memory: no per-request state on backend instances, and
  in `single_model` mode loading one backend evicts the other (409 if it's mid-generation).
  CPU-only backends (TTS) are exempt.
- Backends receive a ready prompt and return media; keep LLM prompt rewriting out of backends.
- Add a new backend **id** for a materially different checkpoint; never swap weights behind an
  existing id.
- `models/`, `vendor/`, `_untracked/`, `tmp/` are gitignored; keep model binaries out of Git.
  Put reproducible scripts in `scripts/`, throwaway work in `tmp/`.
- Never equate mocked tests with working GPU inference; state what is unverified.
- The host machine may be using it's GPU for LLM inference (that you might be running on). If you can't allocate memory, ask the user to run the test themselves if possible.


## Docs index

- `API.md` — full API reference (endpoints, fields, errors) — **keep current**
- `README.md` — user-facing summary: endpoints + backend list
- `docs/ADDING-MODELS.md` — contract + workflow for adding models (read before touching backends)
- `docs/<MODEL>.md` — per-model notes (conversion, sizing, licenses): QWENIMAGE21(-TURBO),
  MOSSIMAGE, MINIMAXH3IMAGE, MINIMAXH3VIDEO, MING-IMAGE-DESIGN, FIBO2, KANDINSKY-IMAGESR,
  KREA2TURBO, SENSENOVAU16, UNLIMITEDSVG
