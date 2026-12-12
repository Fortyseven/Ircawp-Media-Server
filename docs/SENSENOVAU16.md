# SenseNova-U1.6 (`sensenovau16`)

Text-to-image backend for [SenseNova-U1.6-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT)
(OpenSenseNova, Apache-2.0), run from the authors' **official Q4_0 GGUF**. A native
multimodal model on the NEO-unify architecture: one network that understands and
generates images, working in **pixel space (no VAE)** with a flow-matching Euler
sampler. This backend exposes **text-to-image only**.

## Runtime (not Diffusers)

There is no Diffusers pipeline. The backend imports the upstream runtime from a
pinned clone in `vendor/SenseNova-U1` (gitignored, like `vendor/ming-image`):

```bash
git clone https://github.com/OpenSenseNova/SenseNova-U1.git vendor/SenseNova-U1
git -C vendor/SenseNova-U1 checkout 79389c582e6afa887207f0a377762b31c305c5de   # 2026-12-06
```

The backend appends `vendor/SenseNova-U1/src` to `sys.path` and imports
`sensenova_u1` (its model/config registration with Transformers is a process-wide
side effect, harmless to the other backends). It uses the runtime's own
`load_model_and_tokenizer_for_format(..., model_format="gguf")` and
`make_offload_ctx`, and re-implements the ~20-line `SenseNovaU1T2I` wrapper, which
lives in an example script rather than the package.

The upstream `pyproject.toml` pins `requires-python <3.14` and `torch==2.8.0`. This
repo runs Python 3.14 / torch 2.14 / Transformers 5.17 and the tested path (GGUF,
SDPA attention, text-to-image) works there, but that is only what was run; other
paths (flash-attn, FP8/INT8 native checkpoints, editing) were not tried.

GGUF loading uses Diffusers' `GGUFParameter` quantizer (already a dependency); the
GGUF extra of upstream (`gguf`, `diffusers`) is satisfied by `pyproject.toml`.

## Local artifacts

Everything the backend needs is in `models/sensenova-u1.6/` (self-contained, 12 GB)
plus `vendor/SenseNova-U1/` (1.2 GB clone): no Hugging Face access is needed at run
time, and the repo is not gated. Back up both directories.

```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download( \
  'sensenova/SenseNova-U1.6-8B-MoT-GGUF', revision='78774504dd6316c48ba4704df0ce805684df70eb', \
  allow_patterns=['SenseNova-U1.6-8B-MoT-Q4_0.gguf','config.json','tokenizer_config.json', \
  'vocab.json','merges.txt','special_tokens_map.json','added_tokens.json','LICENSE'], \
  local_dir='models/sensenova-u1.6')"
```

| File                           | Size             | sha256 (first 16)  | Tensors                    |
| ------------------------------ | ---------------- | ------------------ | -------------------------- |
| `SenseNova-U1.6-8B-MoT-Q4_0.gguf` | 12,281,421,216 B | `135ccdde87ebf92f` | 589 Q4_0, 527 F32 (1,116) |

This is the authors' own conversion (not self-quantized): this repo's usual "retain an
F16 and quantize from it" step does not apply, because the source would be the 35 GB
bf16 base and the runtime only validates the official file. Q6_K (16.6 GB) and Q8_0
(20.7 GB) also exist upstream and load the same way if more quality is wanted; they
were not tried. Q4_0 is a plainer 4-bit format than the Q4_K_S used for the other
backends here.

## Settings

| Item            | Value                                                                  |
| --------------- | ---------------------------------------------------------------------- |
| Steps           | 50 (upstream default for the base checkpoint)                          |
| Guidance        | `cfg_scale` 4.0, `cfg_norm` none, `cfg_interval` (0, 1)                |
| Timestep shift  | 3.0                                                                    |
| Size            | multiples of **32** (image patch); upstream's default bucket is 4 MP   |
| Aspect          | upstream accepts 1:3 to 3:1                                            |
| Dtype/attention | bfloat16, SDPA                                                         |

Sizes arrive from the server as multiples of 16; the backend **snaps them to the
nearest multiple of 32** (minimum 32) and records the actual `width`/`height` in the
PNG metadata, so a 1000x1000 request returns 992x992 and a 1008-wide one returns 1024.
Aspect ratios outside 1:3..3:1 are not rejected; quality there is unknown.

Not exposed: upstream's `think_mode` (the model reasons in text before drawing; that
is model-side prompt rewriting, which this repo keeps out of backends), batch size > 1,
CFG normalisation modes, and `cfg_interval`.

## Guidance and resolution (what actually drives quality)

Use the default **CFG 4** (the UI's "cfg scale" box only says "default"; leave it blank
or type 4). Upstream uses 4.0 for every 50-step run; CFG 1.0 only appears with the
8-step distilled LoRA, which does not apply to this GGUF. Measured on the same seed:

- CFG 1 (no guidance): mangled subjects and garbled lettering, on a simple scene.
- CFG 2-3: fine on simple scenes (animal with a sign, a portrait), but **fine detail
  collapses** on a texture-heavy prompt: a macro eye at CFG 2 came out with smooth,
  plasticky skin, vague lashes and a mushy window reflection.
- CFG 4-5: noticeably sharper (pores, individual lash strands, vessels, crisp reflection).

Detail also scales with canvas size because the model works in pixel space with a
32-pixel patch. Same prompt and seed, CFG 4, 50 steps, `full` mode, RTX 4090:

| Canvas      | Generation | Peak VRAM allocated | Notes                                           |
| ----------- | ---------- | ------------------- | ----------------------------------------------- |
| 1024x768    | 18 s       | 11.3 GiB            | good                                            |
| 1536x1152   | 33 s       | 11.8 GiB            | clearly more micro-detail                       |
| 2048x1536   | 57 s       | 12.5 GiB            | richest; upstream's default bucket is ~4 MP     |

`balanced` mode was not measured at these larger sizes. Raise `max_output_size` (the
config value is the longest edge) for detail-heavy prompts.

## Configuration

```yaml
backends:
    sensenovau16:
        max_output_size: 1024
        steps: 50
        cfg_scale: 4.0
        model_dir: "models/sensenova-u1.6" # GGUF + config/tokenizer files
        # gguf: "models/sensenova-u1.6/SenseNova-U1.6-8B-MoT-Q4_0.gguf"
        vram_mode: "balanced" # full | fast | balanced | low
        # timestep_shift: 3.0
        # attn_backend: "sdpa"
```

Local files only (URLs are rejected, missing files stop startup before any loading).
`cfg_scale` is the capability's native guidance key, so the request's guidance
override reaches it; `steps` is honoured from the request. No `negative_prompt`
(the runtime has none), no scheduler choice.

`vram_mode` (upstream's layer offload; output is identical across modes):

- `balanced` (default): layers stream from system RAM with async prefetch. ~2 GiB
  VRAM, ~11 GB RAM, best when the GPU is shared with the host's LLM.
- `full`: whole model resident, ~11 GiB VRAM, ~30% faster, ~3 GB RAM.
- `fast` / `low`: other trade-offs, not measured here.

## Measured (2026-12-12, RTX 4090 24 GB)

GPU otherwise idle apart from ~2.3 GiB held by other processes. 1024x1024, seed 11,
50 steps, CFG 4, prompt with in-image text. Times include prompt encoding and offload
swaps, not the first load.

| Mode       | Load  | Generation | Peak VRAM allocated | Process RSS |
| ---------- | ----- | ---------- | ------------------- | ----------- |
| `full`     | 16 s  | 21.5 s     | 11.23 GiB           | 2.9 GiB     |
| `balanced` | 7-8 s | 28.4-30.7 s | 2.21 GiB           | 11.0 GiB    |

Other timings (`balanced`): 768x768, 10 steps, CFG 4: 11.6 s; same with CFG 1.0 (one
forward per step): 3.6 s; 1344x768, 30 steps through the HTTP API: 28 s including the
first-request model load. `balanced` output was **bit-identical** to `full` (no
differing pixel) and the backend reproduced the standalone run exactly.

Cancellation was exercised for real under layer offload: a request cancelled mid-run
stopped after a few seconds (step 17 of 50), wrote no file, left 0.01 GiB allocated,
and the next request ran normally.

## Distilled 4/8-step LoRAs: why they are not used

The authors' speed-up is 4- and 8-step LoRAs for the *bf16* base, **merged into the
weights** before generation (`load_and_merge_lora_weight_from_safetensors`); the
runtime has no unmerged-adapter path. A LoRA cannot be merged into a Q4_0 GGUF (the
delta is below the quantization resolution), so the GGUF runs the full 50-step
schedule. At 1 MP that is 21-31 s here, which is acceptable; a 2 MP+ canvas will be
noticeably slower. The alternatives, each a separate piece of work and a *new backend
id* (never swap weights behind an existing id): merge the 8-step LoRA into the bf16
base (35 GB download) and quantize the result, or add an unmerged-LoRA path as done for
`mossimage8`. Neither was attempted; whether a 4-bit quant keeps the distilled
behaviour is unknown.

## Verified vs not

Verified on this host: runtime imports and runs under this repo's Python/torch/
Transformers; GGUF load (589 quantized layers dequantized at forward time); real GPU
generation in `full` and `balanced` modes; bit-identical output across the two;
coherent images, correct in-image text ("SENSENOVA"); seed, steps, guidance and size
reaching the model; 32-multiple snapping; PNG metadata; per-step progress (exactly
N of N, guided and unguided); real mid-run cancellation and recovery; `/backends`
listing and `/images/generations` through the live server; clear refusal on
`/images/edits` (HTTP 500 with the message; same error path as `krea2turbo`, and `mossimage` raises the same way).

Not verified: quality against the bf16 base (no same-seed comparison; Q4_0 judged by
eye on two prompts); Q6_K/Q8_0; sizes above ~1.4 MP; `fast`/`low` modes; editing,
interleaved generation and self-correction (upstream validates only text-to-image for
the GGUF, and this backend does not expose them); flash-attn; offline operation with
network disabled; `vendor/` portability to another host; the frontend model picker.
