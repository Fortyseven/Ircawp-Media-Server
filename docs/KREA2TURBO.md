# Krea-2-Turbo (`krea2turbo`)

Text-to-image backend for [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo)
(v1.0, 2026-06-22): a 13B diffusion transformer distilled from Krea 2 Raw, Qwen3-VL
text conditioning, Qwen-Image VAE. Diffusers `Krea2Pipeline` (present in the pinned
Diffusers revision). **Text-to-image only**: no editing, no negative prompt, no
scheduler choice.

## Licence and access

- **Gated** repository: accept the Krea 2 Community License on Hugging Face and have a
  token cached (`~/.cache/huggingface/token`) before the first download.
- Krea 2 Community License plus the Krea Acceptable Use Policy. It requires deployers
  to implement content filtering or equivalent review; this server does none.
  Read `LICENSE.pdf` in the repo before any hosted or commercial use.

## Official settings (model card / `model_index.json`)

| Item          | Value                                                                              |
| ------------- | ---------------------------------------------------------------------------------- |
| Steps         | 8                                                                                  |
| Guidance      | 0.0 (CFG disabled; `guidance_scale > 0` enables the Krea convention `cond + g * (cond - uncond)`) |
| Shift         | `is_distilled: true` makes the pipeline use fixed `mu = 1.15`                      |
| Sigmas        | `linspace(1, 1/steps, steps)` (pipeline default; not overridden by the backend)    |
| Size          | multiples of 16; the card's example uses 2048x2048                                 |
| Text encoder  | `Qwen3VLModel` (4B-class, hidden layers 2,5,...,35 fused), 8.3 GB bf16             |
| VAE           | `AutoencoderKLQwenImage`                                                           |

## Local artifacts

Built from the Diffusers-layout shards (`transformer/*.safetensors`, 25 GB; the
26 GB `turbo.safetensors` in the repo is a duplicate original-layout file and is not
downloaded). Source revision `98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7`.

```bash
# Download everything except the duplicate single file (about 36 GB).
.venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('krea/Krea-2-Turbo', ignore_patterns=['turbo.safetensors','images/*','*.pdf'])"

TMPDIR=$PWD/tmp .venv/bin/python scripts/convert_krea2turbo_to_gguf.py \
    --out models/krea2_turbo_F16.gguf

/home/fortyseven/dev/_outside/llama.cpp/build/bin/llama-quantize \
    --tensor-type img_in=f16 --tensor-type final_layer=f16 \
    --tensor-type text_fusion.projector=f16 \
    --tensor-type time_embed=q8_0 --tensor-type time_mod_proj=q8_0 \
    --tensor-type txt_in=q8_0 \
    models/krea2_turbo_F16.gguf models/krea2_turbo_Q4_K_S.gguf Q4_K_S

.venv/bin/python scripts/verify_krea2turbo_gguf.py models/krea2_turbo_Q4_K_S.gguf
```

| File   | Size             | Tensor types                                          |
| ------ | ---------------- | ----------------------------------------------------- |
| F16    | 25,643,166,176 B | 264 F16, 166 F32 (matrices F16, vectors/tables F32)   |
| Q4_K_S | 7.4 GB (4.60 BPW) | 256 Q4_K, 5 Q8_0, 3 F16, 166 F32                      |

Retain the F16 file; derive any other quant from it. Both files match all 430 official
tensor names and shapes (`verify_krea2turbo_gguf.py`).

Quantization policy: the 28 main blocks and the text-fusion blocks are Q4_K. Kept
higher because a 4-bit error there is disproportionately visible: `img_in` and
`final_layer.linear` (input/output projections, F16), `text_fusion.projector`
(a 1x12 mixing weight, F16), and the conditioning path `time_embed`, `time_mod_proj`,
`txt_in` (Q8_0). `scale_shift_table` modulation parameters are 2-D but are written
and kept F32 (llama-quantize would otherwise treat them as weights).

The converter uses the `qwen2` metadata workaround and Krea-2 dimensions
(6144 / 28 layers) only so llama-quantize accepts the file; do not reuse it for other
architectures.

### Gotcha: flattened `text_fusion.projector.weight`

The official tensor is (1, 12). llama-quantize rewrites the file and drops the
trailing unit dimension, so the Q4_K_S file holds (12,), which fails Diffusers' shape
check. The F16 file keeps (1, 12). The backend therefore reads the GGUF itself
(`_load_gguf_state_dict`) and reshapes that one tensor before handing the state dict
to `from_single_file`. A registered single-file mapping function would **not** help:
Diffusers skips it when the checkpoint keys already match the model's.

## Configuration

```yaml
backends:
    krea2turbo:
        max_output_size: 1024
        steps: 8
        gguf: "models/krea2_turbo_Q4_K_S.gguf" # local file only; URLs rejected
        base_model: "krea/Krea-2-Turbo" # text encoder, VAE, tokenizer, scheduler
        text_encoder_4bit: true # bitsandbytes NF4 (default true)
        fast_offload: true # see cpu_mirror.py (default true)
        # vae_tiling: true
```

The text encoder, VAE and tokenizer still come from the (gated) base repo via the
Hugging Face cache, so this backend is **not** offline-standalone: back up
`~/.cache/huggingface/hub/models--krea--Krea-2-Turbo` too (or point `base_model` at a
local copy of it) and test offline before relying on it.

Capabilities: `seed` honoured; `steps: False` (the client hides the steps control; the
API/config still accept a value, which is passed through, but only 8 is established for
this distillation); no `cfg`, no `negative_prompt`, no `scheduler_family`.

## Measured (2026-12-12, RTX 4090 24 GB)

GPU otherwise idle apart from ~2.1 GiB held by other processes. Seed 11, same prompt.
First pipeline load from the warm HF cache took about 10 s.

| Case                              | Time (warm) | Peak VRAM allocated |
| --------------------------------- | ----------- | ------------------- |
| 1024x1024, stock offload          | 17.6 s      | 7.76 GiB            |
| 1024x1024, fast offload           | 13.5 s      | 7.76 GiB            |
| 1344x768, fast offload            | 13.5 s      | 7.75 GiB            |
| 2048x2048, fast offload           | 55.3 s      | 16.79 GiB           |

~1.5 s per denoising step at 1024². Times include prompt encoding and offload swaps
but not the first-request load. Fast offload output was **bit-identical** to stock
(no differing pixel) and 23% faster. The 2048 canvas fits only when the card is
otherwise idle (the host's LLM can hold most of the VRAM); 1024 is the default.

## Verified vs not

Verified on this host: F16/Q4_K_S conversion and tensor audit; real GPU generation at
1024x1024, 1344x768, 2048x2048; PNG metadata (seed, 8 steps, guidance 0.0, size);
same-seed determinism; stock vs fast offload identity; `/backends` listing and
`/images/generations` with `model: "krea2turbo"` through the live server; a prompt with
in-image text ("KREA" sign) rendered correctly and looked clean at Q4_K_S.

Not verified: quality against the unquantized bf16 reference (no same-seed bf16
comparison was run, so the Q4_K_S/Q8_0 policy is judged by eye only); live HTTP
cancellation and progress polling (the callback is unit-tested with a mock only);
offline operation; `vae_tiling`; the frontend selection flow.
