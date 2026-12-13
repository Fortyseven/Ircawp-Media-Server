# Patches against upstream Unlimited-SVG

Upstream: <https://huggingface.co/baidu/Unlimited-SVG>, revision
`b639846504cd82058351bd2db65da17c4a848b6c`, MIT licensed (`LICENSE`, copyright Baidu).
The files here are the upstream remote-code files (`modeling_unlimitedsvg.py`,
`modeling_deepseekv2.py`, `deepencoder.py`, `configuration_deepseek_v2.py`,
`conversation.py`) plus `runtime.py` and this note (ours). `configuration_deepseek_v2.py` and
`conversation.py` are unchanged. Edits in the code are marked `[patched ...]`.

The upstream code targets transformers 4.46. On 5.x it runs without raising but produces
wrong SVG. This package (every patch below, loaded through `runtime.load` in the project venv:
transformers 5.17, Python 3.14, no `trust_remote_code`) was checked on a real RTX 4090 against
upstream running on transformers 4.46.3: the raw output text was identical on 6 images (~100 to
12000 tokens), re-checked after the final refactors.
`tests/test_unlimitedsvg_runtime.py` guards each 5.x hazard on tiny CPU models.

## transformers 5.x hazards

1. **`LlamaAttention` removed as a dependency.** Its signature and RoPE plumbing changed in
   5.x. `DeepseekV2MHAAttention` (eager, default RoPE, fp32 softmax, additive 4-D mask) replaces
   it; parameter names (`q_proj`, `k_proj`, `v_proj`, `o_proj`) still match the checkpoint.
   `RopeOracleTests` compares it with 5.17's own `LlamaAttention`. The legacy-mask helper,
   flash-attn and `torch.fx` imports are removed or shimmed (docstring decorators,
   `ALL_LAYERNORM_LAYERS`); only the eager MHA path (`use_mla=false`) is used.
2. **Config `__init__` dropped.** 5.x makes config subclasses dataclasses and generates a new
   `__init__` for those without one, silently losing every `DeepseekV2Config` default (`rope_theta`,
   `hidden_act`, ...). `UnlimitedSVGConfig` defines `__init__(self, **kwargs)` to keep them.
3. **Meta-device buffers.** 5.x builds models on the meta device, so a buffer computed in
   `__init__` and absent from the checkpoint comes back as uninitialised memory.
   - The RoPE `inv_freq` is no longer a buffer: it is computed on the CPU per device and cached in a
     plain dict. It must be computed on the CPU: CUDA `pow` differs by one ulp, which MoE routing
     amplified into ~3% token disagreements against upstream.
   - CLIP `position_ids` (not in the checkpoint) is built on the fly with `torch.arange` in
     `CLIPVisionEmbeddings.forward`; the unused buffer is still declared.
4. **`position_ids` and cache handling in `prepare_inputs_for_generation`.** `generate()` now
   passes full-length `position_ids` and a `Cache` object is truthy even when empty, so the
   `if past_key_values:` trim never ran. Both `UnlimitedSVGForCausalLM` and the base
   `DeepseekV2ForCausalLM` now trim `position_ids` to the new tokens whenever the cache holds
   tokens. `seen_tokens` is gone; the cache length comes from `get_seq_length()` and the limit from
   `get_max_length(0)` (`-1` or less: unbounded). The index matters: `get_max_length()` without one
   raises on an empty `DynamicCache` (no layers yet, i.e. the first step). The deprecated
   `get_max_cache_shape()` just delegates to `get_max_length(0)` and logs on every step. Legacy tuple
   caches and `get_usable_length` are removed; `config.output_attentions`, `output_hidden_states`,
   `use_return_dict` and `pad_token_id` are read with defaults.
5. **`GenerationMixin`.** `PreTrainedModel` no longer inherits it; AutoModel plus remote code used
   to bolt it on at load time. `DeepseekV2ForCausalLM` (and so `UnlimitedSVGForCausalLM`) now
   lists it as a base, so the class can generate when built directly.

## Other changes

6. **No `addict` / `easydict`.** A small `adict` (a `dict` with attribute access) in
   `deepencoder.py` replaces both; the one `addict.Dict(...)` call site and the
   `vit_model_cfg` use it. `typing.Dict` is imported for the annotations that upstream
   resolved to `addict.Dict`.
7. **No `eval()` on model output.** The `save_results` and `test_compress` branches of
   `infer()` (which `eval()`ed text the model generated) and the helpers only they used
   (`re_match`, `extract_coordinates_and_label`, `draw_bounding_boxes`,
   `process_image_with_refs`) are deleted, with the imports that became unused
   (`matplotlib`, `tqdm`, `numpy`, `re`, `ImageDraw`, `ImageFont`). The `eval_mode` path is unchanged.
8. **`infer(generation_kwargs=None)`.** Replaces the hard-coded `max_new_tokens=8192,
   no_repeat_ngram_size=35, temperature=0.0`. Defaults (`DEFAULT_GENERATION_KWARGS`) are the
   model README's settings: `max_new_tokens=30000, no_repeat_ngram_size=0, do_sample=False,
   repetition_penalty=1`, no `temperature`. Caller kwargs are merged over them without
   mutating the caller's dict, so callers never need to patch `generate`. `.cuda()` and
   `torch.autocast("cuda")` stay.
9. **`disable_torch_init` removed.** It replaced `torch.nn.Linear/LayerNorm.reset_parameters` with
   no-ops for the whole process, which would leave layers of any later-loaded backend
   uninitialised. `MoEGate.reset_parameters` was renamed `_init_gate_weight` (same body).
10. **`runtime.py` (new).** `load_tokenizer` reads `tokenizer.json` through
    `PreTrainedTokenizerFast` and `load` builds `UnlimitedSVGForCausalLM.from_pretrained(...)`
    directly: no `trust_remote_code`, no AutoModel, no remote code executed from the model directory.
11. **`infer()` is `eval_mode`-only.** Upstream's `eval_mode=False` branch streamed the answer to
    stdout through `NoEOSTextStreamer` and returned `None`. The branch, the streamer class and the
    `TextStreamer` import are deleted; `eval_mode=False` now raises `ValueError` (the parameter stays
    for call compatibility). The single `generate()` call is otherwise unchanged.
12. **Dead code removed from `infer()`.** The `valid_img_tokens` bookkeeping, the `ratio` and
    `image_draw` locals that only fed it, and a redundant `images_seq_mask = []` (reassigned a few lines
    later) are deleted; none of them reached a tensor or `generate()`. The unused imports `requests`,
    `BytesIO`, `InterpolationMode` and `time` are dropped. Side effect: a prompt without an image no
    longer dies on `images[0]` (the backend never takes that path).
