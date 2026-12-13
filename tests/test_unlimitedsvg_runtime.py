"""Vendored Unlimited-SVG runtime: transformers-5.x regression tests on tiny CPU models.

`app/backends/vector/unlimited_svg/` is a patched copy of the model's upstream remote-code
package (see its PATCHES.md). The 6.7 GB model is never loaded here; every test builds a
random model a few thousand parameters large. Each hazard below silently corrupted output
on transformers 5.x (no exception, just wrong SVG), so each has a test that fails loudly:

  1. config subclasses lost every `DeepseekV2Config` default
  2. buffers missing from the checkpoint come back as uninitialised memory
  3. `generate()` hands over full-length position_ids and an empty cache is falsy
  4. the upstream `LlamaAttention` dependency changed its RoPE plumbing

GPU behaviour (and bit-equality with upstream) was checked by hand; see PATCHES.md.
"""

import ast
import contextlib
import importlib
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

REPO = Path(__file__).resolve().parent.parent
PACKAGE = "app.backends.vector.unlimited_svg"
PACKAGE_DIR = REPO / "app" / "backends" / "vector" / "unlimited_svg"
MODEL_DIR = REPO / "models" / "unlimited-svg"

# A small MoE decoder: layer 0 dense, layer 1 mixture-of-experts, plain MHA (no MLA).
TINY = dict(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    moe_intermediate_size=16,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    n_shared_experts=1,
    n_routed_experts=4,
    num_experts_per_tok=2,
    first_k_dense_replace=1,
    use_mla=False,
    topk_method="greedy",
    n_group=1,
    topk_group=1,
    max_position_embeddings=128,
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=0,
)


def _mod(name):
    return importlib.import_module(f"{PACKAGE}.{name}")


def _tiny_model(kind, seed=0, generative=False):
    """A float32 eval-mode random model on CPU; `kind` is "deepseek" or "unlimitedsvg".

    `generative` builds the class with GenerationMixin if it lacks it (see _with_generate).

    The decisive weights (std 0.3, not the 0.02 init) keep the logits well separated, so
    greedy argmax never sits on a float-rounding tie.
    """
    torch.manual_seed(seed)
    if kind == "deepseek":
        config = _mod("configuration_deepseek_v2").DeepseekV2Config(**TINY, attn_implementation="eager")
        model = _mod("modeling_deepseekv2").DeepseekV2ForCausalLM(config)
    else:
        svg = _mod("modeling_unlimitedsvg")
        config = svg.UnlimitedSVGConfig(**TINY, attn_implementation="eager")
        with _stub_vision_towers():
            cls = _with_generate(svg.UnlimitedSVGForCausalLM) if generative else svg.UnlimitedSVGForCausalLM
            model = cls(config)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.3)
    return model.eval()


@contextlib.contextmanager
def _stub_vision_towers():
    """Replace the SAM and CLIP towers (hundreds of MB) with parameterless stubs.

    The text decoder is the code under test; with all-zero image tensors the model skips
    the vision path entirely, exactly as it does for a text-only continuation step.
    """
    svg = _mod("modeling_unlimitedsvg")
    with (
        patch.object(svg, "build_sam_vit_b", lambda *a, **k: torch.nn.Identity()),
        patch.object(svg, "build_clip_l", lambda *a, **k: torch.nn.Identity()),
    ):
        yield


def _text_only_kwargs(length):
    """The image kwargs UnlimitedSVGForCausalLM insists on; all zero means "no image"."""
    return dict(
        images=[(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 8, 8))],
        images_seq_mask=torch.zeros(1, length, dtype=torch.bool),
        images_spatial_crop=torch.zeros(1, 2, dtype=torch.long),
    )


def _with_generate(cls):
    """Return `cls`, or `cls` plus GenerationMixin if it cannot generate by itself.

    transformers' own auto classes bolt the mixin onto remote-code models at load time.
    This keeps the generation-logic tests independent of whether the vendored class
    inherits it directly; `test_causal_lm_class_can_generate_on_its_own` checks that.
    """
    if hasattr(cls, "generate"):
        return cls
    from transformers.models.auto.auto_factory import add_generation_mixin_to_remote_model

    return add_generation_mixin_to_remote_model(cls)


class ConfigDefaultsTests(unittest.TestCase):
    def test_config_subclass_keeps_every_deepseek_default(self):
        # transformers 5.x generates a fresh __init__ for config subclasses that do not
        # define one, silently dropping DeepseekV2Config.__init__ and all its defaults.
        config = _mod("modeling_unlimitedsvg").UnlimitedSVGConfig(hidden_size=32)
        self.assertEqual(config.hidden_size, 32)
        self.assertEqual(config.rope_theta, 10000.0)
        self.assertEqual(config.hidden_act, "silu")
        self.assertIs(config.attention_bias, False)
        self.assertEqual(config.rms_norm_eps, 1e-6)
        self.assertEqual(config.attention_dropout, 0.0)

    def test_deepseek_config_keeps_its_defaults_too(self):
        config = _mod("configuration_deepseek_v2").DeepseekV2Config(hidden_size=32)
        self.assertEqual(config.rope_theta, 10000.0)
        self.assertEqual(config.hidden_act, "silu")
        self.assertEqual(config.rms_norm_eps, 1e-6)


class CacheCorrectnessTests(unittest.TestCase):
    N = 9

    def _ids(self):
        torch.manual_seed(123)
        return torch.randint(3, TINY["vocab_size"], (1, self.N))

    def _full_logits(self, model, ids, kind):
        extra = _text_only_kwargs(ids.shape[1]) if kind == "unlimitedsvg" else {}
        return model(ids, use_cache=False, **extra).logits

    def test_incremental_decoding_matches_a_full_forward(self):
        for kind in ("deepseek", "unlimitedsvg"):
            for explicit_positions in (True, False):
                with self.subTest(model=kind, explicit_positions=explicit_positions):
                    model, ids = _tiny_model(kind), self._ids()
                    extra = lambda n: _text_only_kwargs(n) if kind == "unlimitedsvg" else {}  # noqa: E731
                    with torch.no_grad():
                        full = self._full_logits(model, ids, kind)
                        # Prefill all but the last 3 tokens, then feed the rest one by one.
                        split = self.N - 3
                        out = model(ids[:, :split], use_cache=True, **extra(split))
                        cache = out.past_key_values
                        self.assertEqual(cache.get_seq_length(), split)
                        for pos in range(split, self.N):
                            kwargs = {}
                            if explicit_positions:
                                kwargs["position_ids"] = torch.tensor([[pos]])
                            step = model(
                                ids[:, pos : pos + 1],
                                past_key_values=cache,
                                use_cache=True,
                                **kwargs,
                                **extra(1),
                            )
                            torch.testing.assert_close(
                                step.logits[:, -1], full[:, pos], atol=1e-4, rtol=1e-4
                            )
                        self.assertEqual(cache.get_seq_length(), self.N)

    def test_generate_matches_a_manual_greedy_loop(self):
        # `generate()` is what the backend calls. Under 5.x it passes full-length
        # position_ids and an empty DynamicCache is falsy; the unpatched
        # prepare_inputs_for_generation then feeds mismatched lengths.
        model, ids = _tiny_model("unlimitedsvg", generative=True), self._ids()
        steps = 6
        with torch.no_grad():
            generated = model.generate(
                ids,
                do_sample=False,
                max_new_tokens=steps,
                eos_token_id=None,
                pad_token_id=0,
                use_cache=True,
                **_text_only_kwargs(self.N),
            )
            current = ids
            for _ in range(steps):
                logits = model(current, use_cache=False, **_text_only_kwargs(current.shape[1])).logits
                top2 = logits[0, -1].topk(2).values
                self.assertGreater(float(top2[0] - top2[1]), 1e-3, "test model too close to a tie")
                current = torch.cat([current, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        self.assertEqual(generated.tolist(), current.tolist())

    def test_causal_lm_class_can_generate_on_its_own(self):
        # runtime.load() builds the class directly (no AutoModel), and 5.x no longer lets
        # PreTrainedModel inherit GenerationMixin; infer() calls self.generate(...).
        cls = _mod("modeling_unlimitedsvg").UnlimitedSVGForCausalLM
        self.assertTrue(callable(getattr(cls, "generate", None)), "UnlimitedSVGForCausalLM has no generate()")
        from transformers import GenerationMixin

        self.assertTrue(issubclass(cls, GenerationMixin))


class PrepareInputsCacheEdgeTests(unittest.TestCase):
    """`prepare_inputs_for_generation` must cope with any Cache state `generate()` can hand it.

    A bare `DynamicCache()` has no layers yet. `get_max_length()` without a layer index takes
    max() over the (empty) layer list and raises, which is why the cache's own deprecated
    `get_max_cache_shape()` delegates to `get_max_length(0)`; the vendored code must do the same.
    """

    N = 6

    def _inputs(self, kind):
        torch.manual_seed(5)
        model = _tiny_model(kind)
        ids = torch.randint(3, TINY["vocab_size"], (1, self.N))
        extra = _text_only_kwargs(self.N) if kind == "unlimitedsvg" else {}
        return model, ids, extra

    def test_empty_bare_cache_is_accepted_and_keeps_all_tokens(self):
        from transformers import DynamicCache

        for kind in ("deepseek", "unlimitedsvg"):
            with self.subTest(model=kind):
                model, ids, extra = self._inputs(kind)
                out = model.prepare_inputs_for_generation(
                    ids,
                    past_key_values=DynamicCache(),
                    attention_mask=torch.ones_like(ids),
                    position_ids=torch.arange(self.N)[None],
                    **extra,
                )
                self.assertEqual(out["input_ids"].shape, (1, self.N))
                self.assertEqual(out["position_ids"].shape, (1, self.N))

    def test_populated_cache_trims_tokens_and_full_length_position_ids(self):
        for kind in ("deepseek", "unlimitedsvg"):
            with self.subTest(model=kind):
                model, ids, extra = self._inputs(kind)
                with torch.no_grad():
                    cache = model(ids, use_cache=True, **extra).past_key_values
                grown = torch.cat([ids, ids[:, :1]], dim=1)  # generate() passes the whole sequence
                out = model.prepare_inputs_for_generation(
                    grown,
                    past_key_values=cache,
                    attention_mask=torch.ones_like(grown),
                    position_ids=torch.arange(self.N + 1)[None],
                    **extra,
                )
                self.assertEqual(out["input_ids"].shape, (1, 1))
                self.assertEqual(out["position_ids"].tolist(), [[self.N]])


class CheckpointRoundTripTests(unittest.TestCase):
    """from_pretrained builds on the meta device in 5.x: anything not in the checkpoint
    is uninitialised memory afterwards."""

    def _write_checkpoint(self, model, directory):
        from safetensors.torch import save_file

        model.config.save_pretrained(directory)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(Path(directory) / "model.safetensors"))

    def test_reloaded_model_reproduces_the_original_logits(self):
        for kind in ("deepseek", "unlimitedsvg"):
            with self.subTest(model=kind), tempfile.TemporaryDirectory() as tmp:
                original = _tiny_model(kind)
                self._write_checkpoint(original, tmp)
                cls = type(original)
                with _stub_vision_towers():
                    reloaded = cls.from_pretrained(tmp, attn_implementation="eager", dtype=torch.float32).eval()

                # RoPE tables are computed on the fly, never stored as buffers.
                buffer_names = [name for name, _ in reloaded.named_buffers()]
                self.assertEqual([n for n in buffer_names if "inv_freq" in n or "_cached" in n], [])

                ids = torch.randint(3, TINY["vocab_size"], (1, 7), generator=torch.Generator().manual_seed(5))
                extra = _text_only_kwargs(7) if kind == "unlimitedsvg" else {}
                with torch.no_grad():
                    expected = original(ids, use_cache=False, **extra).logits
                    actual = reloaded(ids, use_cache=False, **extra).logits
                self.assertTrue(torch.isfinite(actual).all(), "reloaded logits contain NaN/inf")
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


class RopeOracleTests(unittest.TestCase):
    """DeepseekV2MHAAttention replaced the upstream LlamaAttention; compare it with
    transformers 5.17's own LlamaAttention + LlamaRotaryEmbedding using the same weights."""

    HIDDEN, HEADS, LENGTH = 32, 4, 7

    def _pair(self, theta=10000.0):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding

        deepseek = _mod("configuration_deepseek_v2").DeepseekV2Config(
            hidden_size=self.HIDDEN,
            num_attention_heads=self.HEADS,
            num_key_value_heads=self.HEADS,
            use_mla=False,
            attn_implementation="eager",
        )
        llama = LlamaConfig(
            hidden_size=self.HIDDEN,
            num_attention_heads=self.HEADS,
            num_key_value_heads=self.HEADS,
            attention_bias=False,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": theta},
            attn_implementation="eager",
        )
        torch.manual_seed(0)
        reference = LlamaAttention(llama, layer_idx=0).eval()
        mine = _mod("modeling_deepseekv2").DeepseekV2MHAAttention(deepseek, layer_idx=0).eval()
        mine.load_state_dict(reference.state_dict())  # q/k/v/o_proj names must match
        return mine, reference, LlamaRotaryEmbedding(llama)

    def _causal_mask(self, batch):
        t = self.LENGTH
        return torch.full((t, t), float("-inf")).triu(1)[None, None].expand(batch, 1, t, t)

    def test_outputs_match_llama_attention_with_default_rope(self):
        mine, reference, rotary = self._pair()
        torch.manual_seed(1)
        x = torch.randn(2, self.LENGTH, self.HIDDEN)
        mask = self._causal_mask(2)
        for start in (0, 5):  # a continuation (cache) starts at a non-zero position
            with self.subTest(start=start), torch.no_grad():
                positions = torch.arange(start, start + self.LENGTH).unsqueeze(0).expand(2, -1)
                expected, _ = reference(x, position_embeddings=rotary(x, positions), attention_mask=mask)
                actual = mine(x, attention_mask=mask, position_ids=positions)[0]
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_the_oracle_is_sensitive_to_the_rope_base(self):
        # Guards the guard: a different theta must give visibly different output.
        mine, reference, _ = self._pair()
        _, _, other_rotary = self._pair(theta=500000.0)
        x = torch.randn(1, self.LENGTH, self.HIDDEN, generator=torch.Generator().manual_seed(2))
        positions = torch.arange(self.LENGTH).unsqueeze(0)
        mask = self._causal_mask(1)
        with torch.no_grad():
            wrong, _ = reference(x, position_embeddings=other_rotary(x, positions), attention_mask=mask)
            actual = mine(x, attention_mask=mask, position_ids=positions)[0]
        self.assertGreater(float((wrong - actual).abs().max()), 1e-3)


class ClipPositionIdsTests(unittest.TestCase):
    def test_forward_ignores_the_position_ids_buffer(self):
        # The buffer is absent from the checkpoint, so on 5.x it holds whatever was in
        # memory. Forward must build its own arange instead of reading it.
        deepencoder = _mod("deepencoder")
        torch.manual_seed(0)
        embeddings = deepencoder.CLIPVisionEmbeddings(hidden_size=16, image_size=28, patch_size=14).eval()
        for side in (28, 56):  # 56 forces the position-embedding interpolation path
            with self.subTest(side=side), torch.no_grad():
                pixels = torch.randn(2, 3, side, side, generator=torch.Generator().manual_seed(side))
                clean = embeddings(pixels, None)
                buffers = dict(embeddings.named_buffers())
                for name, buf in buffers.items():
                    if name == "position_ids":
                        buf.fill_(10**9)
                try:
                    dirty = embeddings(pixels, None)
                finally:
                    if "position_ids" in buffers:
                        buffers["position_ids"].copy_(torch.arange(embeddings.num_positions)[None])
                self.assertTrue(torch.isfinite(dirty).all())
                torch.testing.assert_close(dirty, clean, atol=0, rtol=0)


class SourceHygieneTests(unittest.TestCase):
    BLOCKED = ("addict", "easydict", "matplotlib")

    def _sources(self):
        self.assertTrue(PACKAGE_DIR.is_dir(), f"{PACKAGE_DIR} does not exist")
        files = sorted(PACKAGE_DIR.rglob("*.py"))
        self.assertTrue(files, "vendored package has no python files")
        return files

    def test_no_eval_or_exec_anywhere(self):
        for path in self._sources():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                # `model.eval()` is nn.Module.eval and fine; only the builtins are banned.
                builtin = isinstance(func, ast.Name) and func.id in ("eval", "exec")
                via_module = (
                    isinstance(func, ast.Attribute)
                    and func.attr in ("eval", "exec")
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "builtins"
                )
                with self.subTest(file=path.name, line=node.lineno):
                    self.assertFalse(builtin or via_module, "eval()/exec() on model output is forbidden")

    def test_no_import_of_removed_dependencies(self):
        for path in self._sources():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                for name in names:
                    with self.subTest(file=path.name, line=node.lineno, module=name):
                        self.assertNotIn(name.split(".")[0], self.BLOCKED)

    def test_no_process_wide_torch_monkeypatching(self):
        """Upstream `infer()` called `disable_torch_init()`, which replaces
        `torch.nn.Linear/LayerNorm.reset_parameters` with no-ops for the whole process.
        In a long-lived server that would leave any layer a later backend creates
        uninitialised, so the vendored copy must neither define nor call it."""
        for path in self._sources():
            text = path.read_text(encoding="utf-8")
            with self.subTest(file=path.name):
                self.assertNotIn("reset_parameters", text)
                self.assertNotIn("disable_torch_init", text)

    def test_model_module_imports_with_the_removed_dependencies_blocked(self):
        prefix = PACKAGE + "."
        saved = {k: v for k, v in sys.modules.items() if k == PACKAGE or k.startswith(prefix)}
        parent = sys.modules.get(PACKAGE.rpartition(".")[0])
        parent_attr = getattr(parent, "unlimited_svg", None)
        for key in saved:
            del sys.modules[key]
        try:
            blocked = {name: None for name in self.BLOCKED}  # None makes `import x` raise ImportError
            with patch.dict(sys.modules, blocked):
                module = importlib.import_module(f"{PACKAGE}.modeling_unlimitedsvg")
            self.assertTrue(hasattr(module, "UnlimitedSVGForCausalLM"))
        finally:
            for key in [k for k in sys.modules if k == PACKAGE or k.startswith(prefix)]:
                del sys.modules[key]
            sys.modules.update(saved)
            if parent is not None and parent_attr is not None:
                parent.unlimited_svg = parent_attr


class InferContractTests(unittest.TestCase):
    def test_signature_takes_generation_kwargs_and_no_result_saving(self):
        infer = _mod("modeling_unlimitedsvg").UnlimitedSVGForCausalLM.infer
        params = inspect.signature(infer).parameters
        self.assertIn("generation_kwargs", params)
        self.assertIsNone(params["generation_kwargs"].default)
        self.assertNotIn("save_results", params)
        self.assertNotIn("test_compress", params)

    def _run_infer(self, **extra):
        """Drive the real infer() on CPU with a recording stand-in for `self`."""
        from unittest.mock import MagicMock

        from PIL import Image

        svg = _mod("modeling_unlimitedsvg")
        recorded = {}

        def fake_generate(input_ids, **kwargs):
            recorded["kwargs"] = kwargs
            return torch.cat([input_ids, torch.tensor([[7, 8, 1]])], dim=1)

        class FakeTokenizer:
            eos_token_id = 1

            def encode(self, text, add_special_tokens=False):
                return [10 + (ord(c) % 50) for c in text]

            def decode(self, ids, **kwargs):
                return "<svg>ok</svg><｜end▁of▁sentence｜>"

        model = MagicMock()
        model.generate.side_effect = fake_generate
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "in.png"
            Image.new("RGB", (64, 64), (200, 30, 30)).save(image_path)
            # infer() moves tensors with .cuda(); keep them on the CPU for this test.
            with patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self):
                with warnings_ignored():
                    result = svg.UnlimitedSVGForCausalLM.infer(
                        model,
                        FakeTokenizer(),
                        prompt="<image> SVG:",
                        image_file=str(image_path),
                        output_path=str(Path(tmp) / "out"),
                        base_size=64,
                        image_size=64,
                        crop_mode=False,
                        eval_mode=True,
                        **extra,
                    )
        return result, recorded["kwargs"]

    def test_infer_applies_the_documented_generation_defaults(self):
        for generation_kwargs in (None, {}):
            with self.subTest(generation_kwargs=generation_kwargs):
                result, kwargs = self._run_infer(generation_kwargs=generation_kwargs)
                self.assertIn("<svg>ok</svg>", result)
                self.assertEqual(kwargs["max_new_tokens"], 30000)
                self.assertEqual(kwargs["no_repeat_ngram_size"], 0)
                self.assertIs(kwargs["do_sample"], False)
                self.assertEqual(kwargs["repetition_penalty"], 1)
                self.assertNotIn("temperature", kwargs)

    def test_infer_merges_generation_kwargs_over_the_defaults(self):
        marker = object()
        given = {
            "max_new_tokens": 321,
            "do_sample": True,
            "temperature": 0.3,
            "logits_processor": marker,
        }
        snapshot = dict(given)
        _, kwargs = self._run_infer(generation_kwargs=given)
        self.assertEqual(kwargs["max_new_tokens"], 321)
        self.assertIs(kwargs["do_sample"], True)
        self.assertEqual(kwargs["temperature"], 0.3)
        self.assertIs(kwargs["logits_processor"], marker)
        # Defaults the caller did not mention survive, and the caller's dict is untouched.
        self.assertEqual(kwargs["no_repeat_ngram_size"], 0)
        self.assertEqual(kwargs["repetition_penalty"], 1)
        self.assertEqual(given, snapshot)


@contextlib.contextmanager
def warnings_ignored():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


class RuntimeModuleTests(unittest.TestCase):
    def test_runtime_exposes_load_and_load_tokenizer(self):
        runtime = _mod("runtime")
        for name in ("load", "load_tokenizer"):
            with self.subTest(function=name):
                function = getattr(runtime, name)
                self.assertTrue(callable(function))
                first = next(iter(inspect.signature(function).parameters))
                self.assertEqual(first, "model_dir")

    @unittest.skipUnless((MODEL_DIR / "tokenizer.json").is_file(), "local model bundle not downloaded")
    def test_load_tokenizer_needs_no_remote_code(self):
        import shutil

        from transformers import AutoTokenizer, PreTrainedTokenizerFast

        runtime = _mod("runtime")

        def spy(original):
            def wrapper(*args, **kwargs):
                self.assertFalse(kwargs.get("trust_remote_code"), "tokenizer loading must not trust remote code")
                return original(*args, **kwargs)

            return wrapper

        with tempfile.TemporaryDirectory() as tmp:
            # Only the data files: with no .py next to them, remote code cannot be loaded.
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                if (MODEL_DIR / name).is_file():
                    shutil.copy(MODEL_DIR / name, Path(tmp) / name)
            self.assertEqual(list(Path(tmp).glob("*.py")), [])
            with (
                patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}),
                patch.object(AutoTokenizer, "from_pretrained", spy(AutoTokenizer.from_pretrained)),
                patch.object(PreTrainedTokenizerFast, "from_pretrained", spy(PreTrainedTokenizerFast.from_pretrained)),
            ):
                tokenizer = runtime.load_tokenizer(tmp)

        image_id = tokenizer.convert_tokens_to_ids("<image>")
        self.assertIsInstance(image_id, int)
        self.assertNotEqual(image_id, tokenizer.unk_token_id)
        ids = tokenizer.encode("<image> SVG:", add_special_tokens=False)
        self.assertEqual(ids.count(image_id), 1)
        self.assertEqual(ids[0], image_id)
        self.assertEqual(image_id, 128815)  # infer() hard-codes this id for the image placeholder
        self.assertEqual(tokenizer.eos_token_id, 1)

    def test_package_ships_its_licence_and_patch_notes(self):
        licence = PACKAGE_DIR / "LICENSE"
        self.assertTrue(licence.is_file(), "LICENSE missing from the vendored package")
        self.assertIn("MIT License", licence.read_text(encoding="utf-8"))
        patches = PACKAGE_DIR / "PATCHES.md"
        self.assertTrue(patches.is_file(), "PATCHES.md missing from the vendored package")
        self.assertGreater(len(patches.read_text(encoding="utf-8").strip()), 100)


if __name__ == "__main__":
    unittest.main()
