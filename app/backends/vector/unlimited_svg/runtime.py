"""Loading entry points for the vendored Unlimited-SVG model (no remote code, no AutoModel).

The model is built straight from `UnlimitedSVGForCausalLM`, and the tokenizer is the plain
`tokenizer.json` that ships with the weights, so nothing in the model directory is ever
imported or executed.
"""

from pathlib import Path


def load_tokenizer(model_dir):
    """Return the model's tokenizer, read from `tokenizer.json` only (no remote code)."""
    from transformers import PreTrainedTokenizerFast

    directory = Path(model_dir)
    return PreTrainedTokenizerFast(
        tokenizer_file=str(directory / "tokenizer.json"),
        bos_token="<｜begin▁of▁sentence｜>",
        eos_token="<｜end▁of▁sentence｜>",
        pad_token="<｜▁pad▁｜>",
        additional_special_tokens=["<|User|>", "<|Assistant|>"],
        clean_up_tokenization_spaces=False,
    )


def load(model_dir):
    """Return `(model, tokenizer)`: the bfloat16 eval-mode model on the GPU, and its tokenizer."""
    import torch

    from .modeling_unlimitedsvg import UnlimitedSVGForCausalLM

    model = UnlimitedSVGForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    )
    return model.eval().cuda(), load_tokenizer(model_dir)
