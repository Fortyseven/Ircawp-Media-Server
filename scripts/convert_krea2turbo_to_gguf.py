"""Convert the Krea-2-Turbo transformer to an unquantized GGUF without renaming tensors.

Reads the official Diffusers-layout shards (`transformer/*.safetensors`), keeps all
430 tensor names, writes matrices as F16 and vectors/norms as F32. The
`scale_shift_table` modulation parameters are written as F32 as well (they are
2-D, so a quantizer would otherwise treat them as weights).

The qwen2 architecture key is spoofed only so llama-quantize accepts the file; it
does not describe the diffusion model. The backend loads tensors by name through
Diffusers' GGUF loader and ignores the language-model metadata. Dimensions below
are Krea-2's own (dim 48 heads x 128 = 6144, 28 blocks); do not reuse them for
another architecture.

BF16 has a wider range than F16; the converter fails if any matrix overflows F16
(use --matrix-dtype bf16 in that case).
"""

import argparse
import json
from pathlib import Path

import gguf
from huggingface_hub import hf_hub_download
import safetensors
import torch

DIM = 6144
NUM_LAYERS = 28
INDEX_NAME = "transformer/diffusion_pytorch_model.safetensors.index.json"
F32_NAMES = ("scale_shift_table",)


def _resolve(repo, filename):
    local = Path(repo)
    if local.is_dir():
        return str(local / filename)
    return hf_hub_download(repo_id=repo, filename=filename)


def convert(repo, out, matrix_dtype="f16"):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(_resolve(repo, INDEX_NAME), encoding="utf-8") as index_file:
        index = json.load(index_file)

    if matrix_dtype == "f16":
        torch_matrix, ggml_matrix = torch.float16, gguf.GGMLQuantizationType.F16
    else:
        torch_matrix, ggml_matrix = torch.bfloat16, gguf.GGMLQuantizationType.BF16

    model_name = Path(repo).name if Path(repo).is_dir() else repo.rsplit("/", 1)[-1]
    writer = gguf.GGUFWriter(str(out), "qwen2", use_temp_file=True)
    tensor_count = 0
    try:
        writer.add_name(f"{model_name} {matrix_dtype.upper()}")
        writer.add_source_repo_url(f"https://huggingface.co/{repo}")
        writer.add_description(
            f"{model_name} transformer tensors converted to {matrix_dtype.upper()}/F32; "
            "qwen2 metadata is spoofed only for llama-quantize compatibility."
        )
        writer.add_context_length(4096)
        writer.add_embedding_length(DIM)
        writer.add_block_count(NUM_LAYERS)
        writer.add_layer_norm_rms_eps(1e-5)

        for shard_name in dict.fromkeys(index["weight_map"].values()):
            shard_path = _resolve(repo, f"transformer/{shard_name}")
            with safetensors.safe_open(
                shard_path, framework="pt", device="cpu"
            ) as shard:
                for name in shard.keys():
                    source = shard.get_tensor(name)
                    keep_f32 = source.ndim < 2 or any(n in name for n in F32_NAMES)
                    if keep_f32:
                        tensor = source.to(dtype=torch.float32)
                        raw_dtype = gguf.GGMLQuantizationType.F32
                    else:
                        tensor = source.to(dtype=torch_matrix)
                        raw_dtype = ggml_matrix
                        if matrix_dtype == "f16" and not torch.isfinite(tensor).all():
                            raise ValueError(f"{name} overflows F16")
                    # numpy has no bfloat16: hand the writer the raw 16-bit view.
                    array = (
                        tensor.view(torch.int16).numpy()
                        if raw_dtype == gguf.GGMLQuantizationType.BF16
                        else tensor.numpy()
                    )
                    writer.add_tensor(
                        name,
                        array,
                        raw_shape=tensor.shape,
                        raw_dtype=raw_dtype,
                    )
                    tensor_count += 1
                    del source, tensor, array

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()

    print(f"Wrote {tensor_count} tensors to {out} ({out.stat().st_size} bytes)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="krea/Krea-2-Turbo")
    parser.add_argument(
        "--out", type=Path, default=Path("models/krea2_turbo_F16.gguf")
    )
    parser.add_argument("--matrix-dtype", choices=("f16", "bf16"), default="f16")
    args = parser.parse_args(argv)
    convert(args.repo, args.out, args.matrix_dtype)


if __name__ == "__main__":
    main()
