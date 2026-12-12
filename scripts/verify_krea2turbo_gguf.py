"""Verify a Krea-2-Turbo GGUF against the official Diffusers-layout safetensors.

Compares every tensor name and logical shape (GGUF shape arrays are reversed
relative to PyTorch) and prints the tensor-type histogram. Exit status 1 on any
mismatch.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import gguf
from huggingface_hub import hf_hub_download
import safetensors

INDEX_NAME = "transformer/diffusion_pytorch_model.safetensors.index.json"


def _resolve(repo, filename):
    local = Path(repo)
    if local.is_dir():
        return str(local / filename)
    return hf_hub_download(repo_id=repo, filename=filename)


def official_shapes(repo):
    with open(_resolve(repo, INDEX_NAME), encoding="utf-8") as f:
        index = json.load(f)
    shapes = {}
    for shard in dict.fromkeys(index["weight_map"].values()):
        with safetensors.safe_open(_resolve(repo, f"transformer/{shard}"), "pt") as s:
            for name in s.keys():
                shapes[name] = tuple(s.get_slice(name).get_shape())
    return shapes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf_path", type=Path)
    parser.add_argument("--repo", default="krea/Krea-2-Turbo")
    args = parser.parse_args(argv)

    expected = official_shapes(args.repo)
    reader = gguf.GGUFReader(str(args.gguf_path))
    actual = {t.name: tuple(reversed(t.shape.tolist())) for t in reader.tensors}
    # 1-D GGUF tensors have a single dim; official 0-d scalars do not occur here.
    problems = []
    for name in sorted(expected.keys() - actual.keys()):
        problems.append(f"missing in GGUF: {name}")
    for name in sorted(actual.keys() - expected.keys()):
        problems.append(f"unexpected in GGUF: {name}")
    for name in sorted(expected.keys() & actual.keys()):
        squeeze = lambda shape: tuple(d for d in shape if d != 1)  # noqa: E731
        if expected[name] != actual[name] and squeeze(expected[name]) == squeeze(actual[name]):
            # llama-quantize drops trailing unit dims; the backend restores them.
            print(f"note: {name} official {expected[name]} gguf {actual[name]} (unit dim dropped)")
        elif expected[name] != actual[name]:
            problems.append(f"shape {name}: official {expected[name]} gguf {actual[name]}")

    types = collections.Counter(t.tensor_type.name for t in reader.tensors)
    print(f"{len(actual)} GGUF tensors vs {len(expected)} official; types: {dict(types)}")
    for line in problems:
        print(line)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
