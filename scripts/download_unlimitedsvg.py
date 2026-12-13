"""Download Unlimited-SVG into models/ for the `unlimitedsvg` backend.

Only the files the backend reads are fetched, at a pinned revision. The repo's own
Python files (modeling_*.py etc.) are deliberately NOT downloaded: the backend runs a
vendored, patched copy (app/backends/vector/unlimited_svg/) and never executes
code from the model directory.

    .venv/bin/python scripts/download_unlimitedsvg.py [target_dir]
"""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "baidu/Unlimited-SVG"
REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
DEFAULT_TARGET = Path(__file__).resolve().parent.parent / "models" / "unlimited-svg"
PATTERNS = [
    "LICENSE",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
]


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TARGET
    path = snapshot_download(
        REPO, revision=REVISION, allow_patterns=PATTERNS, local_dir=target
    )
    print(path)


if __name__ == "__main__":
    main()
