"""Download Kandinsky-ImageSR-2.0 into models/ as a self-contained local bundle.

Only the files the backend loads are fetched (not the promo video/assets), at a
pinned revision so the local copy is reproducible.

    .venv/bin/python scripts/download_kandinsky_imagesr.py [target_dir]
"""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "kandinskylab/Kandinsky-ImageSR-2.0"
REVISION = "3dd0e6aefb1e86b2af95f01f0599195d68e610cd"
DEFAULT_TARGET = Path(__file__).resolve().parent.parent / "models" / "kandinsky-imagesr-2.0"
PATTERNS = [
    "model_index.json",
    "SOURCE.json",
    "transformer/*",
    "vae/*",
]


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TARGET
    path = snapshot_download(
        REPO, revision=REVISION, allow_patterns=PATTERNS, local_dir=target
    )
    print(path)


if __name__ == "__main__":
    main()
