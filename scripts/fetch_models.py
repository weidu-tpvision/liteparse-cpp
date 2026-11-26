#!/usr/bin/env python3
"""Download only the English/Latin ocria-nano v1.0.0 model files (~1.3 MB total).

Files are verified against the exact SHA-256 pins from LiteParse v2.21.2.
Note: The model weights are governed by the OCRia-nano-1 Model License
(downloaded alongside the weights as LICENSE), not Apache-2.0.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request

BASE_URL = "https://huggingface.co/llamaindex/OCRia-nano-1/resolve/v1.0.0"

LATIN_FILES = [
    ("det.onnx", 347580, "70ea641d74c4d7d3acb734002cc1507350d8350ad44aeedc6f8ac6017dbcff7a"),
    ("det.meta.json", 17, "ada6b3c5de0800eb43fa81dbec714d47cd2a712a22952ef23cf38c805b27350e"),
    ("rec_latin.onnx", 943530, "7ac8f6815b4b127f244c14f86c51f65224c82e022c1ee71f867f2be955be4da4"),
    ("rec_latin.charset.json", 4933, "d386eea5691a4f3d9e40f48a3979cf859caf626c3ec43214c7911a713e1f4ed0"),
]

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "models" / "ocria-nano"


def download_verified(name: str, expected_size: int | None, expected_sha256: str | None) -> None:
    dst = OUT_DIR / name
    if dst.exists() and expected_sha256 is not None:
        got = hashlib.sha256(dst.read_bytes()).hexdigest()
        if got == expected_sha256:
            print(f"  [ok] {name} (cached)")
            return

    url = f"{BASE_URL}/{name}"
    print(f"  [dl] {name} ...")
    with urllib.request.urlopen(url) as r:
        data = r.read()

    if expected_size is not None and len(data) != expected_size:
        raise RuntimeError(f"{name}: size {len(data)} != expected {expected_size}")
    if expected_sha256 is not None:
        got = hashlib.sha256(data).hexdigest()
        if got != expected_sha256:
            raise RuntimeError(f"{name}: sha256 {got} != expected {expected_sha256}")

    dst.write_bytes(data)
    print(f"  [ok] {name} ({len(data)} bytes)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ocria-nano v1.0.0 (English/Latin) into {OUT_DIR}")
    for name, size, sha in LATIN_FILES:
        download_verified(name, size, sha)
    # Also fetch the model LICENSE file for transparency
    try:
        download_verified("LICENSE", None, None)
    except Exception as e:
        print(f"  [warn] could not fetch LICENSE: {e}")
    print("Done.")


if __name__ == "__main__":
    main()
