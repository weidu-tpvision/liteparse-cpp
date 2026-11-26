#!/usr/bin/env python3
"""Download selected ocria-nano v1.0.0 ONNX model groups (SHA-256 verified).

Examples:
  python3 scripts/fetch_models.py                    # Latin only (~1.3 MB)
  python3 scripts/fetch_models.py --groups latin,cjk # Latin + CJK + router (~6.6 MB)
  python3 scripts/fetch_models.py --all              # All 4 scripts + router (~13.3 MB)

Note: The model weights are governed by the OCRia-nano-1 Model License
(downloaded alongside the weights as LICENSE), not Apache-2.0.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request

BASE_URL = "https://huggingface.co/llamaindex/OCRia-nano-1/resolve/v1.0.0"

DET_FILES = [
    ("det.onnx", 347580, "70ea641d74c4d7d3acb734002cc1507350d8350ad44aeedc6f8ac6017dbcff7a"),
    ("det.meta.json", 17, "ada6b3c5de0800eb43fa81dbec714d47cd2a712a22952ef23cf38c805b27350e"),
]

ROUTER_FILES = [
    ("router.onnx", 159029, "daccb2e3ce3891b7cb95037ada3861e05fd288d7678d2a1e662d9483e04dd361"),
]

GROUP_FILES = {
    "latin": [
        ("rec_latin.onnx", 943530, "7ac8f6815b4b127f244c14f86c51f65224c82e022c1ee71f867f2be955be4da4"),
        ("rec_latin.charset.json", 4933, "d386eea5691a4f3d9e40f48a3979cf859caf626c3ec43214c7911a713e1f4ed0"),
    ],
    "cjk": [
        ("rec_cjk.onnx", 5077778, "ad7154b54a549dbfead48dd49142bcc76ee168cb0cd874f6efacab543f0b9262"),
        ("rec_cjk.charset.json", 43274, "0e48eca81c1c0afa5a3e081fdf5fcbdc669e746e7e0a7f264e85ac76c496035b"),
    ],
    "rtl": [
        ("rec_rtl.onnx", 2842451, "9ccee36bb07b81ef310c6b50e707adabe8c6b92caea61105213686ea8977f4cf"),
        ("rec_rtl.charset.json", 1876, "8ad9b8f6c1bdc17b42a2351948e84a73c487f5bed7f783bc5e8474efad126a80"),
        ("rec_rtl.meta.json", 20, "31fd2893cc4d48ec50b4b21a1f113f527ae9a4ac1b3ea395b0cc5969f56d46b5"),
    ],
    "world": [
        ("rec_world.onnx", 3913987, "c57d01a945d741886d356bdedc636f0572d0810c6a7c2f26dbb9ce0466b92220"),
        ("rec_world.charset.json", 11602, "ebfd39142cec3f267eda2b81b42966ac9b0f73841a52285770f4db40a016d689"),
    ],
}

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
    ap = argparse.ArgumentParser(description="Fetch ocria-nano v1.0.0 ONNX models")
    ap.add_argument(
        "--groups",
        default="latin",
        help="Comma-separated script groups to fetch: latin,cjk,rtl,world (default: latin)",
    )
    ap.add_argument("--all", action="store_true", help="Fetch all 4 script groups + router")
    ap.add_argument("--with-router", action="store_true", help="Also fetch router.onnx")
    args = ap.parse_args()

    groups = list(GROUP_FILES.keys()) if args.all else [
        g.strip().lower() for g in args.groups.split(",") if g.strip()
    ]
    for g in groups:
        if g not in GROUP_FILES:
            raise SystemExit(f"Unknown group {g!r}; expected one of {list(GROUP_FILES)}")

    need_router = args.all or args.with_router or len(groups) > 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching ocria-nano v1.0.0 ({', '.join(groups)}"
          f"{' + router' if need_router else ''}) into {OUT_DIR}")

    for name, size, sha in DET_FILES:
        download_verified(name, size, sha)
    if need_router:
        for name, size, sha in ROUTER_FILES:
            download_verified(name, size, sha)
    for g in groups:
        for name, size, sha in GROUP_FILES[g]:
            download_verified(name, size, sha)

    try:
        download_verified("LICENSE", None, None)
    except Exception as e:
        print(f"  [warn] could not fetch LICENSE: {e}")
    print("Done.")


if __name__ == "__main__":
    main()
