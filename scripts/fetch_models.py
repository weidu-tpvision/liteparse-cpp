#!/usr/bin/env python3
"""Download selected ocria-nano v1.5.0 ONNX model groups (SHA-256 verified).

Examples:
  python3 scripts/fetch_models.py                    # Latin only (~6.8 MB; +4.9 MB u8 on x86_64)
  python3 scripts/fetch_models.py --groups latin,cjk # Latin + CJK + router (~12.5 MB)
  python3 scripts/fetch_models.py --all              # All 4 scripts + router (~28.3 MB)

Note: The model weights are governed by the OCRia-nano Model License
(downloaded alongside the weights as LICENSE), not Apache-2.0.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
import urllib.request

VERSION = "1.5.0"
BASE_URL = f"https://huggingface.co/llamaindex/OCRia-nano/resolve/v{VERSION}"

DET_FILES = [
    ("det.onnx", 1841590, "1b02389ed66947eedf208dbf8547491d8c03a929b4e17b9529a9b601a21f7f83"),
    ("det.meta.json", 17, "ada6b3c5de0800eb43fa81dbec714d47cd2a712a22952ef23cf38c805b27350e"),
]

ROUTER_FILES = [
    ("router.onnx", 159029, "daccb2e3ce3891b7cb95037ada3861e05fd288d7678d2a1e662d9483e04dd361"),
]

GROUP_FILES = {
    "latin": [
        ("rec_latin.onnx", 4923509, "5e97fcd6a2ce80dc0dbf7f5765d1536344dd6f89bb83444861b6d9432940db10"),
        ("rec_latin.charset.json", 5106, "28750343723775058ac5f5455bca5d23bd31a9f93d887ae70260e3ac029988d0"),
        ("rec_latin.meta.json", 36, "955ab1af09fed77c7da9449693e4a1aab79ca50c9fb258a4c431e9acec0e21dd"),
    ],
    "cjk": [
        ("rec_cjk.onnx", 5549085, "369272ef08815c473f99c54f7835ccb9efe3c30f44ae0ee140cd30cf04bfd266"),
        ("rec_cjk.charset.json", 43274, "0e48eca81c1c0afa5a3e081fdf5fcbdc669e746e7e0a7f264e85ac76c496035b"),
        ("rec_cjk.meta.json", 36, "955ab1af09fed77c7da9449693e4a1aab79ca50c9fb258a4c431e9acec0e21dd"),
    ],
    "rtl": [
        ("rec_rtl.onnx", 4725018, "672586fdadcd5666887eafa9b58809644ec2e6d966884b3fcb16f2dfe6ed1637"),
        ("rec_rtl.charset.json", 1876, "8ad9b8f6c1bdc17b42a2351948e84a73c487f5bed7f783bc5e8474efad126a80"),
        ("rec_rtl.meta.json", 35, "1094046ecf470064c93cf757f569691e81f664fb62fbd1cbca0cc8421dd8c488"),
    ],
    "world": [
        ("rec_world.onnx", 11045186, "48ecf28f1643f8a606e9fb15a523ef5480bc69d552a6fff70062262286ad588a"),
        ("rec_world.charset.json", 11602, "ebfd39142cec3f267eda2b81b42966ac9b0f73841a52285770f4db40a016d689"),
        ("rec_world.meta.json", 36, "955ab1af09fed77c7da9449693e4a1aab79ca50c9fb258a4c431e9acec0e21dd"),
    ],
}

# uint8-weight Latin recognizer for x86_64 CPUs without AVX-512 VNNI / AVX-VNNI
U8_GROUP_FILES = {
    "latin": [
        ("rec_latin.u8.onnx", 4923509, "30cae919d054ab25a4cd161d268b3c8b54001d5a360fccb5a7c7385be3874508"),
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
    ap = argparse.ArgumentParser(description=f"Fetch ocria-nano v{VERSION} ONNX models")
    ap.add_argument(
        "--groups",
        default="latin",
        help="Comma-separated script groups to fetch: latin,cjk,rtl,world (default: latin)",
    )
    ap.add_argument("--all", action="store_true", help="Fetch all 4 script groups + router")
    ap.add_argument("--with-router", action="store_true", help="Also fetch router.onnx")
    ap.add_argument(
        "--with-u8",
        action="store_true",
        help="Also fetch rec_latin.u8.onnx (for x86_64 CPUs without AVX-512/AVX VNNI; auto-enabled on x86_64)",
    )
    ap.add_argument(
        "--no-u8",
        action="store_true",
        help="Skip fetching rec_latin.u8.onnx even on x86_64",
    )
    args = ap.parse_args()

    groups = list(GROUP_FILES.keys()) if args.all else [
        g.strip().lower() for g in args.groups.split(",") if g.strip()
    ]
    for g in groups:
        if g not in GROUP_FILES:
            raise SystemExit(f"Unknown group {g!r}; expected one of {list(GROUP_FILES)}")

    need_router = args.all or args.with_router or len(groups) > 1
    is_x86_64 = platform.machine().lower() in ("x86_64", "amd64")
    need_u8 = (not args.no_u8) and (args.with_u8 or is_x86_64)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching ocria-nano v{VERSION} ({', '.join(groups)}"
          f"{' + router' if need_router else ''}"
          f"{' + u8' if need_u8 and any(g in U8_GROUP_FILES for g in groups) else ''}) into {OUT_DIR}")

    for name, size, sha in DET_FILES:
        download_verified(name, size, sha)
    if need_router:
        for name, size, sha in ROUTER_FILES:
            download_verified(name, size, sha)
    for g in groups:
        for name, size, sha in GROUP_FILES[g]:
            download_verified(name, size, sha)
        if need_u8 and g in U8_GROUP_FILES:
            for name, size, sha in U8_GROUP_FILES[g]:
                download_verified(name, size, sha)

    try:
        download_verified("LICENSE", None, None)
    except Exception as e:
        print(f"  [warn] could not fetch LICENSE: {e}")
    print("Done.")


if __name__ == "__main__":
    main()
