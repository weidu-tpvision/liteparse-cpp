#!/usr/bin/env python3
"""Download selected ocria-nano v1.5.0 or v1.0.0 ONNX model groups (SHA-256 verified).

Examples:
  python3 scripts/fetch_models.py                    # v1.5.0 Latin only (~6.8 MB; +4.9 MB u8 on x86_64)
  python3 scripts/fetch_models.py --groups latin,cjk # v1.5.0 Latin + CJK + router (~12.5 MB)
  python3 scripts/fetch_models.py --all              # v1.5.0 All 4 scripts + router (~28.3 MB)
  python3 scripts/fetch_models.py --version 1.0.0 --out models/ocria-nano-1.0  # Legacy v1.0.0 Latin (~1.3 MB)

Note: The model weights are governed by the OCRia-nano Model License
(downloaded alongside the weights as LICENSE), not Apache-2.0.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
import urllib.request

DEFAULT_VERSION = "1.5.0"

RELEASES = {
    "1.5.0": {
        "base_url": "https://huggingface.co/llamaindex/OCRia-nano/resolve/v1.5.0",
        "det": [
            ("det.onnx", 1841590, "1b02389ed66947eedf208dbf8547491d8c03a929b4e17b9529a9b601a21f7f83"),
            ("det.meta.json", 17, "ada6b3c5de0800eb43fa81dbec714d47cd2a712a22952ef23cf38c805b27350e"),
        ],
        "router": [
            ("router.onnx", 159029, "daccb2e3ce3891b7cb95037ada3861e05fd288d7678d2a1e662d9483e04dd361"),
        ],
        "groups": {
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
        },
        # uint8-weight Latin recognizer for x86_64 CPUs without AVX-512 VNNI / AVX-VNNI
        "u8_groups": {
            "latin": [
                ("rec_latin.u8.onnx", 4923509, "30cae919d054ab25a4cd161d268b3c8b54001d5a360fccb5a7c7385be3874508"),
            ],
        },
    },
    "1.0.0": {
        "base_url": "https://huggingface.co/llamaindex/OCRia-nano-1/resolve/v1.0.0",
        "det": [
            ("det.onnx", 347580, "70ea641d74c4d7d3acb734002cc1507350d8350ad44aeedc6f8ac6017dbcff7a"),
            ("det.meta.json", 17, "ada6b3c5de0800eb43fa81dbec714d47cd2a712a22952ef23cf38c805b27350e"),
        ],
        "router": [
            ("router.onnx", 159029, "daccb2e3ce3891b7cb95037ada3861e05fd288d7678d2a1e662d9483e04dd361"),
        ],
        "groups": {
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
        },
        "u8_groups": {},
    },
}

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "ocria-nano"


def download_verified(
    out_dir: Path,
    base_url: str,
    name: str,
    expected_size: int | None,
    expected_sha256: str | None,
) -> None:
    dst = out_dir / name
    if dst.exists() and expected_sha256 is not None:
        got = hashlib.sha256(dst.read_bytes()).hexdigest()
        if got == expected_sha256:
            print(f"  [ok] {name} (cached)")
            return

    url = f"{base_url}/{name}"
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
    ap = argparse.ArgumentParser(description="Fetch ocria-nano v1.5.0 or v1.0.0 ONNX models")
    ap.add_argument(
        "--version",
        choices=sorted(RELEASES.keys()),
        default=DEFAULT_VERSION,
        help=f"Model release version to fetch (default: {DEFAULT_VERSION})",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output model directory (default: {DEFAULT_OUT_DIR})",
    )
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
        help="Also fetch rec_latin.u8.onnx (for x86_64 CPUs without AVX-512/AVX VNNI; auto-enabled on x86_64 for v1.5.0)",
    )
    ap.add_argument(
        "--no-u8",
        action="store_true",
        help="Skip fetching rec_latin.u8.onnx even on x86_64",
    )
    args = ap.parse_args()

    rel = RELEASES[args.version]
    base_url = rel["base_url"]
    group_files = rel["groups"]
    u8_group_files = rel["u8_groups"]

    groups = list(group_files.keys()) if args.all else [
        g.strip().lower() for g in args.groups.split(",") if g.strip()
    ]
    for g in groups:
        if g not in group_files:
            raise SystemExit(f"Unknown group {g!r}; expected one of {list(group_files)}")

    need_router = args.all or args.with_router or len(groups) > 1
    is_x86_64 = platform.machine().lower() in ("x86_64", "amd64")
    need_u8 = (not args.no_u8) and (args.with_u8 or is_x86_64)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fetching ocria-nano v{args.version} ({', '.join(groups)}"
          f"{' + router' if need_router else ''}"
          f"{' + u8' if need_u8 and any(g in u8_group_files for g in groups) else ''}) into {out_dir}")

    for name, size, sha in rel["det"]:
        download_verified(out_dir, base_url, name, size, sha)
    if need_router:
        for name, size, sha in rel["router"]:
            download_verified(out_dir, base_url, name, size, sha)
    for g in groups:
        for name, size, sha in group_files[g]:
            download_verified(out_dir, base_url, name, size, sha)
        if need_u8 and g in u8_group_files:
            for name, size, sha in u8_group_files[g]:
                download_verified(out_dir, base_url, name, size, sha)

    try:
        download_verified(out_dir, base_url, "LICENSE", None, None)
    except Exception as e:
        print(f"  [warn] could not fetch LICENSE: {e}")
    print("Done.")


if __name__ == "__main__":
    main()
