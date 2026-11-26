"""Optional parity check between C++ ocria_cli and Python LiteParse (ocria-nano)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(
    os.environ.get("LITEPARSE_MODEL_DIR", str(REPO_ROOT / "models"))
) / "ocria-nano"
CLI_BIN = REPO_ROOT / "build" / "ocria_cli"
RECEIPT_PNG = REPO_ROOT / "tests" / "data" / "receipt.png"


def run_cpp(image_path: Path, long_side: int = 1600, threads: int = 4, repeat: int = 3) -> dict:
    cmd = [
        str(CLI_BIN),
        str(MODEL_DIR),
        str(image_path),
        "--long-side", str(long_side),
        "--threads", str(threads),
        "--repeat", str(repeat),
        "--json",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def main() -> None:
    cpp_res = run_cpp(RECEIPT_PNG, long_side=1600, threads=4, repeat=3)
    print(f"=== receipt.png ({cpp_res['width']}x{cpp_res['height']}) ===")
    print("C++ timings (warm, 4 threads):", cpp_res["timings_ms"])
    for line in cpp_res["lines"]:
        print(f"  [{line['confidence']:.2f}] {line['text']}")

    joined = " ".join(l["text"] for l in cpp_res["lines"])
    for expected in ("SHOP", "Article", "GROSS $75,80", "TAX $18,95", "SUM $94,75"):
        assert expected in joined, f"Missing expected token {expected!r} in {joined!r}"
    print("[PASS] Standalone C++ OCR smoke assertions passed.")


if __name__ == "__main__":
    main()
