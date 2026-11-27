#!/usr/bin/env python3
"""Fetch header-only build dependencies into third_party/.

- Official ONNX Runtime 1.31.1 C/C++ headers (extracted via HTTP Range requests
  from Microsoft's NuGet package — ~1 MB downloaded, not the full 160 MB archive).
- Pinned stb_image.h v2.34 (SHA-256 verified, for the ocria_cli image loader).

Note: When cross-compiling against an older target libonnxruntime.so (e.g. 1.24.0),
pass -DORT_INCLUDE_DIR=/path/to/matching/include so ORT_API_VERSION matches the
target runtime library.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import struct
import urllib.request
import zlib

NUGET_URL = (
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/"
    "1.31.1/microsoft.ml.onnxruntime.1.31.1.nupkg"
)
STB_COMMIT = "1da9ade1e66195252114f5da497f244704a6c58d"
STB_URL = f"https://raw.githubusercontent.com/nothings/stb/{STB_COMMIT}/stb_image.h"
STB_SHA256 = "dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020"

REPO_ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY = REPO_ROOT / "third_party"
ORT_INC = THIRD_PARTY / "onnxruntime"
ORT_LIB = ORT_INC / "lib"

LINUX_RID = {
    "x86_64": "linux-x64",
    "amd64": "linux-x64",
    "aarch64": "linux-arm64",
    "arm64": "linux-arm64",
}


def fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def fetch_ort(with_runtime: bool = False) -> None:
    ORT_INC.mkdir(parents=True, exist_ok=True)
    runtime_entry = None
    if with_runtime:
        arch = platform.machine().lower()
        rid = LINUX_RID.get(arch)
        if not rid:
            raise RuntimeError(f"Unsupported Linux arch for NuGet runtime: {arch}")
        runtime_entry = f"runtimes/{rid}/native/libonnxruntime.so"
        ORT_LIB.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(NUGET_URL, method="HEAD")
    with urllib.request.urlopen(req) as r:
        size = int(r.headers["Content-Length"])

    tail = fetch_range(NUGET_URL, max(0, size - 65536), size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd == -1:
        raise RuntimeError("ZIP EOCD record not found in NuGet package")
    _, _, _, _, cd_size, cd_offset = struct.unpack_from("<HHHHII", tail, eocd + 4)
    cd = fetch_range(NUGET_URL, cd_offset, cd_offset + cd_size - 1)

    pos = 0
    count = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            raise RuntimeError("Corrupt ZIP central directory")
        (
            comp_method,
            _,
            _,
            _,
            comp_size,
            _,
            name_len,
            extra_len,
            cmt_len,
            _,
            _,
            _,
            lfh_off,
        ) = struct.unpack_from("<HHHIIIHHHHHII", cd, pos + 10)
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8")
        pos += 46 + name_len + extra_len + cmt_len

        is_header = name.startswith("build/native/include/") and name.endswith(".h")
        is_lib = runtime_entry is not None and name == runtime_entry
        if is_header or is_lib:
            blob = fetch_range(NUGET_URL, lfh_off, lfh_off + 30 + name_len + 1024 + comp_size)
            nlen, elen = struct.unpack_from("<HH", blob, 26)
            raw = blob[30 + nlen + elen : 30 + nlen + elen + comp_size]
            data = zlib.decompress(raw, -15) if comp_method == 8 else raw
            if is_header:
                (ORT_INC / os.path.basename(name)).write_bytes(data)
                count += 1
            else:
                dst = ORT_LIB / "libonnxruntime.so"
                dst.write_bytes(data)
                print(f"Extracted {runtime_entry} ({len(data) / 1e6:.1f} MB) into {dst}")
    print(f"Extracted {count} ONNX Runtime 1.31.1 headers into {ORT_INC}")


def fetch_stb_image() -> None:
    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    dst = THIRD_PARTY / "stb_image.h"
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == STB_SHA256:
        print(f"Verified cached stb_image.h in {dst}")
        return
    with urllib.request.urlopen(STB_URL) as r:
        data = r.read()
    got = hashlib.sha256(data).hexdigest()
    if got != STB_SHA256:
        raise RuntimeError(f"stb_image.h sha256 {got} != expected {STB_SHA256}")
    dst.write_bytes(data)
    print(f"Downloaded and verified stb_image.h ({len(data)} bytes) into {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fetch ORT 1.31.1 headers (+ optional runtime) and stb_image.h")
    ap.add_argument(
        "--with-runtime",
        action="store_true",
        help="Also download libonnxruntime.so for the current Linux arch (x86_64 or aarch64)",
    )
    args = ap.parse_args()
    fetch_ort(with_runtime=args.with_runtime)
    fetch_stb_image()
