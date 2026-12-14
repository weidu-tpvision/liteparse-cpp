# liteparse-cpp

Standalone, zero-OpenCV **C++17** port of [LiteParse](https://github.com/run-llama/liteparse)'s `ocria-nano` (**v1.5.0**) OCR engine running on **ONNX Runtime**.

- **Zero heavy dependencies**: no OpenCV, no PDFium, no Rust, no Python runtime needed at inference time.
- **Modular CMake build**: pick only the script recognizers you need — from **~6.8 MB** (Latin-only) up to **~28.3 MB** (Latin + CJK + RTL + World + script/flip router).
- **Portable Linux builds**: supports **Linux `x86_64`**, **`arm64` (`aarch64`)**, and **`arm32` (`armv7-a` NEON hard-float)**, with automatic `rec_latin.u8.onnx` fallback on `x86_64` CPUs without AVX-512/AVX VNNI.
- **Exact parity**: ports LiteParse's `img.rs`, `det.rs`, and `rec.rs` algorithms directly (including v1.5.0 `H=48` recognizers).

---

## CMake Model Options

| Option | Default | Model Included | Size |
|---|---|---|---:|
| `OCRIA_ENABLE_LATIN` | `ON` | `rec_latin.onnx` (Latin/Cyrillic/Greek, H=48; +`rec_latin.u8.onnx` on non-VNNI x86_64) | 4.92 MB |
| `OCRIA_ENABLE_CJK` | `OFF` | `rec_cjk.onnx` (Chinese/Japanese/Korean, H=48) | 5.55 MB |
| `OCRIA_ENABLE_RTL` | `OFF` | `rec_rtl.onnx` (Arabic/Hebrew + visual→logical reorder, H=48) | 4.73 MB |
| `OCRIA_ENABLE_WORLD` | `OFF` | `rec_world.onnx` (~17 scripts: Indic, Thai, Armenian, etc., H=48) | 11.05 MB |
| `OCRIA_ENABLE_ROUTER` | auto (`ON` if ≥2 scripts) | `router.onnx` (4-way script router + orientation) | 159 KB |
| `OCRIA_ENABLE_ALL` | `OFF` | Enables all 4 scripts + router | ~28.3 MB (incl. 1.84 MB `det.onnx`) |

---

## Quick Start (Linux `x86_64` & `aarch64`)

1. **Fetch ONNX Runtime 1.31.1 headers + runtime and `stb_image.h`**:
   ```bash
   python3 scripts/fetch_headers.py --with-runtime
   ```

2. **Fetch `ocria-nano` v1.5.0 models (SHA-256 verified)**:
   ```bash
   python3 scripts/fetch_models.py                    # Latin only (~6.8 MB; +4.9 MB u8 on x86_64)
   python3 scripts/fetch_models.py --groups latin,cjk # Specific scripts + router
   python3 scripts/fetch_models.py --all              # All 4 scripts + router (~28.3 MB)
   ```

3. **Build & test** (all builds live under `build/{x86,arm64,arm32}` via `CMakePresets.json` or `-B`):
   ```bash
   # Minimal Latin-only build (replace x86 with arm64 on aarch64 hosts)
   cmake --preset x86
   cmake --build --preset x86 -j
   ctest --preset x86

   # Full multilingual build (all 4 scripts + router)
   cmake --preset x86-all
   cmake --build --preset x86-all -j
   python3 tests/verify_parity.py --cli build/x86/ocria_cli
   ```

4. **Run CLI**:
   ```bash
   ./build/x86/ocria_cli models/ocria-nano tests/data/receipt.png --threads 4
   ```

---

## Cross-Compiling (`x86`, `arm64`, `arm32`)

Fetch headers once (`python3 scripts/fetch_headers.py`), then pass the toolchain file (or preset), desired `OCRIA_ENABLE_*` flags, and your target `libonnxruntime.so`:

```bash
# Linux x86_64
cmake --preset cross-x86 -DORT_LIB_PATH=/path/to/x86_64/libonnxruntime.so
cmake --build build/x86 -j

# Linux arm64 (aarch64)
cmake --preset cross-arm64 -DORT_LIB_PATH=/path/to/arm64/libonnxruntime.so
cmake --build build/arm64 -j

# Linux arm32 (armv7-a, NEON hard-float)
cmake --preset arm32 -DORT_LIB_PATH=/path/to/arm32/libonnxruntime.so
cmake --build build/arm32 -j
```

*(Cross-compiled binaries use `$ORIGIN` RPATH, so placing `libonnxruntime.so.1` alongside `ocria_cli` works on target without setting `LD_LIBRARY_PATH`. If your target `libonnxruntime.so` is older than 1.31.1 — e.g. 1.24.0 — also pass `-DORT_INCLUDE_DIR=/path/to/matching/include` so `ORT_API_VERSION` matches the target runtime.)*

---

## C++ Library Usage

Link against `ocria::ocria` (or `ocria_latin` for backwards compatibility), or install via `cmake --install build --prefix /usr/local` and use `find_package(ocria REQUIRED)`:

```cpp
#include "ocria.hpp"

ocria::OcriaConfig cfg;
cfg.threads = 4;
cfg.det_long_side = 1280; // 1600 default; 960 or 1280 for lower latency

ocria::OcriaEngine engine("models/ocria-nano", cfg);
ocria::OcrTimings timings;
// Accepts 1-channel Gray, 3-channel RGB (zero-copy), or 4-channel RGBA buffers:
auto lines = engine.run(rgb_pixels, width, height, 3, &timings);
```

---

## Licensing Notice

- **This C++ code** is licensed under **Apache-2.0** (matching upstream [run-llama/liteparse](https://github.com/run-llama/liteparse)).
- **`ocria-nano` model weights** downloaded by `scripts/fetch_models.py` are governed separately by LlamaIndex's **OCRia-nano-1 Model License** (modified OpenRAIL-M, saved as `models/ocria-nano/LICENSE`). Review its terms before commercial distribution.

## Documentation
- [docs/CPP_OCRIA_PLAN.md](docs/CPP_OCRIA_PLAN.md) — Architecture, tensor contract, and portability notes.
- [docs/OCR_MODEL_GUIDE.md](docs/OCR_MODEL_GUIDE.md) — `ocria-nano` specs, pre/postprocessing formulas, and PP-OCRv5/v6 comparison.
