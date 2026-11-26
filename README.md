# liteparse-cpp

Standalone, zero-OpenCV **C++17** port of [LiteParse](https://github.com/run-llama/liteparse)'s `ocria-nano` English/Latin OCR engine (`det.onnx` + `rec_latin.onnx`, **~1.3 MB** total weights) running on **ONNX Runtime**.

- **Zero heavy dependencies**: no OpenCV, no PDFium, no Rust, no Python runtime needed at inference time.
- **Tiny footprint**: ~290 KB CLI binary + `libonnxruntime.so` + ~1.3 MB ONNX models.
- **Portable Linux builds**: supports **Linux `x86_64`**, **`arm64` (`aarch64`)**, and **`arm32` (`armv7-a` NEON hard-float)**.
- **Exact parity**: ports LiteParse's `img.rs`, `det.rs`, and `rec.rs` algorithms directly for token-level parity with Python `LiteParse(ocr_backend="ocria-nano")`.

---

## Quick Start (Linux `x86_64` & `aarch64`)

1. **Fetch ONNX Runtime 1.31.1 headers + runtime and `stb_image.h`**:
   ```bash
   python3 scripts/fetch_headers.py --with-runtime
   ```

2. **Fetch English/Latin `ocria-nano` models (~1.3 MB, SHA-256 verified)**:
   ```bash
   python3 scripts/fetch_models.py
   ```

3. **Build & run standalone smoke test**:
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j
   ctest --test-dir build --output-on-failure
   ```

4. **Run CLI directly**:
   ```bash
   ./build/ocria_cli models/ocria-nano tests/data/receipt.png --threads 4
   ```

---

## Cross-Compiling (`x86_64`, `arm64`, `arm32`)

Fetch headers once (`python3 scripts/fetch_headers.py`), then pass the toolchain file and your target `libonnxruntime.so`:

```bash
# Linux x86_64
cmake -S . -B build-x86_64 \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-linux-x86_64.cmake \
  -DORT_LIB_PATH=/path/to/x86_64/libonnxruntime.so
cmake --build build-x86_64 -j

# Linux arm64 (aarch64)
cmake -S . -B build-arm64 \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-linux-arm64.cmake \
  -DORT_LIB_PATH=/path/to/arm64/libonnxruntime.so
cmake --build build-arm64 -j

# Linux arm32 (armv7-a, NEON hard-float)
cmake -S . -B build-arm32 \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-linux-arm32.cmake \
  -DORT_LIB_PATH=/path/to/arm32/libonnxruntime.so
cmake --build build-arm32 -j
```

*(Cross-compiled binaries use `$ORIGIN` RPATH, so placing `libonnxruntime.so.1` alongside `ocria_cli` works on target without setting `LD_LIBRARY_PATH`.)*

---

## C++ Library Usage

```cpp
#include "ocria_latin.hpp"

ocria::OcriaConfig cfg;
cfg.threads = 4;
cfg.det_long_side = 1280; // 1600 default; 960 or 1280 for lower latency

ocria::OcriaLatinEngine engine("models/ocria-nano", cfg);
ocria::OcrTimings timings;
auto lines = engine.run(rgb_pixels, width, height, 3, &timings);
```

---

## Licensing Notice

- **This C++ code** is licensed under **Apache-2.0** (matching upstream [run-llama/liteparse](https://github.com/run-llama/liteparse)).
- **`ocria-nano` model weights** downloaded by `scripts/fetch_models.py` are governed separately by LlamaIndex's **OCRia-nano-1 Model License** (modified OpenRAIL-M, saved as `models/ocria-nano/LICENSE`). Review its terms before commercial distribution.

## Documentation
- [docs/CPP_OCRIA_PLAN.md](docs/CPP_OCRIA_PLAN.md) — Architecture, tensor contract, and portability notes.
- [docs/OCR_MODEL_GUIDE.md](docs/OCR_MODEL_GUIDE.md) — `ocria-nano` specs, pre/postprocessing formulas, and PP-OCRv5/v6 comparison.
