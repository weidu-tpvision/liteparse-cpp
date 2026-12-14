#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ocria {

enum class ScriptGroup : int {
    Latin = 0,
    Cjk = 1,
    Rtl = 2,
    World = 3,
};

struct OcriaConfig {
    int threads = 0;            // 0 = std::thread::hardware_concurrency()
    int det_long_side = 1600;   // max long side for det.onnx (multiples of 32)
    float det_thresh = -1.0f;   // < 0 reads "thresh" from det.meta.json (fallback 0.5)
    float det_min_score = 0.6f; // minimum mean prob per connected component
    float det_merge = 0.6f;     // collinear box merge gap in line-heights (0 = off)
    bool enable_router = true;  // use router.onnx when compiled in & present
    bool filter_junk = true;    // drop symbol-only / tiny low-confidence noise
    size_t max_run_pixels = 0;  // 0 = unbounded (set e.g. 4*32*1280 for low-RAM devices)
    /// Force a specific script group instead of auto-routing (-1 = auto).
    int force_script = -1;
    /// Adaptive second detection pass for small print: max long side (0 = disabled).
    int det_adaptive_max_side = 3200;
    /// Retry 90/270-deg sideways pages when upright detection/reading fails.
    bool enable_sideways_retry = true;
};

struct OcrLine {
    std::string text;
    float confidence = 0.0f;
    float bbox[4] = {0, 0, 0, 0};                         // [x1, y1, x2, y2] in original image pixels
    float quad[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};  // [TL, TR, BR, BL]
    ScriptGroup script = ScriptGroup::Latin;
};

struct OcrTimings {
    double det_ms = 0.0;
    double crop_ms = 0.0;
    double route_ms = 0.0;
    double rec_ms = 0.0;
    double total_ms = 0.0;
};

class OcriaEngine {
public:
    explicit OcriaEngine(const std::string& model_dir, const OcriaConfig& cfg = {});
    ~OcriaEngine();

    OcriaEngine(const OcriaEngine&) = delete;
    OcriaEngine& operator=(const OcriaEngine&) = delete;
    OcriaEngine(OcriaEngine&&) noexcept;
    OcriaEngine& operator=(OcriaEngine&&) noexcept;

    /// Run OCR on an 8-bit row-major image (channels = 1 Gray, 3 RGB, or 4 RGBA).
    std::vector<OcrLine> run(const uint8_t* data, int width, int height, int channels,
                             OcrTimings* timings = nullptr) const;

    /// Returns which script groups are actually loaded in this engine instance.
    std::vector<std::string> loaded_scripts() const;
    bool has_router() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Backwards-compatible alias for Latin-only callers.
using OcriaLatinEngine = OcriaEngine;

} // namespace ocria
