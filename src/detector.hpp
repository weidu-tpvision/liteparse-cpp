#pragma once

#include "img_ops.hpp"
#include "ort_session.hpp"

#include <string>
#include <utility>
#include <vector>

namespace ocria {

struct AdaptiveConfig {
    float min_h = 14.0f;
    float target_h = 22.0f;
    int max_side = 3200; // <= 0 disables adaptive second pass
    float quantile = 0.25f;
    float min_cover = 0.003f;
};

namespace detail {
Quad order_quad(const Quad& q);
std::vector<Quad> merge_scales(const std::vector<Quad>& coarse,
                               const std::vector<Quad>& fine,
                               float display_h);
} // namespace detail

class Detector {
public:
    Detector(const std::string& model_path,
             int threads,
             int long_side,
             float thresh,
             float min_score,
             float merge_gap,
             AdaptiveConfig adaptive = {});

    /// Detect text-line quads [TL, TR, BR, BL] in `img` pixels, sorted in reading-ish order
    /// (runs adaptive second pass for small print when enabled and triggered).
    std::vector<Quad> detect(ImgView img) const;

    /// First detection pass only (no adaptive fine pass): cheaper check for sideways retry.
    std::vector<Quad> detect_coarse(ImgView img) const;

    /// Perspective-crop a (possibly rotated) quad; rotates vertical boxes (h/w >= 1.5) 90 deg CCW.
    static Img crop(ImgView img, const Quad& q);

private:
    std::pair<std::vector<Quad>, double> detect_at(ImgView img, int long_side) const;
    bool compute_adaptive_side(const std::vector<Quad>& boxes,
                               double scale,
                               ImgView img,
                               int& out_side,
                               float& out_small_h) const;

    OrtModelSession session_;
    int long_side_;
    float thresh_;
    float min_score_;
    float merge_gap_;
    AdaptiveConfig adaptive_;
};

} // namespace ocria
