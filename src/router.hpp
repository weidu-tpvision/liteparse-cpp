#pragma once

#include "img_ops.hpp"
#include "ort_session.hpp"

#include <array>
#include <string>
#include <vector>

namespace ocria {

struct RouteResult {
    /// Routed script group index (0=latin, 1=cjk, 2=rtl, 3=world) per crop.
    std::vector<int> groups;
    /// True if the page appears upside-down (180 deg).
    bool flip = false;
    /// Width-weighted share per script group.
    std::array<double, 4> share = {0.0, 0.0, 0.0, 0.0};
    /// Width-weighted 4-way orientation share [0°, 90°, 180°, 270°].
    std::array<double, 4> orient_share = {1.0, 0.0, 0.0, 0.0};
};

class Router {
public:
    Router(const std::string& model_path, int threads);

    RouteResult route(const std::vector<Img>& crops) const;

private:
    OrtModelSession session_;
};

} // namespace ocria
