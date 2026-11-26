#include "router.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ocria {

namespace {

constexpr size_t ROUTER_H = 32;
constexpr size_t ROUTER_W = 512;
constexpr size_t ROUTER_BATCH = 64;

std::vector<float> prep_router(const Img& crop) {
    Img g = crop.to_gray();
    double raw_w = static_cast<double>(g.w) * static_cast<double>(ROUTER_H) /
                   static_cast<double>(std::max<size_t>(1, g.h));
    size_t nw = std::max<size_t>(8, static_cast<size_t>(std::nearbyint(raw_w)));
    Img scaled = (g.h > ROUTER_H) ? resize_area(g, nw, ROUTER_H)
                                  : resize_linear(g, nw, ROUTER_H);

    // Tile short lines horizontally across ROUTER_W=512, then cut to it.
    std::vector<float> x(ROUTER_H * ROUTER_W, 0.0f);
    for (size_t y = 0; y < ROUTER_H; ++y) {
        const uint8_t* row = scaled.data.data() + y * scaled.w;
        float* dst = x.data() + y * ROUTER_W;
        for (size_t xx = 0; xx < ROUTER_W; ++xx) {
            dst[xx] = static_cast<float>(row[xx % scaled.w]) / 127.5f - 1.0f;
        }
    }
    return x;
}

void softmax_inplace(const float* src, float* dst, size_t n) {
    float m = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) m = std::max(m, src[i]);
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = std::exp(src[i] - m);
        s += dst[i];
    }
    for (size_t i = 0; i < n; ++i) dst[i] /= s;
}

template <typename T>
int argmax_n(const T* v, size_t n) {
    int best = 0;
    for (size_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = static_cast<int>(i);
    }
    return best;
}

} // namespace

Router::Router(const std::string& model_path, int threads)
    : session_(model_path, threads) {}

RouteResult Router::route(const std::vector<Img>& crops) const {
    constexpr float OVERRIDE_CONF = 0.9f;
    constexpr double MIN_ASPECT = 4.0;
    constexpr size_t FLIP_MIN_LINES = 3;
    constexpr double FLIP_VOTE = 0.7;
    constexpr double OTHER_SHARE = 0.65;

    RouteResult res;
    if (crops.empty()) return res;

    std::vector<std::array<float, 4>> gp;
    std::vector<float> fp;
    gp.reserve(crops.size());
    fp.reserve(crops.size());

    for (size_t start = 0; start < crops.size(); start += ROUTER_BATCH) {
        size_t n = std::min(ROUTER_BATCH, crops.size() - start);
        std::vector<float> x;
        x.reserve(n * ROUTER_H * ROUTER_W);
        for (size_t j = 0; j < n; ++j) {
            auto tile = prep_router(crops[start + j]);
            x.insert(x.end(), tile.begin(), tile.end());
        }
        TensorF32 g_out, f_out;
        session_.run_f32_pair(
            {static_cast<int64_t>(n), 1, static_cast<int64_t>(ROUTER_H),
             static_cast<int64_t>(ROUTER_W)},
            x, "group", "flip", g_out, f_out);

        for (size_t j = 0; j < n; ++j) {
            std::array<float, 4> p{};
            softmax_inplace(g_out.data.data() + j * 4, p.data(), 4);
            gp.push_back(p);
            float pf[2];
            softmax_inplace(f_out.data.data() + j * 2, pf, 2);
            fp.push_back(pf[1]);
        }
    }

    double wsum = 0.0;
    for (size_t i = 0; i < crops.size(); ++i) {
        double wi = static_cast<double>(crops[i].w);
        wsum += wi;
        for (int k = 0; k < 4; ++k) res.share[k] += static_cast<double>(gp[i][k]) * wi;
    }
    if (wsum > 0.0) {
        for (double& s : res.share) s /= wsum;
    }

    int dom = argmax_n(res.share.data(), 4);
    if (dom != 0 && res.share[dom] <= OTHER_SHARE) {
        dom = 0;
    }

    res.groups.resize(crops.size(), dom);
    double vote = 0.0;
    for (size_t i = 0; i < crops.size(); ++i) {
        int own = argmax_n(gp[i].data(), 4);
        float pmax = *std::max_element(gp[i].begin(), gp[i].end());
        if (own != dom && pmax > OVERRIDE_CONF &&
            static_cast<double>(crops[i].w) >= MIN_ASPECT * static_cast<double>(crops[i].h)) {
            res.groups[i] = own;
        } else {
            res.groups[i] = dom;
        }
        vote += static_cast<double>(fp[i]) * static_cast<double>(crops[i].w);
    }

    res.flip = (crops.size() >= FLIP_MIN_LINES) && (vote > FLIP_VOTE * wsum);
    return res;
}

} // namespace ocria
