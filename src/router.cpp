#include "router.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ocria {

namespace {

constexpr size_t ROUTER_H = 32;
constexpr size_t ROUTER_W = 512;
constexpr size_t ROUTER_BATCH = 64;

void prep_router_into(const Img& crop, float* dst_base) {
    Img g = crop.to_gray();
    double raw_w = static_cast<double>(g.w) * static_cast<double>(ROUTER_H) /
                   static_cast<double>(std::max<size_t>(1, g.h));
    size_t nw = std::max<size_t>(8, static_cast<size_t>(std::nearbyint(raw_w)));
    Img scaled = (g.h > ROUTER_H) ? resize_area(g, nw, ROUTER_H)
                                  : resize_linear(g, nw, ROUTER_H);

    // Tile short lines horizontally across ROUTER_W=512, then cut to it.
    constexpr float INV_127_5 = 1.0f / 127.5f;
    for (size_t y = 0; y < ROUTER_H; ++y) {
        const uint8_t* row = scaled.data.data() + y * scaled.w;
        float* dst = dst_base + y * ROUTER_W;
        for (size_t xx = 0; xx < ROUTER_W; ++xx) {
            dst[xx] = static_cast<float>(row[xx % scaled.w]) * INV_127_5 - 1.0f;
        }
    }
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
    std::vector<std::array<float, 4>> op;
    gp.reserve(crops.size());
    op.reserve(crops.size());

    for (size_t start = 0; start < crops.size(); start += ROUTER_BATCH) {
        size_t n = std::min(ROUTER_BATCH, crops.size() - start);
        std::vector<float> x(n * ROUTER_H * ROUTER_W);
        for (size_t j = 0; j < n; ++j) {
            prep_router_into(crops[start + j], x.data() + j * ROUTER_H * ROUTER_W);
        }
        TensorF32 g_out, f_out;
        session_.run_f32_pair(
            {static_cast<int64_t>(n), 1, static_cast<int64_t>(ROUTER_H),
             static_cast<int64_t>(ROUTER_W)},
            x, "group", "flip", g_out, f_out);

        size_t f_dim = std::max<size_t>(2, f_out.data.size() / std::max<size_t>(1, n));
        for (size_t j = 0; j < n; ++j) {
            std::array<float, 4> p{};
            softmax_inplace(g_out.data.data() + j * 4, p.data(), 4);
            gp.push_back(p);
            if (f_dim == 4) {
                std::array<float, 4> po{};
                softmax_inplace(f_out.data.data() + j * 4, po.data(), 4);
                op.push_back(po);
            } else {
                float pf[2];
                softmax_inplace(f_out.data.data() + j * f_dim, pf, 2);
                op.push_back({pf[0], 0.0f, pf[1], 0.0f});
            }
        }
    }

    double wsum = 0.0;
    res.orient_share = {0.0, 0.0, 0.0, 0.0};
    for (size_t i = 0; i < crops.size(); ++i) {
        double wi = static_cast<double>(crops[i].w);
        wsum += wi;
        for (int k = 0; k < 4; ++k) {
            res.share[k] += static_cast<double>(gp[i][k]) * wi;
            res.orient_share[k] += static_cast<double>(op[i][k]) * wi;
        }
    }
    if (wsum > 0.0) {
        for (int k = 0; k < 4; ++k) {
            res.share[k] /= wsum;
            res.orient_share[k] /= wsum;
        }
    }

    int dom = argmax_n(res.share.data(), 4);
    if (dom != 0 && res.share[dom] <= OTHER_SHARE) {
        dom = 0;
    }

    res.groups.resize(crops.size(), dom);
    for (size_t i = 0; i < crops.size(); ++i) {
        int own = argmax_n(gp[i].data(), 4);
        float pmax = *std::max_element(gp[i].begin(), gp[i].end());
        if (own != dom && pmax > OVERRIDE_CONF &&
            static_cast<double>(crops[i].w) >= MIN_ASPECT * static_cast<double>(crops[i].h)) {
            res.groups[i] = own;
        } else {
            res.groups[i] = dom;
        }
    }

    res.flip = (crops.size() >= FLIP_MIN_LINES) && (res.orient_share[2] > FLIP_VOTE);
    return res;
}

} // namespace ocria
