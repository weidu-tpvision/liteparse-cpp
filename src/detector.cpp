#include "detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ocria {

namespace {

constexpr float SHRINK = 0.3f;
constexpr float ADAPTIVE_MIN_GAIN = 1.15f;
constexpr float ADAPTIVE_MIN_TEXT_H = 6.0f;
constexpr float DISPLAY_RATIO = 3.0f;

inline float norm2(float x, float y) {
    return std::sqrt(x * x + y * y);
}

inline float dist2(const std::array<float, 2>& a, const std::array<float, 2>& b) {
    return norm2(a[0] - b[0], a[1] - b[1]);
}

inline float quad_h(const Quad& q) {
    return norm2(q[3][0] - q[0][0], q[3][1] - q[0][1]);
}

inline std::array<float, 2> quad_centre(const Quad& q) {
    return {(q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25f,
            (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25f};
}

struct Extent {
    float x0, y0, x1, y1;
};

inline Extent quad_extent(const Quad& q) {
    Extent e{std::numeric_limits<float>::infinity(),
             std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity()};
    for (const auto& p : q) {
        e.x0 = std::min(e.x0, p[0]);
        e.y0 = std::min(e.y0, p[1]);
        e.x1 = std::max(e.x1, p[0]);
        e.y1 = std::max(e.y1, p[1]);
    }
    return e;
}

inline bool point_inside(const Quad& q, const std::array<float, 2>& p) {
    Extent e = quad_extent(q);
    return p[0] >= e.x0 && p[0] <= e.x1 && p[1] >= e.y0 && p[1] <= e.y1;
}

inline float min_y(const Quad& q) {
    float m = std::numeric_limits<float>::infinity();
    for (const auto& p : q) m = std::min(m, p[1]);
    return m;
}

inline float min_x(const Quad& q) {
    float m = std::numeric_limits<float>::infinity();
    for (const auto& p : q) m = std::min(m, p[0]);
    return m;
}

} // namespace

namespace detail {

Quad order_quad(const Quad& q) {
    float cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25f;
    float cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25f;
    float e1x = q[1][0] - q[0][0], e1y = q[1][1] - q[0][1];
    float e2x = q[2][0] - q[1][0], e2y = q[2][1] - q[1][1];
    float n1 = norm2(e1x, e1y);
    float n2 = norm2(e2x, e2y);
    // Near-square boxes (e.g. a lone "1") have no reliable long axis: prefer the edge
    // nearer horizontal so they aren't rotated 90 deg and misread as a dash.
    float lx = (n1 >= n2) ? e1x : e2x, ly = (n1 >= n2) ? e1y : e2y, ln = (n1 >= n2) ? n1 : n2;
    float sx = (n1 >= n2) ? e2x : e1x, sy = (n1 >= n2) ? e2y : e1y, sn = (n1 >= n2) ? n2 : n1;
    bool use_short = (ln < 1.5f * sn) && (std::abs(sx) > std::abs(lx));
    float ux = use_short ? sx : lx;
    float uy = use_short ? sy : ly;
    float n = norm2(ux, uy) + 1e-6f;
    ux /= n;
    uy /= n;
    if (ux < 0.0f) {
        ux = -ux;
        uy = -uy;
    }
    float vx = -uy, vy = ux;
    float a[4], b[4];
    for (int i = 0; i < 4; ++i) {
        a[i] = (q[i][0] - cx) * ux + (q[i][1] - cy) * uy;
        b[i] = (q[i][0] - cx) * vx + (q[i][1] - cy) * vy;
    }
    auto pick = [&](auto fn, bool find_max) {
        int best = 0;
        for (int i = 1; i < 4; ++i) {
            if ((find_max && fn(i) > fn(best)) || (!find_max && fn(i) < fn(best))) best = i;
        }
        return best;
    };
    int tl = pick([&](int i) { return a[i] + b[i]; }, false);
    int tr = pick([&](int i) { return a[i] - b[i]; }, true);
    int br = pick([&](int i) { return a[i] + b[i]; }, true);
    int bl = pick([&](int i) { return a[i] - b[i]; }, false);
    return {q[tl], q[tr], q[br], q[bl]};
}

std::vector<Quad> merge_scales(const std::vector<Quad>& coarse,
                               const std::vector<Quad>& fine,
                               float display_h) {
    constexpr float SAME_LINE_H = 0.6f;
    constexpr float MISSED = 0.2f;
    constexpr float BLOB = 0.4f;
    constexpr float WHOLE = 0.8f;

    std::vector<uint8_t> drop_fine(fine.size(), 0);
    std::vector<Quad> kept;
    for (const auto& b : coarse) {
        float bh = quad_h(b);
        if (bh < display_h) continue;
        Extent be = quad_extent(b);
        float area = std::max(1.0f, (be.x1 - be.x0) * (be.y1 - be.y0));
        float covered = 0.0f;
        for (const auto& f : fine) {
            Extent fe = quad_extent(f);
            float iw = std::max(0.0f, std::min(fe.x1, be.x1) - std::max(fe.x0, be.x0));
            float ih = std::max(0.0f, std::min(fe.y1, be.y1) - std::max(fe.y0, be.y0));
            covered += iw * ih;
        }
        if (covered < MISSED * area) {
            kept.push_back(b);
            continue;
        }
        std::vector<size_t> pieces;
        float lower_area = 0.0f;
        for (size_t i = 0; i < fine.size(); ++i) {
            if (drop_fine[i]) continue;
            if (!point_inside(b, quad_centre(fine[i]))) continue;
            if (quad_h(fine[i]) >= SAME_LINE_H * bh) {
                pieces.push_back(i);
            } else {
                Extent fe = quad_extent(fine[i]);
                lower_area += (fe.x1 - fe.x0) * (fe.y1 - fe.y0);
            }
        }
        if (pieces.empty() || lower_area >= BLOB * area) {
            continue;
        }
        float max_span = 0.0f;
        for (size_t i : pieces) {
            Extent fe = quad_extent(fine[i]);
            max_span = std::max(max_span, fe.x1 - fe.x0);
        }
        if (pieces.size() >= 2 || max_span < WHOLE * (be.x1 - be.x0)) {
            kept.push_back(b);
            for (size_t i : pieces) drop_fine[i] = 1;
        }
    }
    for (size_t i = 0; i < fine.size(); ++i) {
        if (!drop_fine[i]) kept.push_back(fine[i]);
    }
    return kept;
}

} // namespace detail

namespace {

std::vector<Quad> merge_collinear(const std::vector<Quad>& boxes, float gap) {
    constexpr float MAX_TILT = 0.35f;
    constexpr float MAX_PERP = 0.35f;
    constexpr float MIN_H_RATIO = 0.6f;
    constexpr float MAX_DANGLE = 0.07f;
    size_t n = boxes.size();
    if (n < 2) return boxes;

    std::vector<std::array<float, 2>> c(n), u(n), v(n);
    std::vector<float> len(n), hgt(n);
    std::vector<uint8_t> flat(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const auto& q = boxes[i];
        c[i] = {(q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25f,
                (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25f};
        float dx = q[1][0] - q[0][0], dy = q[1][1] - q[0][1];
        float l = std::max(norm2(dx, dy), 1e-3f);
        u[i] = {dx / l, dy / l};
        v[i] = {-u[i][1], u[i][0]};
        len[i] = l;
        hgt[i] = std::max(norm2(q[3][0] - q[0][0], q[3][1] - q[0][1]), 1e-3f);
        flat[i] = (std::abs(u[i][1]) <= MAX_TILT && len[i] >= 0.5f * hgt[i]) ? 1 : 0;
    }

    float cos_min = 1.0f - MAX_DANGLE * MAX_DANGLE * 0.5f;
    std::vector<int> right_link(n, -1);
    std::vector<std::pair<float, int>> left_best(n, {std::numeric_limits<float>::infinity(), -1});

    for (size_t a = 0; a < n; ++a) {
        if (!flat[a]) continue;
        std::pair<float, int> best = {std::numeric_limits<float>::infinity(), -1};
        for (size_t b = 0; b < n; ++b) {
            if (a == b || !flat[b]) continue;
            float dx = c[b][0] - c[a][0];
            float dy = c[b][1] - c[a][1];
            float along = dx * u[a][0] + dy * u[a][1];
            float perp = std::abs(dx * v[a][0] + dy * v[a][1]);
            float hm = (hgt[a] + hgt[b]) * 0.5f;
            float g = along - (len[a] + len[b]) * 0.5f;
            bool ok = along > 0.0f &&
                      std::min(hgt[a], hgt[b]) / std::max(hgt[a], hgt[b]) >= MIN_H_RATIO &&
                      std::abs(u[a][0] * u[b][0] + u[a][1] * u[b][1]) >= cos_min &&
                      perp <= MAX_PERP * hm &&
                      g <= gap * hm &&
                      g >= -0.5f * std::min(len[a], len[b]);
            if (ok) {
                if (g < best.first) best = {g, static_cast<int>(b)};
                if (g < left_best[b].first) left_best[b] = {g, static_cast<int>(a)};
            }
        }
        right_link[a] = best.second;
    }

    // Keep only mutual nearest links
    std::vector<int> nxt(n, -1), prv(n, -1);
    for (size_t a = 0; a < n; ++a) {
        int b = right_link[a];
        if (b >= 0 && left_best[b].second == static_cast<int>(a)) {
            nxt[a] = b;
            prv[b] = static_cast<int>(a);
        }
    }

    std::vector<uint8_t> used(n, 0);
    std::vector<Quad> out;
    for (size_t i = 0; i < n; ++i) {
        if (used[i] || prv[i] >= 0) continue;
        std::vector<size_t> chain;
        int cur = static_cast<int>(i);
        while (cur >= 0 && !used[cur]) {
            used[cur] = 1;
            chain.push_back(static_cast<size_t>(cur));
            cur = nxt[cur];
        }
        if (chain.size() == 1) {
            out.push_back(boxes[chain[0]]);
            continue;
        }
        size_t longest = chain[0];
        for (size_t idx : chain) {
            if (len[idx] > len[longest]) longest = idx;
        }
        auto ax = u[longest];
        auto ay = v[longest];
        float u0 = std::numeric_limits<float>::infinity();
        float u1 = -std::numeric_limits<float>::infinity();
        float v0 = std::numeric_limits<float>::infinity();
        float v1 = -std::numeric_limits<float>::infinity();
        for (size_t idx : chain) {
            for (const auto& pt : boxes[idx]) {
                float pu = pt[0] * ax[0] + pt[1] * ax[1];
                float pv = pt[0] * ay[0] + pt[1] * ay[1];
                u0 = std::min(u0, pu);
                u1 = std::max(u1, pu);
                v0 = std::min(v0, pv);
                v1 = std::max(v1, pv);
            }
        }
        auto mk = [&](float pu, float pv) -> std::array<float, 2> {
            return {pu * ax[0] + pv * ay[0], pu * ax[1] + pv * ay[1]};
        };
        out.push_back({mk(u0, v0), mk(u1, v0), mk(u1, v1), mk(u0, v1)});
    }
    for (size_t i = 0; i < n; ++i) {
        if (!used[i]) out.push_back(boxes[i]);
    }
    return out;
}

void sort_reading(std::vector<Quad>& boxes) {
    std::stable_sort(boxes.begin(), boxes.end(), [](const Quad& a, const Quad& b) {
        double ya = std::nearbyint(static_cast<double>(min_y(a)) / 8.0);
        double yb = std::nearbyint(static_cast<double>(min_y(b)) / 8.0);
        if (ya != yb) return ya < yb;
        return min_x(a) < min_x(b);
    });
}

} // namespace

Detector::Detector(const std::string& model_path,
                   int threads,
                   int long_side,
                   float thresh,
                   float min_score,
                   float merge_gap,
                   AdaptiveConfig adaptive)
    : session_(model_path, threads),
      long_side_(long_side),
      thresh_(thresh),
      min_score_(min_score),
      merge_gap_(merge_gap),
      adaptive_(adaptive) {}

std::vector<Quad> Detector::detect(ImgView img) const {
    auto [boxes, scale] = detect_at(img, long_side_);
    int fine_side = 0;
    float small_h = 0.0f;
    if (compute_adaptive_side(boxes, scale, img, fine_side, small_h)) {
        auto [fine, fine_scale] = detect_at(img, fine_side);
        (void)fine_scale;
        boxes = detail::merge_scales(boxes, fine, DISPLAY_RATIO * small_h);
        sort_reading(boxes);
    }
    return boxes;
}

std::vector<Quad> Detector::detect_coarse(ImgView img) const {
    return detect_at(img, long_side_).first;
}

bool Detector::compute_adaptive_side(const std::vector<Quad>& boxes,
                                     double scale,
                                     ImgView img,
                                     int& out_side,
                                     float& out_small_h) const {
    if (adaptive_.max_side <= 0 || boxes.size() < 8 || scale <= 0.0) return false;

    std::vector<std::pair<float, float>> hs;
    hs.reserve(boxes.size());
    for (const auto& q : boxes) {
        float h = quad_h(q) * static_cast<float>(scale);
        if (h < ADAPTIVE_MIN_TEXT_H) continue;
        float len = norm2(q[1][0] - q[0][0], q[1][1] - q[0][1]);
        hs.emplace_back(h, len);
    }
    if (hs.empty()) return false;
    std::sort(hs.begin(), hs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    float total = 0.0f;
    for (const auto& p : hs) total += p.second;
    float target = std::clamp(adaptive_.quantile, 0.0f, 1.0f) * total;
    float acc = 0.0f;
    float h_quant = hs.back().first;
    for (const auto& p : hs) {
        acc += p.second;
        if (acc >= target) {
            h_quant = p.first;
            break;
        }
    }
    if (h_quant >= adaptive_.min_h) return false;

    float small_area = 0.0f;
    for (const auto& q : boxes) {
        float hq = quad_h(q) * static_cast<float>(scale);
        if (hq >= ADAPTIVE_MIN_TEXT_H && hq < adaptive_.min_h) {
            Extent e = quad_extent(q);
            small_area += (e.x1 - e.x0) * (e.y1 - e.y0);
        }
    }
    float img_area = static_cast<float>(std::max<size_t>(1, img.w * img.h));
    if (small_area / img_area < adaptive_.min_cover) return false;

    int raw_side = static_cast<int>(static_cast<float>(long_side_) * adaptive_.target_h / h_quant);
    int side = (std::min(raw_side, adaptive_.max_side) / 32) * 32;
    int img_max = static_cast<int>(std::max(img.w, img.h));
    side = std::min(side, img_max);
    if (static_cast<float>(side) < static_cast<float>(long_side_) * ADAPTIVE_MIN_GAIN) {
        return false;
    }
    out_side = side;
    out_small_h = h_quant / static_cast<float>(scale);
    return true;
}

std::pair<std::vector<Quad>, double> Detector::detect_at(ImgView img, int long_side) const {
    double big_h = static_cast<double>(img.h);
    double big_w = static_cast<double>(img.w);
    double s = std::min(1.0, static_cast<double>(long_side) / std::max(big_h, big_w));
    size_t h = std::max<size_t>(32, static_cast<size_t>(std::nearbyint(big_h * s / 32.0)) * 32);
    size_t w = std::max<size_t>(32, static_cast<size_t>(std::nearbyint(big_w * s / 32.0)) * 32);
    double sx = static_cast<double>(w) / big_w;
    double sy = static_cast<double>(h) / big_h;

    Img small = resize_area(img, w, h);
    std::vector<float> x(3 * h * w);
    const size_t hw = h * w;
    constexpr float INV_127_5 = 1.0f / 127.5f;
    float* dst_r = x.data();
    float* dst_g = x.data() + hw;
    float* dst_b = x.data() + 2 * hw;
    const uint8_t* src = small.data.data();
    for (size_t i = 0; i < hw; ++i) {
        dst_r[i] = static_cast<float>(src[i * 3 + 0]) * INV_127_5 - 1.0f;
        dst_g[i] = static_cast<float>(src[i * 3 + 1]) * INV_127_5 - 1.0f;
        dst_b[i] = static_cast<float>(src[i * 3 + 2]) * INV_127_5 - 1.0f;
    }

    TensorF32 prob = session_.run_f32(
        {1, 3, static_cast<int64_t>(h), static_cast<int64_t>(w)}, x, "prob");
    if (prob.shape.size() < 4 || prob.shape[2] <= 0 || prob.shape[3] <= 0) {
        throw std::runtime_error("unexpected detector output tensor shape");
    }
    size_t ph = static_cast<size_t>(prob.shape[2]);
    size_t pw = static_cast<size_t>(prob.shape[3]);
    if (prob.data.size() < ph * pw) {
        throw std::runtime_error("detector output tensor smaller than expected");
    }
    float stride = static_cast<float>(h / ph);

    std::vector<uint8_t> mask(prob.data.size());
    for (size_t i = 0; i < prob.data.size(); ++i) {
        mask[i] = (prob.data[i] > thresh_) ? 1 : 0;
    }

    std::vector<Quad> boxes;
    for (const auto& comp : components4(mask, pw, ph)) {
        if (comp.pixels.size() < 2) continue;
        double sum = 0.0;
        for (const auto& px : comp.pixels) {
            sum += prob.data[px.second * pw + px.first];
        }
        float mean = static_cast<float>(sum / static_cast<double>(comp.pixels.size()));
        if (mean < min_score_) continue;

        size_t rows = comp.y1 - comp.y0 + 1;
        std::vector<std::pair<size_t, size_t>> span(rows, {std::numeric_limits<size_t>::max(), 0});
        for (const auto& px : comp.pixels) {
            auto& r = span[px.second - comp.y0];
            r.first = std::min(r.first, px.first);
            r.second = std::max(r.second, px.first);
        }
        std::vector<std::pair<float, float>> pts;
        pts.reserve(rows * 4);
        for (size_t i = 0; i < rows; ++i) {
            if (span[i].first == std::numeric_limits<size_t>::max()) continue;
            float y = static_cast<float>(comp.y0 + i);
            float x0 = static_cast<float>(span[i].first);
            float x1 = static_cast<float>(span[i].second + 1);
            pts.emplace_back(x0 * stride, y * stride);
            pts.emplace_back(x0 * stride, (y + 1.0f) * stride);
            pts.emplace_back(x1 * stride, y * stride);
            pts.emplace_back(x1 * stride, (y + 1.0f) * stride);
        }
        RotRect r = min_area_rect(pts);
        float a_mod = std::fmod(r.angle + 90.0f, 180.0f);
        if (a_mod < 0.0f) a_mod += 180.0f;
        bool w_is_horizontal = std::abs(a_mod - 90.0f) < 45.0f;
        float kernel_h = w_is_horizontal ? r.h : r.w;
        float line_h = kernel_h / (1.0f - 2.0f * SHRINK);
        float d = SHRINK * line_h;
        r.w += 2.0f * d;
        r.h += 2.0f * d;

        Quad quad = box_points(r);
        for (auto& pt : quad) {
            pt[0] = std::clamp(static_cast<float>(static_cast<double>(pt[0]) / sx), 0.0f, static_cast<float>(img.w));
            pt[1] = std::clamp(static_cast<float>(static_cast<double>(pt[1]) / sy), 0.0f, static_cast<float>(img.h));
        }
        boxes.push_back(detail::order_quad(quad));
    }

    if (merge_gap_ > 0.0f && boxes.size() >= 2) {
        boxes = merge_collinear(boxes, merge_gap_);
    }

    sort_reading(boxes);
    return {std::move(boxes), s};
}

Img Detector::crop(ImgView img, const Quad& q) {
    size_t w = std::max<size_t>(2, static_cast<size_t>(std::max(dist2(q[0], q[1]), dist2(q[2], q[3]))));
    size_t h = std::max<size_t>(2, static_cast<size_t>(std::max(dist2(q[0], q[3]), dist2(q[1], q[2]))));
    Quad dst = {{
        {0.0f, 0.0f},
        {static_cast<float>(w), 0.0f},
        {static_cast<float>(w), static_cast<float>(h)},
        {0.0f, static_cast<float>(h)},
    }};
    auto m = perspective_transform(q, dst);
    Img c = warp_perspective_cubic(img, m, w, h);
    if (static_cast<double>(h) / static_cast<double>(w) >= 1.5) {
        return c.rot90(1);
    }
    return c;
}

} // namespace ocria
