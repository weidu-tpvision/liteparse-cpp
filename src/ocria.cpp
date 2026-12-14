#include "ocria.hpp"
#include "detector.hpp"
#include "img_ops.hpp"
#include "recognizer.hpp"
#ifdef OCRIA_HAS_ROUTER
#include "router.hpp"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace ocria {

namespace {

constexpr const char* GROUP_NAMES[4] = {"latin", "cjk", "rtl", "world"};
constexpr float SIDEWAYS_RETRY_MAX_CONF = 0.56f;
constexpr size_t SIDEWAYS_RETRY_MIN_BOXES = 4;
constexpr float SIDEWAYS_RETRY_MAX_LONG_SHARE = 0.45f;
constexpr float SIDEWAYS_RETRY_MARGIN = 0.15f;
constexpr size_t SIDEWAYS_SPARSE_MAX_LONG = 5;

Img rot90_ccw(ImgView img) {
    Img out(img.h, img.w, img.ch);
    for (size_t i = 0; i < out.h; ++i) {
        for (size_t j = 0; j < out.w; ++j) {
            size_t sx = img.w - 1 - i;
            size_t sy = j;
            const uint8_t* src = img.data + (sy * img.w + sx) * img.ch;
            uint8_t* dst = out.data.data() + (i * out.w + j) * img.ch;
            for (size_t c = 0; c < img.ch; ++c) dst[c] = src[c];
        }
    }
    return out;
}

size_t count_utf8_chars(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++n;
    }
    return n;
}

float quad_width(const Quad& q) {
    float x0 = std::numeric_limits<float>::infinity();
    float x1 = -std::numeric_limits<float>::infinity();
    for (const auto& p : q) {
        x0 = std::min(x0, p[0]);
        x1 = std::max(x1, p[0]);
    }
    return x1 - x0;
}

float read_conf(const std::vector<std::pair<std::string, float>>& reads) {
    double num = 0.0;
    double den = 0.0;
    for (const auto& [text, c] : reads) {
        size_t a = 0, b = text.size();
        while (a < b && std::isspace(static_cast<unsigned char>(text[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(text[b - 1]))) --b;
        double n = static_cast<double>(std::max<size_t>(1, count_utf8_chars(text.substr(a, b - a))));
        num += static_cast<double>(c) * n;
        den += n;
    }
    return den > 0.0 ? static_cast<float>(num / den) : 0.0f;
}

bool file_exists(const std::string& path) {
    std::ifstream ifs(path);
    return ifs.good();
}

float read_det_meta_thresh(const std::string& model_dir, float fallback) {
    std::ifstream ifs(model_dir + "/det.meta.json");
    if (!ifs) return fallback;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();
    auto pos = s.find("\"thresh\"");
    if (pos == std::string::npos) return fallback;
    pos = s.find(':', pos);
    if (pos == std::string::npos) return fallback;
    try {
        return std::stof(s.substr(pos + 1));
    } catch (...) {
        return fallback;
    }
}

RecMeta read_rec_meta(const std::string& model_dir, const char* group) {
    std::ifstream ifs(model_dir + "/rec_" + group + ".meta.json");
    if (!ifs) return RecMeta{};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return detail::parse_rec_meta_json(ss.str());
}

/// On x86_64 without AVX-512 VNNI or AVX-VNNI, ORT's U8S8 convolutions use VPMADDUBSW
/// whose 16-bit pair sums saturate and degrade OCR accuracy. Prefer `*.u8.onnx` there.
bool needs_u8_weights() {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return true;
    bool osxsave = (ecx & (1u << 27)) != 0;
    if (!osxsave) return true;

    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    bool os_avx = (xcr0_lo & 0x6u) == 0x6u;
    bool os_avx512 = os_avx && ((xcr0_lo & 0xE0u) == 0xE0u);

    if (os_avx512 && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        if ((ecx & (1u << 11)) != 0) return false; // AVX512_VNNI
    }
    if (os_avx && __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
        if ((eax & (1u << 4)) != 0) return false; // AVX_VNNI
    }
    return true;
#else
    return false;
#endif
}

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_unicode_punct_or_symbol(uint32_t cp) {
    return (cp >= 0x00A0 && cp <= 0x00BF) || // Latin-1 punctuation & symbols
           (cp >= 0x2000 && cp <= 0x206F) || // General Punctuation
           (cp >= 0x2190 && cp <= 0x27BF) || // Arrows, math, box drawing, dingbats
           (cp >= 0x2E00 && cp <= 0x2E7F) || // Supplemental Punctuation
           (cp >= 0x3000 && cp <= 0x303F) || // CJK Symbols and Punctuation
           (cp >= 0xFE30 && cp <= 0xFE6F) || // CJK Compatibility / Small Form Variants
           (cp >= 0xFF01 && cp <= 0xFF0F) || // Fullwidth ASCII punctuation
           (cp >= 0xFF1A && cp <= 0xFF20) ||
           (cp >= 0xFF3B && cp <= 0xFF40) ||
           (cp >= 0xFF5B && cp <= 0xFF65);
}

} // namespace

namespace detail {

bool is_junk(const std::string& text, float conf) {
    std::string t = trim_ws(text);
    if (t.empty()) return true;
    size_t n_chars = 0;
    size_t alnum = 0;
    size_t i = 0;
    while (i < t.size()) {
        unsigned char c = static_cast<unsigned char>(t[i]);
        uint32_t cp = c;
        if (c < 0x80) {
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < t.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(t[i + 1]) & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < t.size()) {
            cp = ((c & 0x0F) << 12) |
                 ((static_cast<unsigned char>(t[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(t[i + 2]) & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < t.size()) {
            cp = ((c & 0x07) << 18) |
                 ((static_cast<unsigned char>(t[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(t[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(t[i + 3]) & 0x3F);
            i += 4;
        } else {
            i += 1;
        }
        ++n_chars;
        if (cp < 0x80) {
            if (std::isalnum(static_cast<unsigned char>(cp))) ++alnum;
        } else if (!is_unicode_punct_or_symbol(cp)) {
            ++alnum;
        }
    }
    if (alnum == 0) return true;
    if (n_chars <= 2 && conf < 0.6f) return true;
    return false;
}

size_t long_lines(const std::vector<Quad>& boxes) {
    size_t count = 0;
    for (const auto& q : boxes) {
        float x0 = std::numeric_limits<float>::infinity();
        float y0 = std::numeric_limits<float>::infinity();
        float x1 = -std::numeric_limits<float>::infinity();
        float y1 = -std::numeric_limits<float>::infinity();
        for (const auto& p : q) {
            x0 = std::min(x0, p[0]);
            y0 = std::min(y0, p[1]);
            x1 = std::max(x1, p[0]);
            y1 = std::max(y1, p[1]);
        }
        float dx = x1 - x0;
        float dy = y1 - y0;
        if (dx >= 30.0f && dx >= 3.0f * dy) ++count;
    }
    return count;
}

bool looks_sideways(const std::vector<Quad>& boxes) {
    return boxes.size() >= 15 &&
           static_cast<double>(long_lines(boxes)) < 0.25 * static_cast<double>(boxes.size());
}

bool mostly_tall(const std::vector<Quad>& boxes) {
    size_t tall = 0;
    for (const auto& q : boxes) {
        float x0 = std::numeric_limits<float>::infinity();
        float y0 = std::numeric_limits<float>::infinity();
        float x1 = -std::numeric_limits<float>::infinity();
        float y1 = -std::numeric_limits<float>::infinity();
        for (const auto& p : q) {
            x0 = std::min(x0, p[0]);
            y0 = std::min(y0, p[1]);
            x1 = std::max(x1, p[0]);
            y1 = std::max(y1, p[1]);
        }
        if ((y1 - y0) > 1.5f * (x1 - x0)) ++tall;
    }
    return boxes.size() >= 4 && tall * 10 >= boxes.size() * 4;
}

Quad reading_frame(const Quad& q, bool flip, bool sideways, size_t w0) {
    Quad p = q;
    if (flip) {
        p = {p[2], p[3], p[0], p[1]};
    }
    if (sideways) {
        for (auto& pt : p) {
            float nx = static_cast<float>(static_cast<double>(w0) - 1.0 - static_cast<double>(pt[1]));
            float ny = pt[0];
            pt = {nx, ny};
        }
    }
    return p;
}

} // namespace detail

namespace {

bool is_group_compiled(int g) {
    switch (g) {
        case 0:
#ifdef OCRIA_HAS_LATIN
            return true;
#else
            return false;
#endif
        case 1:
#ifdef OCRIA_HAS_CJK
            return true;
#else
            return false;
#endif
        case 2:
#ifdef OCRIA_HAS_RTL
            return true;
#else
            return false;
#endif
        case 3:
#ifdef OCRIA_HAS_WORLD
            return true;
#else
            return false;
#endif
        default:
            return false;
    }
}

} // namespace

struct ReadPass {
    std::vector<std::pair<std::string, float>> reads;
    std::vector<int> groups;
    bool flip = false;
    std::array<double, 4> orient_share = {1.0, 0.0, 0.0, 0.0};
    double crop_ms = 0.0;
    double route_ms = 0.0;
    double rec_ms = 0.0;
};

struct OcriaEngine::Impl {
    OcriaConfig cfg;
    Detector det;
#ifdef OCRIA_HAS_ROUTER
    std::unique_ptr<Router> router;
#endif
    std::array<std::unique_ptr<Recognizer>, 4> recs;
    int default_group = -1;

    static AdaptiveConfig make_adaptive(const OcriaConfig& c) {
        AdaptiveConfig a;
        a.max_side = c.det_adaptive_max_side;
        return a;
    }

    Impl(const std::string& model_dir, const OcriaConfig& c)
        : cfg(c),
          det(model_dir + "/det.onnx",
              c.threads,
              c.det_long_side,
              c.det_thresh >= 0.0f ? c.det_thresh : read_det_meta_thresh(model_dir, 0.5f),
              c.det_min_score,
              c.det_merge,
              make_adaptive(c)) {
        const bool use_u8 = needs_u8_weights();
        for (int g = 0; g < 4; ++g) {
            if (!is_group_compiled(g)) continue;
            std::string u8_onnx = model_dir + "/rec_" + GROUP_NAMES[g] + ".u8.onnx";
            std::string onnx = (use_u8 && file_exists(u8_onnx))
                ? u8_onnx
                : (model_dir + "/rec_" + GROUP_NAMES[g] + ".onnx");
            std::string charset = model_dir + "/rec_" + GROUP_NAMES[g] + ".charset.json";
            if (!file_exists(onnx) || !file_exists(charset)) continue;
            RecMeta meta = read_rec_meta(model_dir, GROUP_NAMES[g]);
            recs[g] = std::make_unique<Recognizer>(
                onnx, charset, c.threads, meta.visual_rtl, c.max_run_pixels,
                meta.input_h, meta.xscale);
            if (default_group < 0) default_group = g;
        }
        if (default_group < 0) {
            throw std::runtime_error(
                "No enabled recognizer models found in " + model_dir +
                " (check CMake OCRIA_ENABLE_* options and run scripts/fetch_models.py)");
        }
#ifdef OCRIA_HAS_ROUTER
        if (c.enable_router) {
            std::string rpath = model_dir + "/router.onnx";
            if (file_exists(rpath)) {
                router = std::make_unique<Router>(rpath, c.threads);
            }
        }
#endif
    }

    ReadPass read_boxes(ImgView img, const std::vector<Quad>& boxes, int flip_hint = -1) const {
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        ReadPass pass;
        if (boxes.empty()) return pass;

        auto t0 = Clock::now();
        std::vector<Img> crops;
        crops.reserve(boxes.size());
        for (const auto& q : boxes) {
            crops.push_back(Detector::crop(img, q));
        }
        auto t1 = Clock::now();

        pass.groups.assign(crops.size(), default_group);
        if (cfg.force_script >= 0 && cfg.force_script < 4) {
            int fg = cfg.force_script;
            if (!recs[fg]) {
                throw std::runtime_error(
                    std::string("Requested script group '") + GROUP_NAMES[fg] +
                    "' is not loaded in this build/model_dir");
            }
            std::fill(pass.groups.begin(), pass.groups.end(), fg);
            pass.flip = (flip_hint > 0);
            if (pass.flip) {
                for (auto& c : crops) c = c.rot90(2);
            }
        } else {
#ifdef OCRIA_HAS_ROUTER
            if (router && !crops.empty()) {
                auto r = router->route(crops);
                pass.flip = (flip_hint >= 0) ? (flip_hint != 0) : r.flip;
                pass.orient_share = r.orient_share;
                for (size_t i = 0; i < crops.size(); ++i) {
                    int g = r.groups[i];
                    pass.groups[i] = recs[g] ? g : default_group;
                }
                if (pass.flip) {
                    for (auto& c : crops) c = c.rot90(2);
                }
            } else if (flip_hint > 0) {
                pass.flip = true;
                for (auto& c : crops) c = c.rot90(2);
            }
#else
            if (flip_hint > 0) {
                pass.flip = true;
                for (auto& c : crops) c = c.rot90(2);
            }
#endif
        }
        auto t2 = Clock::now();

        pass.reads.assign(crops.size(), {"", 0.0f});
        for (int g = 0; g < 4; ++g) {
            if (!recs[g]) continue;
            std::vector<size_t> idx;
            for (size_t i = 0; i < crops.size(); ++i) {
                if (pass.groups[i] == g) idx.push_back(i);
            }
            if (idx.empty()) continue;
            auto sub = recs[g]->read_subset(crops, idx);
            for (size_t k = 0; k < idx.size(); ++k) {
                pass.reads[idx[k]] = std::move(sub[k]);
            }
        }
        auto t3 = Clock::now();

        pass.crop_ms = ms(t0, t1);
        pass.route_ms = ms(t1, t2);
        pass.rec_ms = ms(t2, t3);
        return pass;
    }

    std::pair<float, bool> sample_conf(ImgView img, const std::vector<Quad>& boxes) const {
        if (boxes.empty()) return {0.0f, false};
        std::vector<size_t> idx(boxes.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return quad_width(boxes[a]) > quad_width(boxes[b]);
        });
        size_t n = std::min<size_t>(24, idx.size());
        std::vector<Quad> sample;
        sample.reserve(n);
        for (size_t i = 0; i < n; ++i) sample.push_back(boxes[idx[i]]);
        auto pass = read_boxes(img, sample, -1);
        return {read_conf(pass.reads), pass.flip};
    }
};

OcriaEngine::OcriaEngine(const std::string& model_dir, const OcriaConfig& cfg)
    : impl_(std::make_unique<Impl>(model_dir, cfg)) {}

OcriaEngine::~OcriaEngine() = default;
OcriaEngine::OcriaEngine(OcriaEngine&&) noexcept = default;
OcriaEngine& OcriaEngine::operator=(OcriaEngine&&) noexcept = default;

std::vector<std::string> OcriaEngine::loaded_scripts() const {
    std::vector<std::string> out;
    for (int g = 0; g < 4; ++g) {
        if (impl_->recs[g]) out.emplace_back(GROUP_NAMES[g]);
    }
    return out;
}

bool OcriaEngine::has_router() const {
#ifdef OCRIA_HAS_ROUTER
    return impl_->router != nullptr;
#else
    return false;
#endif
}

std::vector<OcrLine> OcriaEngine::run(const uint8_t* data, int width, int height, int channels,
                                      OcrTimings* timings) const {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    if (!data || width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4)) {
        throw std::invalid_argument("invalid image buffer (expected 1, 3, or 4 channels)");
    }

    size_t w = static_cast<size_t>(width);
    size_t h = static_cast<size_t>(height);
    Img owned_rgb;
    ImgView img_view{w, h, 3, data};
    if (channels == 1) {
        owned_rgb = Img(w, h, 3);
        for (size_t i = 0; i < w * h; ++i) {
            uint8_t v = data[i];
            owned_rgb.data[i * 3 + 0] = v;
            owned_rgb.data[i * 3 + 1] = v;
            owned_rgb.data[i * 3 + 2] = v;
        }
        img_view = owned_rgb;
    } else if (channels == 4) {
        owned_rgb = Img(w, h, 3);
        for (size_t i = 0; i < w * h; ++i) {
            owned_rgb.data[i * 3 + 0] = data[i * 4 + 0];
            owned_rgb.data[i * 3 + 1] = data[i * 4 + 1];
            owned_rgb.data[i * 3 + 2] = data[i * 4 + 2];
        }
        img_view = owned_rgb;
    }

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    double det_ms = 0.0;
    double crop_ms = 0.0;
    double route_ms = 0.0;
    double rec_ms = 0.0;

    auto td0 = Clock::now();
    auto boxes = impl_->det.detect(img_view);
    det_ms += ms(td0, Clock::now());

    bool sideways = false;
    int flip_hint = -1;
    Img turned;

    if (impl_->cfg.enable_sideways_retry) {
        bool tall = detail::mostly_tall(boxes);
        if (detail::looks_sideways(boxes) || tall) {
            Img t = rot90_ccw(img_view);
            auto td1 = Clock::now();
            auto tboxes = impl_->det.detect(t);
            det_ms += ms(td1, Clock::now());
            bool longer = detail::long_lines(tboxes) > 2 * detail::long_lines(boxes) + 5;
            float margin = longer ? 0.05f : 0.1f;
            if (longer || tall) {
                auto [conf_t, flip_t] = impl_->sample_conf(t, tboxes);
                auto [conf_0, _] = impl_->sample_conf(img_view, boxes);
                if (conf_t > conf_0 + margin) {
                    turned = std::move(t);
                    boxes = std::move(tboxes);
                    sideways = true;
                    flip_hint = flip_t ? 1 : 0;
                }
            }
        }
    }

    ImgView active_img = sideways ? ImgView(turned) : img_view;
    auto pass = impl_->read_boxes(active_img, boxes, flip_hint);
    crop_ms += pass.crop_ms;
    route_ms += pass.route_ms;
    rec_ms += pass.rec_ms;

    if (impl_->cfg.enable_sideways_retry && !sideways) {
        bool router_sideways = (pass.orient_share[1] + pass.orient_share[3]) > 0.55;
        bool low_conf_sideways =
            boxes.size() >= SIDEWAYS_RETRY_MIN_BOXES &&
            read_conf(pass.reads) < SIDEWAYS_RETRY_MAX_CONF &&
            static_cast<float>(detail::long_lines(boxes)) <=
                SIDEWAYS_RETRY_MAX_LONG_SHARE * static_cast<float>(boxes.size());
        bool sparse = detail::long_lines(boxes) <= SIDEWAYS_SPARSE_MAX_LONG;
        if (router_sideways || low_conf_sideways || sparse) {
            Img t = rot90_ccw(img_view);
            bool try_turn = router_sideways || low_conf_sideways;
            if (!try_turn) {
                auto td2 = Clock::now();
                auto coarse_t = impl_->det.detect_coarse(t);
                det_ms += ms(td2, Clock::now());
                try_turn = detail::long_lines(coarse_t) > 2 * detail::long_lines(boxes) + 5;
            }
            if (try_turn) {
                auto td3 = Clock::now();
                auto tboxes = impl_->det.detect(t);
                det_ms += ms(td3, Clock::now());
                auto [conf_t, flip_t] = impl_->sample_conf(t, tboxes);
                float margin = router_sideways ? 0.08f : SIDEWAYS_RETRY_MARGIN;
                if (conf_t > read_conf(pass.reads) + margin) {
                    turned = std::move(t);
                    boxes = std::move(tboxes);
                    sideways = true;
                    pass = impl_->read_boxes(turned, boxes, flip_t ? 1 : 0);
                    crop_ms += pass.crop_ms;
                    route_ms += pass.route_ms;
                    rec_ms += pass.rec_ms;
                }
            }
        }
    }

    const bool flip = pass.flip;
    std::vector<OcrLine> out;
    out.reserve(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& text = pass.reads[i].first;
        float conf = pass.reads[i].second;
        if (trim_ws(text).empty()) continue;
        if (impl_->cfg.filter_junk && detail::is_junk(text, conf)) continue;

        OcrLine line;
        line.text = text;
        line.confidence = conf;
        line.script = static_cast<ScriptGroup>(pass.groups[i]);

        Quad q = detail::reading_frame(boxes[i], flip, sideways, w);
        float x1 = std::numeric_limits<float>::infinity();
        float y1 = std::numeric_limits<float>::infinity();
        float x2 = -std::numeric_limits<float>::infinity();
        float y2 = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < 4; ++k) {
            line.quad[k][0] = q[k][0];
            line.quad[k][1] = q[k][1];
            x1 = std::min(x1, q[k][0]);
            y1 = std::min(y1, q[k][1]);
            x2 = std::max(x2, q[k][0]);
            y2 = std::max(y2, q[k][1]);
        }
        line.bbox[0] = std::trunc(x1);
        line.bbox[1] = std::trunc(y1);
        line.bbox[2] = std::trunc(x2);
        line.bbox[3] = std::trunc(y2);
        out.push_back(std::move(line));
    }

    if (flip && !sideways && out.size() > 1) {
        // Restore top-to-bottom, left-to-right reading order for 180-deg rotated pages.
        std::stable_sort(out.begin(), out.end(), [](const OcrLine& a, const OcrLine& b) {
            double ya = std::nearbyint(static_cast<double>(a.bbox[3]) / 8.0);
            double yb = std::nearbyint(static_cast<double>(b.bbox[3]) / 8.0);
            if (ya != yb) return ya > yb;
            return a.bbox[2] > b.bbox[2];
        });
    } else if (flip && sideways && out.size() > 1) {
        // Restore top-to-bottom reading order for 270-deg rotated pages.
        std::reverse(out.begin(), out.end());
    }

    auto t5 = Clock::now();
    if (timings) {
        timings->det_ms = det_ms;
        timings->crop_ms = crop_ms;
        timings->route_ms = route_ms;
        timings->rec_ms = rec_ms;
        timings->total_ms = ms(t0, t5);
    }
    return out;
}

} // namespace ocria
