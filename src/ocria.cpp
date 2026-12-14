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
#include <sstream>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace ocria {

namespace {

constexpr const char* GROUP_NAMES[4] = {"latin", "cjk", "rtl", "world"};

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

struct OcriaEngine::Impl {
    OcriaConfig cfg;
    Detector det;
#ifdef OCRIA_HAS_ROUTER
    std::unique_ptr<Router> router;
#endif
    std::array<std::unique_ptr<Recognizer>, 4> recs;
    int default_group = -1;

    Impl(const std::string& model_dir, const OcriaConfig& c)
        : cfg(c),
          det(model_dir + "/det.onnx",
              c.threads,
              c.det_long_side,
              c.det_thresh >= 0.0f ? c.det_thresh : read_det_meta_thresh(model_dir, 0.5f),
              c.det_min_score,
              c.det_merge) {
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

    auto boxes = impl_->det.detect(img_view);
    auto t1 = Clock::now();

    std::vector<Img> crops;
    crops.reserve(boxes.size());
    for (const auto& q : boxes) {
        crops.push_back(Detector::crop(img_view, q));
    }
    auto t2 = Clock::now();

    std::vector<int> groups(crops.size(), impl_->default_group);
    bool flip = false;

    if (impl_->cfg.force_script >= 0 && impl_->cfg.force_script < 4) {
        int fg = impl_->cfg.force_script;
        if (!impl_->recs[fg]) {
            throw std::runtime_error(
                std::string("Requested script group '") + GROUP_NAMES[fg] +
                "' is not loaded in this build/model_dir");
        }
        std::fill(groups.begin(), groups.end(), fg);
    } else {
#ifdef OCRIA_HAS_ROUTER
        if (impl_->router && !crops.empty()) {
            auto r = impl_->router->route(crops);
            flip = r.flip;
            for (size_t i = 0; i < crops.size(); ++i) {
                int g = r.groups[i];
                groups[i] = impl_->recs[g] ? g : impl_->default_group;
            }
            if (flip) {
                for (auto& c : crops) c = c.rot90(2);
            }
        }
#endif
    }
    auto t3 = Clock::now();

    std::vector<std::pair<std::string, float>> reads(crops.size(), {"", 0.0f});
    for (int g = 0; g < 4; ++g) {
        if (!impl_->recs[g]) continue;
        std::vector<size_t> idx;
        for (size_t i = 0; i < crops.size(); ++i) {
            if (groups[i] == g) idx.push_back(i);
        }
        if (idx.empty()) continue;
        auto sub = impl_->recs[g]->read_subset(crops, idx);
        for (size_t k = 0; k < idx.size(); ++k) {
            reads[idx[k]] = std::move(sub[k]);
        }
    }
    auto t4 = Clock::now();

    std::vector<OcrLine> out;
    out.reserve(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& text = reads[i].first;
        float conf = reads[i].second;
        if (trim_ws(text).empty()) continue;
        if (impl_->cfg.filter_junk && detail::is_junk(text, conf)) continue;

        OcrLine line;
        line.text = text;
        line.confidence = conf;
        line.script = static_cast<ScriptGroup>(groups[i]);

        Quad q = boxes[i];
        if (flip) {
            q = {q[2], q[3], q[0], q[1]};
        }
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

    if (flip && out.size() > 1) {
        // Restore top-to-bottom, left-to-right reading order for 180-deg rotated pages.
        std::stable_sort(out.begin(), out.end(), [](const OcrLine& a, const OcrLine& b) {
            double ya = std::nearbyint(static_cast<double>(a.bbox[3]) / 8.0);
            double yb = std::nearbyint(static_cast<double>(b.bbox[3]) / 8.0);
            if (ya != yb) return ya > yb;
            return a.bbox[2] > b.bbox[2];
        });
    }

    auto t5 = Clock::now();
    if (timings) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        timings->det_ms = ms(t0, t1);
        timings->crop_ms = ms(t1, t2);
        timings->route_ms = ms(t2, t3);
        timings->rec_ms = ms(t3, t4);
        timings->total_ms = ms(t0, t5);
    }
    return out;
}

} // namespace ocria
