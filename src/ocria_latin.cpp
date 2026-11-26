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

bool read_visual_rtl(const std::string& model_dir, const char* group) {
    std::ifstream ifs(model_dir + "/rec_" + group + ".meta.json");
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str().find("true") != std::string::npos;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_junk(const std::string& text, float conf) {
    std::string t = trim_ws(text);
    if (t.empty()) return true;
    size_t alnum = 0;
    for (unsigned char c : t) {
        if (std::isalnum(c) || c >= 0x80) ++alnum;
    }
    if (alnum == 0) return true;
    if (t.size() <= 2 && conf < 0.6f) return true;
    return false;
}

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
        for (int g = 0; g < 4; ++g) {
            if (!is_group_compiled(g)) continue;
            std::string onnx = model_dir + "/rec_" + GROUP_NAMES[g] + ".onnx";
            std::string charset = model_dir + "/rec_" + GROUP_NAMES[g] + ".charset.json";
            if (!file_exists(onnx) || !file_exists(charset)) continue;
            bool vrtl = read_visual_rtl(model_dir, GROUP_NAMES[g]);
            recs[g] = std::make_unique<Recognizer>(onnx, charset, c.threads, vrtl, c.max_run_pixels);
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

    if (!data || width <= 0 || height <= 0 || (channels != 1 && channels != 3)) {
        throw std::invalid_argument("invalid image buffer (expected 1 or 3 channels)");
    }

    size_t w = static_cast<size_t>(width);
    size_t h = static_cast<size_t>(height);
    Img img(w, h, 3);
    if (channels == 1) {
        for (size_t i = 0; i < w * h; ++i) {
            uint8_t v = data[i];
            img.data[i * 3 + 0] = v;
            img.data[i * 3 + 1] = v;
            img.data[i * 3 + 2] = v;
        }
    } else {
        img.data.assign(data, data + w * h * 3);
    }

    auto boxes = impl_->det.detect(img);
    auto t1 = Clock::now();

    std::vector<Img> crops;
    crops.reserve(boxes.size());
    for (const auto& q : boxes) {
        crops.push_back(Detector::crop(img, q));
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
        if (impl_->cfg.filter_junk && is_junk(text, conf)) continue;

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
