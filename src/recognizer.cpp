#include "recognizer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace ocria {

namespace {

constexpr size_t REC_DEFAULT_H = 32;
constexpr size_t REC_MIN_W = 8;
constexpr size_t REC_BASE_MAX_W = 1280;
constexpr size_t REC_BUCKET_W = 128;
constexpr size_t REC_BATCH = 32;

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::vector<uint32_t> decode_utf8(const std::string& s) {
    std::vector<uint32_t> cps;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        if (c < 0x80) {
            cp = c; i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            i += 4;
        } else {
            cp = c; i += 1;
        }
        cps.push_back(cp);
    }
    return cps;
}

bool is_rtl_cp(uint32_t cp) {
    // Exclude Arabic-Indic digits (0x0660..0x0669, 0x06F0..0x06F9) which are written LTR.
    if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9)) return false;
    return (cp >= 0x0590 && cp <= 0x08FF) || (cp >= 0xFB1D && cp <= 0xFEFF);
}

bool is_ltr_alpha_cp(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ||
           (cp >= 'a' && cp <= 'z') ||
           (cp >= 0x00C0 && cp <= 0x024F);
}

bool is_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') ||
           (cp >= 0x0660 && cp <= 0x0669) ||
           (cp >= 0x06F0 && cp <= 0x06F9);
}

bool is_ltr_or_digit_cp(uint32_t cp) {
    return is_ltr_alpha_cp(cp) || is_digit_cp(cp);
}

uint32_t mirror_bracket(uint32_t cp) {
    switch (cp) {
        case '(': return ')';
        case ')': return '(';
        case '[': return ']';
        case ']': return '[';
        case '{': return '}';
        case '}': return '{';
        case '<': return '>';
        case '>': return '<';
        default:  return cp;
    }
}

uint32_t parse_hex4(const std::string& s, size_t pos) {
    if (pos + 4 > s.size()) throw std::runtime_error("truncated \\uXXXX escape in charset");
    uint32_t v = 0;
    for (size_t i = 0; i < 4; ++i) {
        char c = s[pos + i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else throw std::runtime_error("invalid hex digit in charset");
    }
    return v;
}

} // namespace

namespace detail {

/// Lightweight dependency-free visual -> logical RTL reordering for rec_rtl lines.
/// Reverses the overall codepoint sequence (RTL base direction), mirrors paired
/// brackets, and restores left-to-right order for embedded Latin/number runs.
std::string visual_to_logical_rtl(const std::string& s) {
    auto cps = decode_utf8(s);
    bool any_rtl = std::any_of(cps.begin(), cps.end(), is_rtl_cp);
    if (!any_rtl) return s;

    std::reverse(cps.begin(), cps.end());
    for (uint32_t& cp : cps) cp = mirror_bracket(cp);

    // Re-reverse embedded LTR/number runs so numbers and Latin phrases stay upright.
    size_t i = 0;
    while (i < cps.size()) {
        if (is_ltr_or_digit_cp(cps[i])) {
            bool has_alpha = is_ltr_alpha_cp(cps[i]);
            size_t j = i + 1;
            while (j < cps.size()) {
                uint32_t c = cps[j];
                if (is_ltr_or_digit_cp(c)) {
                    if (is_ltr_alpha_cp(c)) has_alpha = true;
                    ++j;
                } else if (c == '.' || c == ',' || c == '-' || c == '/' || c == ':') {
                    ++j;
                } else if (c == ' ' && has_alpha && j + 1 < cps.size() && is_ltr_alpha_cp(cps[j + 1])) {
                    // Bridge spaces between consecutive Latin words (e.g. "Hello World").
                    ++j;
                } else {
                    break;
                }
            }
            while (j > i && !is_ltr_or_digit_cp(cps[j - 1])) --j;
            std::reverse(cps.begin() + static_cast<ptrdiff_t>(i),
                         cps.begin() + static_cast<ptrdiff_t>(j));
            i = j;
        } else {
            ++i;
        }
    }

    std::string out;
    out.reserve(s.size());
    for (uint32_t cp : cps) append_utf8(out, cp);
    return out;
}

/// Minimal RFC-8259 JSON string-array parser for `rec_*.charset.json`.
std::vector<std::string> load_charset_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("cannot open charset: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();

    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size() && s[i] != '[') ++i;
    if (i >= s.size()) throw std::runtime_error("invalid charset JSON (missing '[')");
    ++i;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n' || s[i] == ',')) ++i;
        if (i >= s.size() || s[i] == ']') break;
        if (s[i] != '"') throw std::runtime_error("expected string in charset JSON");
        ++i;
        std::string item;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') {
                ++i;
                if (i >= s.size()) break;
                switch (s[i]) {
                    case '"': item.push_back('"'); ++i; break;
                    case '\\': item.push_back('\\'); ++i; break;
                    case '/': item.push_back('/'); ++i; break;
                    case 'b': item.push_back('\b'); ++i; break;
                    case 'f': item.push_back('\f'); ++i; break;
                    case 'n': item.push_back('\n'); ++i; break;
                    case 'r': item.push_back('\r'); ++i; break;
                    case 't': item.push_back('\t'); ++i; break;
                    case 'u': {
                        ++i;
                        uint32_t cp = parse_hex4(s, i);
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            uint32_t lo = parse_hex4(s, i + 2);
                            i += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(item, cp);
                        break;
                    }
                    default: item.push_back(s[i]); ++i; break;
                }
            } else {
                item.push_back(s[i++]);
            }
        }
        if (i < s.size() && s[i] == '"') ++i;
        out.push_back(std::move(item));
    }
    return out;
}

RecMeta parse_rec_meta_json(const std::string& s) {
    RecMeta meta;
    auto find_value = [&](const char* key) -> size_t {
        std::string needle = std::string("\"") + key + "\"";
        auto pos = s.find(needle);
        if (pos == std::string::npos) return std::string::npos;
        pos = s.find(':', pos + needle.size());
        if (pos == std::string::npos) return std::string::npos;
        ++pos;
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        return pos;
    };

    if (size_t pos = find_value("visual_rtl"); pos != std::string::npos) {
        meta.visual_rtl = (s.compare(pos, 4, "true") == 0);
    }
    if (size_t pos = find_value("input_h"); pos != std::string::npos) {
        try {
            long long v = std::stoll(s.substr(pos));
            if (v > 0) meta.input_h = static_cast<size_t>(v);
        } catch (...) {
        }
    }
    if (size_t pos = find_value("xscale"); pos != std::string::npos) {
        try {
            double v = std::stod(s.substr(pos));
            if (v > 0.0) meta.xscale = v;
        } catch (...) {
        }
    }
    return meta;
}

} // namespace detail

namespace {

Img prep_line(const Img& crop, size_t input_h, double xscale, size_t min_w, size_t max_w) {
    Img g = crop.to_gray();
    double raw_w = static_cast<double>(g.w) * static_cast<double>(input_h) * xscale /
                   static_cast<double>(std::max<size_t>(1, g.h));
    size_t nw = std::clamp<size_t>(static_cast<size_t>(std::nearbyint(raw_w)), min_w, max_w);
    return (g.h > input_h) ? resize_area(g, nw, input_h) : resize_linear(g, nw, input_h);
}

} // namespace

Recognizer::Recognizer(const std::string& model_path,
                       const std::string& charset_path,
                       int threads,
                       bool visual_rtl,
                       size_t max_run_pixels,
                       size_t input_h,
                       double xscale)
    : session_(model_path, threads),
      chars_(detail::load_charset_json(charset_path)),
      visual_rtl_(visual_rtl),
      input_h_(input_h > 0 ? input_h : REC_DEFAULT_H),
      xscale_(xscale > 0.0 ? xscale : 1.0),
      max_run_pixels_(max_run_pixels) {
    double eff_scale = std::max(
        1.0, static_cast<double>(input_h_) * xscale_ / static_cast<double>(REC_DEFAULT_H));
    max_w_ = std::max<size_t>(
        REC_BASE_MAX_W,
        static_cast<size_t>(std::ceil(static_cast<double>(REC_BASE_MAX_W) * eff_scale)));

    // Probe timestep stride via one [1, 1, input_h, 64] run (matches rec.rs).
    std::vector<float> probe(input_h_ * 64, 1.0f);
    TensorI64 ids;
    TensorF32 conf;
    session_.run_rec({1, 1, static_cast<int64_t>(input_h_), 64}, probe, ids, conf);
    size_t steps = ids.shape.size() >= 2 ? static_cast<size_t>(ids.shape[1]) : 16;
    stride_ = 64 / std::max<size_t>(1, steps);
}

std::vector<std::pair<std::string, float>> Recognizer::read(const std::vector<Img>& crops) const {
    std::vector<size_t> all(crops.size());
    std::iota(all.begin(), all.end(), 0);
    return read_subset(crops, all);
}

std::vector<std::pair<std::string, float>> Recognizer::read_subset(
    const std::vector<Img>& all_crops,
    const std::vector<size_t>& indices) const {
    if (indices.empty()) return {};
    std::vector<Img> lines;
    lines.reserve(indices.size());
    for (size_t idx : indices) {
        lines.push_back(prep_line(all_crops[idx], input_h_, xscale_, REC_MIN_W, max_w_));
    }

    std::vector<size_t> order(lines.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return lines[a].w < lines[b].w; });

    std::vector<std::pair<std::string, float>> out(lines.size(), {"", 0.0f});
    for (size_t start = 0; start < order.size(); start += REC_BATCH) {
        size_t end = std::min(start + REC_BATCH, order.size());
        size_t maxw = 1;
        for (size_t k = start; k < end; ++k) maxw = std::max(maxw, lines[order[k]].w);
        size_t w_pad = ((maxw + REC_BUCKET_W - 1) / REC_BUCKET_W) * REC_BUCKET_W;

        size_t chunk = (max_run_pixels_ > 0)
            ? std::max<size_t>(1, max_run_pixels_ / (input_h_ * w_pad))
            : (end - start);
        for (size_t sub = start; sub < end; sub += chunk) {
            size_t sub_n = std::min(chunk, end - sub);
            read_run(lines, order.data() + sub, sub_n, w_pad, out);
        }
    }
    return out;
}

void Recognizer::read_run(const std::vector<Img>& lines,
                          const size_t* idx,
                          size_t n_idx,
                          size_t w_pad,
                          std::vector<std::pair<std::string, float>>& out) const {
    constexpr float INV_127_5 = 1.0f / 127.5f;
    std::vector<float> x(n_idx * input_h_ * w_pad, 1.0f);
    for (size_t j = 0; j < n_idx; ++j) {
        const Img& l = lines[idx[j]];
        for (size_t y = 0; y < input_h_; ++y) {
            float* dst = x.data() + (j * input_h_ + y) * w_pad;
            const uint8_t* src = l.data.data() + y * l.w;
            for (size_t xx = 0; xx < l.w; ++xx) {
                dst[xx] = static_cast<float>(src[xx]) * INV_127_5 - 1.0f;
            }
        }
    }

    TensorI64 ids;
    TensorF32 conf;
    session_.run_rec({static_cast<int64_t>(n_idx), 1, static_cast<int64_t>(input_h_),
                      static_cast<int64_t>(w_pad)},
                     x, ids, conf);
    if (ids.shape.size() < 2 || conf.shape.size() < 2 || ids.shape[1] <= 0) {
        throw std::runtime_error("unexpected recognizer output tensor shape");
    }
    size_t t_all = static_cast<size_t>(ids.shape[1]);
    if (ids.data.size() < n_idx * t_all || conf.data.size() < n_idx * t_all) {
        throw std::runtime_error("recognizer output tensor smaller than expected");
    }

    for (size_t j = 0; j < n_idx; ++j) {
        size_t orig_i = idx[j];
        size_t t = std::min(lines[orig_i].w / stride_, t_all);
        std::string text;
        double conf_sum = 0.0;
        size_t conf_cnt = 0;
        int64_t prev = 0;
        for (size_t k = 0; k < t; ++k) {
            int64_t c = ids.data[j * t_all + k];
            if (c > 0 && c != prev) {
                size_t ci = static_cast<size_t>(c - 1);
                if (ci < chars_.size()) text += chars_[ci];
                conf_sum += static_cast<double>(conf.data[j * t_all + k]);
                ++conf_cnt;
            }
            prev = c;
        }
        if (visual_rtl_) {
            text = detail::visual_to_logical_rtl(text);
        }
        float mean_conf = conf_cnt > 0 ? static_cast<float>(conf_sum / static_cast<double>(conf_cnt)) : 0.0f;
        out[orig_i] = {std::move(text), mean_conf};
    }
}

} // namespace ocria
