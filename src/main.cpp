#include "ocria.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

bool parse_int(const char* s, int& out, int min_val) {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_val || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_size(const char* s, size_t& out) {
    if (!s || !*s || *s == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<size_t>(v);
    return true;
}

bool parse_float(const char* s, float& out, float min_val) {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || v < min_val) return false;
    out = v;
    return true;
}

const char* script_name(ocria::ScriptGroup g) {
    switch (g) {
        case ocria::ScriptGroup::Latin: return "latin";
        case ocria::ScriptGroup::Cjk:   return "cjk";
        case ocria::ScriptGroup::Rtl:   return "rtl";
        case ocria::ScriptGroup::World: return "world";
    }
    return "unknown";
}

int parse_script_arg(const std::string& s) {
    if (s == "auto") return -1;
    if (s == "latin") return 0;
    if (s == "cjk") return 1;
    if (s == "rtl") return 2;
    if (s == "world") return 3;
    return -2;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void print_usage(const char* prog, std::ostream& os = std::cerr) {
    os << "Usage: " << prog << " <model_dir> <image_path> [options]\n"
       << "  -h, --help             Show this help message\n"
       << "  --long-side <N>        Detector max long side (default 1600)\n"
       << "  --det-thresh <F>       Detector probability threshold (default from det.meta.json)\n"
       << "  --det-min-score <F>    Minimum mean component score (default 0.6)\n"
       << "  --det-merge <F>        Collinear box merge gap in line-heights, 0=off (default 0.6)\n"
       << "  --adaptive-max-side N  Adaptive small-print 2nd pass max long side, 0=off (default 3200)\n"
       << "  --no-sideways          Disable 90/270-deg sideways page retry\n"
       << "  --threads <N>          ORT intra-op threads (default 0 = auto)\n"
       << "  --max-run-pixels <N>   Max pixels per recognizer batch, 0=unbounded (default 0)\n"
       << "  --script <name>        auto|latin|cjk|rtl|world (default auto)\n"
       << "  --no-router            Disable router.onnx even if compiled in\n"
       << "  --no-filter-junk       Keep symbol-only and tiny low-confidence detections\n"
       << "  --repeat <N>           Run N times and report warm timings (default 1)\n"
       << "  --json                 Emit JSON output (including bbox and quad)\n";
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0], std::cout);
            return 0;
        }
    }
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }
    std::string model_dir = argv[1];
    std::string image_path = argv[2];
    ocria::OcriaConfig cfg;
    int repeat = 1;
    bool as_json = false;

    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--long-side" && i + 1 < argc) {
            if (!parse_int(argv[++i], cfg.det_long_side, 32)) {
                std::cerr << "Invalid --long-side value (expected integer >= 32)\n";
                return 1;
            }
        } else if (arg == "--det-thresh" && i + 1 < argc) {
            if (!parse_float(argv[++i], cfg.det_thresh, 0.0f) || cfg.det_thresh > 1.0f) {
                std::cerr << "Invalid --det-thresh value (expected float in [0, 1])\n";
                return 1;
            }
        } else if (arg == "--det-min-score" && i + 1 < argc) {
            if (!parse_float(argv[++i], cfg.det_min_score, 0.0f) || cfg.det_min_score > 1.0f) {
                std::cerr << "Invalid --det-min-score value (expected float in [0, 1])\n";
                return 1;
            }
        } else if (arg == "--det-merge" && i + 1 < argc) {
            if (!parse_float(argv[++i], cfg.det_merge, 0.0f)) {
                std::cerr << "Invalid --det-merge value (expected float >= 0)\n";
                return 1;
            }
        } else if (arg == "--adaptive-max-side" && i + 1 < argc) {
            if (!parse_int(argv[++i], cfg.det_adaptive_max_side, 0)) {
                std::cerr << "Invalid --adaptive-max-side value (expected integer >= 0)\n";
                return 1;
            }
        } else if (arg == "--no-sideways") {
            cfg.enable_sideways_retry = false;
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_int(argv[++i], cfg.threads, 0)) {
                std::cerr << "Invalid --threads value (expected integer >= 0)\n";
                return 1;
            }
        } else if (arg == "--max-run-pixels" && i + 1 < argc) {
            if (!parse_size(argv[++i], cfg.max_run_pixels)) {
                std::cerr << "Invalid --max-run-pixels value (expected unsigned integer)\n";
                return 1;
            }
        } else if (arg == "--script" && i + 1 < argc) {
            int s = parse_script_arg(argv[++i]);
            if (s < -1) {
                std::cerr << "Invalid --script value\n";
                return 1;
            }
            cfg.force_script = s;
        } else if (arg == "--no-router") {
            cfg.enable_router = false;
        } else if (arg == "--no-filter-junk") {
            cfg.filter_junk = false;
        } else if (arg == "--repeat" && i + 1 < argc) {
            if (!parse_int(argv[++i], repeat, 1)) {
                std::cerr << "Invalid --repeat value (expected integer >= 1)\n";
                return 1;
            }
        } else if (arg == "--json") {
            as_json = true;
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    int w = 0, h = 0, ch = 0;
    unsigned char* pixels = stbi_load(image_path.c_str(), &w, &h, &ch, 3);
    if (!pixels) {
        std::cerr << "Failed to load image: " << image_path << " (" << stbi_failure_reason() << ")\n";
        return 2;
    }

    try {
        ocria::OcriaEngine engine(model_dir, cfg);
        std::vector<ocria::OcrLine> lines;
        ocria::OcrTimings timings;
        for (int r = 0; r < repeat; ++r) {
            lines = engine.run(pixels, w, h, 3, &timings);
        }
        stbi_image_free(pixels);

        auto loaded = engine.loaded_scripts();
        if (as_json) {
            std::cout << "{\n  \"image\": \"" << json_escape(image_path) << "\",\n"
                      << "  \"width\": " << w << ", \"height\": " << h << ",\n"
                      << "  \"router\": " << (engine.has_router() ? "true" : "false") << ",\n"
                      << "  \"loaded_scripts\": [";
            for (size_t i = 0; i < loaded.size(); ++i) {
                std::cout << "\"" << loaded[i] << "\"" << (i + 1 < loaded.size() ? ", " : "");
            }
            std::cout << "],\n"
                      << "  \"timings_ms\": {\"det\": " << timings.det_ms
                      << ", \"crop\": " << timings.crop_ms
                      << ", \"route\": " << timings.route_ms
                      << ", \"rec\": " << timings.rec_ms
                      << ", \"total\": " << timings.total_ms << "},\n"
                      << "  \"lines\": [\n";
            for (size_t i = 0; i < lines.size(); ++i) {
                const auto& l = lines[i];
                std::cout << "    {\"text\": \"" << json_escape(l.text) << "\", "
                          << "\"script\": \"" << script_name(l.script) << "\", "
                          << "\"confidence\": " << l.confidence << ", "
                          << "\"bbox\": [" << l.bbox[0] << ", " << l.bbox[1] << ", "
                          << l.bbox[2] << ", " << l.bbox[3] << "], "
                          << "\"quad\": [[" << l.quad[0][0] << ", " << l.quad[0][1] << "], "
                          << "[" << l.quad[1][0] << ", " << l.quad[1][1] << "], "
                          << "[" << l.quad[2][0] << ", " << l.quad[2][1] << "], "
                          << "[" << l.quad[3][0] << ", " << l.quad[3][1] << "]]}"
                          << (i + 1 < lines.size() ? "," : "") << "\n";
            }
            std::cout << "  ]\n}\n";
        } else {
            std::fprintf(stderr,
                         "[ocria_cli] %dx%d | lines=%zu | router=%s | det=%.1fms crop=%.1fms route=%.1fms rec=%.1fms total=%.1fms\n",
                         w, h, lines.size(), engine.has_router() ? "on" : "off",
                         timings.det_ms, timings.crop_ms, timings.route_ms, timings.rec_ms, timings.total_ms);
            for (const auto& l : lines) {
                std::printf("[%s %.2f] (%4.0f,%4.0f,%4.0f,%4.0f) %s\n",
                            script_name(l.script), l.confidence,
                            l.bbox[0], l.bbox[1], l.bbox[2], l.bbox[3],
                            l.text.c_str());
            }
        }
    } catch (const std::exception& e) {
        stbi_image_free(pixels);
        std::cerr << "Error: " << e.what() << "\n";
        return 3;
    }
    return 0;
}
