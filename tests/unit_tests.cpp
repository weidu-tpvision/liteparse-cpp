#include "ocria.hpp"
#include "detector.hpp"
#include "img_ops.hpp"
#include "recognizer.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ocria::detail {
bool is_junk(const std::string& text, float conf);
size_t long_lines(const std::vector<ocria::Quad>& boxes);
bool looks_sideways(const std::vector<ocria::Quad>& boxes);
bool mostly_tall(const std::vector<ocria::Quad>& boxes);
ocria::Quad reading_frame(const ocria::Quad& q, bool flip, bool sideways, size_t w0);
} // namespace ocria::detail

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                               \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";   \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

#define EXPECT_EQ(a, b)                                                                 \
    do {                                                                                \
        const auto _a = (a);                                                            \
        const auto _b = (b);                                                            \
        if (!(_a == _b)) {                                                              \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #a " != " #b  \
                      << " (" << _a << " vs " << _b << ")\n";                           \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                          \
    do {                                                                                \
        const double _a = static_cast<double>(a);                                       \
        const double _b = static_cast<double>(b);                                       \
        if (std::abs(_a - _b) > (tol)) {                                                \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #a " ~= " #b  \
                      << " (" << _a << " vs " << _b << ")\n";                           \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

void test_to_gray_and_rot90() {
    ocria::Img rgb(2, 2, 3);
    // (0,0)=white, (1,0)=red, (0,1)=green, (1,1)=blue
    rgb.data = {
        255, 255, 255,   255,   0,   0,
          0, 255,   0,     0,   0, 255,
    };
    ocria::Img g = rgb.to_gray();
    EXPECT_EQ(g.w, 2u);
    EXPECT_EQ(g.h, 2u);
    EXPECT_EQ(g.ch, 1u);
    EXPECT_EQ(g.at(0, 0, 0), 255);
    EXPECT_EQ(g.at(1, 0, 0), 76);   // BT.601 R
    EXPECT_EQ(g.at(0, 1, 0), 150);  // BT.601 G
    EXPECT_EQ(g.at(1, 1, 0), 29);   // BT.601 B

    // 4 quarter turns CCW == identity
    ocria::Img r = g.rot90(1).rot90(1).rot90(1).rot90(1);
    EXPECT_TRUE(r.data == g.data);
    ocria::Img r2 = g.rot90(2);
    EXPECT_EQ(r2.at(0, 0, 0), g.at(1, 1, 0));
    EXPECT_EQ(r2.at(1, 1, 0), g.at(0, 0, 0));
}

void test_resize_and_warp() {
    ocria::Img img(8, 8, 1);
    for (size_t i = 0; i < img.data.size(); ++i) img.data[i] = 120;

    ocria::Img down2 = ocria::resize_area(img, 4, 4);
    EXPECT_EQ(down2.w, 4u);
    EXPECT_EQ(down2.h, 4u);
    EXPECT_EQ(down2.at(2, 2, 0), 120);

    ocria::Img down_nonint = ocria::resize_area(img, 5, 3);
    EXPECT_EQ(down_nonint.w, 5u);
    EXPECT_EQ(down_nonint.h, 3u);
    EXPECT_EQ(down_nonint.at(2, 1, 0), 120);

    ocria::Img up = ocria::resize_linear(img, 16, 12);
    EXPECT_EQ(up.w, 16u);
    EXPECT_EQ(up.h, 12u);
    EXPECT_EQ(up.at(8, 6, 0), 120);

    ocria::Quad q = {{{0, 0}, {8, 0}, {8, 8}, {0, 8}}};
    auto m = ocria::perspective_transform(q, q);
    ocria::Img warped = ocria::warp_perspective_cubic(img, m, 8, 8);
    EXPECT_EQ(warped.w, 8u);
    EXPECT_EQ(warped.h, 8u);
    EXPECT_EQ(warped.at(4, 4, 0), 120);
}

void test_components_and_min_area_rect() {
    std::vector<uint8_t> mask(10 * 10, 0);
    // Component 1: 3x2 box at (1..3, 1..2)
    for (size_t y = 1; y <= 2; ++y)
        for (size_t x = 1; x <= 3; ++x)
            mask[y * 10 + x] = 1;
    // Component 2: 2x2 box at (7..8, 6..7)
    for (size_t y = 6; y <= 7; ++y)
        for (size_t x = 7; x <= 8; ++x)
            mask[y * 10 + x] = 1;

    auto comps = ocria::components4(mask, 10, 10);
    EXPECT_EQ(comps.size(), 2u);
    EXPECT_EQ(comps[0].pixels.size(), 6u);
    EXPECT_EQ(comps[1].pixels.size(), 4u);

    std::vector<std::pair<float, float>> pts = {
        {10.0f, 20.0f}, {50.0f, 20.0f}, {50.0f, 30.0f}, {10.0f, 30.0f},
    };
    auto r = ocria::min_area_rect(pts);
    EXPECT_NEAR(r.cx, 30.0f, 1e-3);
    EXPECT_NEAR(r.cy, 25.0f, 1e-3);
    EXPECT_NEAR(r.w * r.h, 400.0f, 1e-2);
    auto quad = ocria::box_points(r);
    float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f;
    for (const auto& p : quad) {
        min_x = std::min(min_x, p[0]);
        max_x = std::max(max_x, p[0]);
        min_y = std::min(min_y, p[1]);
        max_y = std::max(max_y, p[1]);
    }
    EXPECT_NEAR(min_x, 10.0f, 1e-2);
    EXPECT_NEAR(max_x, 50.0f, 1e-2);
    EXPECT_NEAR(min_y, 20.0f, 1e-2);
    EXPECT_NEAR(max_y, 30.0f, 1e-2);
}

void test_visual_to_logical_rtl() {
    using ocria::detail::visual_to_logical_rtl;
    // Pure LTR passthrough
    EXPECT_EQ(visual_to_logical_rtl("Hello 123"), std::string("Hello 123"));
    // Pure Hebrew visual -> logical: "םלוע םולש" -> "שלום עולם"
    EXPECT_EQ(visual_to_logical_rtl("םלוע םולש"), std::string("שלום עולם"));
    // Embedded ASCII digits & paired brackets: "םלוע (2026) םולש" -> "שלום (2026) עולם"
    EXPECT_EQ(visual_to_logical_rtl("םלוע (2026) םולש"), std::string("שלום (2026) עולם"));
    // Multi-word Latin phrase inside RTL: "םלוע (Hello World) םולש" -> "שלום (Hello World) עולם"
    EXPECT_EQ(visual_to_logical_rtl("םלוע (Hello World) םולש"), std::string("שלום (Hello World) עולם"));
    // Arabic-Indic digits preserved LTR inside Arabic: "ماب ١٢٣ مرحبا" -> visual reversed
    // Visual: "١٢٣ םולש" -> Logical: "שלום ١٢٣"
    EXPECT_EQ(visual_to_logical_rtl("١٢٣ םולש"), std::string("שלום ١٢٣"));
}

void test_load_charset_json() {
    const std::string path = "/tmp/ocria_test_charset.json";
    {
        std::ofstream ofs(path);
        ofs << R"(["a", "\"", "\\", "\u0041", "\u4e2d", "\uD83D\uDE00"])";
    }
    auto chars = ocria::detail::load_charset_json(path);
    std::remove(path.c_str());
    EXPECT_EQ(chars.size(), 6u);
    EXPECT_EQ(chars[0], std::string("a"));
    EXPECT_EQ(chars[1], std::string("\""));
    EXPECT_EQ(chars[2], std::string("\\"));
    EXPECT_EQ(chars[3], std::string("A"));
    EXPECT_EQ(chars[4], std::string("中"));
    EXPECT_EQ(chars[5], std::string("\xF0\x9F\x98\x80")); // U+1F600

    bool threw = false;
    try {
        ocria::detail::load_charset_json("/tmp/nonexistent_ocria_charset_12345.json");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
}

void test_is_junk() {
    using ocria::detail::is_junk;
    EXPECT_TRUE(is_junk("", 0.99f));
    EXPECT_TRUE(is_junk("   ", 0.99f));
    EXPECT_TRUE(is_junk("---", 0.99f));
    EXPECT_TRUE(is_junk("—•。", 0.99f));      // Unicode punctuation only
    EXPECT_TRUE(is_junk("a", 0.50f));        // 1-char low conf
    EXPECT_TRUE(is_junk("元", 0.50f));       // 1 CJK char (3 bytes) low conf -> must be junk
    EXPECT_TRUE(!is_junk("元", 0.85f));      // 1 CJK char high conf -> keep
    EXPECT_TRUE(!is_junk("abc", 0.50f));     // 3 ASCII chars -> keep
    EXPECT_TRUE(!is_junk("中文测", 0.50f));  // 3 CJK chars -> keep
}

void test_engine_edge_cases(const std::string& model_dir, const std::string& receipt_path) {
    // Missing model dir throws
    bool threw_missing = false;
    try {
        ocria::OcriaEngine bad("/tmp/ocria_nonexistent_model_dir_12345");
    } catch (const std::exception&) {
        threw_missing = true;
    }
    EXPECT_TRUE(threw_missing);

    ocria::OcriaConfig cfg;
    cfg.threads = 2;
    ocria::OcriaEngine engine(model_dir, cfg);

    // Invalid image arguments throw std::invalid_argument
    uint8_t dummy[16] = {};
    for (int bad_ch : {0, 2, 5}) {
        bool threw = false;
        try {
            engine.run(dummy, 2, 2, bad_ch);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }
    {
        bool threw = false;
        try {
            engine.run(nullptr, 10, 10, 3);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // Load receipt.png and compare RGB (3ch), RGBA (4ch), Gray (1ch), and chunked max_run_pixels
    int w = 0, h = 0, ch = 0;
    unsigned char* rgb = stbi_load(receipt_path.c_str(), &w, &h, &ch, 3);
    EXPECT_TRUE(rgb != nullptr);
    if (!rgb) return;

    auto lines_rgb = engine.run(rgb, w, h, 3);
    EXPECT_TRUE(!lines_rgb.empty());

    // 4-channel RGBA must match 3-channel RGB identically
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
    for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
        rgba[i * 4 + 0] = rgb[i * 3 + 0];
        rgba[i * 4 + 1] = rgb[i * 3 + 1];
        rgba[i * 4 + 2] = rgb[i * 3 + 2];
        rgba[i * 4 + 3] = 255;
    }
    auto lines_rgba = engine.run(rgba.data(), w, h, 4);
    EXPECT_EQ(lines_rgba.size(), lines_rgb.size());
    for (size_t i = 0; i < std::min(lines_rgba.size(), lines_rgb.size()); ++i) {
        EXPECT_EQ(lines_rgba[i].text, lines_rgb[i].text);
    }

    // 1-channel Grayscale
    std::vector<uint8_t> gray(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (size_t i = 0; i < gray.size(); ++i) {
        gray[i] = static_cast<uint8_t>((rgb[i * 3 + 0] * 77 + rgb[i * 3 + 1] * 150 + rgb[i * 3 + 2] * 29) >> 8);
    }
    auto lines_gray = engine.run(gray.data(), w, h, 1);
    EXPECT_TRUE(!lines_gray.empty());

    // Chunked max_run_pixels must match unbounded RGB text identically
    ocria::OcriaConfig chunk_cfg = cfg;
    chunk_cfg.max_run_pixels = 32 * 256;
    ocria::OcriaEngine chunk_engine(model_dir, chunk_cfg);
    auto lines_chunk = chunk_engine.run(rgb, w, h, 3);
    EXPECT_EQ(lines_chunk.size(), lines_rgb.size());
    for (size_t i = 0; i < std::min(lines_chunk.size(), lines_rgb.size()); ++i) {
        EXPECT_EQ(lines_chunk[i].text, lines_rgb[i].text);
    }

    stbi_image_free(rgb);
}

void test_rec_meta_and_order_quad() {
    auto m_default = ocria::detail::parse_rec_meta_json("{}");
    EXPECT_EQ(m_default.visual_rtl, false);
    EXPECT_EQ(m_default.input_h, 32u);
    EXPECT_NEAR(m_default.xscale, 1.0, 1e-9);

    auto m_v15 = ocria::detail::parse_rec_meta_json(R"({"visual_rtl": false, "input_h": 48})");
    EXPECT_EQ(m_v15.visual_rtl, false);
    EXPECT_EQ(m_v15.input_h, 48u);
    EXPECT_NEAR(m_v15.xscale, 1.0, 1e-9);

    auto m_rtl = ocria::detail::parse_rec_meta_json(
        R"({"visual_rtl": true, "input_h": 48, "xscale": 0.6667})");
    EXPECT_EQ(m_rtl.visual_rtl, true);
    EXPECT_EQ(m_rtl.input_h, 48u);
    EXPECT_NEAR(m_rtl.xscale, 0.6667, 1e-6);

    // Near-square box (e.g. a lone "1", 27x28) should stay horizontal, not rotate 90 deg
    ocria::Quad near_sq = {{{10.0f, 10.0f}, {37.0f, 10.0f}, {37.0f, 38.0f}, {10.0f, 38.0f}}};
    ocria::Quad ordered_sq = ocria::detail::order_quad(near_sq);
    EXPECT_NEAR(ordered_sq[0][0], 10.0f, 1e-4);
    EXPECT_NEAR(ordered_sq[0][1], 10.0f, 1e-4);
    EXPECT_NEAR(ordered_sq[1][0], 37.0f, 1e-4);
    EXPECT_NEAR(ordered_sq[1][1], 10.0f, 1e-4);

    // Truly vertical box (20x100) stays vertical
    ocria::Quad vert = {{{10.0f, 10.0f}, {30.0f, 10.0f}, {30.0f, 110.0f}, {10.0f, 110.0f}}};
    ocria::Quad ordered_v = ocria::detail::order_quad(vert);
    EXPECT_TRUE(std::abs(ordered_v[1][1] - ordered_v[0][1]) >
                std::abs(ordered_v[1][0] - ordered_v[0][0]));
}

void test_merge_scales_and_sideways_helpers() {
    auto rect = [](float x0, float y0, float x1, float y1) -> ocria::Quad {
        return {{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}};
    };

    // 1. Blob over 3 stacked fine lines is dropped in favor of the fine lines
    {
        std::vector<ocria::Quad> coarse = {rect(0, 0, 200, 30)};
        std::vector<ocria::Quad> fine = {
            rect(0, 0, 200, 10), rect(0, 10, 200, 20), rect(0, 20, 180, 30)};
        auto m = ocria::detail::merge_scales(coarse, fine, 30.0f);
        EXPECT_EQ(m.size(), 3u);
    }

    // 2. Display headline broken into two pieces by fine pass is kept whole from coarse
    {
        std::vector<ocria::Quad> coarse = {rect(0, 0, 400, 80)};
        std::vector<ocria::Quad> fine = {
            rect(0, 5, 150, 75), rect(170, 5, 400, 75), rect(0, 100, 300, 112)};
        auto m = ocria::detail::merge_scales(coarse, fine, 30.0f);
        EXPECT_EQ(m.size(), 2u);
        EXPECT_NEAR(m[0][1][0], 400.0f, 1e-4); // whole coarse headline
        EXPECT_NEAR(m[1][0][1], 100.0f, 1e-4); // fine body line
    }

    // 3. Small lines under display_h are left to fine pass even when split
    {
        std::vector<ocria::Quad> coarse = {rect(0, 0, 400, 20)};
        std::vector<ocria::Quad> fine = {rect(0, 2, 150, 18), rect(170, 2, 400, 18)};
        auto m = ocria::detail::merge_scales(coarse, fine, 30.0f);
        EXPECT_EQ(m.size(), 2u);
    }

    // 4. Missed display line is recovered from coarse, whole fine line preferred
    {
        std::vector<ocria::Quad> coarse = {rect(0, 0, 400, 80), rect(0, 200, 300, 240)};
        std::vector<ocria::Quad> fine = {rect(2, 3, 398, 78)};
        auto m = ocria::detail::merge_scales(coarse, fine, 30.0f);
        EXPECT_EQ(m.size(), 2u);
    }

    // 5. Sideways helpers & reading_frame coordinate mapping
    std::vector<ocria::Quad> tall_boxes;
    for (int i = 0; i < 6; ++i) {
        tall_boxes.push_back(rect(i * 30.0f, 10.0f, i * 30.0f + 15.0f, 110.0f));
    }
    EXPECT_EQ(ocria::detail::long_lines(tall_boxes), 0u);
    EXPECT_TRUE(ocria::detail::mostly_tall(tall_boxes));

    ocria::Quad q = rect(10.0f, 20.0f, 50.0f, 30.0f);
    ocria::Quad mapped = ocria::detail::reading_frame(q, false, true, 100);
    // x = w0 - 1 - y', y = x'
    EXPECT_NEAR(mapped[0][0], 79.0f, 1e-4);
    EXPECT_NEAR(mapped[0][1], 10.0f, 1e-4);
}

} // namespace

int main(int argc, char** argv) {
    test_to_gray_and_rot90();
    test_resize_and_warp();
    test_components_and_min_area_rect();
    test_visual_to_logical_rtl();
    test_load_charset_json();
    test_is_junk();
    test_rec_meta_and_order_quad();
    test_merge_scales_and_sideways_helpers();

    if (argc >= 3) {
        test_engine_edge_cases(argv[1], argv[2]);
    }

    if (g_failures == 0) {
        std::cout << "ALL C++ UNIT TESTS PASSED.\n";
        return 0;
    }
    std::cerr << g_failures << " unit test failure(s).\n";
    return 1;
}
