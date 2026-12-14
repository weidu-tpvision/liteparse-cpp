#pragma once

#include "img_ops.hpp"
#include "ort_session.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace ocria {

struct RecMeta {
    bool visual_rtl = false;
    size_t input_h = 32;
    double xscale = 1.0;
};

namespace detail {
std::string visual_to_logical_rtl(const std::string& s);
std::vector<std::string> load_charset_json(const std::string& path);
RecMeta parse_rec_meta_json(const std::string& json_text);
} // namespace detail

class Recognizer {
public:
    Recognizer(const std::string& model_path,
               const std::string& charset_path,
               int threads,
               bool visual_rtl = false,
               size_t max_run_pixels = 0,
               size_t input_h = 32,
               double xscale = 1.0);

    /// Returns (text, mean_confidence) for each line crop in input order.
    std::vector<std::pair<std::string, float>> read(const std::vector<Img>& crops) const;

    /// Returns (text, mean_confidence) for a subset of crops indexed by `indices`.
    std::vector<std::pair<std::string, float>> read_subset(
        const std::vector<Img>& all_crops,
        const std::vector<size_t>& indices) const;

    size_t stride() const { return stride_; }
    size_t vocab_size() const { return chars_.size(); }
    bool visual_rtl() const { return visual_rtl_; }
    size_t input_h() const { return input_h_; }
    double xscale() const { return xscale_; }
    size_t max_w() const { return max_w_; }

private:
    void read_run(const std::vector<Img>& lines,
                  const size_t* idx,
                  size_t n_idx,
                  size_t w_pad,
                  std::vector<std::pair<std::string, float>>& out) const;

    OrtModelSession session_;
    std::vector<std::string> chars_;
    bool visual_rtl_ = false;
    size_t input_h_ = 32;
    double xscale_ = 1.0;
    size_t max_w_ = 1280;
    size_t stride_ = 4;
    size_t max_run_pixels_ = 0;
};

} // namespace ocria
