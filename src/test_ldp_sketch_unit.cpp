#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

#include "index/LDPQuantizedSketch.hpp"

namespace {

void expect_close(double value, double expected, double tol, const char* message) {
    if (std::fabs(value - expected) > tol) {
        std::cerr << message << ": got " << value << ", expected " << expected << "\n";
        std::abort();
    }
}

double clean_similarity(const uint8_t* code, const ldpq::Metadata& meta) {
    double sum = 0.0;
    for (auto pos : meta.selected_positions) {
        int z = ldpq::sign_from_bit(ldpq::clean_bit(code, pos));
        sum += static_cast<double>(z * z);
    }
    return sum / static_cast<double>(meta.selected_positions.size());
}

}  // namespace

int main() {
    ldpq::Config cfg;
    cfg.epsilon = 2.0;
    cfg.sketch_len = 8;
    cfg.seed = 7;

    std::vector<double> importance(64, 1.0);
    std::vector<uint32_t> selected = ldpq::select_uniform(64, cfg.sketch_len, cfg.seed);
    std::vector<double> eps = ldpq::allocate_epsilons(cfg, selected, importance);
    double sum_eps = std::accumulate(eps.begin(), eps.end(), 0.0);
    assert(sum_eps <= cfg.epsilon + 1e-9);

    std::vector<float> rho = ldpq::rho_values(eps);
    for (size_t i = 0; i < eps.size(); ++i) {
        double p = (1.0 + rho[i]) * 0.5;
        double q = (1.0 - rho[i]) * 0.5;
        expect_close(p / q, std::exp(eps[i]), 1e-5, "RR likelihood ratio");
    }

    std::vector<double> peaked_importance(64, 0.1);
    peaked_importance[9] = 5.0;
    peaked_importance[3] = 4.0;
    auto top = ldpq::select_top_variance(peaked_importance, 2);
    assert(top.size() == 2);
    assert(top[0] == 3 && top[1] == 9);

    ldpq::Metadata meta;
    meta.n = 1;
    meta.raw_dim = 16;
    meta.dim = 16;
    meta.centroid_count = 1;
    meta.bit_count = 64;
    meta.sketch_len = cfg.sketch_len;
    meta.epsilon = cfg.epsilon;
    meta.selected_positions = selected;
    meta.rho = rho;

    std::vector<uint8_t> code(meta.dim, 0);
    for (size_t i = 0; i < code.size(); ++i) {
        code[i] = static_cast<uint8_t>(i & 15U);
    }

    constexpr size_t trials = 20000;
    double estimated = 0.0;
    std::vector<uint8_t> sketch(ldpq::sketch_bytes(meta.sketch_len));
    for (size_t t = 0; t < trials; ++t) {
        ldpq::privatize(code.data(), meta.selected_positions, meta.rho, t, cfg.seed, sketch.data());
        estimated += ldpq::estimate_similarity(sketch.data(), code.data(), meta);
    }
    estimated /= static_cast<double>(trials);
    expect_close(estimated, clean_similarity(code.data(), meta), 0.04, "unbiased sketch estimator");

    std::vector<float> rho_short(64, 0.5f);
    std::vector<float> rho_long(256, 0.5f);
    assert(ldpq::error_bound(rho_long, 1e-6) < ldpq::error_bound(rho_short, 1e-6));

    std::cout << "LDP sketch unit tests passed\n";
    return 0;
}
