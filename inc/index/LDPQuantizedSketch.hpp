#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "index/Rotator.hpp"

namespace ldpq {

enum class SelectionMode : uint32_t { Uniform = 0, Variance = 1 };
enum class BudgetMode : uint32_t { Uniform = 0, Importance = 1 };

struct Config {
    double epsilon = 1.0;
    size_t sketch_len = 128;
    SelectionMode selection_mode = SelectionMode::Uniform;
    BudgetMode budget_mode = BudgetMode::Uniform;
    uint32_t seed = 100;
    double delta = 1e-6;
};

struct Metadata {
    uint64_t n = 0;
    uint64_t raw_dim = 0;
    uint64_t dim = 0;
    uint64_t centroid_count = 0;
    uint64_t bit_count = 0;
    uint64_t sketch_len = 0;
    double epsilon = 1.0;
    uint32_t selection_mode = 0;
    uint32_t budget_mode = 0;
    uint32_t seed = 100;
    std::vector<uint32_t> selected_positions;
    std::vector<float> rho;
};

inline size_t sketch_bytes(size_t sketch_len) { return (sketch_len + 7) / 8; }

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline bool clean_bit(const uint8_t* code, size_t bit_pos) {
    uint8_t value = code[bit_pos / 4] & 15U;
    return ((value >> (bit_pos % 4)) & 1U) != 0;
}

inline int sign_from_bit(bool bit) { return bit ? 1 : -1; }

inline void set_packed_bit(uint8_t* sketch, size_t pos, bool bit) {
    if (bit) {
        sketch[pos / 8] |= static_cast<uint8_t>(1U << (pos % 8));
    } else {
        sketch[pos / 8] &= static_cast<uint8_t>(~(1U << (pos % 8)));
    }
}

inline bool get_packed_bit(const uint8_t* sketch, size_t pos) {
    return ((sketch[pos / 8] >> (pos % 8)) & 1U) != 0;
}

inline std::vector<uint32_t> select_uniform(size_t bit_count, size_t sketch_len, uint32_t seed) {
    if (sketch_len > bit_count) {
        throw std::invalid_argument("sketch_len cannot exceed bit_count");
    }
    std::vector<uint32_t> positions(bit_count);
    std::iota(positions.begin(), positions.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(positions.begin(), positions.end(), rng);
    positions.resize(sketch_len);
    std::sort(positions.begin(), positions.end());
    return positions;
}

inline std::vector<uint32_t> select_top_variance(const std::vector<double>& importance, size_t sketch_len) {
    if (sketch_len > importance.size()) {
        throw std::invalid_argument("sketch_len cannot exceed bit_count");
    }
    std::vector<uint32_t> positions(importance.size());
    std::iota(positions.begin(), positions.end(), 0);
    std::partial_sort(
        positions.begin(),
        positions.begin() + sketch_len,
        positions.end(),
        [&](uint32_t lhs, uint32_t rhs) {
            if (importance[lhs] == importance[rhs]) {
                return lhs < rhs;
            }
            return importance[lhs] > importance[rhs];
        }
    );
    positions.resize(sketch_len);
    std::sort(positions.begin(), positions.end());
    return positions;
}

inline std::vector<double> allocate_epsilons(
    const Config& cfg,
    const std::vector<uint32_t>& selected_positions,
    const std::vector<double>& importance
) {
    std::vector<double> eps(selected_positions.size(), 0.0);
    constexpr double min_eps = 1e-6;
    if (cfg.budget_mode == BudgetMode::Importance) {
        double sum_importance = 0.0;
        for (auto pos : selected_positions) {
            sum_importance += importance.empty() ? 0.0 : importance[pos];
        }
        if (sum_importance > 0.0) {
            for (size_t i = 0; i < selected_positions.size(); ++i) {
                eps[i] = cfg.epsilon * importance[selected_positions[i]] / sum_importance;
            }
        }
    }

    double sum_eps = std::accumulate(eps.begin(), eps.end(), 0.0);
    if (sum_eps <= 0.0) {
        std::fill(eps.begin(), eps.end(), cfg.epsilon / selected_positions.size());
    }
    for (auto& value : eps) {
        value = std::max(value, min_eps);
    }
    sum_eps = std::accumulate(eps.begin(), eps.end(), 0.0);
    if (sum_eps > cfg.epsilon) {
        double scale = cfg.epsilon / sum_eps;
        for (auto& value : eps) {
            value *= scale;
        }
    }
    return eps;
}

inline std::vector<float> rho_values(const std::vector<double>& epsilons) {
    std::vector<float> rho(epsilons.size());
    for (size_t i = 0; i < epsilons.size(); ++i) {
        double exp_eps = std::exp(epsilons[i]);
        double p = exp_eps / (exp_eps + 1.0);
        double q = 1.0 / (exp_eps + 1.0);
        rho[i] = static_cast<float>(p - q);
    }
    return rho;
}

inline void privatize(
    const uint8_t* clean_code,
    const std::vector<uint32_t>& selected_positions,
    const std::vector<float>& rho,
    uint64_t vector_id,
    uint32_t seed,
    uint8_t* sketch
) {
    std::fill(sketch, sketch + sketch_bytes(selected_positions.size()), 0);
    for (size_t i = 0; i < selected_positions.size(); ++i) {
        bool bit = clean_bit(clean_code, selected_positions[i]);
        uint64_t rnd = splitmix64((static_cast<uint64_t>(seed) << 32) ^ (vector_id << 16) ^ i);
        double u = (rnd >> 11) * (1.0 / 9007199254740992.0);
        double p = (1.0 + rho[i]) * 0.5;
        bool noisy_bit = u <= p ? bit : !bit;
        set_packed_bit(sketch, i, noisy_bit);
    }
}

inline double estimate_similarity(
    const uint8_t* noisy_sketch,
    const uint8_t* query_code,
    const Metadata& meta
) {
    double sum = 0.0;
    for (size_t i = 0; i < meta.selected_positions.size(); ++i) {
        int noisy_z = sign_from_bit(get_packed_bit(noisy_sketch, i));
        int query_a = sign_from_bit(clean_bit(query_code, meta.selected_positions[i]));
        sum += static_cast<double>(noisy_z * query_a) / meta.rho[i];
    }
    return sum / static_cast<double>(meta.selected_positions.size());
}

inline double error_bound(const std::vector<float>& rho, double delta) {
    float min_rho = *std::min_element(rho.begin(), rho.end());
    return (1.0 / min_rho) * std::sqrt(2.0 * std::log(2.0 / delta) / rho.size());
}

inline void write_index(
    const char* path,
    const Metadata& meta,
    const std::vector<uint8_t>& sketches,
    const Rotator& rotator,
    const float* centroids
) {
    std::ofstream output(path, std::ios::binary);
    const char magic[8] = {'L', 'D', 'P', 'Q', 'S', 'K', '1', '\0'};
    output.write(magic, sizeof(magic));
    output.write((char*)&meta.n, sizeof(uint64_t));
    output.write((char*)&meta.raw_dim, sizeof(uint64_t));
    output.write((char*)&meta.dim, sizeof(uint64_t));
    output.write((char*)&meta.centroid_count, sizeof(uint64_t));
    output.write((char*)&meta.bit_count, sizeof(uint64_t));
    output.write((char*)&meta.sketch_len, sizeof(uint64_t));
    output.write((char*)&meta.epsilon, sizeof(double));
    output.write((char*)&meta.selection_mode, sizeof(uint32_t));
    output.write((char*)&meta.budget_mode, sizeof(uint32_t));
    output.write((char*)&meta.seed, sizeof(uint32_t));
    output.write((char*)meta.selected_positions.data(), sizeof(uint32_t) * meta.selected_positions.size());
    output.write((char*)meta.rho.data(), sizeof(float) * meta.rho.size());
    rotator.save(output);
    output.write((char*)centroids, sizeof(float) * meta.centroid_count * meta.raw_dim);
    output.write((char*)sketches.data(), sketches.size());
}

inline void read_index(
    const char* path,
    Metadata& meta,
    std::vector<uint8_t>& sketches,
    Rotator* rotator = nullptr,
    std::vector<float>* centroids = nullptr
) {
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    input.read(magic, sizeof(magic));
    if (std::string(magic, magic + 6) != "LDPQSK") {
        throw std::runtime_error("Bad LDP sketch index magic");
    }
    input.read((char*)&meta.n, sizeof(uint64_t));
    input.read((char*)&meta.raw_dim, sizeof(uint64_t));
    input.read((char*)&meta.dim, sizeof(uint64_t));
    input.read((char*)&meta.centroid_count, sizeof(uint64_t));
    input.read((char*)&meta.bit_count, sizeof(uint64_t));
    input.read((char*)&meta.sketch_len, sizeof(uint64_t));
    input.read((char*)&meta.epsilon, sizeof(double));
    input.read((char*)&meta.selection_mode, sizeof(uint32_t));
    input.read((char*)&meta.budget_mode, sizeof(uint32_t));
    input.read((char*)&meta.seed, sizeof(uint32_t));
    meta.selected_positions.resize(meta.sketch_len);
    meta.rho.resize(meta.sketch_len);
    input.read((char*)meta.selected_positions.data(), sizeof(uint32_t) * meta.selected_positions.size());
    input.read((char*)meta.rho.data(), sizeof(float) * meta.rho.size());
    if (rotator != nullptr) {
        *rotator = Rotator(static_cast<uint32_t>(meta.raw_dim));
        rotator->load(input);
    } else {
        input.seekg(sizeof(float) * meta.dim * meta.dim, std::ios::cur);
    }
    size_t centroid_values = meta.centroid_count * meta.raw_dim;
    if (centroids != nullptr) {
        centroids->resize(centroid_values);
        input.read((char*)centroids->data(), sizeof(float) * centroid_values);
    } else {
        input.seekg(sizeof(float) * centroid_values, std::ios::cur);
    }
    sketches.resize(meta.n * sketch_bytes(meta.sketch_len));
    input.read((char*)sketches.data(), sketches.size());
}

/*
 * Privacy note:
 * Each selected clean quantized bit z_k in {-1,+1} is released through binary
 * randomized response with p_k = exp(epsilon_k)/(exp(epsilon_k)+1) and
 * q_k = 1/(exp(epsilon_k)+1). Thus p_k/q_k = exp(epsilon_k), so each selected
 * bit release satisfies epsilon_k-LDP. Releasing s selected bits satisfies
 * epsilon-LDP by sequential composition when sum_k epsilon_k <= epsilon.
 * The quantizer itself is not claimed to be LDP; privacy is introduced by
 * randomized response immediately after clean 4-bit code generation and before
 * server-side LDP sketch storage. The LDP index stores only noisy sketches plus
 * query-time quantizer metadata; it does not store raw vectors or clean codes.
 *
 * Estimator note:
 * With tilde_z_k in {-1,+1}, E[tilde_z_k | z_k] = rho_k z_k where
 * rho_k = p_k - q_k. Therefore (tilde_z_k * a_k / rho_k) is an unbiased
 * estimator of z_k * a_k for a query sign a_k, and averaging over selected
 * positions gives an unbiased estimate of the selected-bit clean similarity.
 */

}  // namespace ldpq
