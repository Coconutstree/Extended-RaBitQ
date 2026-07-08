#define HIGH_ACC_FAST_SCAN
#define EIGEN_DONT_PARALLELIZE
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "index/IVF.hpp"
#include "index/LDPQuantizedSketch.hpp"
#include "utils/IO.hpp"

namespace {

ldpq::SelectionMode parse_selection(const std::string& value) {
    if (value == "uniform") return ldpq::SelectionMode::Uniform;
    if (value == "variance") return ldpq::SelectionMode::Variance;
    throw std::invalid_argument("selection_mode must be uniform or variance");
}

ldpq::BudgetMode parse_budget(const std::string& value) {
    if (value == "uniform") return ldpq::BudgetMode::Uniform;
    if (value == "importance") return ldpq::BudgetMode::Importance;
    throw std::invalid_argument("budget_mode must be uniform or importance");
}

const char* selection_name(ldpq::SelectionMode mode) {
    return mode == ldpq::SelectionMode::Uniform ? "uniform" : "variance";
}

const char* budget_name(ldpq::BudgetMode mode) {
    return mode == ldpq::BudgetMode::Uniform ? "uniform" : "importance";
}

void update_importance(const uint8_t* codes, size_t rows, size_t D, std::vector<double>& sums) {
    for (size_t row = 0; row < rows; ++row) {
        const uint8_t* code = codes + row * D;
        for (size_t dim = 0; dim < D; ++dim) {
            uint8_t value = code[dim] & 15U;
            size_t base = dim * 4;
            sums[base + 0] += (value >> 0) & 1U;
            sums[base + 1] += (value >> 1) & 1U;
            sums[base + 2] += (value >> 2) & 1U;
            sums[base + 3] += (value >> 3) & 1U;
        }
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 9) {
        std::cerr << "Usage: ./create_ldp_index DATASET K B EPSILON SKETCH_LEN "
                     "selection_mode budget_mode seed [limit]\n";
        return 1;
    }

    char* DATASET = argv[1];
    size_t K = std::stoul(argv[2]);
    int B = std::atoi(argv[3]);
    ldpq::Config cfg;
    cfg.epsilon = std::stod(argv[4]);
    cfg.sketch_len = std::stoul(argv[5]);
    cfg.selection_mode = parse_selection(argv[6]);
    cfg.budget_mode = parse_budget(argv[7]);
    cfg.seed = static_cast<uint32_t>(std::stoul(argv[8]));
    size_t limit = argc >= 10 ? std::stoul(argv[9]) : 0;
    if (B != 4) {
        throw std::invalid_argument("LDP sketch path currently supports the existing 4-bit path only");
    }

    char data_file[500];
    char centroids_file[500];
    char cids_file[500];
    char ivf_file[500];
    char ldp_file[500];
    std::snprintf(data_file, sizeof(data_file), "../data/%s/%s_base.fvecs", DATASET, DATASET);
    std::snprintf(centroids_file, sizeof(centroids_file), "../data/%s/%s_centroid_%zu.fvecs", DATASET, DATASET, K);
    std::snprintf(cids_file, sizeof(cids_file), "../data/%s/%s_cluster_id_%zu.ivecs", DATASET, DATASET, K);
    std::snprintf(ivf_file, sizeof(ivf_file), "../data/%s/ivf_exhaf%d.index", DATASET, B);
    std::snprintf(
        ldp_file,
        sizeof(ldp_file),
        "../data/%s/ldp_exhaf%d_eps%.3g_s%zu_%s_%s_seed%u.index",
        DATASET,
        B,
        cfg.epsilon,
        cfg.sketch_len,
        selection_name(cfg.selection_mode),
        budget_name(cfg.budget_mode),
        cfg.seed
    );

    FloatRowMat data;
    FloatRowMat centroids;
    UintRowMat cids;
    load_vecs<float, FloatRowMat>(data_file, data);
    load_vecs<float, FloatRowMat>(centroids_file, centroids);
    load_vecs<PID, UintRowMat>(cids_file, cids);

    IVF ivf;
    ivf.load(ivf_file);
    size_t N = limit == 0 ? static_cast<size_t>(data.rows()) : std::min(limit, static_cast<size_t>(data.rows()));
    size_t D = ivf.padded_dim();
    size_t bit_count = D * 4;
    if (cfg.sketch_len > bit_count) {
        throw std::invalid_argument("sketch_len cannot exceed D * 4");
    }

    std::vector<std::vector<PID>> id_lists(K);
    for (PID id = 0; id < N; ++id) {
        PID cid = cids(id, 0);
        id_lists[cid].push_back(id);
    }

    std::vector<double> importance(bit_count, 0.0);
    bool need_importance =
        cfg.selection_mode == ldpq::SelectionMode::Variance ||
        cfg.budget_mode == ldpq::BudgetMode::Importance;
    if (need_importance) {
        std::vector<double> sums(bit_count, 0.0);
        for (size_t cid = 0; cid < K; ++cid) {
            if (id_lists[cid].empty()) continue;
            std::vector<uint8_t> clean(id_lists[cid].size() * D);
            ivf.quantizer().export_total_4bit_codes(
                data.data(), centroids.data() + cid * ivf.dim(), id_lists[cid], ivf.rotator(), clean.data()
            );
            update_importance(clean.data(), id_lists[cid].size(), D, sums);
        }
        for (size_t i = 0; i < bit_count; ++i) {
            double mean = sums[i] / static_cast<double>(N);
            importance[i] = 4.0 * mean * (1.0 - mean);
        }
    }

    ldpq::Metadata meta;
    meta.n = N;
    meta.raw_dim = ivf.dim();
    meta.dim = D;
    meta.centroid_count = K;
    meta.bit_count = bit_count;
    meta.sketch_len = cfg.sketch_len;
    meta.epsilon = cfg.epsilon;
    meta.selection_mode = static_cast<uint32_t>(cfg.selection_mode);
    meta.budget_mode = static_cast<uint32_t>(cfg.budget_mode);
    meta.seed = cfg.seed;
    if (cfg.selection_mode == ldpq::SelectionMode::Variance) {
        meta.selected_positions = ldpq::select_top_variance(importance, cfg.sketch_len);
    } else {
        meta.selected_positions = ldpq::select_uniform(bit_count, cfg.sketch_len, cfg.seed);
    }
    auto epsilons = ldpq::allocate_epsilons(cfg, meta.selected_positions, importance);
    meta.rho = ldpq::rho_values(epsilons);

    size_t bytes_per_sketch = ldpq::sketch_bytes(cfg.sketch_len);
    std::vector<uint8_t> sketches(N * bytes_per_sketch);
    for (size_t cid = 0; cid < K; ++cid) {
        if (id_lists[cid].empty()) continue;
        std::vector<uint8_t> clean(id_lists[cid].size() * D);
        ivf.quantizer().export_total_4bit_codes(
            data.data(), centroids.data() + cid * ivf.dim(), id_lists[cid], ivf.rotator(), clean.data()
        );
        for (size_t i = 0; i < id_lists[cid].size(); ++i) {
            PID id = id_lists[cid][i];
            ldpq::privatize(
                clean.data() + i * D,
                meta.selected_positions,
                meta.rho,
                id,
                cfg.seed,
                sketches.data() + static_cast<size_t>(id) * bytes_per_sketch
            );
        }
        if ((cid + 1) % 256 == 0 || cid + 1 == K) {
            std::cout << "LDP encoded cluster " << cid + 1 << "/" << K << "\n" << std::flush;
        }
    }

    ldpq::write_index(ldp_file, meta, sketches, ivf.rotator(), centroids.data());
    std::cout << "LDP index written to " << ldp_file << "\n";
    std::cout << "error_bound(delta=" << cfg.delta << ")=" << ldpq::error_bound(meta.rho, cfg.delta) << "\n";
    return 0;
}
