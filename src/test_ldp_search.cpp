#define HIGH_ACC_FAST_SCAN
#define EIGEN_DONT_PARALLELIZE
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

#include "index/LDPQuantizedSketch.hpp"
#include "index/Quantizer.hpp"
#include "utils/IO.hpp"
#include "utils/StopW.hpp"
#include "utils/space.hpp"

namespace {

const char* selection_name(const std::string& mode) { return mode == "variance" ? "variance" : "uniform"; }
const char* budget_name(const std::string& mode) { return mode == "importance" ? "importance" : "uniform"; }

PID nearest_cluster(const float* rotated_query, const FloatRowMat& rotated_centroids) {
    PID best = 0;
    float best_dist = L2Sqr(rotated_query, &rotated_centroids(0, 0), rotated_centroids.cols());
    for (PID cid = 1; cid < static_cast<PID>(rotated_centroids.rows()); ++cid) {
        float dist = L2Sqr(rotated_query, &rotated_centroids(cid, 0), rotated_centroids.cols());
        if (dist < best_dist) {
            best_dist = dist;
            best = cid;
        }
    }
    return best;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 9) {
        std::cerr << "Usage: ./test_ldp_search DATASET K B EPSILON SKETCH_LEN "
                     "selection_mode budget_mode seed [query_limit]\n";
        return 1;
    }

    char* DATASET = argv[1];
    size_t K = std::stoul(argv[2]);
    int B = std::atoi(argv[3]);
    double epsilon = std::stod(argv[4]);
    size_t sketch_len = std::stoul(argv[5]);
    std::string selection = argv[6];
    std::string budget = argv[7];
    uint32_t seed = static_cast<uint32_t>(std::stoul(argv[8]));
    size_t query_limit = argc >= 10 ? std::stoul(argv[9]) : 0;
    constexpr size_t TOPK = 100;

    char query_file[500];
    char gt_file[500];
    char ldp_file[500];
    char log_file[500];
    std::snprintf(query_file, sizeof(query_file), "../data/%s/%s_query.fvecs", DATASET, DATASET);
    std::snprintf(gt_file, sizeof(gt_file), "../data/%s/%s_groundtruth.ivecs", DATASET, DATASET);
    std::snprintf(
        ldp_file,
        sizeof(ldp_file),
        "../data/%s/ldp_exhaf%d_eps%.3g_s%zu_%s_%s_seed%u.index",
        DATASET,
        B,
        epsilon,
        sketch_len,
        selection_name(selection),
        budget_name(budget),
        seed
    );
    std::snprintf(
        log_file,
        sizeof(log_file),
        "../build/test_ldp_%s_exhaf%d_eps%.3g_s%zu_%s_%s_seed%u.log",
        DATASET,
        B,
        epsilon,
        sketch_len,
        selection_name(selection),
        budget_name(budget),
        seed
    );

    FloatRowMat query;
    UintRowMat gt;
    load_vecs<float, FloatRowMat>(query_file, query);
    load_vecs<PID, UintRowMat>(gt_file, gt);

    ldpq::Metadata meta;
    std::vector<uint8_t> sketches;
    Rotator rotator;
    std::vector<float> centroid_storage;
    ldpq::read_index(ldp_file, meta, sketches, &rotator, &centroid_storage);
    if (B != 4) {
        throw std::invalid_argument("LDP sketch path currently supports the existing 4-bit path only");
    }
    if (K != meta.centroid_count) {
        throw std::invalid_argument("K does not match the LDP index metadata");
    }
    size_t bytes_per_sketch = ldpq::sketch_bytes(meta.sketch_len);
    size_t NQ = query_limit == 0 ? static_cast<size_t>(query.rows()) : std::min(query_limit, static_cast<size_t>(query.rows()));

    FloatRowMat centroids(meta.centroid_count, meta.raw_dim);
    std::memcpy(centroids.data(), centroid_storage.data(), sizeof(float) * centroid_storage.size());
    FloatRowMat padded_centroids(meta.centroid_count, meta.dim);
    padded_centroids.setZero();
    for (size_t cid = 0; cid < meta.centroid_count; ++cid) {
        std::memcpy(&padded_centroids(cid, 0), &centroids(cid, 0), sizeof(float) * meta.raw_dim);
    }
    FloatRowMat rotated_centroids(meta.centroid_count, meta.dim);
    rotator.rotate(padded_centroids, rotated_centroids);

    FloatRowMat padded_query(NQ, meta.dim);
    padded_query.setZero();
    FloatRowMat rotated_query(NQ, meta.dim);
    for (size_t i = 0; i < NQ; ++i) {
        std::memcpy(&padded_query(i, 0), &query(i, 0), sizeof(float) * meta.raw_dim);
    }
    rotator.rotate(padded_query, rotated_query);

    DataQuantizer quantizer(meta.raw_dim, B - 1);
    std::vector<uint8_t> qcode(meta.dim);
    std::vector<PID> single_id(1, 0);
    StopW stopw;
    size_t correct10 = 0;
    size_t correct100 = 0;
    double total_search_us = 0.0;

    for (size_t qi = 0; qi < NQ; ++qi) {
        PID cid = nearest_cluster(&rotated_query(qi, 0), rotated_centroids);
        quantizer.export_total_4bit_codes(
            &query(qi, 0),
            centroids.data() + static_cast<size_t>(cid) * meta.raw_dim,
            single_id,
            rotator,
            qcode.data()
        );

        stopw.reset();
        std::vector<std::pair<double, PID>> scores;
        scores.reserve(meta.n);
        for (PID id = 0; id < meta.n; ++id) {
            double sim = ldpq::estimate_similarity(
                sketches.data() + static_cast<size_t>(id) * bytes_per_sketch,
                qcode.data(),
                meta
            );
            scores.emplace_back(sim, id);
        }
        size_t eval_topk = std::min(TOPK, static_cast<size_t>(meta.n));
        std::partial_sort(
            scores.begin(),
            scores.begin() + eval_topk,
            scores.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; }
        );
        total_search_us += stopw.getElapsedTimeMicro();

        for (size_t j = 0; j < eval_topk; ++j) {
            if (j < 10) {
                for (size_t k = 0; k < 10; ++k) {
                    if (gt(qi, k) == scores[j].second) {
                        correct10++;
                        break;
                    }
                }
            }
            for (size_t k = 0; k < TOPK; ++k) {
                if (gt(qi, k) == scores[j].second) {
                    correct100++;
                    break;
                }
            }
        }
        std::cout << "query " << qi + 1 << "/" << NQ
                  << " recall@100_so_far=" << static_cast<double>(correct100) / ((qi + 1) * TOPK)
                  << "\n" << std::flush;
    }

    double recall10 = static_cast<double>(correct10) / (NQ * 10);
    double recall100 = static_cast<double>(correct100) / (NQ * TOPK);
    double qps = NQ / (total_search_us / 1e6);
    size_t index_bytes = get_filesize(ldp_file);

    std::ofstream log(log_file, std::ios::out);
    log << "Run config:\n";
    log << "  dataset=" << DATASET << "\n";
    log << "  base_count=" << meta.n << "\n";
    log << "  query_count=" << NQ << "\n";
    log << "  quantizer=Extended-RaBitQ original 4-bit clean code\n";
    log << "  search=ldp_sketch_similarity\n";
    log << "  server_storage=noisy_sketches_plus_query_quantizer_metadata_no_raw_or_clean_codes\n";
    log << "  epsilon=" << epsilon << "\n";
    log << "  sketch_len=" << sketch_len << "\n";
    log << "  selection_mode=" << selection << "\n";
    log << "  budget_mode=" << budget << "\n";
    log << "  seed=" << seed << "\n";
    log << "  index_path=" << ldp_file << "\n";
    log << "Index storage size: " << static_cast<double>(index_bytes) / 1000000.0
        << " MB (total_bytes=" << index_bytes << ")\n";
    log << "recall@10=" << recall10 << "\n";
    log << "recall@100=" << recall100 << "\n";
    log << "QPS=" << qps << "\n";
    log << "error_bound_delta_1e-6=" << ldpq::error_bound(meta.rho, 1e-6) << "\n";
    log.close();

    std::cout << "recall@10=" << recall10 << "\n";
    std::cout << "recall@100=" << recall100 << "\n";
    std::cout << "QPS=" << qps << "\n";
    std::cout << "log=" << log_file << "\n";
    return 0;
}
