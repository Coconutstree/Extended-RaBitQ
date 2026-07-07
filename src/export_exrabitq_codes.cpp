#define HIGH_ACC_FAST_SCAN
#define EIGEN_DONT_PARALLELIZE
#include <cassert>
#include <cstdio>
#include <iostream>

#include "index/IVF.hpp"
#include "utils/IO.hpp"

int main(int argc, char* argv[]) {
    assert(argc == 5);
    char* DATASET = argv[1];
    size_t K = atoi(argv[2]);
    int B = atoi(argv[3]);
    size_t LIMIT = atoi(argv[4]);
    assert(B == 4);

    char data_file[500];
    char query_file[500];
    char centroids_file[500];
    char cids_file[500];
    char ivf_file[500];
    char base_code_file[500];
    char query_code_file[500];

    sprintf(data_file, "../data/%s/%s_base.fvecs", DATASET, DATASET);
    sprintf(query_file, "../data/%s/%s_query.fvecs", DATASET, DATASET);
    sprintf(centroids_file, "../data/%s/%s_centroid_%ld.fvecs", DATASET, DATASET, K);
    sprintf(cids_file, "../data/%s/%s_cluster_id_%ld.ivecs", DATASET, DATASET, K);
    sprintf(ivf_file, "../data/%s/ivf_exhaf%d.index", DATASET, B);
    sprintf(base_code_file, "../data/%s/%s_exrabitq%d_base_codes.u8bin", DATASET, DATASET, B);
    sprintf(query_code_file, "../data/%s/%s_exrabitq%d_query_codes.u8bin", DATASET, DATASET, B);

    FloatRowMat data;
    FloatRowMat query;
    FloatRowMat centroids;
    UintRowMat cids;
    load_vecs<float, FloatRowMat>(data_file, data);
    load_vecs<float, FloatRowMat>(query_file, query);
    load_vecs<float, FloatRowMat>(centroids_file, centroids);
    load_vecs<PID, UintRowMat>(cids_file, cids);

    IVF ivf;
    ivf.load(ivf_file);

    size_t base_limit = LIMIT == 0 ? static_cast<size_t>(data.rows()) : std::min(LIMIT, static_cast<size_t>(data.rows()));
    size_t query_limit = LIMIT == 0 ? static_cast<size_t>(query.rows()) : std::min(LIMIT, static_cast<size_t>(query.rows()));

    std::cout << "Exporting Extended-RaBitQ original 4-bit base codes to " << base_code_file << "\n";
    ivf.export_base_total_codes(data.data(), centroids.data(), cids.data(), base_code_file, base_limit);
    std::cout << "Exporting Extended-RaBitQ original 4-bit query codes to " << query_code_file << "\n";
    ivf.export_query_total_codes(query.data(), centroids.data(), query_code_file, query_limit);
    std::cout << "Done\n";

    return 0;
}
