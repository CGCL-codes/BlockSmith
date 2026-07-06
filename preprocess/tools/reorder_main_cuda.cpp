#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "def.h"
#include "matrix.h"

using namespace std;

int main(int argc, char** argv) {
    if (argc < 6) {
        cerr << "Usage: " << argv[0]
             << " <input.mtx> <output.mtx> <row_block> <col_block> <threshold>" << endl;
        return 1;
    }

    string input_filename = argv[1];
    string output_filename = argv[2];
    intT rowBlock_size = std::stoi(argv[3]);
    intT colBlock_size = std::stoi(argv[4]);
    double cluster_thres = std::stod(argv[5]);

    COO_matrix now_matrix = readMTX(input_filename);

    CSR_matrix csr_matrix;
    COOtoCSR(now_matrix, csr_matrix);

    std::vector<intT> clusters = get_clusters_iterate_cuda(csr_matrix, cluster_thres, rowBlock_size, colBlock_size);

    CSR_matrix clustered_mtx = get_clustered_mtx_sort_regrouping(csr_matrix, clusters, rowBlock_size);
    OursReorderKernelTiming kernel_timing = get_last_ours_reorder_kernel_timing_cuda();

    save_to_mtx(output_filename, clustered_mtx);
    bool verbose_timing = false;
    if (const char* env = std::getenv("BLOCKSMITH_REORDER_TIMING_VERBOSE")) {
        verbose_timing = (std::string(env) != "0" && std::string(env) != "");
    }

    auto old_flags = std::cout.flags();
    auto old_precision = std::cout.precision();
    std::cout << std::fixed << std::setprecision(3)
              << "[ours_preprocess_ms] total=" << kernel_timing.total_kernel_ms << std::endl;
    if (verbose_timing) {
        std::cout << "[ours_preprocess_breakdown_ms] mode=kernel_only"
                  << ", count_unique=" << kernel_timing.count_unique_ms
                  << ", fill_unique=" << kernel_timing.fill_unique_ms
                  << ", compute_distances=" << kernel_timing.compute_distances_ms
                  << ", kernel_total=" << kernel_timing.total_kernel_ms
                  << ", launches=" << kernel_timing.launches
                  << std::endl;
    }
    std::cout.flags(old_flags);
    std::cout.precision(old_precision);

    return 0;
}
