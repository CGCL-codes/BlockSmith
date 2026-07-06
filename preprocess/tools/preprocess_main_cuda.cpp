#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <tuple>
#include <vector>

#include "def.h"
#include "matrix.h"

using namespace std;

int main(int argc, char** argv) {
    if (argc < 8) {
        cerr << "Usage: " << argv[0]
             << " <input.mtx> <reordered_output.mtx> <row_block> <col_block|0=auto> <threshold>"
             << " <condense_output.txt> <block_log.csv>" << endl;
        return 1;
    }

    std::string input_filename = argv[1];
    std::string output_filename = argv[2];
    intT rowBlock_size = std::stoi(argv[3]);
    intT colBlock_size = std::stoi(argv[4]);
    double cluster_thres = std::stod(argv[5]);
    std::string condense_info_path = argv[6];
    std::string log_csv_path = argv[7];

    COO_matrix now_matrix = readMTX(input_filename);
    CSR_matrix csr_matrix;
    COOtoCSR(now_matrix, csr_matrix);

    if (csr_matrix.rows > 200000) {
        cout << "[SKIPPED] Matrix too large (" << csr_matrix.rows << " rows): " << input_filename << endl;
        return 10;
    }

    if (colBlock_size == 0) {
        intT matrix_dim = csr_matrix.rows;
        if (matrix_dim < 50000) {
            colBlock_size = 4;
        } else if (matrix_dim < 100000) {
            colBlock_size = 32;
        } else {
            colBlock_size = 128;
        }
        cout << "% Auto width: " << colBlock_size << " for matrix with " << matrix_dim << " rows." << endl;
    }

    cout << "% block size:" << rowBlock_size << "x" << colBlock_size << endl;
    cout << "% reorder distance threshold: " << cluster_thres << endl;

    std::vector<intT> clusters = get_clusters_iterate_cuda(csr_matrix, cluster_thres, rowBlock_size, colBlock_size);
    OursReorderKernelTiming kernel_timing = get_last_ours_reorder_kernel_timing_cuda();

    CSR_matrix clustered_mtx = get_clustered_mtx_sort_regrouping(csr_matrix, clusters, rowBlock_size);

    RCBCSR_matrix rcbcsr_mtx = matrix_condense(clustered_mtx, rowBlock_size, 8);

    bool verbose_timing = false;
    if (const char* env = std::getenv("BLOCKSMITH_PREPROCESS_TIMING_VERBOSE")) {
        verbose_timing = (std::string(env) != "0" && std::string(env) != "");
    }
    auto old_flags = cout.flags();
    auto old_precision = cout.precision();
    cout << std::fixed << std::setprecision(3)
         << "[ours_preprocess_ms] total=" << kernel_timing.total_kernel_ms << endl;
    if (verbose_timing) {
        cout << "[ours_preprocess_breakdown_ms] mode=kernel_only"
             << ", count_unique=" << kernel_timing.count_unique_ms
             << ", fill_unique=" << kernel_timing.fill_unique_ms
             << ", compute_distances=" << kernel_timing.compute_distances_ms
             << ", kernel_total=" << kernel_timing.total_kernel_ms
             << ", launches=" << kernel_timing.launches
             << endl;
    }
    cout.flags(old_flags);
    cout.precision(old_precision);

    intT reordered_blocks = rcbcsr_mtx.block_nnz;
    std::ofstream log_file(log_csv_path, std::ios_base::app);
    if (log_file.is_open()) {
        std::string matrix_name = input_filename.substr(input_filename.find_last_of("/\\") + 1);
        log_file << matrix_name << "," << reordered_blocks << "," << kernel_timing.total_kernel_ms << "\n";
    }

    FILE* file = fopen(condense_info_path.c_str(), "w");
    if (file != nullptr) {
        fprintf(file, "%% block size:%ldx%ld\n", rcbcsr_mtx.row_block_size, rcbcsr_mtx.col_block_size);
        fprintf(file, "%% rows cols nnz window_count block_count\n");
        intT window_count = ceil((double)rcbcsr_mtx.cols / rcbcsr_mtx.row_block_size);
        fprintf(file, "%ld %ld %ld %ld %ld\n", csr_matrix.rows, rcbcsr_mtx.cols, csr_matrix.nnz, window_count, rcbcsr_mtx.block_nnz);
        for (intT i = 0; i < rcbcsr_mtx.block_row_ptr.size(); i++) {
            fprintf(file, "%ld ", rcbcsr_mtx.block_row_ptr[i]);
        }
        fprintf(file, "\n");
        for (intT i = 0; i < rcbcsr_mtx.origin_row_indices.size(); i++) {
            fprintf(file, "%ld ", rcbcsr_mtx.origin_row_indices[i]);
        }
        fprintf(file, "\n");
        for (intT i = 0; i < rcbcsr_mtx.origin_col_indices.size(); i++) {
            fprintf(file, "%ld ", rcbcsr_mtx.origin_col_indices[i]);
        }
        fprintf(file, "\n");
        for (intT i = 0; i < rcbcsr_mtx.values.size(); i++) {
            fprintf(file, "%lf ", rcbcsr_mtx.values[i]);
        }
        fprintf(file, "\n");
        fclose(file);
    }

    save_to_mtx(output_filename, clustered_mtx);
    return 0;
}
