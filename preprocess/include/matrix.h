#pragma once

#include <string>
#include <vector>
#include "def.h"

using namespace std;

struct COOElement {
    intT row, col;
    double value;
};

struct COO_matrix {
    intT rows;
    intT cols;
    intT nnz;
    vector<COOElement> coo;
};

struct CSR_matrix {
    intT rows;
    intT cols;
    intT nnz;
    vector<double> values;
    vector<intT> col_indices;
    vector<intT> row_ptr;
    vector<intT> reorder_id;
    vector<intT> origin_id;
    intT** row_block_cnt;

};

struct RCBCSR_matrix {
    intT rows;
    intT cols;
    intT block_nnz;
    intT row_block_size;
    intT col_block_size;
    vector<intT> block_row_ptr;
    vector<intT> block_col_indices_ptr;
    vector<intT> origin_row_indices;
    vector<intT> origin_col_indices;
    vector<double> values;

};

struct OursReorderKernelTiming {
    double count_unique_ms = 0.0;
    double fill_unique_ms = 0.0;
    double compute_distances_ms = 0.0;
    double total_kernel_ms = 0.0;
    intT launches = 0;
};

COO_matrix readMTX(const string& filename);
void save_to_mtx(const string& filename, const CSR_matrix& mtx);

void COOtoCSR(COO_matrix& coo, CSR_matrix& csr);

CSR_matrix get_clustered_mtx_sort_regrouping(const CSR_matrix mtx, vector<intT> &clusters, intT rowBlock_size);
vector<intT> get_clusters_iterate_cuda(const CSR_matrix& mtx, double cluster_thres, intT rowBlock_size, intT colBlock_size);
OursReorderKernelTiming get_last_ours_reorder_kernel_timing_cuda();

RCBCSR_matrix matrix_condense(const CSR_matrix mtx, intT row_block_size, intT col_block_size);
