#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "matrix.h"

namespace {

bool blocksmith_reorder_verbose() {
    const char* env = std::getenv("BLOCKSMITH_REORDER_VERBOSE");
    if (env == nullptr || env[0] == '\0') {
        return false;
    }
    return std::string(env) != "0";
}

}  // namespace

CSR_matrix get_clustered_mtx_sort_regrouping(
    const CSR_matrix mtx,
    std::vector<intT>& clusters,
    intT rowBlock_size) {
    CSR_matrix clustered_mtx;
    clustered_mtx.origin_id.assign(mtx.rows, -1);

    std::vector<intT> row_ptr(mtx.rows + 1, 0);
    std::vector<intT> col_indices(mtx.nnz);
    std::vector<double> values(mtx.nnz);
    std::vector<intT> new_row_order(mtx.rows, -1);

    intT max_cluster = *std::max_element(clusters.begin(), clusters.end());
    std::vector<intT> cluster_sizes(max_cluster + 1, 0);
    for (intT i = 0; i < mtx.rows; ++i) {
        cluster_sizes[clusters[i]]++;
    }

    std::vector<intT> cluster_indices;
    for (intT i = 1; i <= max_cluster; ++i) {
        if (cluster_sizes[i] > 0) {
            cluster_indices.push_back(i);
        }
    }

    std::sort(cluster_indices.begin(), cluster_indices.end(), [&cluster_sizes](intT a, intT b) {
        return cluster_sizes[a] > cluster_sizes[b];
    });

    for (intT i = 0; i < static_cast<intT>(cluster_indices.size()); ++i) {
        intT dst_cluster = cluster_indices[i];
        if (cluster_sizes[dst_cluster] >= rowBlock_size) {
            continue;
        }
        for (intT j = static_cast<intT>(cluster_indices.size()) - 1; j > i; --j) {
            intT src_cluster = cluster_indices[j];
            if (cluster_sizes[src_cluster] > 0 &&
                cluster_sizes[dst_cluster] + cluster_sizes[src_cluster] <= rowBlock_size) {
                for (intT k = 0; k < mtx.rows; ++k) {
                    if (clusters[k] == src_cluster) {
                        clusters[k] = dst_cluster;
                    }
                }
                cluster_sizes[dst_cluster] += cluster_sizes[src_cluster];
                cluster_sizes[src_cluster] = 0;
            }
        }
    }

    std::sort(cluster_indices.begin(), cluster_indices.end(), [&cluster_sizes](intT a, intT b) {
        return cluster_sizes[a] > cluster_sizes[b];
    });
    cluster_indices.push_back(0);

    std::vector<intT> cluster_start(max_cluster + 1, -1);
    intT current_start = 0;
    for (intT cluster_id : cluster_indices) {
        if (cluster_sizes[cluster_id] > 0) {
            cluster_start[cluster_id] = current_start;
            current_start += cluster_sizes[cluster_id];
        }
    }

    intT full_clusters = 0;
    intT not_empty_clusters = 0;
    intT cluster_not_rows = 0;
    for (intT size : cluster_sizes) {
        if (size == 0) {
            continue;
        }
        not_empty_clusters += 1;
        if (size == rowBlock_size) {
            full_clusters += 1;
        } else {
            cluster_not_rows += size;
        }
    }

    if (blocksmith_reorder_verbose()) {
        double ratio = static_cast<double>(full_clusters) * rowBlock_size / mtx.rows;
        std::printf("cluster_numbers: %ld\n", not_empty_clusters);
        std::printf("full_cluster_numbers: %ld\n", full_clusters);
        std::printf("not_clustered_rows: %ld\n", cluster_not_rows);
        std::printf("clustered row ratio: %lf\n", ratio);
    }

    std::vector<intT> temp_start = cluster_start;
    for (intT i = 0; i < mtx.rows; ++i) {
        intT cluster_id = clusters[i];
        if (cluster_start[cluster_id] != -1) {
            new_row_order[temp_start[cluster_id]++] = i;
        }
    }

    for (intT i = 0; i < mtx.rows; ++i) {
        if (new_row_order[i] == -1) {
            std::printf("Error: missing row assignment during clustering at row %ld.\n", i);
            std::exit(1);
        }
    }

    for (intT i = 0; i < mtx.rows; ++i) {
        intT old_row = new_row_order[i];
        clustered_mtx.origin_id[i] = old_row;
        row_ptr[i + 1] = row_ptr[i] + (mtx.row_ptr[old_row + 1] - mtx.row_ptr[old_row]);
    }

    for (intT i = 0; i < mtx.rows; ++i) {
        intT old_row = new_row_order[i];
        for (intT j = mtx.row_ptr[old_row]; j < mtx.row_ptr[old_row + 1]; ++j) {
            col_indices[row_ptr[i] + (j - mtx.row_ptr[old_row])] = mtx.col_indices[j];
            values[row_ptr[i] + (j - mtx.row_ptr[old_row])] = mtx.values[j];
        }
    }

    clustered_mtx.rows = mtx.rows;
    clustered_mtx.cols = mtx.cols;
    clustered_mtx.nnz = mtx.nnz;
    clustered_mtx.row_ptr = row_ptr;
    clustered_mtx.col_indices = col_indices;
    clustered_mtx.values = values;

    return clustered_mtx;
}
