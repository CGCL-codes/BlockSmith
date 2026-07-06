#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/scan.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "matrix.h"

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err__ = (call);                                               \
        if (err__ != cudaSuccess) {                                               \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__)              \
                      << " (" << static_cast<int>(err__) << ") at "               \
                      << __FILE__ << ":" << __LINE__ << std::endl;                \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace {

struct KernelTimingBreakdown {
    float count_unique_ms = 0.0f;
    float fill_unique_ms = 0.0f;
    float compute_distance_ms = 0.0f;
    intT compute_distance_launches = 0;
};

OursReorderKernelTiming g_last_ours_reorder_kernel_timing_cuda;

bool is_truthy_env(const char* value) {
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    return std::string(value) != "0";
}

bool should_print_grouping_timing() {
    return is_truthy_env(std::getenv("BLOCKSMITH_GROUPING_TIMING_VERBOSE"));
}

void reset_last_kernel_timing() {
    g_last_ours_reorder_kernel_timing_cuda = OursReorderKernelTiming{};
}

void update_last_kernel_timing(const KernelTimingBreakdown& kernel_timing) {
    g_last_ours_reorder_kernel_timing_cuda.count_unique_ms = kernel_timing.count_unique_ms;
    g_last_ours_reorder_kernel_timing_cuda.fill_unique_ms = kernel_timing.fill_unique_ms;
    g_last_ours_reorder_kernel_timing_cuda.compute_distances_ms = kernel_timing.compute_distance_ms;
    g_last_ours_reorder_kernel_timing_cuda.total_kernel_ms =
        kernel_timing.count_unique_ms + kernel_timing.fill_unique_ms + kernel_timing.compute_distance_ms;
    g_last_ours_reorder_kernel_timing_cuda.launches = kernel_timing.compute_distance_launches;
}

__global__ void count_unique_block_ids_per_row_kernel(
    const intT* csr_row_ptr,
    const intT* csr_col_indices,
    intT rows,
    intT col_block_size,
    intT* unique_counts) {
    intT row = static_cast<intT>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }

    intT row_start = csr_row_ptr[row];
    intT row_end = csr_row_ptr[row + 1];
    if (row_start >= row_end) {
        unique_counts[row] = 0;
        return;
    }

    intT unique_count = 0;
    intT prev_block_id = -1;
    for (intT idx = row_start; idx < row_end; ++idx) {
        intT block_id = csr_col_indices[idx] / col_block_size;
        if (block_id != prev_block_id) {
            ++unique_count;
            prev_block_id = block_id;
        }
    }
    unique_counts[row] = unique_count;
}

__global__ void fill_unique_block_ids_per_row_kernel(
    const intT* csr_row_ptr,
    const intT* csr_col_indices,
    const intT* row_block_ptr,
    intT rows,
    intT col_block_size,
    intT* row_block_indices) {
    intT row = static_cast<intT>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }

    intT row_start = csr_row_ptr[row];
    intT row_end = csr_row_ptr[row + 1];
    intT write_pos = row_block_ptr[row];
    intT prev_block_id = -1;

    for (intT idx = row_start; idx < row_end; ++idx) {
        intT block_id = csr_col_indices[idx] / col_block_size;
        if (block_id != prev_block_id) {
            row_block_indices[write_pos++] = block_id;
            prev_block_id = block_id;
        }
    }
}

__global__ void compute_distances_to_active_seeds_kernel(
    const intT* row_block_ptr,
    const intT* row_block_indices,
    intT target_row,
    const intT* seed_rows,
    intT seed_count,
    double* distances) {
    intT seed_idx = static_cast<intT>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (seed_idx >= seed_count) {
        return;
    }

    intT seed_row = seed_rows[seed_idx];

    intT a_start = row_block_ptr[target_row];
    intT a_end = row_block_ptr[target_row + 1];
    intT b_start = row_block_ptr[seed_row];
    intT b_end = row_block_ptr[seed_row + 1];

    intT ia = a_start;
    intT ib = b_start;
    intT inter_cnt = 0;

    while (ia < a_end && ib < b_end) {
        intT a_val = row_block_indices[ia];
        intT b_val = row_block_indices[ib];
        if (a_val == b_val) {
            ++inter_cnt;
            ++ia;
            ++ib;
        } else if (a_val < b_val) {
            ++ia;
        } else {
            ++ib;
        }
    }

    intT len_a = a_end - a_start;
    intT len_b = b_end - b_start;
    intT union_cnt = len_a + len_b - inter_cnt;
    double distance = 1.0;
    if (union_cnt > 0) {
        distance = 1.0 - static_cast<double>(inter_cnt) / static_cast<double>(union_cnt);
    }
    distances[seed_idx] = distance;
}

void build_row_block_representation_cuda(
    const CSR_matrix& mtx,
    intT col_block_size,
    thrust::device_vector<intT>& d_row_block_ptr,
    thrust::device_vector<intT>& d_row_block_indices,
    std::vector<intT>& h_row_block_ptr,
    KernelTimingBreakdown& kernel_timing) {
    thrust::device_vector<intT> d_csr_row_ptr(mtx.row_ptr.begin(), mtx.row_ptr.end());
    thrust::device_vector<intT> d_csr_col_indices(mtx.col_indices.begin(), mtx.col_indices.end());
    thrust::device_vector<intT> d_unique_counts(mtx.rows, 0);

    const int threads = 256;
    const int blocks = static_cast<int>((mtx.rows + threads - 1) / threads);
    cudaEvent_t kernel_start = nullptr;
    cudaEvent_t kernel_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));

    CUDA_CHECK(cudaEventRecord(kernel_start));
    count_unique_block_ids_per_row_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_csr_row_ptr.data()),
        thrust::raw_pointer_cast(d_csr_col_indices.data()),
        mtx.rows,
        col_block_size,
        thrust::raw_pointer_cast(d_unique_counts.data()));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(kernel_stop));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_timing.count_unique_ms, kernel_start, kernel_stop));

    d_row_block_ptr.resize(mtx.rows + 1);
    thrust::exclusive_scan(d_unique_counts.begin(), d_unique_counts.end(), d_row_block_ptr.begin());

    intT total_unique_blocks = 0;
    if (mtx.rows > 0) {
        intT last_count = 0;
        intT last_ptr = 0;
        CUDA_CHECK(cudaMemcpy(
            &last_count,
            thrust::raw_pointer_cast(d_unique_counts.data()) + (mtx.rows - 1),
            sizeof(intT),
            cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            &last_ptr,
            thrust::raw_pointer_cast(d_row_block_ptr.data()) + (mtx.rows - 1),
            sizeof(intT),
            cudaMemcpyDeviceToHost));
        total_unique_blocks = last_ptr + last_count;
    }
    CUDA_CHECK(cudaMemcpy(
        thrust::raw_pointer_cast(d_row_block_ptr.data()) + mtx.rows,
        &total_unique_blocks,
        sizeof(intT),
        cudaMemcpyHostToDevice));

    d_row_block_indices.resize(total_unique_blocks);
    if (mtx.rows > 0 && total_unique_blocks > 0) {
        CUDA_CHECK(cudaEventRecord(kernel_start));
        fill_unique_block_ids_per_row_kernel<<<blocks, threads>>>(
            thrust::raw_pointer_cast(d_csr_row_ptr.data()),
            thrust::raw_pointer_cast(d_csr_col_indices.data()),
            thrust::raw_pointer_cast(d_row_block_ptr.data()),
            mtx.rows,
            col_block_size,
            thrust::raw_pointer_cast(d_row_block_indices.data()));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(kernel_stop));
        CUDA_CHECK(cudaEventSynchronize(kernel_stop));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_timing.fill_unique_ms, kernel_start, kernel_stop));
    }

    h_row_block_ptr.resize(mtx.rows + 1);
    thrust::copy(d_row_block_ptr.begin(), d_row_block_ptr.end(), h_row_block_ptr.begin());
    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_stop));
}

}  // namespace

std::vector<intT> get_clusters_iterate_cuda(
    const CSR_matrix& mtx,
    double cluster_thres,
    intT rowBlock_size,
    intT colBlock_size) {
    reset_last_kernel_timing();

    if (colBlock_size <= 0) {
        std::cerr << "colBlockSize must be > 0 in get_clusters_iterate_cuda." << std::endl;
        std::exit(1);
    }

    std::vector<intT> clusters(mtx.rows + 1, -1);
    if (mtx.rows == 0) {
        return clusters;
    }

    auto grouping_total_start = std::chrono::high_resolution_clock::now();
    auto build_repr_start = std::chrono::high_resolution_clock::now();
    thrust::device_vector<intT> d_row_block_ptr;
    thrust::device_vector<intT> d_row_block_indices;
    std::vector<intT> h_row_block_ptr;
    KernelTimingBreakdown kernel_timing;
    build_row_block_representation_cuda(
        mtx,
        colBlock_size,
        d_row_block_ptr,
        d_row_block_indices,
        h_row_block_ptr,
        kernel_timing);
    auto build_repr_end = std::chrono::high_resolution_clock::now();

    std::vector<std::pair<intT, intT>> cluster_info;
    thrust::device_vector<intT> d_seed_rows;
    thrust::device_vector<double> d_distances;
    std::vector<intT> h_seed_rows;
    std::vector<double> h_distances;

    auto cluster_loop_start = std::chrono::high_resolution_clock::now();
    const bool verbose_grouping_timing = should_print_grouping_timing();
    auto print_kernel_timing = [&kernel_timing, verbose_grouping_timing]() {
        if (!verbose_grouping_timing) {
            return;
        }
        float total_kernel_ms =
            kernel_timing.count_unique_ms + kernel_timing.fill_unique_ms + kernel_timing.compute_distance_ms;
        auto old_flags = std::cout.flags();
        auto old_precision = std::cout.precision();
        std::cout << std::fixed << std::setprecision(3)
                  << "kernel runtime (ms): count_unique=" << kernel_timing.count_unique_ms
                  << ", fill_unique=" << kernel_timing.fill_unique_ms
                  << ", compute_distances=" << kernel_timing.compute_distance_ms
                  << ", compute_dist_launches=" << kernel_timing.compute_distance_launches
                  << ", total_kernel=" << total_kernel_ms
                  << std::endl;
        std::cout << "[ours_grouping_kernel_ms] count_unique=" << kernel_timing.count_unique_ms
                  << ", fill_unique=" << kernel_timing.fill_unique_ms
                  << ", compute_distances=" << kernel_timing.compute_distance_ms
                  << ", total_kernel=" << total_kernel_ms
                  << ", launches=" << kernel_timing.compute_distance_launches
                  << std::endl;
        std::cout.flags(old_flags);
        std::cout.precision(old_precision);
    };

    intT first_cluster = 0;
    while (first_cluster < mtx.rows &&
           h_row_block_ptr[first_cluster] == h_row_block_ptr[first_cluster + 1]) {
        clusters[first_cluster] = 0;
        ++first_cluster;
    }

    if (first_cluster >= mtx.rows) {
        auto cluster_loop_end = std::chrono::high_resolution_clock::now();
        auto build_ms = std::chrono::duration_cast<std::chrono::milliseconds>(build_repr_end - build_repr_start).count();
        auto loop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cluster_loop_end - cluster_loop_start).count();
        auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cluster_loop_end - grouping_total_start).count();
        if (verbose_grouping_timing) {
            std::cout << "grouping runtime: " << total_ms * 1.0f / 1000.0f << " s" << std::endl;
            std::cout << "grouping stage runtime (ms): build_row_infos=" << build_ms
                      << ", cluster_loop=" << loop_ms
                      << ", total=" << total_ms << std::endl;
            std::cout << "[ours_grouping_stage_ms] build_row_infos=" << build_ms
                      << ", cluster_loop=" << loop_ms
                      << ", total=" << total_ms << std::endl;
        }
        update_last_kernel_timing(kernel_timing);
        print_kernel_timing();
        return clusters;
    }

    cluster_info.push_back(std::make_pair(1, first_cluster));
    clusters[first_cluster] = 1;
    cudaEvent_t distance_start = nullptr;
    cudaEvent_t distance_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&distance_start));
    CUDA_CHECK(cudaEventCreate(&distance_stop));

    for (intT row = first_cluster + 1; row < mtx.rows; ++row) {
        if (h_row_block_ptr[row] == h_row_block_ptr[row + 1]) {
            clusters[row] = 0;
            continue;
        }

        if (!cluster_info.empty()) {
            h_seed_rows.resize(cluster_info.size());
            for (size_t j = 0; j < cluster_info.size(); ++j) {
                h_seed_rows[j] = cluster_info[j].second;
            }

            d_seed_rows.assign(h_seed_rows.begin(), h_seed_rows.end());
            d_distances.resize(h_seed_rows.size());

            const int threads = 256;
            const int blocks = static_cast<int>((h_seed_rows.size() + threads - 1) / threads);
            CUDA_CHECK(cudaEventRecord(distance_start));
            compute_distances_to_active_seeds_kernel<<<blocks, threads>>>(
                thrust::raw_pointer_cast(d_row_block_ptr.data()),
                thrust::raw_pointer_cast(d_row_block_indices.data()),
                row,
                thrust::raw_pointer_cast(d_seed_rows.data()),
                static_cast<intT>(h_seed_rows.size()),
                thrust::raw_pointer_cast(d_distances.data()));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(distance_stop));
            CUDA_CHECK(cudaEventSynchronize(distance_stop));
            float this_distance_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&this_distance_ms, distance_start, distance_stop));
            kernel_timing.compute_distance_ms += this_distance_ms;
            ++kernel_timing.compute_distance_launches;

            h_distances.resize(h_seed_rows.size());
            thrust::copy(d_distances.begin(), d_distances.end(), h_distances.begin());

            for (size_t j = 0; j < cluster_info.size(); ++j) {
                if (h_distances[j] <= cluster_thres) {
                    cluster_info[j].first++;
                    clusters[row] = cluster_info[j].second + 1;
                    if (cluster_info[j].first == rowBlock_size) {
                        cluster_info.erase(cluster_info.begin() + j);
                    }
                    break;
                }
            }
        }

        if (clusters[row] == -1) {
            cluster_info.push_back(std::make_pair(1, row));
            clusters[row] = row + 1;
        }

        std::sort(cluster_info.begin(), cluster_info.end(), [](std::pair<intT, intT> a, std::pair<intT, intT> b) {
            return a.first > b.first;
        });
    }
    CUDA_CHECK(cudaEventDestroy(distance_start));
    CUDA_CHECK(cudaEventDestroy(distance_stop));

    auto cluster_loop_end = std::chrono::high_resolution_clock::now();
    auto build_ms = std::chrono::duration_cast<std::chrono::milliseconds>(build_repr_end - build_repr_start).count();
    auto loop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cluster_loop_end - cluster_loop_start).count();
    auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cluster_loop_end - grouping_total_start).count();
    if (verbose_grouping_timing) {
        std::cout << "grouping runtime: " << total_ms * 1.0f / 1000.0f << " s" << std::endl;
        std::cout << "grouping stage runtime (ms): build_row_infos=" << build_ms
                  << ", cluster_loop=" << loop_ms
                  << ", total=" << total_ms << std::endl;
        std::cout << "[ours_grouping_stage_ms] build_row_infos=" << build_ms
                  << ", cluster_loop=" << loop_ms
                  << ", total=" << total_ms << std::endl;
    }
    update_last_kernel_timing(kernel_timing);
    print_kernel_timing();
    return clusters;
}

OursReorderKernelTiming get_last_ours_reorder_kernel_timing_cuda() {
    return g_last_ours_reorder_kernel_timing_cuda;
}
