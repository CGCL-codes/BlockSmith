#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <random>
#include <iostream>
#include <ctime>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <cassert>
#include <chrono>

#include "./config.h"
#include "./utils.cu"
#include "./kernels_n32.cu"

using namespace nvcuda;

// error check helper function
void checkKernelError(const char* kernel_name) {
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "\n!!! KERNEL_ERROR after launching " << kernel_name 
                  << ": " << cudaGetErrorString(err) << std::endl << std::endl;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <matrix.mtx> <preprocessed.txt>" << std::endl;
        return 1;
    }

    // ======================================================================
    //  prepare host data
    // ======================================================================
    cudaDeviceReset();
    cudaSetDevice(DEV_ID);

    int M, K;
    int N = 32;
    int ITER = 50;
    int nnz;
    int BALANCE_SIZE = 16;

    // read original MTX file
    std::cout << "-----Read original MTX file-----------" << std::endl;
    std::vector<int> row_indices_coo, col_indices_coo;
    std::vector<float> values;
    const char* filename = argv[1];
    readMTXFile(filename, row_indices_coo, col_indices_coo, values, M, K, nnz);
    sort_by_row_indices(row_indices_coo, col_indices_coo, values);
    std::vector<int> row_offset_csr = get_csr_offset(row_indices_coo, M, K, nnz);
    
    // read reordered RC-BCSR file
    std::cout << "-----Read reordered file-----------" << std::endl;
    std::vector<int> rc_block_offset, rc_original_row_id, rc_original_col_id;
    std::vector<float> rc_value;
    int rc_rows, rc_cols, rc_nnz, rc_window_count, rc_block_count;
    const char* filename_2 = argv[2];
    readFile_get_RC_BCSR(filename_2, rc_block_offset, rc_original_row_id, rc_original_col_id, rc_value, rc_rows, rc_cols, rc_nnz, rc_window_count, rc_block_count);
    padding(rc_original_row_id, 8);
    
    // prepare balance data
    std::vector<int> balance_offset, balance_offset_winptr, balance_new_to_old;
    separate_in_row(rc_block_offset, BALANCE_SIZE, balance_offset, balance_offset_winptr, balance_new_to_old);
    int balance_part_count = balance_offset.size() - 1;

    // prepare host dense matrix and CPU reference result
    float *B_host = (float *)malloc(K * N * sizeof(float));
    float *C_host = (float *)malloc(M * N * sizeof(float));
    float *C_host_cpu_compute = (float *)malloc(M * N * sizeof(float));
    float *C_host_cpu_timing = (float *)malloc(M * N * sizeof(float));
    for (size_t i = 0; i < K * N; i++) { B_host[i] = float((rand() % 100 - 50) / 100.0f); }
    for (size_t i = 0; i < M * N; i++) { C_host_cpu_compute[i] = 0.0f; }
    spmm_csr_cpu(row_offset_csr, col_indices_coo, values, M, K, N, B_host, C_host_cpu_compute);
    const int CPU_ITER = 20;
    auto cpu_timing_start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < CPU_ITER; ++i) {
        std::fill(C_host_cpu_timing, C_host_cpu_timing + static_cast<size_t>(M) * N, 0.0f);
        spmm_csr_cpu(row_offset_csr, col_indices_coo, values, M, K, N, B_host, C_host_cpu_timing);
    }
    auto cpu_timing_end = std::chrono::high_resolution_clock::now();
    float cpu_spmm_ms = std::chrono::duration<float, std::milli>(cpu_timing_end - cpu_timing_start).count() / CPU_ITER;
    std::cout << "CPU SpMM elapsed time: " << cpu_spmm_ms << " ms (avg over " << CPU_ITER << " iters)" << std::endl;


    // ======================================================================
    //  allocate device memory
    // ======================================================================
    int *block_offset_device, *old_row_id_device, *old_col_id_device;
    float *rc_value_device;
    int *balance_offset_device, *balance_new_to_old_device;
    float *B_device, *C_device_base, *C_device_f2, *C_device_balance, *C_device_f4, *C_device_f4_balance;

    cudaMalloc((void **)&block_offset_device, rc_block_offset.size() * sizeof(int));
    cudaMalloc((void **)&old_row_id_device, rc_original_row_id.size() * sizeof(int));
    cudaMalloc((void **)&old_col_id_device, rc_original_col_id.size() * sizeof(int));
    cudaMalloc((void **)&rc_value_device, rc_value.size() * sizeof(float));
    cudaMalloc((void **)&balance_offset_device, balance_offset.size() * sizeof(int));
    cudaMalloc((void **)&balance_new_to_old_device, balance_new_to_old.size() * sizeof(int));
    cudaMalloc((void **)&B_device, K * N * sizeof(float));
    cudaMalloc((void **)&C_device_base, M * N * sizeof(float));
    cudaMalloc((void **)&C_device_f2, M * N * sizeof(float));
    cudaMalloc((void **)&C_device_balance, M * N * sizeof(float));
    cudaMalloc((void **)&C_device_f4, M * N * sizeof(float));
    cudaMalloc((void **)&C_device_f4_balance, M * N * sizeof(float));

    // timer and performance test configuration
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    float milliseconds = 0.0f;
    dim3 grid(rc_window_count, 1, 1);
    dim3 block(WARP_SIZE, (N + 16 - 1) / 16, 1);
    dim3 block_f4(WARP_SIZE, (N + 32 - 1) / 32, 1);
    dim3 grid_balance(balance_part_count, 1, 1);
    dim3 block_balance_f4(WARP_SIZE, (N + 32 - 1) / 32, 1);
    
    std::cout << std::fixed << std::setprecision(7);
    std::cout << "\n----------- Performance test start (isolate environment before each test) -----------" << std::endl;

    std::vector<size_t> different_indices;
    float rtol=1e-2, atol=1e-2;

    // =========================================================
    // 1. mma_kernel_base_transpose test
    std::cout << "\n--- Testing mma_kernel_base_transpose ---" << std::endl;
    cudaMemcpy(block_offset_device, &rc_block_offset[0], rc_block_offset.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_row_id_device, &rc_original_row_id[0], rc_original_row_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_col_id_device, &rc_original_col_id[0], rc_original_col_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(rc_value_device, &rc_value[0], rc_value.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_device, B_host, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(C_device_base, 0, M * N * sizeof(float));
    // warmup
    for (size_t i = 0; i < 50; i++) {
        mma_kernel_base_transpose<<<grid, block>>>(M, N, K, block_offset_device, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_base);
    }
    cudaEventRecord(start);
    for (size_t i = 0; i < ITER; i++) {
        mma_kernel_base_transpose<<<grid, block>>>(M, N, K, block_offset_device, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_base);
    }
    checkKernelError("mma_kernel_base_transpose");
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&milliseconds, start, end);
    std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
    cudaMemcpy(C_host, C_device_base, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    different_indices.clear();
    all_close(C_host, C_host_cpu_compute, M * N, different_indices, rtol, atol);

    // =========================================================
            // 2. mma_kernel_base_transpose_map_f2 test
    std::cout << "\n--- Testing mma_kernel_base_transpose_map_f2 ---" << std::endl;
    cudaMemcpy(block_offset_device, &rc_block_offset[0], rc_block_offset.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_row_id_device, &rc_original_row_id[0], rc_original_row_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_col_id_device, &rc_original_col_id[0], rc_original_col_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(rc_value_device, &rc_value[0], rc_value.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_device, B_host, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(C_device_f2, 0, M * N * sizeof(float));
    // warmup
    for (size_t i = 0; i < 50; i++) {
        mma_kernel_base_transpose_map_f2<<<grid, block>>>(M, N, K, block_offset_device, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_f2);
    }
    cudaEventRecord(start);
    for (size_t i = 0; i < ITER; i++) {
        mma_kernel_base_transpose_map_f2<<<grid, block>>>(M, N, K, block_offset_device, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_f2);
    }
    checkKernelError("mma_kernel_base_transpose_map_f2");
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&milliseconds, start, end);
    std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
    cudaMemcpy(C_host, C_device_f2, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    different_indices.clear();
    all_close(C_host, C_host_cpu_compute, M * N, different_indices, rtol, atol);
    
    // =========================================================
    // 3. mma_kernel_base_transpose_balance test
    std::cout << "\n--- Testing mma_kernel_base_transpose_balance ---" << std::endl;
    cudaMemcpy(old_row_id_device, &rc_original_row_id[0], rc_original_row_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_col_id_device, &rc_original_col_id[0], rc_original_col_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(rc_value_device, &rc_value[0], rc_value.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_device, B_host, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(balance_offset_device, &balance_offset[0], balance_offset.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(balance_new_to_old_device, &balance_new_to_old[0], balance_new_to_old.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(C_device_balance, 0, M * N * sizeof(float));
    // warmup
    for (size_t i = 0; i < 50; i++) {
        mma_kernel_base_transpose_balance<<<grid_balance, block>>>(M, N, K, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_balance, balance_offset_device, balance_new_to_old_device, BALANCE_SIZE);
    }
    cudaMemset(C_device_balance, 0, M * N * sizeof(float));
    cudaEventRecord(start);
    for (size_t i = 0; i < ITER; i++) {
        mma_kernel_base_transpose_balance<<<grid_balance, block>>>(M, N, K, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_balance, balance_offset_device, balance_new_to_old_device, BALANCE_SIZE);
    }
    checkKernelError("mma_kernel_base_transpose_balance");
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&milliseconds, start, end);
    std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
    cudaMemcpy(C_host, C_device_balance, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < M * N; i++) { C_host[i] /= ITER; }
    different_indices.clear();
    all_close(C_host, C_host_cpu_compute, M * N, different_indices, rtol, atol);

    // =========================================================
    // 4. mma_kernel_base_transpose_map_f4 test
    std::cout << "\n--- Testing mma_kernel_base_transpose_map_f4 ---" << std::endl;
    cudaMemcpy(block_offset_device, &rc_block_offset[0], rc_block_offset.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_row_id_device, &rc_original_row_id[0], rc_original_row_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_col_id_device, &rc_original_col_id[0], rc_original_col_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(rc_value_device, &rc_value[0], rc_value.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_device, B_host, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(C_device_f4, 0, M * N * sizeof(float));
    // warmup
    for (size_t i = 0; i < 50; i++) {
        mma_kernel_base_transpose_map_f4<<<grid, block_f4>>>(M, N, K, block_offset_device, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_f4);
    }
    cudaEventRecord(start);
    for (size_t i = 0; i < ITER; i++) {
        mma_kernel_base_transpose_map_f4<<<grid, block_f4>>>(M, N, K, block_offset_device, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_f4);
    }
    checkKernelError("mma_kernel_base_transpose_map_f4");
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&milliseconds, start, end);
    std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
    cudaMemcpy(C_host, C_device_f4, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    different_indices.clear();
    all_close(C_host, C_host_cpu_compute, M * N, different_indices, rtol, atol);

    // =========================================================
    // 5. mma_kernel_base_transpose_balance_f4 test
    std::cout << "\n--- Testing mma_kernel_base_transpose_balance_f4 ---" << std::endl;
    cudaMemcpy(old_row_id_device, &rc_original_row_id[0], rc_original_row_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(old_col_id_device, &rc_original_col_id[0], rc_original_col_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(rc_value_device, &rc_value[0], rc_value.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_device, B_host, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(balance_offset_device, &balance_offset[0], balance_offset.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(balance_new_to_old_device, &balance_new_to_old[0], balance_new_to_old.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(C_device_f4_balance, 0, M * N * sizeof(float));
    // warmup
    for (size_t i = 0; i < 50; i++) {
        mma_kernel_base_transpose_balance_f4<<<grid_balance, block_balance_f4>>>(M, N, K, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_f4_balance, balance_offset_device, balance_new_to_old_device, BALANCE_SIZE);
    }
    cudaMemset(C_device_f4_balance, 0, M * N * sizeof(float));
    cudaEventRecord(start);
    for (size_t i = 0; i < ITER; i++) {
        mma_kernel_base_transpose_balance_f4<<<grid_balance, block_balance_f4>>>(M, N, K, old_row_id_device, old_col_id_device, rc_value_device, B_device, C_device_f4_balance, balance_offset_device, balance_new_to_old_device, BALANCE_SIZE);
    }
    checkKernelError("mma_kernel_base_transpose_balance_f4");
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&milliseconds, start, end);
    std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
    cudaMemcpy(C_host, C_device_f4_balance, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < M * N; i++) { C_host[i] /= ITER; }
    different_indices.clear();
    all_close(C_host, C_host_cpu_compute, M * N, different_indices, rtol, atol);


    std::cout << "\n----------- Performance test summary -----------" << std::endl;

    // release memory
    free(B_host);
    free(C_host);
    free(C_host_cpu_compute);
    free(C_host_cpu_timing);
    cudaFree(block_offset_device);
    cudaFree(old_row_id_device);
    cudaFree(old_col_id_device);
    cudaFree(rc_value_device);
    cudaFree(B_device);
    cudaFree(C_device_base);
    cudaFree(C_device_f2);
    cudaFree(C_device_balance);
    cudaFree(C_device_f4);
    cudaFree(C_device_f4_balance);
    cudaFree(balance_offset_device);
    cudaFree(balance_new_to_old_device);
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    return 0;
}
