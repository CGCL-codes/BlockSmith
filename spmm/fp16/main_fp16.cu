#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>

#include "./config.h"
#include "./utils.cu"
#include "./kernels_n32_fp16.cu"

using namespace nvcuda;

void checkKernelError(const char* kernel_name) {
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::cerr << "\n!!! KERNEL_ERROR after launching " << kernel_name
      << ": " << cudaGetErrorString(err) << std::endl << std::endl;
  }
}

int main(int argc, char** argv) {
  cudaDeviceReset();
  cudaSetDevice(DEV_ID);

  if (argc < 3) {
    std::cout << "Usage: " << argv[0]
              << " <matrix.mtx> <reordered.txt> [N] [ITER] [BALANCE_SIZE]" << std::endl;
    return 1;
  }

  const char* matrix_path = argv[1];
  const char* reorder_path = argv[2];
  int N = (argc >= 4) ? std::atoi(argv[3]) : 32;
  int ITER = (argc >= 5) ? std::atoi(argv[4]) : 50;
  int BALANCE_SIZE = (argc >= 6) ? std::atoi(argv[5]) : 16;

  if (N <= 0 || ITER <= 0 || BALANCE_SIZE <= 0) {
    std::cout << "Usage: " << argv[0]
              << " <matrix.mtx> <reordered.txt> [N] [ITER] [BALANCE_SIZE]" << std::endl;
    return 1;
  }
  if (N % 32 != 0) {
    std::cerr << "N must be divisible by 32 for mma_kernel_base_transpose_balance_f4_fp16." << std::endl;
    return 1;
  }

  std::cout << "----- Read original MTX file -----------" << std::endl;
  std::vector<int> row_indices_coo, col_indices_coo;
  std::vector<float> values;
  int M, K, nnz;
  readMTXFile(matrix_path, row_indices_coo, col_indices_coo, values, M, K, nnz);
  sort_by_row_indices(row_indices_coo, col_indices_coo, values);
  std::vector<int> row_offset_csr = get_csr_offset(row_indices_coo, M, K, nnz);

  std::cout << "----- Read reordered RC-BCSR file -----------" << std::endl;
  std::vector<int> rc_block_offset, rc_original_row_id, rc_original_col_id;
  std::vector<float> rc_value_f32;
  int rc_rows, rc_cols, rc_nnz, rc_window_count, rc_block_count;
  readFile_get_RC_BCSR(
    reorder_path,
    rc_block_offset, rc_original_row_id, rc_original_col_id, rc_value_f32,
    rc_rows, rc_cols, rc_nnz, rc_window_count, rc_block_count
  );
  const int rc_window_count_from_header = rc_window_count;
  rc_window_count = static_cast<int>(rc_block_offset.size()) - 1;
  rc_block_count = static_cast<int>(rc_original_col_id.size()) / 8;
  if (rc_rows != M || rc_cols != K) {
    std::cerr << "Matrix shape mismatch between MTX and reordered TXT: "
              << "MTX=(" << M << "," << K << "), TXT=("
              << rc_rows << "," << rc_cols << ")" << std::endl;
    return 2;
  }
  if (rc_block_offset.size() < 2 || rc_original_row_id.empty() ||
      rc_original_col_id.empty() || rc_value_f32.empty()) {
    std::cerr << "Reordered TXT did not provide valid RC-BCSR payload." << std::endl;
    return 2;
  }
  padding(rc_original_row_id, 8);
  if (rc_original_row_id.size() < static_cast<size_t>(rc_window_count) * 8) {
    std::cerr << "RC row-id payload is shorter than the window layout requires." << std::endl;
    return 2;
  }

  std::vector<int> balance_offset, balance_offset_winptr, balance_new_to_old;
  separate_in_row(rc_block_offset, BALANCE_SIZE, balance_offset, balance_offset_winptr, balance_new_to_old);
  int balance_part_count = static_cast<int>(balance_offset.size()) - 1;

  const size_t dense_size = static_cast<size_t>(K) * N;
  const size_t output_size = static_cast<size_t>(M) * N;
  const size_t rc_value_count = rc_value_f32.size();

  float* B_host_f32 = (float*)malloc(dense_size * sizeof(float));
  float* C_host_f32 = (float*)malloc(output_size * sizeof(float));
  float* C_host_cpu_ref = (float*)malloc(output_size * sizeof(float));
  half* B_host_f16 = (half*)malloc(dense_size * sizeof(half));
  half* C_host_f16 = (half*)malloc(output_size * sizeof(half));
  half* rc_value_f16 = (half*)malloc(rc_value_count * sizeof(half));

  srand(0);
  for (size_t i = 0; i < dense_size; i++) {
    B_host_f32[i] = float((rand() % 100 - 50) / 100.0f);
    B_host_f16[i] = __float2half(B_host_f32[i]);
  }
  for (size_t i = 0; i < rc_value_count; i++) {
    rc_value_f16[i] = __float2half(rc_value_f32[i]);
  }
  for (size_t i = 0; i < output_size; i++) {
    C_host_cpu_ref[i] = 0.0f;
  }

  spmm_csr_cpu(row_offset_csr, col_indices_coo, values, M, K, N, B_host_f32, C_host_cpu_ref);

  int* block_offset_device;
  int* old_row_id_device;
  int* old_col_id_device;
  int* balance_offset_device;
  int* balance_new_to_old_device;
  half* rc_value_device;
  half* B_device;
  half* C_device;

  cudaMalloc((void**)&block_offset_device, rc_block_offset.size() * sizeof(int));
  cudaMalloc((void**)&old_row_id_device, rc_original_row_id.size() * sizeof(int));
  cudaMalloc((void**)&old_col_id_device, rc_original_col_id.size() * sizeof(int));
  cudaMalloc((void**)&balance_offset_device, balance_offset.size() * sizeof(int));
  cudaMalloc((void**)&balance_new_to_old_device, balance_new_to_old.size() * sizeof(int));
  cudaMalloc((void**)&rc_value_device, rc_value_count * sizeof(half));
  cudaMalloc((void**)&B_device, dense_size * sizeof(half));
  cudaMalloc((void**)&C_device, output_size * sizeof(half));

  cudaMemcpy(block_offset_device, rc_block_offset.data(), rc_block_offset.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(old_row_id_device, rc_original_row_id.data(), rc_original_row_id.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(old_col_id_device, rc_original_col_id.data(), rc_original_col_id.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(balance_offset_device, balance_offset.data(), balance_offset.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(balance_new_to_old_device, balance_new_to_old.data(), balance_new_to_old.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(rc_value_device, rc_value_f16, rc_value_count * sizeof(half), cudaMemcpyHostToDevice);
  cudaMemcpy(B_device, B_host_f16, dense_size * sizeof(half), cudaMemcpyHostToDevice);

  cudaEvent_t start, end;
  cudaEventCreate(&start);
  cudaEventCreate(&end);
  float milliseconds = 0.0f;

  dim3 grid(rc_window_count, 1, 1);
  dim3 block(WARP_SIZE, (N + 16 - 1) / 16, 1);
  dim3 block_f4(WARP_SIZE, (N + 32 - 1) / 32, 1);
  dim3 grid_balance(balance_part_count, 1, 1);

  std::cout << std::fixed << std::setprecision(7);
  std::cout << "\n----------- FP16 SpMM Kernel Performance test -----------" << std::endl;
  std::cout << "matrix=" << matrix_path << std::endl;
  std::cout << "reordered=" << reorder_path << std::endl;
  std::cout << "M=" << M << ", K=" << K << ", N=" << N
            << ", header_windows=" << rc_window_count_from_header
            << ", windows=" << rc_window_count
            << ", rc_blocks=" << rc_block_count
            << ", balance_parts=" << balance_part_count
            << ", ITER=" << ITER << std::endl;
  std::cout << "B operand: random values with srand(0)" << std::endl;

  std::vector<size_t> different_indices;
  float rtol = 1e-2f;
  float atol = 1e-2f;

  std::cout << "\n--- Testing mma_kernel_base_transpose_fp16 ---" << std::endl;
  cudaMemset(C_device, 0, output_size * sizeof(half));
  for (int i = 0; i < 50; i++) {
    mma_kernel_base_transpose_fp16<<<grid, block>>>(
      M, N, K,
      block_offset_device,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device
    );
  }
  cudaMemset(C_device, 0, output_size * sizeof(half));
  cudaEventRecord(start);
  for (int i = 0; i < ITER; i++) {
    mma_kernel_base_transpose_fp16<<<grid, block>>>(
      M, N, K,
      block_offset_device,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device
    );
  }
  checkKernelError("mma_kernel_base_transpose_fp16");
  cudaEventRecord(end);
  cudaEventSynchronize(end);
  cudaEventElapsedTime(&milliseconds, start, end);
  std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
  cudaMemcpy(C_host_f16, C_device, output_size * sizeof(half), cudaMemcpyDeviceToHost);
  for (size_t i = 0; i < output_size; i++) {
    C_host_f32[i] = __half2float(C_host_f16[i]);
  }
  different_indices.clear();
  all_close(C_host_f32, C_host_cpu_ref, output_size, different_indices, rtol, atol);

  std::cout << "\n--- Testing mma_kernel_base_transpose_map_f2_fp16 ---" << std::endl;
  cudaMemset(C_device, 0, output_size * sizeof(half));
  for (int i = 0; i < 50; i++) {
    mma_kernel_base_transpose_map_f2_fp16<<<grid, block>>>(
      M, N, K,
      block_offset_device,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device
    );
  }
  cudaMemset(C_device, 0, output_size * sizeof(half));
  cudaEventRecord(start);
  for (int i = 0; i < ITER; i++) {
    mma_kernel_base_transpose_map_f2_fp16<<<grid, block>>>(
      M, N, K,
      block_offset_device,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device
    );
  }
  checkKernelError("mma_kernel_base_transpose_map_f2_fp16");
  cudaEventRecord(end);
  cudaEventSynchronize(end);
  cudaEventElapsedTime(&milliseconds, start, end);
  std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
  cudaMemcpy(C_host_f16, C_device, output_size * sizeof(half), cudaMemcpyDeviceToHost);
  for (size_t i = 0; i < output_size; i++) {
    C_host_f32[i] = __half2float(C_host_f16[i]);
  }
  different_indices.clear();
  all_close(C_host_f32, C_host_cpu_ref, output_size, different_indices, rtol, atol);

  std::cout << "\n--- Testing mma_kernel_base_transpose_balance_fp16 ---" << std::endl;
  cudaMemset(C_device, 0, output_size * sizeof(half));
  for (int i = 0; i < 50; i++) {
    mma_kernel_base_transpose_balance_fp16<<<grid_balance, block>>>(
      M, N, K,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device,
      balance_offset_device, balance_new_to_old_device, BALANCE_SIZE
    );
  }
  cudaMemset(C_device, 0, output_size * sizeof(half));
  cudaEventRecord(start);
  for (int i = 0; i < ITER; i++) {
    mma_kernel_base_transpose_balance_fp16<<<grid_balance, block>>>(
      M, N, K,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device,
      balance_offset_device, balance_new_to_old_device, BALANCE_SIZE
    );
  }
  checkKernelError("mma_kernel_base_transpose_balance_fp16");
  cudaEventRecord(end);
  cudaEventSynchronize(end);
  cudaEventElapsedTime(&milliseconds, start, end);
  std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
  cudaMemcpy(C_host_f16, C_device, output_size * sizeof(half), cudaMemcpyDeviceToHost);
  for (size_t i = 0; i < output_size; i++) {
    C_host_f32[i] = __half2float(C_host_f16[i]);
    C_host_f32[i] /= ITER;
  }
  different_indices.clear();
  all_close(C_host_f32, C_host_cpu_ref, output_size, different_indices, rtol, atol);

  std::cout << "\n--- Testing mma_kernel_base_transpose_map_f4_fp16 ---" << std::endl;
  cudaMemset(C_device, 0, output_size * sizeof(half));
  for (int i = 0; i < 50; i++) {
    mma_kernel_base_transpose_map_f4_fp16<<<grid, block_f4>>>(
      M, N, K,
      block_offset_device,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device
    );
  }
  cudaMemset(C_device, 0, output_size * sizeof(half));
  cudaEventRecord(start);
  for (int i = 0; i < ITER; i++) {
    mma_kernel_base_transpose_map_f4_fp16<<<grid, block_f4>>>(
      M, N, K,
      block_offset_device,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device
    );
  }
  checkKernelError("mma_kernel_base_transpose_map_f4_fp16");
  cudaEventRecord(end);
  cudaEventSynchronize(end);
  cudaEventElapsedTime(&milliseconds, start, end);
  std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
  cudaMemcpy(C_host_f16, C_device, output_size * sizeof(half), cudaMemcpyDeviceToHost);
  for (size_t i = 0; i < output_size; i++) {
    C_host_f32[i] = __half2float(C_host_f16[i]);
  }
  different_indices.clear();
  all_close(C_host_f32, C_host_cpu_ref, output_size, different_indices, rtol, atol);

  std::cout << "\n--- Testing mma_kernel_base_transpose_balance_f4_fp16 ---" << std::endl;
  cudaMemset(C_device, 0, output_size * sizeof(half));
  for (int i = 0; i < 50; i++) {
    mma_kernel_base_transpose_balance_f4_fp16<<<grid_balance, block_f4>>>(
      M, N, K,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device,
      balance_offset_device, balance_new_to_old_device, BALANCE_SIZE
    );
  }
  cudaMemset(C_device, 0, output_size * sizeof(half));
  cudaEventRecord(start);
  for (int i = 0; i < ITER; i++) {
    mma_kernel_base_transpose_balance_f4_fp16<<<grid_balance, block_f4>>>(
      M, N, K,
      old_row_id_device, old_col_id_device,
      rc_value_device, B_device, C_device,
      balance_offset_device, balance_new_to_old_device, BALANCE_SIZE
    );
  }
  checkKernelError("mma_kernel_base_transpose_balance_f4_fp16");
  cudaEventRecord(end);
  cudaEventSynchronize(end);
  cudaEventElapsedTime(&milliseconds, start, end);
  std::cout << "Elapsed time: " << milliseconds / ITER << " ms" << std::endl;
  cudaMemcpy(C_host_f16, C_device, output_size * sizeof(half), cudaMemcpyDeviceToHost);
  for (size_t i = 0; i < output_size; i++) {
    C_host_f32[i] = __half2float(C_host_f16[i]);
    C_host_f32[i] /= ITER;
  }
  different_indices.clear();
  all_close(C_host_f32, C_host_cpu_ref, output_size, different_indices, rtol, atol);

  std::cout << "\n----------- FP16 SpMM test summary -----------" << std::endl;

  free(B_host_f32);
  free(C_host_f32);
  free(C_host_cpu_ref);
  free(B_host_f16);
  free(C_host_f16);
  free(rc_value_f16);

  cudaFree(block_offset_device);
  cudaFree(old_row_id_device);
  cudaFree(old_col_id_device);
  cudaFree(balance_offset_device);
  cudaFree(balance_new_to_old_device);
  cudaFree(rc_value_device);
  cudaFree(B_device);
  cudaFree(C_device);
  cudaEventDestroy(start);
  cudaEventDestroy(end);

  return 0;
}
