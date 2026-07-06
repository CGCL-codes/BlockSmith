#include <vector>
#include <cstring>
#include <stdio.h>
#include <stdlib.h>
#include <iostream>

#include <mma.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

#include "config.h"

__device__ __forceinline__
void mma_m16n8k8_fp16(
  half2 *C_frag,
  half2 *A_frag,
  half2 *B_frag
) {
  auto *c = reinterpret_cast<uint32_t *>(C_frag);
  auto *a = reinterpret_cast<uint32_t *>(A_frag);
  auto *b = reinterpret_cast<uint32_t *>(B_frag);
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
    "{ %0, %1 }, "
    "{ %2, %3 }, "
    "{ %4 }, "
    "{ %5, %6 };"
    : "=r"(c[0]), "=r"(c[1])
    : "r"(a[0]), "r"(a[1]),
      "r"(b[0]),
      "r"(c[0]), "r"(c[1])
  );
}

__global__
void mma_kernel_base_transpose_fp16(
  const int M, const int N, const int K,
  const int* __restrict__ tcblock_offset,
  const int* __restrict__ old_row_id,
  const int* __restrict__ old_col_id,
  const half* __restrict__ rc_value,
  const half* __restrict__ input,
  half* output
) {
  const unsigned bid = blockIdx.x;
  unsigned block_start = tcblock_offset[bid];
  unsigned block_end = tcblock_offset[bid + 1];
  if (block_start == block_end)
    // No non-zero block in this window, return directly
    return ;

  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;

  // warp_id * 16
  // since each warp processes 16 columns of B in the transpose layout
  const unsigned warp_offset_transpose = (wid << 4);

  half2 A_frag;
  half2 B_frag[2];
  half2 C_frag[2] = {
    __float2half2_rn(0.0f),
    __float2half2_rn(0.0f)
  };

  const unsigned A_index_0_transpose = (groupID << 3) + (threadID_in_group << 1);
  const unsigned A_index_1_transpose = A_index_0_transpose + 1;
  unsigned A_offset_transpose, block_offset;
  unsigned dense_B_idx_0, dense_B_idx_1, dense_B_idx_2, dense_B_idx_3;

  for (unsigned i = block_start; i < block_end; i++) {

    block_offset = (i << 3);  // i * 8

    dense_B_idx_0 =   // mma a0 (B0)
      old_col_id[block_offset + (threadID_in_group << 1)] * N  // row for B
      + warp_offset_transpose + groupID;                       // col for B
    dense_B_idx_1 =   // mma a1 (B1)
      old_col_id[block_offset + (threadID_in_group << 1 | 1)] * N
      + warp_offset_transpose + groupID;
    dense_B_idx_2 =   // mma a2 (B2)
      old_col_id[block_offset + (threadID_in_group << 1)] * N
      + warp_offset_transpose + groupID + 8;
    dense_B_idx_3 =   // mma a3 (B3)
      old_col_id[block_offset + (threadID_in_group << 1 | 1)] * N
      + warp_offset_transpose + groupID + 8;
    B_frag[0] = __halves2half2(input[dense_B_idx_0], input[dense_B_idx_1]);
    B_frag[1] = __halves2half2(input[dense_B_idx_2], input[dense_B_idx_3]);

    A_offset_transpose = (i << 6);  // i * (8 * 8)
    A_frag = __halves2half2(
      rc_value[A_offset_transpose + A_index_0_transpose],
      rc_value[A_offset_transpose + A_index_1_transpose]
    );

    __syncthreads();
    mma_m16n8k8_fp16(C_frag, B_frag, &A_frag);
  }
  const unsigned C_index_0_transpose =
    old_row_id[(bid << 3) + (threadID_in_group << 1)] * N   // row for C
    + groupID + warp_offset_transpose;                      // col for C
  const unsigned C_index_1_transpose =
    old_row_id[(bid << 3) + (threadID_in_group << 1 | 1)] * N
    + groupID + warp_offset_transpose;
  output[C_index_0_transpose] = C_frag[0].x;
  output[C_index_1_transpose] = C_frag[0].y;
  output[C_index_0_transpose + 8] = C_frag[1].x;
  output[C_index_1_transpose + 8] = C_frag[1].y;
}

__global__
void mma_kernel_base_transpose_map_f2_fp16(
  const int M, const int N, const int K,
  const int* __restrict__ tcblock_offset,
  const int* __restrict__ old_row_id,
  const int* __restrict__ old_col_id,
  const half* __restrict__ rc_value,
  const half* __restrict__ input,
  half* output
) {
  const unsigned bid = blockIdx.x;
  unsigned block_start = tcblock_offset[bid];
  unsigned block_end = tcblock_offset[bid + 1];
  if (block_start == block_end)
    return ;

  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  const unsigned warp_offset_transpose = (wid << 4);

  half2 A_frag;
  half2 B_frag[2];
  half2 C_frag[2] = {
    __float2half2_rn(0.0f),
    __float2half2_rn(0.0f)
  };

  const unsigned A_index_0_transpose = (groupID << 3) + (threadID_in_group << 1);
  unsigned A_offset_transpose, block_offset;
  unsigned B_base_idx0, B_base_idx1;

  for (int i = block_start; i < block_end; ++i) {

    block_offset = (i << 3);

    B_base_idx0 =
      old_col_id[block_offset + (threadID_in_group << 1)] * N
      + warp_offset_transpose + (groupID << 1);
    B_base_idx1 =
      old_col_id[block_offset + (threadID_in_group << 1 | 1)] * N
      + warp_offset_transpose + (groupID << 1);
    
    const auto B_tile_0_ptr = reinterpret_cast<const half2 *>(&input[B_base_idx0]);
    const auto B_tile_1_ptr = reinterpret_cast<const half2 *>(&input[B_base_idx1]);

    half2 tmp0 = __ldg(B_tile_0_ptr);
    half2 tmp1 = __ldg(B_tile_1_ptr);

    B_frag[0] = __halves2half2(tmp0.x, tmp1.x);
    B_frag[1] = __halves2half2(tmp0.y, tmp1.y);

    A_offset_transpose = (i << 6);
    const auto A_tile_ptr = reinterpret_cast<const half2 *>(
      &rc_value[A_offset_transpose + A_index_0_transpose]
    );
    A_frag = __ldg(A_tile_ptr);

    __syncthreads();
    mma_m16n8k8_fp16(C_frag, B_frag, &A_frag);
  }

  const unsigned C_index_0_transpose =
    old_row_id[(bid << 3) + (threadID_in_group << 1)] * N
    + warp_offset_transpose + (groupID << 1);
  const unsigned C_index_1_transpose =
    old_row_id[(bid << 3) + (threadID_in_group << 1 | 1)] * N
    + warp_offset_transpose + (groupID << 1);
  output[C_index_0_transpose] = C_frag[0].x;
  output[C_index_1_transpose] = C_frag[0].y;
  output[C_index_0_transpose + 1] = C_frag[1].x;
  output[C_index_1_transpose + 1] = C_frag[1].y;
}

__global__
void mma_kernel_base_transpose_balance_fp16(
  const int M, const int N, const int K,
  const int* __restrict__ old_row_id,
  const int* __restrict__ old_col_id,
  const half* __restrict__ rc_value,
  const half* __restrict__ input,
  half* output,
  const int* __restrict__ balance_offset,
  const int* __restrict__ balance_new_to_old,
  const int BALANCE_SIZE
) {
  const unsigned bid = blockIdx.x;
  const unsigned window_id = balance_new_to_old[bid];
  unsigned block_start = balance_offset[bid];
  unsigned block_end = balance_offset[bid + 1];
  if (block_start == block_end)
    return ;
  
  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned warp_offset_transpose = (wid << 4);

  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;

  half2 A_frag;
  half2 B_frag[2];
  half2 C_frag[2] = {
    __float2half2_rn(0.0f),
    __float2half2_rn(0.0f)
  };

  const unsigned A_index_0_transpose = (groupID << 3) + (threadID_in_group << 1);
  unsigned A_offset_transpose, block_offset;
  unsigned B_base_idx0, B_base_idx1;

  for (int i = block_start; i < block_end; ++i) {

    block_offset = (i << 3);

    B_base_idx0 =
      old_col_id[block_offset + (threadID_in_group << 1)] * N
      + warp_offset_transpose + (groupID << 1);
    B_base_idx1 =
      old_col_id[block_offset + (threadID_in_group << 1 | 1)] * N
      + warp_offset_transpose + (groupID << 1);
    
    const auto B_tile_0_ptr = reinterpret_cast<const half2 *>(&input[B_base_idx0]);
    const auto B_tile_1_ptr = reinterpret_cast<const half2 *>(&input[B_base_idx1]);

    half2 tmp0 = __ldg(B_tile_0_ptr);
    half2 tmp1 = __ldg(B_tile_1_ptr);

    B_frag[0] = __halves2half2(tmp0.x, tmp1.x);
    B_frag[1] = __halves2half2(tmp0.y, tmp1.y);

    A_offset_transpose = (i << 6);
    const auto A_tile_ptr = reinterpret_cast<const half2 *>(
      &rc_value[A_offset_transpose + A_index_0_transpose]
    );
    A_frag = __ldg(A_tile_ptr);

    __syncthreads();
    mma_m16n8k8_fp16(C_frag, B_frag, &A_frag);
  }

  const unsigned C_index_0_transpose =
    old_row_id[(window_id << 3) + (threadID_in_group << 1)] * N
    + warp_offset_transpose + (groupID << 1);
  const unsigned C_index_1_transpose =
    old_row_id[(window_id << 3) + (threadID_in_group << 1 | 1)] * N
    + warp_offset_transpose + (groupID << 1);
  auto *output0 = &output[C_index_0_transpose];
  auto *output1 = &output[C_index_1_transpose];
  atomicAdd(output0, C_frag[0].x);
  atomicAdd(output1, C_frag[0].y);
  atomicAdd(output0 + 1, C_frag[1].x);
  atomicAdd(output1 + 1, C_frag[1].y);
}

__global__
void mma_kernel_base_transpose_map_f4_fp16(
  const int M, const int N, const int K,
  const int* __restrict__ tcblock_offset,
  const int* __restrict__ old_row_id,
  const int* __restrict__ old_col_id,
  const half* __restrict__ rc_value,
  const half* __restrict__ input,
  half *output
) {
  const unsigned bid = blockIdx.x;
  const unsigned block_start = tcblock_offset[bid];
  const unsigned block_end = tcblock_offset[bid + 1];
  if (block_start == block_end)
    return ;
  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  const unsigned warp_offset_transpose = (wid << 5);

  half2 A_frag;
  half2 B_frag[2][2];
  half2 C_frag[2][2] = {
    {
      __float2half2_rn(0.0f),
      __float2half2_rn(0.0f)
    },
    {
      __float2half2_rn(0.0f),
      __float2half2_rn(0.0f)
    }
  };

  const unsigned A_index_base_transpose = (groupID << 3) + (threadID_in_group << 1);
  unsigned B_base_idx0, B_base_idx1, block_offset, A_offset_transpose;
  for (int i = block_start; i < block_end; ++i) {
    block_offset = (i << 3);
    B_base_idx0 =
      old_col_id[block_offset + (threadID_in_group << 1)] * N
      + warp_offset_transpose + (groupID << 2);
    B_base_idx1 =
      old_col_id[block_offset + (threadID_in_group << 1 | 1)] * N
      + warp_offset_transpose + (groupID << 2);

    B_frag[0][0] = __halves2half2(
      input[B_base_idx0 + 0],
      input[B_base_idx1 + 0]
    );
    B_frag[0][1] = __halves2half2(
      input[B_base_idx0 + 1],
      input[B_base_idx1 + 1]
    );
    B_frag[1][0] = __halves2half2(
      input[B_base_idx0 + 2],
      input[B_base_idx1 + 2]
    );
    B_frag[1][1] = __halves2half2(
      input[B_base_idx0 + 3],
      input[B_base_idx1 + 3]
    );

    A_offset_transpose = (i << 6);
    const auto A_tile_ptr = reinterpret_cast<const half2 *>(
      &rc_value[A_offset_transpose + A_index_base_transpose]
    );
    A_frag = __ldg(A_tile_ptr);

    __syncthreads();
    mma_m16n8k8_fp16(C_frag[0], B_frag[0], &A_frag);
    mma_m16n8k8_fp16(C_frag[1], B_frag[1], &A_frag);
  }

  const unsigned C_index_0_transpose =
    old_row_id[(bid << 3) + (threadID_in_group << 1)] * N
    + warp_offset_transpose + (groupID << 2);
  const unsigned C_index_1_transpose =
    old_row_id[(bid << 3) + (threadID_in_group << 1 | 1)] * N
    + warp_offset_transpose + (groupID << 2);

  uint64_t C_tile_0 =
    static_cast<uint64_t>(__half_as_ushort(C_frag[0][0].x))
    | (static_cast<uint64_t>(__half_as_ushort(C_frag[0][1].x)) << 16)
    | (static_cast<uint64_t>(__half_as_ushort(C_frag[1][0].x)) << 32)
    | (static_cast<uint64_t>(__half_as_ushort(C_frag[1][1].x)) << 48);
  uint64_t C_tile_1 =
    static_cast<uint64_t>(__half_as_ushort(C_frag[0][0].y))
    | (static_cast<uint64_t>(__half_as_ushort(C_frag[0][1].y)) << 16)
    | (static_cast<uint64_t>(__half_as_ushort(C_frag[1][0].y)) << 32)
    | (static_cast<uint64_t>(__half_as_ushort(C_frag[1][1].y)) << 48);
  auto *output0 = reinterpret_cast<uint64_t *>(&output[C_index_0_transpose]);
  auto *output1 = reinterpret_cast<uint64_t *>(&output[C_index_1_transpose]);
  *output0 = C_tile_0;
  *output1 = C_tile_1;
}

__global__
void mma_kernel_base_transpose_balance_f4_fp16(
  const int M, const int N, const int K,
  const int* __restrict__ old_row_id,
  const int* __restrict__ old_col_id,
  const half* __restrict__ rc_value,
  const half* __restrict__ input,
  half *output,
  const int* __restrict__ balance_offset,
  const int* __restrict__ balance_new_to_old,
  const int BALANCE_SIZE
) {
  const unsigned bid = blockIdx.x;
  const unsigned window_id = balance_new_to_old[bid];
  const unsigned block_start = balance_offset[bid];
  const unsigned block_end = balance_offset[bid + 1];
  if (block_start == block_end)
    return ;

  const unsigned wid = threadIdx.y;
  const unsigned laneid = threadIdx.x;
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  const unsigned warp_offset_transpose = (wid << 5);
  
  half2 A_frag;
  half2 B_frag[2][2];
  half2 C_frag[2][2] = {
    {
      __float2half2_rn(0.0f),
      __float2half2_rn(0.0f)
    },
    {
      __float2half2_rn(0.0f),
      __float2half2_rn(0.0f)
    }
  };

  const unsigned A_index_base_transpose = (groupID << 3) + (threadID_in_group << 1);
  unsigned B_base_idx0, B_base_idx1, block_offset, A_offset_transpose;
  for (int i = block_start; i < block_end; ++i) {
    block_offset = (i << 3);
    B_base_idx0 =
      old_col_id[block_offset + (threadID_in_group << 1)] * N
      + warp_offset_transpose + (groupID << 2);
    B_base_idx1 =
      old_col_id[block_offset + (threadID_in_group << 1 | 1)] * N
      + warp_offset_transpose + (groupID << 2);

    const auto B_tile_0_ptr = reinterpret_cast<const uint64_t *>(&input[B_base_idx0]);
    const auto B_tile_1_ptr = reinterpret_cast<const uint64_t *>(&input[B_base_idx1]);
    uint64_t tmp0 = __ldg(B_tile_0_ptr);
    uint64_t tmp1 = __ldg(B_tile_1_ptr);
    B_frag[0][0] = __halves2half2(
      __ushort_as_half(tmp0 & 0xFFFF),
      __ushort_as_half(tmp1 & 0xFFFF)
    );
    B_frag[0][1] = __halves2half2(
      __ushort_as_half((tmp0 >> 16) & 0xFFFF),
      __ushort_as_half((tmp1 >> 16) & 0xFFFF)
    );
    B_frag[1][0] = __halves2half2(
      __ushort_as_half((tmp0 >> 32) & 0xFFFF),
      __ushort_as_half((tmp1 >> 32) & 0xFFFF)
    );
    B_frag[1][1] = __halves2half2(
      __ushort_as_half((tmp0 >> 48) & 0xFFFF),
      __ushort_as_half((tmp1 >> 48) & 0xFFFF)
    );

    A_offset_transpose = (i << 6);
    const auto A_tile_ptr = reinterpret_cast<const half2 *>(
      &rc_value[A_offset_transpose + A_index_base_transpose]
    );
    A_frag = __ldg(A_tile_ptr);

    __syncthreads();
    mma_m16n8k8_fp16(C_frag[0], B_frag[0], &A_frag);
    mma_m16n8k8_fp16(C_frag[1], B_frag[1], &A_frag);
  }

  const unsigned C_index_0_transpose =
    old_row_id[(window_id << 3) + (threadID_in_group << 1)] * N
    + warp_offset_transpose + (groupID << 2);
  const unsigned C_index_1_transpose =
    old_row_id[(window_id << 3) + (threadID_in_group << 1 | 1)] * N
    + warp_offset_transpose + (groupID << 2);

  auto *output0 = &output[C_index_0_transpose];
  auto *output1 = &output[C_index_1_transpose];
  atomicAdd(output0, C_frag[0][0].x);
  atomicAdd(output0 + 1, C_frag[0][1].x);
  atomicAdd(output0 + 2, C_frag[1][0].x);
  atomicAdd(output0 + 3, C_frag[1][1].x);
  atomicAdd(output1, C_frag[0][0].y);
  atomicAdd(output1 + 1, C_frag[0][1].y);
  atomicAdd(output1 + 2, C_frag[1][0].y);
  atomicAdd(output1 + 3, C_frag[1][1].y);
}
