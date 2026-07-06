#include <cuda.h>
#include <mma.h>
#include <cuda_runtime.h>

#include "config.h"

using namespace nvcuda;
__global__ void mma_kernel_base_transpose(
    const int M, const int N, const int K, 
    const int *__restrict__ tcblock_offset,
    const int *__restrict__ old_row_id,
    const int *__restrict__ old_col_id,
    const float *__restrict__ rc_value,
    float *__restrict__ input,		   
    float *output
) {
  const unsigned bid = blockIdx.x; 
  unsigned block_start = tcblock_offset[bid]; 
  unsigned block_end = tcblock_offset[bid + 1];
  if(block_start==block_end) return;
	
	const unsigned wid = threadIdx.y;								
	const unsigned laneid = threadIdx.x;							
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  const unsigned warp_offset_transpose = (wid<<4);
  uint32_t RA[2];
  uint32_t RB[4];
  float RC[4] = {0.0f};
  
  const unsigned A_index_0_transpose = (groupID<<3) + threadID_in_group;
  const unsigned A_index_1_transpose = A_index_0_transpose + 4;
  unsigned A_offset_transpose, B_offset_transpose;
  unsigned dense_B_idx_0, dense_B_idx_1, dense_B_idx_2, dense_B_idx_3;
  for (unsigned i = block_start; i < block_end; i++){  
    B_offset_transpose = (i<<3);
    dense_B_idx_0 = old_col_id[B_offset_transpose + threadID_in_group] * N + groupID + warp_offset_transpose;
    dense_B_idx_1 = old_col_id[B_offset_transpose + threadID_in_group] * N + groupID + 8 + warp_offset_transpose;
    dense_B_idx_2 = old_col_id[B_offset_transpose + threadID_in_group + 4] * N + groupID + warp_offset_transpose;
    dense_B_idx_3 = old_col_id[B_offset_transpose + threadID_in_group + 4] * N + groupID + 8 + warp_offset_transpose;
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[0]) : "f"(input[dense_B_idx_0]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[1]) : "f"(input[dense_B_idx_1]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[2]) : "f"(input[dense_B_idx_2]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[3]) : "f"(input[dense_B_idx_3]));
    A_offset_transpose = (i<<6);
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[0]) : "f"(rc_value[A_offset_transpose + A_index_0_transpose]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[1]) : "f"(rc_value[A_offset_transpose + A_index_1_transpose]));
    __syncthreads();
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13};"
        : "=f"(RC[0]), "=f"(RC[1]), "=f"(RC[2]), "=f"(RC[3])
        : "r"(RB[0]), "r"(RB[1]), "r"(RB[2]), "r"(RB[3]),
        "r"(RA[0]), "r"(RA[1]),
        "f"(RC[0]), "f"(RC[1]), "f"(RC[2]), "f"(RC[3]));
  }
  const unsigned C_index_0_transpose = old_row_id[(bid<<3) + (threadID_in_group<<1)] * N + groupID + warp_offset_transpose;
  const unsigned C_index_1_transpose = old_row_id[(bid<<3) + (threadID_in_group<<1) + 1] * N + groupID + warp_offset_transpose;
  output[C_index_0_transpose]=RC[0];
  output[C_index_1_transpose]=RC[1];
  output[C_index_0_transpose + 8]=RC[2];
  output[C_index_1_transpose + 8]=RC[3];
}
__global__ void mma_kernel_base_transpose_map_f2(
    const int M, const int N, const int K, 
    const int *__restrict__ tcblock_offset,
    const int *__restrict__ old_row_id,
    const int *__restrict__ old_col_id,
    const float *__restrict__ rc_value,
    float *__restrict__ input,		   
    float *output
) {
  const unsigned bid = blockIdx.x;
  unsigned block_start = tcblock_offset[bid];
  unsigned block_end = tcblock_offset[bid + 1];
  if(block_start==block_end) return;
	
	const unsigned wid = threadIdx.y;								
	const unsigned laneid = threadIdx.x;							
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  const unsigned warp_offset_transpose = (wid<<4);
  uint32_t RA[2];
  uint32_t RB[4];
  float RC[4] = {0.0f};
  
  const unsigned A_index_0_transpose = (groupID<<3) + threadID_in_group;
  const unsigned A_index_1_transpose = A_index_0_transpose + 4;
  unsigned A_offset_transpose, B_offset_transpose;
  for (unsigned i = block_start; i < block_end; i++){  
    B_offset_transpose = (i<<3);
    int base_idx_for_RB01 = old_col_id[B_offset_transpose + threadID_in_group] * N + (groupID << 1) + warp_offset_transpose;
    const float2* ptr_to_load_RB01 = reinterpret_cast<const float2*>(&input[base_idx_for_RB01]);
    float2 loaded_data_RB01 = __ldg(ptr_to_load_RB01);
    int base_idx_for_RB23 = old_col_id[B_offset_transpose + threadID_in_group + 4] * N + (groupID << 1) + warp_offset_transpose;
    const float2* ptr_to_load_RB23 = reinterpret_cast<const float2*>(&input[base_idx_for_RB23]);
    float2 loaded_data_RB23 = __ldg(ptr_to_load_RB23);
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[0]) : "f"(loaded_data_RB01.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[1]) : "f"(loaded_data_RB01.y));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[2]) : "f"(loaded_data_RB23.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[3]) : "f"(loaded_data_RB23.y));
    A_offset_transpose = (i<<6);
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[0]) : "f"(rc_value[A_offset_transpose + A_index_0_transpose]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[1]) : "f"(rc_value[A_offset_transpose + A_index_1_transpose]));
    __syncthreads();
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13};"
        : "=f"(RC[0]), "=f"(RC[1]), "=f"(RC[2]), "=f"(RC[3])
        : "r"(RB[0]), "r"(RB[1]), "r"(RB[2]), "r"(RB[3]),
        "r"(RA[0]), "r"(RA[1]),
        "f"(RC[0]), "f"(RC[1]), "f"(RC[2]), "f"(RC[3]));
  }
  const unsigned C_index_0_transpose = old_row_id[(bid<<3) + (threadID_in_group<<1)] * N + (groupID<<1) + warp_offset_transpose;
  const unsigned C_index_1_transpose = old_row_id[(bid<<3) + (threadID_in_group<<1) + 1] * N + (groupID<<1) + warp_offset_transpose;
  output[C_index_0_transpose]=RC[0];
  output[C_index_1_transpose]=RC[1];
  output[C_index_0_transpose + 1]=RC[2];
  output[C_index_1_transpose + 1]=RC[3];
}
__global__ void mma_kernel_base_transpose_map_f4(
    const int M, const int N, const int K, 
    const int *__restrict__ tcblock_offset,
    const int *__restrict__ old_row_id,
    const int *__restrict__ old_col_id,
    const float *__restrict__ rc_value,
    float *__restrict__ input,		   
    float *output
) {
  const unsigned bid = blockIdx.x;
  unsigned block_start = tcblock_offset[bid];
  unsigned block_end = tcblock_offset[bid + 1];
  if(block_start==block_end) return;
	
	const unsigned wid = threadIdx.y;								
	const unsigned laneid = threadIdx.x;							
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  const unsigned warp_offset_transpose = (wid<<5);
  uint32_t RA[2];
  uint32_t RB[8];
  float RC[8] = {0.0f};
  
  const unsigned A_index_0_transpose = (groupID<<3) + threadID_in_group;
  const unsigned A_index_1_transpose = A_index_0_transpose + 4;
  unsigned A_offset_transpose, B_offset_transpose;
  for (unsigned i = block_start; i < block_end; i++){  
    B_offset_transpose = (i<<3);
    
    int base_idx_for_RB0123 = old_col_id[B_offset_transpose + threadID_in_group] * N + (groupID << 2) + warp_offset_transpose;
    const float4* ptr_to_load_RB0123 = reinterpret_cast<const float4*>(&input[base_idx_for_RB0123]);
    float4 loaded_data_RB0123 = __ldg(ptr_to_load_RB0123);
    
    int base_idx_for_RB4567 = old_col_id[B_offset_transpose + threadID_in_group + 4] * N + (groupID << 2) + warp_offset_transpose;
    const float4* ptr_to_load_RB4567 = reinterpret_cast<const float4*>(&input[base_idx_for_RB4567]);
    float4 loaded_data_RB4567 = __ldg(ptr_to_load_RB4567);
    
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[0]) : "f"(loaded_data_RB0123.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[1]) : "f"(loaded_data_RB0123.y));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[2]) : "f"(loaded_data_RB0123.z));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[3]) : "f"(loaded_data_RB0123.w));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[4]) : "f"(loaded_data_RB4567.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[5]) : "f"(loaded_data_RB4567.y));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[6]) : "f"(loaded_data_RB4567.z));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[7]) : "f"(loaded_data_RB4567.w));
    A_offset_transpose = (i<<6);
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[0]) : "f"(rc_value[A_offset_transpose + A_index_0_transpose]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[1]) : "f"(rc_value[A_offset_transpose + A_index_1_transpose]));
    __syncthreads();
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13};"
        : "=f"(RC[0]), "=f"(RC[1]), "=f"(RC[2]), "=f"(RC[3])
        : "r"(RB[0]), "r"(RB[1]), "r"(RB[4]), "r"(RB[5]),
        "r"(RA[0]), "r"(RA[1]),
        "f"(RC[0]), "f"(RC[1]), "f"(RC[2]), "f"(RC[3]));
    
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13};"
        : "=f"(RC[4]), "=f"(RC[5]), "=f"(RC[6]), "=f"(RC[7])
        : "r"(RB[2]), "r"(RB[3]), "r"(RB[6]), "r"(RB[7]),
        "r"(RA[0]), "r"(RA[1]),
        "f"(RC[4]), "f"(RC[5]), "f"(RC[6]), "f"(RC[7]));
  }
  const unsigned C_index_0_transpose = old_row_id[(bid<<3) + (threadID_in_group<<1)] * N + (groupID<<2) + warp_offset_transpose;
  const unsigned C_index_1_transpose = old_row_id[(bid<<3) + (threadID_in_group<<1) + 1] * N + (groupID<<2) + warp_offset_transpose;
  *((float4*)(output + C_index_0_transpose)) = make_float4(RC[0], RC[2], RC[4], RC[6]);
  *((float4*)(output + C_index_1_transpose)) = make_float4(RC[1], RC[3], RC[5], RC[7]);
}
__global__ void mma_kernel_base_transpose_balance(
    const int M, const int N, const int K, 
    const int *__restrict__ old_row_id,
    const int *__restrict__ old_col_id,
    const float *__restrict__ rc_value,
    float *__restrict__ input,		   
    float *output,
    const int *__restrict__ balance_offset,
    const int *__restrict__ balance_new_to_old,
    const int  BALANCE_SIZE
) {
  const unsigned bid = blockIdx.x;
  const unsigned window_id = balance_new_to_old[bid];
  unsigned block_start = balance_offset[bid];
  unsigned block_end = balance_offset[bid + 1];
  if(block_start == block_end) return;
    
  const unsigned wid = threadIdx.y;                
  const unsigned laneid = threadIdx.x;            
  
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  
  const unsigned warp_offset_transpose = (wid<<4);
  uint32_t RA[2];
  uint32_t RB[4];
  float RC[4] = {0.0f};
  
  const unsigned A_index_0_transpose = (groupID<<3) + threadID_in_group;
  const unsigned A_index_1_transpose = A_index_0_transpose + 4;
  unsigned A_offset_transpose, B_offset_transpose;
  for (unsigned i = block_start; i < block_end; i++){  
    B_offset_transpose = (i<<3);
    int base_idx_for_RB01 = old_col_id[B_offset_transpose + threadID_in_group] * N + (groupID << 1) + warp_offset_transpose;
    const float2* ptr_to_load_RB01 = reinterpret_cast<const float2*>(&input[base_idx_for_RB01]);
    float2 loaded_data_RB01 = __ldg(ptr_to_load_RB01);
    int base_idx_for_RB23 = old_col_id[B_offset_transpose + threadID_in_group + 4] * N + (groupID << 1) + warp_offset_transpose;
    const float2* ptr_to_load_RB23 = reinterpret_cast<const float2*>(&input[base_idx_for_RB23]);
    float2 loaded_data_RB23 = __ldg(ptr_to_load_RB23);
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[0]) : "f"(loaded_data_RB01.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[1]) : "f"(loaded_data_RB01.y));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[2]) : "f"(loaded_data_RB23.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[3]) : "f"(loaded_data_RB23.y));
    A_offset_transpose = (i<<6);
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[0]) : "f"(rc_value[A_offset_transpose + A_index_0_transpose]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[1]) : "f"(rc_value[A_offset_transpose + A_index_1_transpose]));
    __syncthreads();
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13};"
        : "=f"(RC[0]), "=f"(RC[1]), "=f"(RC[2]), "=f"(RC[3])
        : "r"(RB[0]), "r"(RB[1]), "r"(RB[2]), "r"(RB[3]),
        "r"(RA[0]), "r"(RA[1]),
        "f"(RC[0]), "f"(RC[1]), "f"(RC[2]), "f"(RC[3]));
  }
  const unsigned C_index_0_transpose = old_row_id[(window_id<<3) + (threadID_in_group<<1)] * N + (groupID<<1) + warp_offset_transpose;
  const unsigned C_index_1_transpose = old_row_id[(window_id<<3) + (threadID_in_group<<1) + 1] * N + (groupID<<1) + warp_offset_transpose;
  float *output0 = output + C_index_0_transpose;
  float *output1 = output + C_index_1_transpose;
  atomicAdd(output0, RC[0]);
  atomicAdd(output0 + 1, RC[2]);
  atomicAdd(output1, RC[1]);
  atomicAdd(output1 + 1, RC[3]);
}
__global__ void mma_kernel_base_transpose_balance_f4(
    const int M, const int N, const int K, 
    const int *__restrict__ old_row_id,
    const int *__restrict__ old_col_id,
    const float *__restrict__ rc_value,
    float *__restrict__ input,		   
    float *output,
    const int *__restrict__ balance_offset,
    const int *__restrict__ balance_new_to_old,
    const int  BALANCE_SIZE
) {
  const unsigned bid = blockIdx.x;
  const unsigned window_id = balance_new_to_old[bid];
  unsigned block_start = balance_offset[bid];
  unsigned block_end = balance_offset[bid + 1];
  if(block_start==block_end) return;
	
	const unsigned wid = threadIdx.y;								
	const unsigned laneid = threadIdx.x;							
  const unsigned groupID = laneid >> 2;
  const unsigned threadID_in_group = laneid & 0x3;
  const unsigned warp_offset_transpose = (wid<<5);
  uint32_t RA[2];
  uint32_t RB[8];
  float RC[8] = {0.0f};
  
  const unsigned A_index_0_transpose = (groupID<<3) + threadID_in_group;
  const unsigned A_index_1_transpose = A_index_0_transpose + 4;
  unsigned A_offset_transpose, B_offset_transpose;
  for (unsigned i = block_start; i < block_end; i++){  
    B_offset_transpose = (i<<3);
    
    int base_idx_for_RB0123 = old_col_id[B_offset_transpose + threadID_in_group] * N + (groupID << 2) + warp_offset_transpose;
    const float4* ptr_to_load_RB0123 = reinterpret_cast<const float4*>(&input[base_idx_for_RB0123]);
    float4 loaded_data_RB0123 = __ldg(ptr_to_load_RB0123);
    
    int base_idx_for_RB4567 = old_col_id[B_offset_transpose + threadID_in_group + 4] * N + (groupID << 2) + warp_offset_transpose;
    const float4* ptr_to_load_RB4567 = reinterpret_cast<const float4*>(&input[base_idx_for_RB4567]);
    float4 loaded_data_RB4567 = __ldg(ptr_to_load_RB4567);
    
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[0]) : "f"(loaded_data_RB0123.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[1]) : "f"(loaded_data_RB0123.y));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[2]) : "f"(loaded_data_RB0123.z));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[3]) : "f"(loaded_data_RB0123.w));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[4]) : "f"(loaded_data_RB4567.x));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[5]) : "f"(loaded_data_RB4567.y));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[6]) : "f"(loaded_data_RB4567.z));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RB[7]) : "f"(loaded_data_RB4567.w));
    A_offset_transpose = (i<<6);
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[0]) : "f"(rc_value[A_offset_transpose + A_index_0_transpose]));
    asm("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(RA[1]) : "f"(rc_value[A_offset_transpose + A_index_1_transpose]));
    __syncthreads();
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13};"
        : "=f"(RC[0]), "=f"(RC[1]), "=f"(RC[2]), "=f"(RC[3])
        : "r"(RB[0]), "r"(RB[1]), "r"(RB[4]), "r"(RB[5]),
        "r"(RA[0]), "r"(RA[1]),
        "f"(RC[0]), "f"(RC[1]), "f"(RC[2]), "f"(RC[3]));
    
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13};"
        : "=f"(RC[4]), "=f"(RC[5]), "=f"(RC[6]), "=f"(RC[7])
        : "r"(RB[2]), "r"(RB[3]), "r"(RB[6]), "r"(RB[7]),
        "r"(RA[0]), "r"(RA[1]),
        "f"(RC[4]), "f"(RC[5]), "f"(RC[6]), "f"(RC[7]));
  }
  const unsigned C_index_0_transpose = old_row_id[(window_id<<3) + (threadID_in_group<<1)] * N + (groupID<<2) + warp_offset_transpose;
  const unsigned C_index_1_transpose = old_row_id[(window_id<<3) + (threadID_in_group<<1) + 1] * N + (groupID<<2) + warp_offset_transpose;
  atomicAdd(output + C_index_0_transpose, RC[0]);
  atomicAdd(output + C_index_0_transpose + 1, RC[2]);
  atomicAdd(output + C_index_0_transpose + 2, RC[4]);
  atomicAdd(output + C_index_0_transpose + 3, RC[6]);
  
  atomicAdd(output + C_index_1_transpose, RC[1]);
  atomicAdd(output + C_index_1_transpose + 1, RC[3]);
  atomicAdd(output + C_index_1_transpose + 2, RC[5]);
  atomicAdd(output + C_index_1_transpose + 3, RC[7]);
}
