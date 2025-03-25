#ifndef __WGSPMM_H__
#define __WGSPMM_H__

#include <cuda.h>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>
#include <driver_types.h>
#include <cstdint>
#include <cute/arch/copy_sm90_desc.hpp>
#include "spmm/wgspmm/mma_utils.h"
#include "spmm/wgspmm/tma_utils.h"
#include "utils/basic_utils.h"

constexpr int TMAThreads = 128;
constexpr int ComputeThreads = 128;

constexpr uint32_t BLOCK_M = 64;
constexpr uint32_t BLOCK_N = 8;
constexpr uint32_t BLOCK_K = 128;
constexpr uint32_t SMEM_META_SIZE =
    BLOCK_M / 2 * BLOCK_K / 16 * sizeof(uint32_t);
constexpr uint32_t SMEM_A_SIZE = BLOCK_M * BLOCK_K / 2 * sizeof(half);
constexpr uint32_t SMEM_B_SIZE_ONCE = BLOCK_N * BLOCK_K / 2 * sizeof(half);
constexpr uint32_t SMEM_B_SIZE = SMEM_B_SIZE_ONCE * 2;
constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(half);
constexpr uint32_t SMEM_SIZE = SMEM_META_SIZE + SMEM_A_SIZE + SMEM_B_SIZE +
                               SMEM_D_SIZE + 2 * sizeof(uint64_t);

__global__ static void wgspmm(
    int m, int n, int k, const __grid_constant__ CUtensorMap tensor_map_meta,
    const __grid_constant__ CUtensorMap tensor_map_a,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_d) {
  using WGMMA = typename FP16MMASelector<BLOCK_N>::type;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  if (threadIdx.x == ComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_meta));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto smem_meta = reinterpret_cast<uint32_t*>(smem_buffer);
  auto smem_a = reinterpret_cast<half*>(smem_buffer + SMEM_META_SIZE);
  auto smem_b1 =
      reinterpret_cast<half*>(smem_buffer + SMEM_META_SIZE + SMEM_A_SIZE);
  auto smem_b2 = reinterpret_cast<half*>(smem_buffer + SMEM_META_SIZE +
                                         SMEM_A_SIZE + SMEM_B_SIZE_ONCE);
  auto smem_d = reinterpret_cast<half*>(smem_buffer + SMEM_META_SIZE +
                                        SMEM_A_SIZE + SMEM_B_SIZE);
  auto barrier = reinterpret_cast<cutlass::arch::ClusterTransactionBarrier*>(
      smem_buffer + SMEM_META_SIZE + SMEM_A_SIZE + SMEM_B_SIZE + SMEM_D_SIZE);
  auto full_barrier = barrier;
  auto empty_barrier = barrier + 1;

  // init barrier
  if (threadIdx.x == ComputeThreads) {
    full_barrier->init(1);
    empty_barrier->init(ComputeThreads / 32);
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();

  if (threadIdx.x >= ComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == ComputeThreads) {
      printf("produce wait for empty\n");
      empty_barrier->wait(1);
      printf("produce wait over\n");
      constexpr auto cache_hint =
          static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
      cute::SM90_TMA_LOAD_2D::copy(&tensor_map_meta,
                                   reinterpret_cast<uint64_t*>(full_barrier),
                                   cache_hint, smem_meta, 0, 0);
      cute::SM90_TMA_LOAD_2D::copy(&tensor_map_a,
                                   reinterpret_cast<uint64_t*>(full_barrier),
                                   cache_hint, smem_a, 0, 0);
      cute::SM90_TMA_LOAD_2D::copy(&tensor_map_b,
                                   reinterpret_cast<uint64_t*>(full_barrier),
                                   cache_hint, smem_b1, 0, 0);
      cute::SM90_TMA_LOAD_2D::copy(&tensor_map_b,
                                   reinterpret_cast<uint64_t*>(full_barrier),
                                   cache_hint, smem_b2, BLOCK_K / 2, 0);
      printf("produce read over\n");

      // printf("meta: (device swizzle)\n");
      // for (int i = 0; i < BLOCK_M / 8; i++) {
      //   if (i && i % 2 == 0)
      //     printf("\n");
      //   for (int j = 0; j < 32; j++) {
      //     if (j && j % 2 == 0) {
      //       printf("   ");
      //     }
      //     printf("%x ", smem_meta[i * 32 + j]);
      //   }
      //   printf("\n");
      // }

      // printf("meta: (device origin)\n");
      // for (int i = 0; i < BLOCK_M / 8; i++) {
      //   if (i && i % 2 == 0)
      //     printf("\n");
      //   for (int j = 0; j < 32; j++) {
      //     if (j && j % 2 == 0) {
      //       printf("   ");
      //     }
      //     printf("%x ", load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
      //                       smem_meta, i * 32 + j));
      //   }
      //   printf("\n");
      // }

      // printf("a: (device)\n");
      // for (int i = 0; i < BLOCK_M * BLOCK_K / 2; i++) {
      //   printf("%f ", __half2float(smem_a[i]));
      // }
      // printf("\n");

      // printf("b1: (device)\n");
      // for (int i = 0; i < BLOCK_N * BLOCK_K / 2; i++) {
      //   printf("%f ", __half2float(smem_b1[i]));
      // }
      // printf("\n");

      // printf("b2: (device)\n");
      // for (int i = 0; i < BLOCK_N * BLOCK_K / 2; i++) {
      //   printf("%f ", __half2float(smem_b2[i]));
      // }
      // printf("\n");

      full_barrier->arrive_and_expect_tx(SMEM_META_SIZE + SMEM_A_SIZE +
                                         SMEM_B_SIZE);
      printf("produce over\n");
    }
  } else {
    half accum[WGMMA::kNumAccum];
    if (threadIdx.x == 0) {
      printf("consumer wait for full\n");
    }
    // Compute warpgroup
    full_barrier->wait(0);
    if (threadIdx.x == 0) {
      printf("consumer wait over\n");
    }

#pragma unroll
    for (int i = 0; i < WGMMA::kNumAccum / 2; i++) {
      warpgroup_fence_operand(reinterpret_cast<uint32_t*>(accum)[i]);
    }
    warpgroup_arrive();
    constexpr int K_ITER = BLOCK_K / WGMMA::K;
    constexpr int K_HALF = K_ITER / 2;
#pragma unroll
    for (int k = 0; k < K_HALF; k++) {
      uint32_t reg_meta =
          threadIdx.x % 4 < 2
              ? load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                    smem_meta, threadIdx.x / 4 * 8 + 2 * k + (threadIdx.x & 1))
              : 0;
      auto desc_a = make_smem_desc(smem_a + k * WGMMA::K / 2, 1);
      auto desc_b1 = make_smem_desc(smem_b1 + k * WGMMA::K, 1);
      WGMMA::wgmma(desc_a, desc_b1, accum, k, reg_meta, 0);
    }
#pragma unroll
    for (int k = K_HALF; k < K_ITER; k++) {
      uint32_t reg_meta =
          threadIdx.x % 4 < 2
              ? load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                    smem_meta, threadIdx.x / 4 * 8 + 2 * k + (threadIdx.x & 1))
              : 0;
      auto desc_a = make_smem_desc(smem_a + k * WGMMA::K / 2, 1);
      auto desc_b2 = make_smem_desc(smem_b2 + (k - K_HALF) * WGMMA::K, 1);
      WGMMA::wgmma(desc_a, desc_b2, accum, k, reg_meta, 0);
    }
    warpgroup_commit_batch();
#pragma unroll
    for (int i = 0; i < WGMMA::kNumAccum / 2; i++) {
      warpgroup_fence_operand(reinterpret_cast<uint32_t*>(accum)[i]);
    }
    warpgroup_wait<0>();

    if (lane_idx == 0) {
      empty_barrier->arrive();
    }

    // printf("output %d: %f %f %f %f\n", threadIdx.x, __half2float(accum[0]),
    //        __half2float(accum[1]), __half2float(accum[2]),
    //        __half2float(accum[3]));

    // Write back to shared memory using STSM
    static_assert(WGMMA::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
#pragma unroll
    for (auto i = 0; i < WGMMA::kNumAccum / 8; ++i) {
      SM90_U32x4_STSM_N<half2>::copy(
          half2(accum[i * 8 + 0], accum[i * 8 + 1]),
          half2(accum[i * 8 + 2], accum[i * 8 + 3]),
          half2(accum[i * 8 + 4], accum[i * 8 + 5]),
          half2(accum[i * 8 + 6], accum[i * 8 + 7]),
          smem_d + (warp_idx * 16 + lane_idx % 16) * BLOCK_N + i * 16 +
              8 * (lane_idx / 16));
    }
    if constexpr (WGMMA::kNumAccum % 8 != 0) {
      SM90_U32x2_STSM_N<half2>::copy(
          half2(accum[WGMMA::kNumAccum / 8 * 8 + 0],
                accum[WGMMA::kNumAccum / 8 * 8 + 1]),
          half2(accum[WGMMA::kNumAccum / 8 * 8 + 2],
                accum[WGMMA::kNumAccum / 8 * 8 + 3]),
          smem_d + (warp_idx * 16 + lane_idx % 16) * BLOCK_N +
              WGMMA::kNumAccum / 8 * 16);
    }
    cute::tma_store_fence();
    cutlass::arch::NamedBarrier(ComputeThreads).sync();

    // Use TMA store to write back to global memory
    if (threadIdx.x == 0) {
      cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d, 0, 0);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    __syncwarp();
  }
}

inline void wgspmm(int m, int n, int k, uint32_t* metadata_gpu,
                   half* sparse_gpu, half* dense_gpu, half* output_gpu) {
  assert(m == BLOCK_M);
  assert(n == BLOCK_N);

  // tensor map
  auto tma_meta_desc = make_2d_tma_desc(
      metadata_gpu, Layout::RowMajor, m / 2, k / 16, BLOCK_M / 2, BLOCK_K / 16,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);
  auto tma_a_desc = make_2d_tma_desc(
      sparse_gpu, Layout::RowMajor, m, k / 2, BLOCK_M, BLOCK_K / 2,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_b_desc =
      make_2d_tma_desc(dense_gpu, Layout::ColMajor, k, n, BLOCK_K / 2, BLOCK_N,
                       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_d_desc =
      make_2d_tma_desc(output_gpu, Layout::RowMajor, m, n, BLOCK_M, BLOCK_N,
                       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  wgspmm<<<1, TMAThreads + ComputeThreads, SMEM_SIZE>>>(
      m, n, k, tma_meta_desc, tma_a_desc, tma_b_desc, tma_d_desc);
  CUDA_CALL(cudaGetLastError());
  CUDA_CALL(cudaDeviceSynchronize());
}

#endif  // __WGSPMM_H__