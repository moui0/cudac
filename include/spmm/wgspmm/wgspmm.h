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

template <uint32_t N>
struct WGSpMMConfig {
  static constexpr uint32_t BLOCK_M = 64;
  static constexpr uint32_t BLOCK_N = N;
  static constexpr uint32_t BLOCK_K = 128;
  static constexpr uint32_t BLOCK_K_HALF = BLOCK_K / 2;

  static constexpr uint32_t kNumTMAThreads = 128;
  static constexpr uint32_t kNumComputeThreads = 128;

  static constexpr uint32_t SMEM_META_SIZE =
      BLOCK_M / 2 * BLOCK_K / 16 * sizeof(uint32_t);
  static constexpr uint32_t SMEM_A_SIZE = BLOCK_M * BLOCK_K_HALF * sizeof(half);
  static constexpr uint32_t SMEM_B_SIZE_HALF =
      BLOCK_N * BLOCK_K_HALF * sizeof(half);
  static constexpr uint32_t SMEM_B_SIZE = SMEM_B_SIZE_HALF * 2;
  static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(half);
  static constexpr uint32_t SMEM_SIZE = SMEM_META_SIZE + SMEM_A_SIZE +
                                        SMEM_B_SIZE + SMEM_D_SIZE +
                                        2 * sizeof(uint64_t);
};

template <typename Config>
__global__ static void wgspmm(
    int m, int n, int k, const __grid_constant__ CUtensorMap tensor_map_meta,
    const __grid_constant__ CUtensorMap tensor_map_a,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_d) {
  using WGMMA = typename FP16MMASelector<Config::BLOCK_N>::type;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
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
  auto smem_a = reinterpret_cast<half*>(smem_buffer + Config::SMEM_META_SIZE);
  auto smem_b1 = reinterpret_cast<half*>(smem_buffer + Config::SMEM_META_SIZE +
                                         Config::SMEM_A_SIZE);
  auto smem_b2 =
      reinterpret_cast<half*>(smem_buffer + Config::SMEM_META_SIZE +
                              Config::SMEM_A_SIZE + Config::SMEM_B_SIZE_HALF);
  auto smem_d =
      reinterpret_cast<half*>(smem_buffer + Config::SMEM_META_SIZE +
                              Config::SMEM_A_SIZE + Config::SMEM_B_SIZE);
  auto barrier = reinterpret_cast<cutlass::arch::ClusterTransactionBarrier*>(
      smem_buffer + Config::SMEM_META_SIZE + Config::SMEM_A_SIZE +
      Config::SMEM_B_SIZE + Config::SMEM_D_SIZE);
  auto full_barrier = barrier;
  auto empty_barrier = barrier + 1;

  // Initialize barriers
  if (threadIdx.x == Config::kNumComputeThreads) {
    full_barrier->init(1);
    empty_barrier->init(Config::kNumComputeThreads / 32);
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();

  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      empty_barrier->wait(1);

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
                                   cache_hint, smem_b2, Config::BLOCK_K / 2, 0);

      full_barrier->arrive_and_expect_tx(
          Config::SMEM_META_SIZE + Config::SMEM_A_SIZE + Config::SMEM_B_SIZE);
    }
  } else {
    constexpr int K_ITER = Config::BLOCK_K / WGMMA::K;
    constexpr int K_HALF = K_ITER / 2;

    // Compute warpgroup
    half accum[WGMMA::kNumAccum];
    full_barrier->wait(0);

    // Load sparse matrix metadata
    uint32_t meta[K_ITER] = {};
#pragma unroll
    for (int k = 0; k < K_ITER; k++) {
      if (threadIdx.x % 4 < 2) {
        meta[k] = load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
            smem_meta, threadIdx.x / 4 * 8 + 2 * k + (threadIdx.x & 1));
      }
    }

    // MMA
#pragma unroll
    for (int i = 0; i < WGMMA::kNumAccum / 2; i++) {
      warpgroup_fence_operand(reinterpret_cast<uint32_t*>(accum)[i]);
    }
    warpgroup_arrive();
#pragma unroll
    for (int k = 0; k < K_HALF; k++) {
      auto desc_a = make_smem_desc(smem_a + k * WGMMA::K / 2, 1);
      auto desc_b1 = make_smem_desc(smem_b1 + k * WGMMA::K, 1);
      WGMMA::wgmma(desc_a, desc_b1, accum, k, meta[k], 0);
    }
#pragma unroll
    for (int k = K_HALF; k < K_ITER; k++) {
      auto desc_a = make_smem_desc(smem_a + k * WGMMA::K / 2, 1);
      auto desc_b2 = make_smem_desc(smem_b2 + (k - K_HALF) * WGMMA::K, 1);
      WGMMA::wgmma(desc_a, desc_b2, accum, k, meta[k], 0);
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

    // Write back to shared memory using STSM
    static_assert(WGMMA::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
#pragma unroll
    for (auto i = 0; i < WGMMA::kNumAccum / 8; ++i) {
      SM90_U32x4_STSM_N<half2>::copy(
          half2(accum[i * 8 + 0], accum[i * 8 + 1]),
          half2(accum[i * 8 + 2], accum[i * 8 + 3]),
          half2(accum[i * 8 + 4], accum[i * 8 + 5]),
          half2(accum[i * 8 + 6], accum[i * 8 + 7]),
          smem_d + (warp_idx * 16 + lane_idx % 16) * Config::BLOCK_N + i * 16 +
              8 * (lane_idx / 16));
    }
    if constexpr (WGMMA::kNumAccum % 8 != 0) {
      SM90_U32x2_STSM_N<half2>::copy(
          half2(accum[WGMMA::kNumAccum / 8 * 8 + 0],
                accum[WGMMA::kNumAccum / 8 * 8 + 1]),
          half2(accum[WGMMA::kNumAccum / 8 * 8 + 2],
                accum[WGMMA::kNumAccum / 8 * 8 + 3]),
          smem_d + (warp_idx * 16 + lane_idx % 16) * Config::BLOCK_N +
              WGMMA::kNumAccum / 8 * 16);
    }
    cute::tma_store_fence();
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // Use TMA store to write back to global memory
    if (threadIdx.x == 0) {
      cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d, 0, 0);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    __syncwarp();
  }
}

__host__ static void wgspmm(int m, int n, int k, uint32_t* metadata_gpu,
                            half* sparse_gpu, half* dense_gpu,
                            half* output_gpu) {
  using Config = WGSpMMConfig<8>;

  assert(m == Config::BLOCK_M);
  assert(n == Config::BLOCK_N);

  // tensor map
  auto tma_meta_desc = make_2d_tma_desc(
      metadata_gpu, Layout::RowMajor, m / 2, k / 16, Config::BLOCK_M / 2,
      Config::BLOCK_K / 16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);
  auto tma_a_desc = make_2d_tma_desc(
      sparse_gpu, Layout::RowMajor, m, k / 2, Config::BLOCK_M,
      Config::BLOCK_K_HALF, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_b_desc = make_2d_tma_desc(
      dense_gpu, Layout::ColMajor, k, n, Config::BLOCK_K_HALF, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_d_desc = make_2d_tma_desc(
      output_gpu, Layout::RowMajor, m, n, Config::BLOCK_M, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  wgspmm<Config><<<1, Config::kNumTMAThreads + Config::kNumComputeThreads,
                   Config::SMEM_SIZE>>>(m, n, k, tma_meta_desc, tma_a_desc,
                                        tma_b_desc, tma_d_desc);

  CUDA_CALL(cudaGetLastError());
  CUDA_CALL(cudaDeviceSynchronize());
}

#endif  // __WGSPMM_H__