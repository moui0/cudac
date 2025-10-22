#ifndef __WGSPMM_H__
#define __WGSPMM_H__

#include <cuda.h>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/fast_math.h>
#include <driver_types.h>
#include <cstdint>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>
#include <cute/numeric/numeric_types.hpp>
#include "spmm/wgspmm/mma_utils.h"
#include "spmm/wgspmm/scheduler.h"
#include "spmm/wgspmm/tma_utils.h"
#include "spmm/wgspmm/wgmma_utils.h"
#include "utils/basic_utils.h"

template <uint32_t m, uint32_t n, uint32_t k, uint32_t N, uint32_t stages,
          uint32_t multicast, bool use_mma>
struct WGSpMMConfig {
  static constexpr uint32_t SHAPE_M = m;
  static constexpr uint32_t SHAPE_N = n;
  static constexpr uint32_t SHAPE_K = k;

  static constexpr uint32_t BLOCK_M = 32;
  static constexpr uint32_t BLOCK_N = N;
  static constexpr uint32_t BLOCK_K = 128;
  static constexpr uint32_t GRID_K = 32 * 1024;

  // mma 怎么操作?  m-n-k
  // fp16 sp -- 16x8x16 / 16x8x32
  // fp16 -- 16x8x16
  // int8 -- 16x8x16 / 16x8x32

  static constexpr uint32_t MMA_M = use_mma ? 16 : BLOCK_M;
  static constexpr uint32_t MMA_N = use_mma ? 8 : BLOCK_N;
  static constexpr uint32_t MMA_K = use_mma ? 32 : 32;
  static constexpr bool kUseMMA = use_mma;
  
  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = multicast;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_K;  // 这个什么用，后面再说。
  static constexpr uint32_t kNumIterations =
      ceil_div(GRID_K, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum = BLOCK_M * BLOCK_N / 64;

  static constexpr uint32_t SMEM_A_SIZE_PER_STAGE =
      BLOCK_M * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_B_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);
  static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(uint32_t);

  static constexpr uint32_t SMEM_A_SIZE = kNumStages * SMEM_A_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_B_SIZE =
      kNumStages * SMEM_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_BARRIER_SIZE =
      kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE = SMEM_A_SIZE +
                                        SMEM_B_SIZE + SMEM_BARRIER_SIZE +
                                        SMEM_D_SIZE;

  static_assert(SMEM_SIZE <= 232448); // for H100

  // static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_M, BLOCK_M); 
  // static constexpr uint32_t GRID_DIM_Y = ceil_div(SHAPE_N, BLOCK_N);  
  static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_K, GRID_K);
  static constexpr uint32_t GRID_DIM_Y = 1;


  static constexpr uint32_t kNumTMAThreads = 64;
  static constexpr uint32_t kNumComputeThreads = 64;
  static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;

  static_assert(SHAPE_N % 8 == 0);
  static_assert(SHAPE_M >= BLOCK_M && SHAPE_M % BLOCK_M == 0);
  static_assert(SHAPE_N >= BLOCK_N && SHAPE_N % BLOCK_N == 0);
  static_assert(SHAPE_K >= BLOCK_K && SHAPE_K % BLOCK_K == 0);
  // static_assert(SHAPE_M % (BLOCK_M * kNumTMAMulticast) == 0 &&
  //               GRID_DIM_X * GRID_DIM_Y % kNumTMAMulticast == 0);
};

template <typename Config>
__global__ void wgspmm(const __grid_constant__ CUtensorMap tensor_map_a,
                       const __grid_constant__ CUtensorMap tensor_map_b,
                       const __grid_constant__ CUtensorMap tensor_map_d) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  static_assert(Config::SMEM_D_SIZE % 1024 == 0);

  auto smem_d = reinterpret_cast<uint32_t*>(smem_buffer);
  uint8_t* smem_a[Config::kNumStages];
  uint8_t* smem_b[Config::kNumStages];
  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

// shared memory分配。
// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_a[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_D_SIZE +
                                        i * Config::SMEM_A_SIZE_PER_STAGE);
    smem_b[i] = reinterpret_cast<uint8_t*>(
        smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_A_SIZE +
        i * Config::SMEM_B_SIZE_PER_STAGE);
  }

  // Fill barriers
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_A_SIZE +
      Config::SMEM_B_SIZE);
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    full_barriers[i] = barrier + i;
    empty_barriers[i] = barrier + Config::kNumStages + i;
  }

  // Initialize barriers
  static_assert(Config::kNumTMAMulticast <= 32, "Too many TMA multicast");
  if (threadIdx.x == Config::kNumComputeThreads) {
#pragma unroll
    for (int i = 0; i < Config::kNumStages; i++) {
      full_barriers[i]->init(1);
      empty_barriers[i]->init(Config::kNumTMAMulticast *
                              Config::kNumComputeThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
    (Config::kNumTMAMulticast > 1) ? cutlass::arch::fence_barrier_init()
                                   : void();
  }
  (Config::kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

  // For pipeline unrolling
  struct DivisibleK {};
  struct NotDivisibleK {};
  auto launch_k_iterations = [](const auto& func) {
    if constexpr (Config::SHAPE_K % Config::kFullKOfAllStages == 0) {
      // #pragma unroll
      for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter)
        func(k_iter, DivisibleK{});
    } else {
      // #pragma unroll
      for (int k_iter = 0; k_iter < Config::kNumIterations - 1; ++k_iter)
        func(k_iter, DivisibleK{});
      func(Config::kNumIterations - 1, NotDivisibleK{});
    }
  };

  // Block scheduler
  // uint32_t m_block_idx = blockIdx.x, n_block_idx = blockIdx.y;
  uint32_t k_grid_idx = blockIdx.x;


  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      launch_k_iterations([&](int k_iter, auto type) {
        constexpr bool kHasDivisibleStages =
            std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages =
            kHasDivisibleStages
                ? Config::kNumStages
                : (Config::GRID_K % Config::kFullKOfAllStages) /
                      Config::BLOCK_K;
        static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);

          auto& full_barrier = *full_barriers[s];
          int k_block_idx = k_iter * Config::kNumStages + s;

          tma_copy(&tensor_map_a, reinterpret_cast<uint64_t*>(&full_barrier),
                   smem_a[s], (k_block_idx + k_grid_idx * (Config::GRID_K / Config::BLOCK_K)) * Config::BLOCK_K,
                   0);
          tma_copy<Config::kNumTMAMulticast>(
              &tensor_map_b, reinterpret_cast<uint64_t*>(&full_barrier),
              smem_b[s], (k_block_idx + k_grid_idx * (Config::GRID_K / Config::BLOCK_K)) * Config::BLOCK_K,
              0);

          full_barrier.arrive_and_expect_tx(Config::SMEM_A_SIZE_PER_STAGE +
                                            Config::SMEM_B_SIZE_PER_STAGE);
        }

// Wait unaligned cases
#pragma unroll
        for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
          empty_barriers[s]->wait((k_iter + 1) & 1);
          full_barriers[s]->arrive();
        }
      });

      // To safely deconstruct distributed shared barriers, we need another round of empty waits
      if constexpr (Config::kNumTMAMulticast > 1) {
#pragma unroll
        for (uint32_t s = 0; s < Config::kNumStages; s++) {
          empty_barriers[s]->wait(1);
        }
      }
    }
  }
  else {
    // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
    const auto math_wg_idx =
        __shfl_sync(0xffffffff, threadIdx.x / Config::kNumComputeThreads, 0);

    // Compute warpgroup
    uint32_t accum[Config::kNumAccum] = {};

    // Empty barrier arrival
    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    launch_k_iterations([&](int k_iter, auto type) {
      constexpr bool kHasDivisibleStages =
          std::is_same_v<decltype(type), DivisibleK>;
      constexpr int kNumInnerStages =
          kHasDivisibleStages
              ? Config::kNumStages
              : (Config::GRID_K % Config::kFullKOfAllStages) / Config::BLOCK_K;
      static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        if constexpr (Config::kUseMMA) {
          
          auto load_a = [&](auto m, auto k) {
            auto a_u32_ptr = reinterpret_cast<const uint32_t*>(smem_a[s]);
            auto offset = m * Config::BLOCK_K + k;

            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
                a_u32_ptr, offset / 4);
          };

          auto load_b = [&](auto n, auto k) {
            auto b_u32_ptr = reinterpret_cast<const uint32_t*>(smem_b[s]);
            auto offset = n * Config::BLOCK_K + k;

            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
                b_u32_ptr, offset / 4);
          };


          for (int iter_n = 0; iter_n < Config::BLOCK_N / Config::MMA_N; iter_n++) {

#pragma unroll
            for (int iter_k = 0; iter_k < Config::BLOCK_K / Config::MMA_K; iter_k++) {
              
              uint32_t a00, a01, a10, a11;
              {
                int warp_m = warp_idx;          
                int lane_m = lane_idx % 16;       // 0-7, 8-15, 0-7, 8-15 
                int lane_k = lane_idx / 16 * 16;   // 0, 0, 16, 16
                int m_base = warp_m * 16; 
                int k_base = iter_k * 32; 

                // auto smem_a_ptr =
                //     smem_a[s] + (m_base + lane_m) * Config::BLOCK_K + k_base + lane_k; 
                
                // cute::SM75_U32x4_LDSM_N::copy(
                //     reinterpret_cast<cute::uint128_t&>(*smem_a_ptr), a00, a10,
                //     a01, a11);
                int m = m_base + lane_m;
                int k = k_base + lane_k;

                a00 = load_a(m + 0, k + 0);
                a10 = load_a(m + 8, k + 0);
                a01 = load_a(m + 0, k + 16);
                a11 = load_a(m + 8, k + 16);
              }

              uint32_t b0, b1;
              {
                // int lane_n= lane_idx >> 2;  // 0-7 0-7 0-7 0-7
                // int lane_k = lane_idx % 4 ;  // 0 16 32 48 
                int n_base = iter_n * 8; 
                int k_base = iter_k * 32; 
                int groupID =  lane_idx >> 2;
                int threadID_in_group = lane_idx % 4;
                int lane_n = groupID;
                int lane_k = threadID_in_group * 4;

                // auto smem_b_ptr = smem_b[s] + (n_base + lane_n) * Config::BLOCK_K + k_base + lane_k; 
                // cute::SM75_U32x2_LDSM_N::copy(
                //       reinterpret_cast<cute::uint128_t&>(*smem_b_ptr), b0, b1);

                int n = n_base + lane_n;
                int k = k_base + lane_k;

                b0 = load_b(n + 0, k + 0);
                b1 = load_b(n + 0, k + 16);
              }

              // mma
              // 
              uint32_t& accum0 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 0]);
              uint32_t& accum1 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 1]);
              uint32_t& accum2 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 2]);
              uint32_t& accum3 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 3]);

              SM80_16x8x32_S32U8U8S32_ROWCOL::fma(
                  accum0, accum1, accum2, accum3, a00, a10, a01, a11, b0, b1, accum0,
                  accum1, accum2, accum3);
            }
          }
        } 
        empty_barrier_arrive(s);
      }

// Wait unaligned cases
#pragma unroll
      for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
        full_barriers[s]->wait(k_iter & 1);
        empty_barrier_arrive(s);
      }
    });

    // Write back to shared memory using STSM
    static_assert(Config::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
    // smem_d[0] = accum[0];
#pragma unroll
    for (auto i = 0; i < Config::kNumAccum / 4; ++i) {
        // smem_d
        int m_base = warp_idx * 16;
        int n_base = i * 8;
        int groupID           = lane_idx >> 2;
        int threadID_in_group = lane_idx % 4;

        smem_d[(m_base + groupID) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 0] = accum[i * 4 + 0];
        smem_d[(m_base + groupID) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 1] = accum[i * 4 + 1];
        smem_d[(m_base + groupID + 8) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 0] = accum[i * 4 + 2];
        smem_d[(m_base + groupID + 8) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 1] = accum[i * 4 + 3];
    }

    cute::tma_store_fence();
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // Use TMA store to write back to global memory
    if (threadIdx.x == 0) {
      cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d,
                                    k_grid_idx * Config::BLOCK_N,
                                    0);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    __syncwarp();
  }
}

template <uint32_t m, uint32_t n, uint32_t k, uint32_t N, uint32_t stages,
          uint32_t multicast, bool use_mma>
void wgspmm(uint8_t* dense1_gpu, uint8_t* dense2_gpu, uint32_t* output_gpu) {
  using Config = WGSpMMConfig<m, n, k, N, stages, multicast, use_mma>;

  // // tensor map
  auto tma_a_desc = make_2d_tma_desc(
      dense1_gpu, Layout::RowMajor, m, k, Config::BLOCK_M,
      Config::BLOCK_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);
  auto tma_b_desc = make_2d_tma_desc(
      dense2_gpu, Layout::ColMajor, k, n, Config::BLOCK_K, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);
  auto tma_d_desc = make_2d_tma_desc(
      output_gpu, Layout::RowMajor, m, n * (Config::SHAPE_K / Config::GRID_K), Config::BLOCK_M, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);
  
  // printf("grid: %d\n", Config::GRID_DIM_X * Config::GRID_DIM_Y);
  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = wgspmm<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

  // // Cluster launch
  cudaLaunchConfig_t config;
  config.gridDim = grid_dim;
  config.blockDim = block_dim;
  config.dynamicSmemBytes = Config::SMEM_SIZE;
  config.stream = nullptr;

  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {multicast, 1, 1};
  config.attrs = &attr;
  config.numAttrs = 1;

  // // Launch
  CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_a_desc,
                               tma_b_desc, tma_d_desc));
  CUDA_CALL(cudaDeviceSynchronize());
}

#endif  // __WGSPMM_H__