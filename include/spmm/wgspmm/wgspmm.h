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

  static constexpr uint32_t BLOCK_M = 64;
  static constexpr uint32_t BLOCK_N = N;   // 这里是16
  static constexpr uint32_t BLOCK_K = 128;
  static constexpr uint32_t BLOCK_K_HALF = BLOCK_K / 2;   // 64

  // mma 怎么操作?  m-n-k
  // fp16 sp -- 16x8x16 / 16x8x32
  // fp16 -- 16x8x16
  // int8 -- 16x8x16 / 16x8x32

  // mma can be 16 or 32, wgmma must be 32
  // 这里 16-8-32
  static constexpr uint32_t MMA_M = use_mma ? 16 : BLOCK_M;
  static constexpr uint32_t MMA_N = use_mma ? 8 : BLOCK_N;
  static constexpr uint32_t MMA_K = use_mma ? 16 : 32;
  static constexpr bool kUseMMA = use_mma;
  
  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = multicast;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_K;  // 这个什么用，后面再说。
  static constexpr uint32_t kNumIterations =
      ceil_div(SHAPE_K, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum = BLOCK_M * BLOCK_N / 128;


  static constexpr uint32_t SMEM_A_SIZE_PER_STAGE =
      BLOCK_M * BLOCK_K_HALF * sizeof(half);
  static constexpr uint32_t SMEM_B_SIZE_HALF_PER_STAGE =
      BLOCK_N * BLOCK_K_HALF * sizeof(half);
  static constexpr uint32_t SMEM_B_SIZE_PER_STAGE =
      SMEM_B_SIZE_HALF_PER_STAGE * 2;  // 这里为什么要x2 还是很有趣的！
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);
  static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(half);

  static constexpr uint32_t SMEM_A_SIZE = kNumStages * SMEM_A_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_B_SIZE_HALF =
      kNumStages * SMEM_B_SIZE_HALF_PER_STAGE;
  static constexpr uint32_t SMEM_B_SIZE = SMEM_B_SIZE_HALF * 2;
  static constexpr uint32_t SMEM_BARRIER_SIZE =
      kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE = SMEM_A_SIZE +
                                        SMEM_B_SIZE + SMEM_BARRIER_SIZE +
                                        SMEM_D_SIZE;

  static_assert(SMEM_SIZE <= 232448); // for H100

  static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_M, BLOCK_M);
  static constexpr uint32_t GRID_DIM_Y = ceil_div(SHAPE_N, BLOCK_N);
  static constexpr uint32_t kNumTMAThreads = 128;
  static constexpr uint32_t kNumComputeThreads = 128;
  static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;

  static_assert(SHAPE_N % 8 == 0);
  static_assert(SHAPE_M >= BLOCK_M && SHAPE_M % BLOCK_M == 0);
  static_assert(SHAPE_N >= BLOCK_N && SHAPE_N % BLOCK_N == 0);
  static_assert(SHAPE_K >= BLOCK_K && SHAPE_K % BLOCK_K == 0);
  static_assert(SHAPE_M % (BLOCK_M * kNumTMAMulticast) == 0 &&
                GRID_DIM_X * GRID_DIM_Y % kNumTMAMulticast == 0);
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

  auto smem_d = reinterpret_cast<half*>(smem_buffer);
  half* smem_a[Config::kNumStages];
  half* smem_b1[Config::kNumStages];
  half* smem_b2[Config::kNumStages];
  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

// shared memory分配。
// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_a[i] = reinterpret_cast<half*>(smem_buffer + Config::SMEM_D_SIZE +
                                        i * Config::SMEM_A_SIZE_PER_STAGE);
    smem_b1[i] = reinterpret_cast<half*>(
        smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_A_SIZE +
        i * Config::SMEM_B_SIZE_HALF_PER_STAGE);
    smem_b2[i] = reinterpret_cast<half*>(
        smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_A_SIZE +
        Config::SMEM_B_SIZE_HALF + i * Config::SMEM_B_SIZE_HALF_PER_STAGE);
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
  uint32_t m_block_idx = blockIdx.x, n_block_idx = blockIdx.y;
  auto scheduler = Scheduler<Config::SHAPE_M, Config::BLOCK_M, Config::BLOCK_N,
                             Config::kNumTMAMulticast>(Config::SHAPE_N);
  scheduler.get_swizzled_block_idx(m_block_idx, n_block_idx);

  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      launch_k_iterations([&](int k_iter, auto type) {
        constexpr bool kHasDivisibleStages =
            std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages =
            kHasDivisibleStages
                ? Config::kNumStages
                : (Config::SHAPE_K % Config::kFullKOfAllStages) /
                      Config::BLOCK_K;
        static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);

          auto& full_barrier = *full_barriers[s];
          int k_block_idx = k_iter * Config::kNumStages + s;

          tma_copy(&tensor_map_a, reinterpret_cast<uint64_t*>(&full_barrier),
                   smem_a[s], k_block_idx * Config::BLOCK_K_HALF,
                   m_block_idx * Config::BLOCK_M);
          tma_copy<Config::kNumTMAMulticast>(
              &tensor_map_b, reinterpret_cast<uint64_t*>(&full_barrier),
              smem_b1[s], k_block_idx * Config::BLOCK_K,
              n_block_idx * Config::BLOCK_N);
          tma_copy<Config::kNumTMAMulticast>(
              &tensor_map_b, reinterpret_cast<uint64_t*>(&full_barrier),
              smem_b2[s], k_block_idx * Config::BLOCK_K + Config::BLOCK_K_HALF,
              n_block_idx * Config::BLOCK_N);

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
  } else {
    // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
    const auto math_wg_idx =
        __shfl_sync(0xffffffff, threadIdx.x / Config::kNumComputeThreads, 0);

    // Compute warpgroup
    half accum[Config::kNumAccum] = {};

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
              : (Config::SHAPE_K % Config::kFullKOfAllStages) / Config::BLOCK_K;
      static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

//         if constexpr (Config::kUseMMA) {
//           // mma 64xNx128
//           auto load_a = [&](auto m, auto k) {
//             auto a_u32_ptr = reinterpret_cast<const uint32_t*>(smem_a[s]);
//             auto offset = m * Config::BLOCK_K_HALF + k;

//             return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
//                 a_u32_ptr, offset / 2);
//           };

//           auto load_b = [&](auto n, auto k) {
//             auto b1_u32_ptr = reinterpret_cast<const uint32_t*>(smem_b1[s]);
//             auto b2_u32_ptr = reinterpret_cast<const uint32_t*>(smem_b2[s]);
//             auto offset = n * Config::BLOCK_K_HALF + k;

//             if (k < Config::BLOCK_K_HALF) {
//               return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
//                   b1_u32_ptr, offset / 2);
//             } else {
//               return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
//                   b2_u32_ptr, (offset - 64) / 2);
//             }
//           };

// #pragma unroll
//           for (int iter_n = 0;
//                iter_n < Config::BLOCK_N / Config::MMA_N /*N/8*/; iter_n++) {
//             //mma 64x8x128

// #pragma unroll
//             for (int iter_k = 0;
//                  iter_k < Config::BLOCK_K / Config::MMA_K /*128/32 = 4*/;
//                  iter_k++) {
//               // mma 64x8x32

//               // whole warp group loads 64x32 a (sparse, 64x16 actual size)
//               // each warp loads 16x32 a (sparse, 16x16 actual size)
//               //         [a00, a01]
//               // a_mma = [a10, a11]
//               // each element above (a00, a01, a10, a11) is 8x8 (in actual size)
//               uint32_t a00, a01, a10, a11;
//               {
//                 auto warp_m = warp_idx;          // 0, 1, 2, 3
//                 auto lane_m = lane_idx / 4;      // 0, 1, 2, ..., 7
//                 auto lane_k = lane_idx % 4 * 2;  // 0, 2, 4, 6

//                 auto m = 16 * warp_m + lane_m;
//                 auto k = 16 * iter_k + lane_k;

//                 a00 = load_a(m + 0, k + 0);
//                 a10 = load_a(m + 8, k + 0);
//                 a01 = load_a(m + 0, k + 8);
//                 a11 = load_a(m + 8, k + 8);
//               }

//               // each warp loads 8x32 b (dense), broadcasted
//               //         [b0]
//               // b_mma = [b1]
//               //         [b2]
//               //         [b3]
//               uint32_t b0, b1, b2, b3;
//               {

//                 auto lane_n = lane_idx / 4;      // 0, 1, 2, ..., 7
//                 auto lane_k = lane_idx % 4 * 2;  // 0, 2, 4, 6

//                 auto n = 8 * iter_n + lane_n;
//                 auto k = 32 * iter_k + lane_k;

//                 b0 = load_b(n, k + 0);
//                 b1 = load_b(n, k + 8);
//                 b2 = load_b(n, k + 16);
//                 b3 = load_b(n, k + 24);
//               }

//               // mma
//               // each warp has 16xn accumumator
//               // each thread has 4 halfs per iter_n, or 2 u32 per iter_n
//               // accum = accum + a_mma @ b_mma
//               uint32_t meta =
//                   load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
//                       smem_meta[s],
//                       threadIdx.x / 4 * 8 + 2 * iter_k + (threadIdx.x & 1));
//               uint32_t& accum0 = reinterpret_cast<uint32_t&>(accum[4 * iter_n + 0]);
//               uint32_t& accum1 = reinterpret_cast<uint32_t&>(accum[4 * iter_n + 2]);
//               SM80_16x8x32_F16F16F16_SparseOrdered_ROWCOL::fma(
//                   accum0, accum1, a00, a10, a01, a11, b0, b1, b2, b3, accum0,
//                   accum1, meta);
//             }
//           }
//         } 
        
        
//         else {

// #ifdef WGMMA_AVALIABLE
//           constexpr int NUM_MMA = Config::BLOCK_K / Config::MMA_K;
//           constexpr int NUM_MMA_HALF = NUM_MMA / 2;

// #pragma unroll
//           for (int i = 0; i < Config::kNumAccum / 2; i++) {
//             warpgroup_fence_operand(reinterpret_cast<uint32_t*>(accum)[i]);
//           }
//           warpgroup_arrive();

// #pragma unroll
//           for (int k = 0; k < NUM_MMA_HALF; k++) {
//             auto desc_a = make_smem_desc(smem_a[s] + k * Config::MMA_K / 2, 1);
//             auto desc_b1 = make_smem_desc(smem_b1[s] + k * Config::MMA_K, 1);
//             wgmma<Config>(desc_a, desc_b1, accum, true, meta[k]);
//           }
// #pragma unroll
//           for (int k = NUM_MMA_HALF; k < NUM_MMA; k++) {
//             auto desc_a = make_smem_desc(smem_a[s] + k * Config::MMA_K / 2, 1);
//             auto desc_b2 = make_smem_desc(
//                 smem_b2[s] + (k - NUM_MMA_HALF) * Config::MMA_K, 1);
//             wgmma<Config>(desc_a, desc_b2, accum, true, meta[k]);
//           }
//           warpgroup_commit_batch();

// #pragma unroll
//           for (int i = 0; i < Config::kNumAccum / 2; i++) {
//             warpgroup_fence_operand(reinterpret_cast<uint32_t*>(accum)[i]);
//           }
//           warpgroup_wait<0>();
// #endif
//         }

        empty_barrier_arrive(s);
      }

// Wait unaligned cases
#pragma unroll
      for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
        full_barriers[s]->wait(k_iter & 1);
        empty_barrier_arrive(s);
      }
    });

//     // Write back to shared memory using STSM
//     static_assert(Config::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
// #pragma unroll
//     for (auto i = 0; i < Config::kNumAccum / 8; ++i) {
//       SM90_U32x4_STSM_N<half2>::copy(
//           half2(accum[i * 8 + 0], accum[i * 8 + 1]),
//           half2(accum[i * 8 + 2], accum[i * 8 + 3]),
//           half2(accum[i * 8 + 4], accum[i * 8 + 5]),
//           half2(accum[i * 8 + 6], accum[i * 8 + 7]),
//           smem_d + (warp_idx * 16 + lane_idx % 16) * Config::BLOCK_N + i * 16 +
//               8 * (lane_idx / 16));
//     }
//     if constexpr (Config::kNumAccum % 8 != 0) {
//       SM90_U32x2_STSM_N<half2>::copy(
//           half2(accum[Config::kNumAccum / 8 * 8 + 0],
//                 accum[Config::kNumAccum / 8 * 8 + 1]),
//           half2(accum[Config::kNumAccum / 8 * 8 + 2],
//                 accum[Config::kNumAccum / 8 * 8 + 3]),
//           smem_d + (warp_idx * 16 + lane_idx % 16) * Config::BLOCK_N +
//               Config::kNumAccum / 8 * 16);
//     }

    cute::tma_store_fence();
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // Use TMA store to write back to global memory
    if (threadIdx.x == 0) {
      cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d,
                                    n_block_idx * Config::BLOCK_N,
                                    m_block_idx * Config::BLOCK_M);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    __syncwarp();
  }
}

template <uint32_t m, uint32_t n, uint32_t k, uint32_t N, uint32_t stages,
          uint32_t multicast, bool use_mma>
void wgspmm(half* dense1_gpu, half* dense2_gpu, half* output_gpu) {
  using Config = WGSpMMConfig<m, n, k, N, stages, multicast, use_mma>;

  // // tensor map
  auto tma_a_desc = make_2d_tma_desc(
      dense1_gpu, Layout::RowMajor, m, k, Config::BLOCK_M,
      Config::BLOCK_K_HALF, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_b_desc = make_2d_tma_desc(
      dense2_gpu, Layout::ColMajor, k, n, Config::BLOCK_K_HALF, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_d_desc = make_2d_tma_desc(
      output_gpu, Layout::RowMajor, m, n, Config::BLOCK_M, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  // dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  // dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = wgspmm<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

  // // Cluster launch
  // cudaLaunchConfig_t config;
  // config.gridDim = grid_dim;
  // config.blockDim = block_dim;
  // config.dynamicSmemBytes = Config::SMEM_SIZE;
  // config.stream = nullptr;

  // // Clusters for TMA multicast
  // // NOTES: `>= 4` cluster size will cause performance degradation
  // cudaLaunchAttribute attr;
  // attr.id = cudaLaunchAttributeClusterDimension;
  // attr.val.clusterDim = {multicast, 1, 1};
  // config.attrs = &attr;
  // config.numAttrs = 1;

  // // Launch
  // CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_a_desc,
  //                              tma_b_desc, tma_d_desc););
  CUDA_CALL(cudaDeviceSynchronize());
}


// template <uint32_t m, uint32_t n, uint32_t k, uint32_t N, uint32_t stages,
//           uint32_t multicast, bool use_mma>
// void wgspmm(uint32_t* metadata_gpu, half* sparse_gpu, half* dense_gpu,
//             half* output_gpu) {
//   using Config = WGSpMMConfig<m, n, k, N, stages, multicast, use_mma>;

//   // tensor map
//   auto tma_meta_desc = make_2d_tma_desc(
//       metadata_gpu, Layout::RowMajor, m / 2, k / 16, Config::BLOCK_M / 2,
//       Config::BLOCK_K / 16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);
//   auto tma_a_desc = make_2d_tma_desc(
//       sparse_gpu, Layout::RowMajor, m, k / 2, Config::BLOCK_M,
//       Config::BLOCK_K_HALF, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
//   auto tma_b_desc = make_2d_tma_desc(
//       dense_gpu, Layout::ColMajor, k, n, Config::BLOCK_K_HALF, Config::BLOCK_N,
//       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
//   auto tma_d_desc = make_2d_tma_desc(
//       output_gpu, Layout::RowMajor, m, n, Config::BLOCK_M, Config::BLOCK_N,
//       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

//   dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
//   dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

//   auto kernel = wgspmm<Config>;
//   CUDA_CALL(cudaFuncSetAttribute(
//       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

//   // Cluster launch
//   cudaLaunchConfig_t config;
//   config.gridDim = grid_dim;
//   config.blockDim = block_dim;
//   config.dynamicSmemBytes = Config::SMEM_SIZE;
//   config.stream = nullptr;

//   // Clusters for TMA multicast
//   // NOTES: `>= 4` cluster size will cause performance degradation
//   cudaLaunchAttribute attr;
//   attr.id = cudaLaunchAttributeClusterDimension;
//   attr.val.clusterDim = {multicast, 1, 1};
//   config.attrs = &attr;
//   config.numAttrs = 1;

//   // Launch
//   CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_meta_desc, tma_a_desc,
//                                tma_b_desc, tma_d_desc););
//   CUDA_CALL(cudaDeviceSynchronize());
// }

#endif  // __WGSPMM_H__