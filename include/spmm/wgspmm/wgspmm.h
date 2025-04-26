#ifndef __WGSPMM_H__
#define __WGSPMM_H__

#include <cuda.h>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/fast_math.h>
#include <driver_types.h>
#include <vector_types.h>
#include <cstdint>
#include <cuda/barrier>
#include <cuda/ptx>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include "spmm/wgspmm/mma_utils.h"
#include "spmm/wgspmm/scheduler.h"
#include "spmm/wgspmm/tma_utils.h"
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

template <uint32_t m, uint32_t n, uint32_t k, uint32_t N, uint32_t stages,
          uint32_t multicast, uint32_t groups>
struct WGSpMMConfig {
  static constexpr uint32_t SHAPE_M = m;
  static constexpr uint32_t SHAPE_N = n;
  static constexpr uint32_t SHAPE_K = k;

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = N;
  static constexpr uint32_t MMA_K = 32;

  static constexpr uint32_t BLOCK_M = groups * MMA_M;
  static constexpr uint32_t BLOCK_N = MMA_N;
  static constexpr uint32_t BLOCK_K = 128;
  static constexpr uint32_t BLOCK_K_HALF = BLOCK_K / 2;

  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = multicast;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_K;
  static constexpr uint32_t kNumIterations =
      ceil_div(SHAPE_K, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum = MMA_M * MMA_N / 128;

  static constexpr uint32_t SMEM_META_SIZE_PER_STAGE =
      BLOCK_M / 2 * BLOCK_K / 16 * sizeof(uint32_t);
  static constexpr uint32_t SMEM_A_SIZE_PER_STAGE =
      BLOCK_M * BLOCK_K_HALF * sizeof(half);
  static constexpr uint32_t SMEM_RESIDUAL_META_SIZE_PER_STAGE =
      BLOCK_M / 2 * BLOCK_K / 32 * sizeof(uint32_t);
  static constexpr uint32_t SMEM_RESIDUAL_B_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K / 2 * sizeof(half);
  static constexpr uint32_t SMEM_B_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K * sizeof(half);

  static constexpr uint32_t SMEM_BARRIER_COUNT = 16;
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * SMEM_BARRIER_COUNT * sizeof(uint64_t);

  static constexpr uint32_t X = 1;
  static constexpr uint32_t SMEM_DENSE_SIZE_PER_STAGE =
      X * BLOCK_M * BLOCK_N * sizeof(half);
  static constexpr uint32_t SMEM_DENSE_SIZE =
      kNumStages * SMEM_DENSE_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_META_SIZE =
      kNumStages * SMEM_META_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_A_SIZE = kNumStages * SMEM_A_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_RESIDUAL_META_SIZE =
      kNumStages * SMEM_RESIDUAL_META_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_RESIDUAL_B_SIZE =
      kNumStages * SMEM_RESIDUAL_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_B_SIZE = kNumStages * SMEM_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(half);
  static constexpr uint32_t SMEM_BARRIER_SIZE =
      kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE_RAW =
      SMEM_META_SIZE + SMEM_A_SIZE + SMEM_RESIDUAL_META_SIZE +
      SMEM_RESIDUAL_B_SIZE + SMEM_B_SIZE + SMEM_D_SIZE + SMEM_BARRIER_SIZE +
      SMEM_DENSE_SIZE;
  static constexpr uint32_t SMEM_SIZE =
      ceil_div(SMEM_SIZE_RAW, uint32_t(16)) * 16;
  static_assert(SMEM_SIZE <= 232448);

  static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_M, BLOCK_M);
  static constexpr uint32_t GRID_DIM_Y = ceil_div(SHAPE_N, BLOCK_N);
  static constexpr uint32_t kNumTMAThreads = 128;
  static constexpr uint32_t kNumComputeThreadsPerGroup = 128;
  static constexpr uint32_t kNumComputeThreads =
      kNumComputeThreadsPerGroup * groups;

  static_assert(SHAPE_N % 8 == 0);
  static_assert(SHAPE_M >= BLOCK_M && SHAPE_M % BLOCK_M == 0);
  static_assert(SHAPE_N >= BLOCK_N && SHAPE_N % BLOCK_N == 0);
  static_assert(SHAPE_K >= BLOCK_K && SHAPE_K % BLOCK_K == 0);
  static_assert(SHAPE_M % (BLOCK_M * kNumTMAMulticast) == 0 &&
                GRID_DIM_X * GRID_DIM_Y % kNumTMAMulticast == 0);
  static_assert(BLOCK_M >= MMA_M && BLOCK_M % MMA_M == 0);
};

template <typename Config>
__global__ void wgspmm(
    const half* __restrict__ dense, int n_reserve,
    const uint16_t* __restrict__ reserve, int residual_max,
    const uint32_t* __restrict__ residual, int nnz_max,
    const uint32_t* __restrict__ row, const uint32_t* __restrict__ col_val,
    const __grid_constant__ CUtensorMap tensor_map_meta,
    const __grid_constant__ CUtensorMap tensor_map_a,
    const __grid_constant__ CUtensorMap tensor_map_residual_meta,
    const __grid_constant__ CUtensorMap tensor_map_residual_b,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_d) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_meta));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(
        &tensor_map_residual_meta));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_residual_b));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  static_assert(Config::SMEM_D_SIZE % 1024 == 0);
  static_assert((Config::SMEM_D_SIZE + Config::SMEM_A_SIZE) % 1024 == 0);

#define DEFINE_SMEM_PTR(type, ident, start_addr, size_per_stage)           \
  type* ident[Config::kNumStages];                                         \
  _Pragma("unroll") for (int i = 0; i < Config::kNumStages; i++) {         \
    ident[i] = reinterpret_cast<type*>(start_addr + i * (size_per_stage)); \
  }                                                                        \
  start_addr += Config::kNumStages * (size_per_stage);

  auto smem_d = reinterpret_cast<half*>(smem_buffer);
  auto offset = reinterpret_cast<uint8_t*>(smem_d) + Config::SMEM_D_SIZE;
  DEFINE_SMEM_PTR(half, smem_a, offset, Config::SMEM_A_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(half, smem_b, offset, Config::SMEM_B_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(half, smem_residual_b, offset,
                  Config::SMEM_RESIDUAL_B_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(uint32_t, smem_meta, offset, Config::SMEM_META_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(uint32_t, smem_residual_meta, offset,
                  Config::SMEM_RESIDUAL_META_SIZE_PER_STAGE)
  Barrier* barriers = reinterpret_cast<Barrier*>(offset);
  Barrier* full_barriers[Config::kNumStages * Config::SMEM_BARRIER_COUNT];
  Barrier* empty_barriers[Config::kNumStages * Config::SMEM_BARRIER_COUNT];
#pragma unroll
  for (int i = 0; i < Config::kNumStages * Config::SMEM_BARRIER_COUNT; i++) {
    full_barriers[i] = barriers++;
  }
  for (int i = 0; i < Config::kNumStages * Config::SMEM_BARRIER_COUNT; i++) {
    empty_barriers[i] = barriers++;
  }
  offset = reinterpret_cast<uint8_t*>(barriers);
  DEFINE_SMEM_PTR(half, smem_dense, offset, Config::SMEM_DENSE_SIZE_PER_STAGE);
  auto smem_residual_a = reinterpret_cast<half*>(offset);
  offset += Config::BLOCK_M * Config::BLOCK_K_HALF / 2 * sizeof(half);
  DEFINE_SMEM_PTR(uint16_t, smem_reserve, offset,
                  Config::BLOCK_M / 4 * n_reserve * sizeof(uint16_t));
  DEFINE_SMEM_PTR(uint32_t, smem_residual, offset,
                  residual_max * sizeof(uint32_t))

  // Initialize barriers
  static_assert(Config::kNumTMAMulticast <= 32, "Too many TMA multicast");
  if (threadIdx.x == Config::kNumComputeThreads) {
#pragma unroll
    for (int i = 0; i < Config::kNumStages * Config::SMEM_BARRIER_COUNT; i++) {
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
          auto _full_barrier = reinterpret_cast<uint64_t*>(&full_barrier);
          auto k_block_idx = k_iter * Config::kNumStages + s;
          auto block_idx =
              m_block_idx * Config::SHAPE_K / Config::BLOCK_K + k_block_idx;

          tma_copy_2d(&tensor_map_meta, _full_barrier, smem_meta[s],
                      k_block_idx * Config::BLOCK_K / 16,
                      m_block_idx * Config::BLOCK_M / 2);
          tma_copy_2d(&tensor_map_a, _full_barrier, smem_a[s],
                      k_block_idx * Config::BLOCK_K_HALF,
                      m_block_idx * Config::BLOCK_M);
          tma_copy_2d(&tensor_map_residual_meta, _full_barrier,
                      smem_residual_meta[s], k_block_idx * Config::BLOCK_K / 32,
                      m_block_idx * Config::BLOCK_M / 2);
          tma_copy_3d<Config::kNumTMAMulticast>(
              &tensor_map_residual_b, _full_barrier, smem_residual_b[s],
              n_block_idx * Config::BLOCK_N, 2,
              k_block_idx * Config::BLOCK_K / 4);
          tma_copy_2d<Config::kNumTMAMulticast>(
              &tensor_map_b, _full_barrier, smem_b[s],
              n_block_idx * Config::BLOCK_N, k_block_idx * Config::BLOCK_K);

          cute::SM90_BULK_COPY_G2S::copy(
              reserve + Config::BLOCK_M / 4 * n_reserve * block_idx,
              _full_barrier, smem_reserve[s],
              Config::BLOCK_M / 4 * n_reserve * sizeof(uint16_t));
          cute::SM90_BULK_COPY_G2S::copy(residual + residual_max * block_idx,
                                         _full_barrier, smem_residual[s],
                                         residual_max * sizeof(uint32_t));

          for (size_t i = 0; i < Config::BLOCK_M / 16; i++) {
            cute::SM90_BULK_COPY_G2S::copy(dense + i * Config::BLOCK_N,
                                           _full_barrier,
                                           smem_dense[s] + i * Config::BLOCK_N,
                                           Config::BLOCK_N * sizeof(half));
          }

          full_barrier.arrive_and_expect_tx(
              Config::SMEM_META_SIZE_PER_STAGE + Config::SMEM_A_SIZE_PER_STAGE +
              Config::SMEM_RESIDUAL_META_SIZE_PER_STAGE +
              Config::SMEM_RESIDUAL_B_SIZE_PER_STAGE +
              Config::SMEM_B_SIZE_PER_STAGE +
              Config::SMEM_DENSE_SIZE_PER_STAGE / 16 +
              Config::BLOCK_M / 4 * n_reserve * sizeof(uint16_t) +
              residual_max * sizeof(uint32_t));
        }

//         // Wait unaligned cases
// #pragma unroll
//         for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
//           empty_barriers[s]->wait((k_iter + 1) & 1);
//           full_barriers[s]->arrive();
//         }
      });

      // To safely deconstruct distributed shared barriers, we need another
      // round of empty waits
      if constexpr (Config::kNumTMAMulticast > 1) {
#pragma unroll
        for (uint32_t s = 0; s < Config::kNumStages; s++) {
          empty_barriers[s]->wait(1);
        }
      }
    }


// if (threadIdx.x >= Config::kNumComputeThreads) {
//   // auto row_idx = m_block_idx * Config::BLOCK_M + threadIdx.x -
//   //                Config::kNumComputeThreads;
//   // auto start = row[row_idx];
//   // auto end = row[row_idx + 1];

//   // TMA warpgroup
//   launch_k_iterations([&](int k_iter, auto type) {
//     constexpr bool kHasDivisibleStages =
//         std::is_same_v<decltype(type), DivisibleK>;
//     constexpr int kNumInnerStages =
//         kHasDivisibleStages
//             ? Config::kNumStages
//             : (Config::SHAPE_K % Config::kFullKOfAllStages) / Config::BLOCK_K;
//     static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

// #pragma unroll
//     for (uint32_t s = 0; s < kNumInnerStages; s++) {
//       // size_t wid = (threadIdx.x - Config::kNumComputeThreads) / 32;
//       auto k_block_idx = k_iter * Config::kNumStages + s;
//       auto& full_barrier = *full_barriers[s];
//       auto _full_barrier = reinterpret_cast<uint64_t*>(&full_barrier);
//       auto& empty_barrier = *empty_barriers[s];
//       auto _empty_barrier = reinterpret_cast<uint64_t*>(&empty_barrier);

//       // if (threadIdx.x == Config::kNumComputeThreads) {
//       //   empty_barriers[s]->wait((k_iter + 1) & 1);
//       // }
//       // if (threadIdx.x % 32 == 0) {
//       if (threadIdx.x == Config::kNumComputeThreads) {
//         empty_barrier.wait((k_iter + 1) & 1);
//       }

//       // if (threadIdx.x % 32 == 0) {
//       // if (threadIdx.x == Config::kNumComputeThreads) {
//       //   for(size_t i=0; i < Config::BLOCK_M / 4; i++) {
//       //     cute::SM90_BULK_COPY_G2S::copy(dense + (wid * Config::BLOCK_M / 4 + i) * Config::BLOCK_N,
//       //       _full_barrier, smem_dense[s] + (wid * Config::BLOCK_M / 4 + i) * Config::BLOCK_N,
//       //       Config::BLOCK_N * sizeof(half));
//       //   }
//       // }


//       // uint16_t col = threadIdx.x - Config::kNumComputeThreads;
//       // if (start + k_block_idx < end) {
//       //   col = col_val[start + k_block_idx] >> 16;
//       // }
//       // smem_dense[s][threadIdx.x - Config::kNumComputeThreads] = col;

//       // for (int i = 0; i < 4; i++) {
//       //   _cp_async<16>(
//       //       reinterpret_cast<uint64_t*>(
//       //           smem_dense[s] +
//       //           (threadIdx.x - Config::kNumComputeThreads) * Config::BLOCK_N +
//       //           i * 8),
//       //       reinterpret_cast<const uint64_t*>(dense + col * Config::BLOCK_N +
//       //                                         i * 8));
//       // }
//       // _cp_async_group_commit();

//       if (threadIdx.x == Config::kNumComputeThreads) {
//         auto block_idx =
//             m_block_idx * Config::SHAPE_K / Config::BLOCK_K + k_block_idx;

//         tma_copy_2d(&tensor_map_meta, _full_barrier, smem_meta[s],
//                     k_block_idx * Config::BLOCK_K / 16,
//                     m_block_idx * Config::BLOCK_M / 2);
//         tma_copy_2d(&tensor_map_a, _full_barrier, smem_a[s],
//                     k_block_idx * Config::BLOCK_K_HALF,
//                     m_block_idx * Config::BLOCK_M);
//         tma_copy_2d(&tensor_map_residual_meta, _full_barrier,
//                     smem_residual_meta[s], k_block_idx * Config::BLOCK_K / 32,
//                     m_block_idx * Config::BLOCK_M / 2);
//         tma_copy_3d<Config::kNumTMAMulticast>(
//             &tensor_map_residual_b, _full_barrier, smem_residual_b[s],
//             n_block_idx * Config::BLOCK_N, 2,
//             k_block_idx * Config::BLOCK_K / 4);
//         tma_copy_2d<Config::kNumTMAMulticast>(
//             &tensor_map_b, _full_barrier, smem_b[s],
//             n_block_idx * Config::BLOCK_N, k_block_idx * Config::BLOCK_K);

//         cute::SM90_BULK_COPY_G2S::copy(
//             reserve + Config::BLOCK_M / 4 * n_reserve * block_idx,
//             _full_barrier, smem_reserve[s],
//             Config::BLOCK_M / 4 * n_reserve * sizeof(uint16_t));
//         cute::SM90_BULK_COPY_G2S::copy(residual + residual_max * block_idx,
//                                        _full_barrier, smem_residual[s],
//                                        residual_max * sizeof(uint32_t));

//         for(size_t i=0; i < Config::BLOCK_M / 16; i++) {
//           cute::SM90_BULK_COPY_G2S::copy(dense +  i * Config::BLOCK_N,
//             _full_barrier, smem_dense[s] + i * Config::BLOCK_N,
//             Config::BLOCK_N * sizeof(half));
//         }
//       }

//       if (threadIdx.x == Config::kNumComputeThreads) {
//         full_barrier.arrive_and_expect_tx(
//             Config::SMEM_META_SIZE_PER_STAGE + Config::SMEM_A_SIZE_PER_STAGE +
//             Config::SMEM_RESIDUAL_META_SIZE_PER_STAGE +
//             Config::SMEM_RESIDUAL_B_SIZE_PER_STAGE +
//             Config::SMEM_B_SIZE_PER_STAGE + 
//             Config::SMEM_DENSE_SIZE_PER_STAGE / 16 +
//             Config::BLOCK_M / 4 * n_reserve * sizeof(uint16_t) +
//             residual_max * sizeof(uint32_t));
//       }
//       // else if (threadIdx.x % 32 == 0)
//       // {
//       //   full_barrier.arrive_and_expect_tx(
//       //     Config::SMEM_DENSE_SIZE_PER_STAGE / 4);
//       // }
//     }
//   });
  } else {
    // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
    const auto math_wg_idx = __shfl_sync(
        0xffffffff, threadIdx.x / Config::kNumComputeThreadsPerGroup, 0);

    constexpr uint32_t ITER = ceil_div(Config::SHAPE_K, Config::BLOCK_K);
    constexpr uint32_t X = 3;

    auto row_idx = m_block_idx * Config::BLOCK_M + warp_idx * 16 + lane_idx / 4;
    uint32_t start[2] = {row[row_idx], row[row_idx + 8]};
    uint32_t end[2] = {row[row_idx + 1], row[row_idx + 9]};
    uint32_t num[2] = {(end[0] - start[0]) / ITER, (end[1] - start[1]) / ITER};
    int cnt[2] = {end[0] - start[0] - num[0] * ITER,
                  end[1] - start[1] - num[1] * ITER};
    half sparse[2][X] = {};
    half2 dense2[2][X][Config::BLOCK_N / 8] = {};

    // Compute warpgroup
    float accum[Config::kNumAccum] = {};
    half haccum[Config::kNumAccum] = {};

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

      constexpr int NUM_MMA = Config::BLOCK_K / Config::MMA_K;

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        // #pragma unroll
        //         for (int i = 0; i < 2; i++) {
        //           auto _num = cnt[i]-- > 0 ? num[i] + 1 : num[i];
        // #pragma unroll
        //           for (int j = 0; j < X; j++) {
        //             if (j == _num)
        //               break;
        //             auto x = col_val[start[i]++];
        //             uint16_t col = x >> 16;
        //             sparse[i][j] = __ushort_as_half(x & 0xffff);
        //             auto _dense = reinterpret_cast<const half2*>(
        //                 dense + col * Config::SHAPE_N + n_block_idx * Config::BLOCK_N +
        //                 lane_idx % 4 * 2);
        // #pragma unroll
        //             for (int n_idx = 0; n_idx < Config::BLOCK_N / 8; n_idx++) {
        //               dense2[i][j][n_idx] = *(_dense + 4 * n_idx);
        //             }
        //           }
        //         }

        // #pragma unroll
        //         for (int i = 0; i < 2; i++) {
        //           auto _num = cnt[i] >= 0 ? num[i] + 1 : num[i];
        // #pragma unroll
        //           for (int j = 0; j < X; j++) {
        //             if (j == _num)
        //               break;
        // #pragma unroll
        //             for (int n_idx = 0; n_idx < Config::BLOCK_N / 8; n_idx++) {
        //               haccum[n_idx * 4 + i * 2] += sparse[i][j] * dense2[i][j][n_idx].x;
        //               haccum[n_idx * 4 + i * 2 + 1] +=
        //                   sparse[i][j] * dense2[i][j][n_idx].y;
        //             }
        //           }
        //         }

        //         cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        //         // reset smem
        //         auto _smem_residual_a = reinterpret_cast<uint32_t*>(smem_residual_a);
        //         for (int i = threadIdx.x; i < Config::BLOCK_M * Config::BLOCK_K / 8;
        //              i += Config::kNumComputeThreads) {
        //           _smem_residual_a[i] = 0;
        //         }
        //         // reserve
        //         auto start_row_idx = threadIdx.x / 8 * 4;
        //         for (int i = 0; i < n_reserve / 16; i++) {
        //           auto reserve = *(reinterpret_cast<uint32_t*>(smem_reserve[s]) +
        //                            threadIdx.x * (n_reserve / 16) + i);
        //           for (int j = 0; j < 2; j++) {
        //             /*
        //              * | 15 | 14 .. 7 | 6 .. 0 |
        //              * | en | src     | dst    |
        //              */
        //             uint16_t zone = (reserve >> 16 * j) & 0xffff;
        //             if (zone) {
        //               uint8_t dst = zone & 0x7f;
        //               uint8_t src = (zone >> 7) & 0xff;
        //               auto ptr = smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_128B>(
        //                   smem_a[s], start_row_idx * Config::BLOCK_K_HALF + src);
        //               *smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_64B>(
        //                   smem_residual_a, start_row_idx * Config::BLOCK_K / 4 + dst) =
        //                   *ptr;
        //               // smem_residual_a[row_idx * Config::BLOCK_K / 4 + dst] = *ptr;
        //               *ptr = __ushort_as_half(0);  // TODO 0
        //             }
        //           }
        //         }

        //         // residual
        //         for (int i = threadIdx.x; i < residual_max;
        //              i += Config::kNumComputeThreads) {
        //           auto idx_val = *(smem_residual[s] + i);
        //           if (!idx_val)
        //             break;
        //           *smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_64B>(smem_residual_a,
        //                                                              idx_val >> 16) =
        //               __ushort_as_half(idx_val & 0xffff);
        //           // smem_residual_a[idx_val >> 16] = __ushort_as_half(idx_val & 0xffff);
        //         }

        //         cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        //         // Load sparse matrix metadata
        //         uint32_t meta[NUM_MMA] = {};
        // #pragma unroll
        //         for (int k = 0; k < NUM_MMA; k++) {
        //           if (threadIdx.x % 4 < 2) {
        //             meta[k] = load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
        //                 smem_meta[s], threadIdx.x / 4 * 8 + 2 * k + (threadIdx.x & 1));
        //           }
        //         }
        //         // MMA
        // #pragma unroll
        //         for (int i = 0; i < Config::kNumAccum; i++) {
        //           warpgroup_fence_operand(accum[i]);
        //         }
        //         warpgroup_arrive();
        // #pragma unroll
        //         for (int k = 0; k < NUM_MMA; k++) {
        //           auto desc_a = make_smem_desc(
        //               smem_a[s] + math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF +
        //                   k * Config::MMA_K / 2,
        //               1);
        //           auto desc_b = make_smem_desc(
        //               smem_b[s] + k * Config::MMA_K * Config::MMA_N, 2, 0, 512);
        //           wgmma<Config>(desc_a, desc_b, accum, meta[k]);
        //         }
        //         warpgroup_commit_batch();
        // #pragma unroll
        //         for (int i = 0; i < Config::kNumAccum; i++) {
        //           warpgroup_fence_operand(accum[i]);
        //         }
        //         warpgroup_wait<0>();

        //         // residual meta
        //         uint32_t residual_meta[NUM_MMA / 2] = {};
        // #pragma unroll
        //         for (int k = 0; k < NUM_MMA / 2; k++) {
        //           if (threadIdx.x % 4 < 2) {
        //             residual_meta[k] =
        //                 load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_NONE>(
        //                     smem_residual_meta[s],
        //                     threadIdx.x / 4 * 4 + 2 * k + (threadIdx.x & 1));
        //           }
        //         }
        //         // residual MMA
        //         // TODO remove residual mma fence ?
        // #pragma unroll
        //         for (int i = 0; i < Config::kNumAccum; i++) {
        //           warpgroup_fence_operand(accum[i]);
        //         }
        //         warpgroup_arrive();
        // #pragma unroll
        //         for (int k = 0; k < NUM_MMA / 2; k++) {
        //           auto desc_a = make_smem_desc(
        //               smem_residual_a +
        //                   math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF / 2 +
        //                   k * Config::MMA_K / 2,
        //               2, 0, 512);
        //           auto desc_b = make_smem_desc(
        //               smem_residual_b[s] + k * Config::MMA_K * Config::MMA_N, 2, 0,
        //               512);
        //           wgmma<Config>(desc_a, desc_b, accum, residual_meta[k]);
        //         }
        //         warpgroup_commit_batch();
        // #pragma unroll
        //         for (int i = 0; i < Config::kNumAccum; i++) {
        //           warpgroup_fence_operand(accum[i]);
        //         }
        //         warpgroup_wait<0>();

        empty_barrier_arrive(s);
      }

// Wait unaligned cases
#pragma unroll
      for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
        full_barriers[s]->wait(k_iter & 1);
        empty_barrier_arrive(s);
      }
    });

#pragma unroll
    for (int i = 0; i < Config::kNumAccum; i++) {
      accum[i] += __half2float(haccum[i]);
    }

    // Write back to shared memory using STSM
    static_assert(Config::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
#pragma unroll
    for (auto i = 0; i < Config::kNumAccum / 8; ++i) {
      SM90_U32x4_STSM_N<half2>::copy(
          __float22half2_rn({accum[i * 8 + 0], accum[i * 8 + 1]}),
          __float22half2_rn({accum[i * 8 + 2], accum[i * 8 + 3]}),
          __float22half2_rn({accum[i * 8 + 4], accum[i * 8 + 5]}),
          __float22half2_rn({accum[i * 8 + 6], accum[i * 8 + 7]}),
          smem_d + (warp_idx * 16 + lane_idx % 16) * Config::BLOCK_N + i * 16 +
              8 * (lane_idx / 16));
    }
    if constexpr (Config::kNumAccum % 8 != 0) {
      SM90_U32x2_STSM_N<half2>::copy(
          __float22half2_rn({accum[Config::kNumAccum / 8 * 8 + 0],
                             accum[Config::kNumAccum / 8 * 8 + 1]}),
          __float22half2_rn({accum[Config::kNumAccum / 8 * 8 + 2],
                             accum[Config::kNumAccum / 8 * 8 + 3]}),
          smem_d + (warp_idx * 16 + lane_idx % 16) * Config::BLOCK_N +
              Config::kNumAccum / 8 * 16);
    }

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
          uint32_t multicast, uint32_t groups>
void wgspmm(uint32_t* metas, half* values, int n_reserve, uint16_t* reserve,
            int residual_max, uint32_t* residual_metas, uint32_t* residual,
            int nnz_max, uint32_t* row, uint32_t* col_val, half* dense,
            half* output) {
  using Config = WGSpMMConfig<m, n, k, N, stages, multicast, groups>;

  // tensor map
  auto tma_meta_desc = make_2d_tma_desc(
      metas, Layout::RowMajor, m / 2, k / 16, Config::BLOCK_M / 2,
      Config::BLOCK_K / 16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);
  auto tma_a_desc = make_2d_tma_desc(
      values, Layout::RowMajor, m, k / 2, Config::BLOCK_M, Config::BLOCK_K_HALF,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_residual_meta_desc = make_2d_tma_desc(
      residual_metas, Layout::RowMajor, m / 2, k / 32, Config::BLOCK_M / 2,
      Config::BLOCK_K / 32,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);  // TODO 32B
  auto tma_residual_b_desc = make_3d_tma_desc(
      dense, n, 4, k / 4, Config::BLOCK_N, 2, Config::BLOCK_K / 4,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B);
  auto tma_b_desc = make_2d_tma_desc(
      dense, Layout::RowMajor, k, n, Config::BLOCK_K, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B);
  auto tma_d_desc = make_2d_tma_desc(
      output, Layout::RowMajor, m, n, Config::BLOCK_M, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  int smem_size =
      Config::SMEM_SIZE +
      Config::kNumStages *
          (Config::BLOCK_M / 4 * n_reserve * sizeof(uint16_t)  // reserve
           + residual_max * sizeof(uint32_t)                   // residual
           ) +
      Config::BLOCK_M * Config::BLOCK_K / 4 * sizeof(half);  // residual mma
  CHECK(smem_size <= 232448);

  auto kernel = wgspmm<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // Cluster launch
  cudaLaunchConfig_t config;
  config.gridDim = grid_dim;
  config.blockDim = block_dim;
  config.dynamicSmemBytes = smem_size;
  config.stream = nullptr;

  // Clusters for TMA multicast
  // NOTES: `>= 4` cluster size will cause performance degradation
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {multicast, 1, 1};
  config.attrs = &attr;
  config.numAttrs = 1;

  // Launch
  CUDA_CALL(cudaLaunchKernelEx(&config, kernel, dense, n_reserve, reserve,
                               residual_max, residual, nnz_max, row, col_val,
                               tma_meta_desc, tma_a_desc,
                               tma_residual_meta_desc, tma_residual_b_desc,
                               tma_b_desc, tma_d_desc););
  CUDA_CALL(cudaDeviceSynchronize());
}

template <uint32_t m, uint32_t n, uint32_t k, uint32_t N, uint32_t stages,
          uint32_t multicast, uint32_t groups>
class WGSpmm {
 public:
  SPC::Matrix& output_matrix;
  SPC::CudaSparseMatrix<float>* sparse_matrix_gpu;
  SPC::CudaMatrix<half>* dense_matrix_gpu;
  SPC::CudaMatrix<half>* output_matrix_gpu;

  WGSpmm(SPC::SparseMatrix& a, SPC::Matrix& b, SPC::Matrix& c, int n_reserve,
         int block_m = 64 * groups)
      : output_matrix(c) {
    CHECK(n_reserve >= 16 && n_reserve % 16 == 0);
    a.Preprocess(n_reserve, block_m);
    printf("%d %d\n", a.nnz_max, a.residual_max);
    sparse_matrix_gpu = new SPC::CudaSparseMatrix<float>(a);
    dense_matrix_gpu = new SPC::CudaMatrix<half>(b);
    output_matrix_gpu = new SPC::CudaMatrix<half>(output_matrix);
  }
  ~WGSpmm() {
    delete sparse_matrix_gpu;
    delete dense_matrix_gpu;
    delete output_matrix_gpu;
  }
  void call() {
    wgspmm<m, n, k, n, stages, multicast, groups>(
        sparse_matrix_gpu->metas, sparse_matrix_gpu->values,
        sparse_matrix_gpu->n_reserve, sparse_matrix_gpu->reserve,
        sparse_matrix_gpu->residual_max, sparse_matrix_gpu->residual_metas,
        sparse_matrix_gpu->residual, sparse_matrix_gpu->nnz_max,
        sparse_matrix_gpu->row, sparse_matrix_gpu->col_val,
        dense_matrix_gpu->Values(), output_matrix_gpu->Values());
  }
  void result() { output_matrix.InitFromCudaMatrix(*output_matrix_gpu); }
};

#endif  // __WGSPMM_H__