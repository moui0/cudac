#ifndef __WGSPMM_H__
#define __WGSPMM_H__

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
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
  static constexpr uint32_t kNumNNZPerIter = 5;

  static constexpr uint32_t SMEM_COL_VAL_SIZE_PER_STAGE =
      kNumNNZPerIter * BLOCK_M * sizeof(uint32_t);
  static constexpr uint32_t SMEM_META_SIZE_PER_STAGE =
      BLOCK_M / 2 * BLOCK_K / 16 * sizeof(uint32_t);
  static constexpr uint32_t SMEM_A_SIZE_PER_STAGE =
      BLOCK_M * BLOCK_K_HALF * sizeof(half);
  static constexpr uint32_t SMEM_RESIDUAL_META_SIZE_PER_STAGE =
      BLOCK_M / 2 * BLOCK_K / 32 * sizeof(uint32_t);
  static constexpr uint32_t SMEM_RESIDUAL_A_SIZE_PER_STAGE =
      BLOCK_M * BLOCK_K_HALF / 2 * sizeof(half);
  static constexpr uint32_t SMEM_RESIDUAL_B_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K / 2 * sizeof(half);
  static constexpr uint32_t SMEM_B_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K * sizeof(half);
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

  static constexpr uint32_t SMEM_COL_VAL_SIZE =
      kNumStages * SMEM_COL_VAL_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_META_SIZE =
      kNumStages * SMEM_META_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_A_SIZE = kNumStages * SMEM_A_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_RESIDUAL_META_SIZE =
      kNumStages * SMEM_RESIDUAL_META_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_RESIDUAL_A_SIZE =
      kNumStages * SMEM_RESIDUAL_A_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_RESIDUAL_B_SIZE =
      kNumStages * SMEM_RESIDUAL_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_B_SIZE = kNumStages * SMEM_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(half);
  static constexpr uint32_t SMEM_BARRIER_SIZE =
      kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE_RAW =
      SMEM_COL_VAL_SIZE + SMEM_META_SIZE + SMEM_A_SIZE +
      SMEM_RESIDUAL_META_SIZE + SMEM_RESIDUAL_A_SIZE + SMEM_RESIDUAL_B_SIZE +
      SMEM_B_SIZE + SMEM_D_SIZE + SMEM_BARRIER_SIZE;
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
    const half* __restrict__ zero, const half* __restrict__ dense, int n_head,
    int n_follow, const uint32_t* __restrict__ reserve, int nnz_max,
    const uint32_t* __restrict__ col_val,
    const __grid_constant__ CUtensorMap tensor_map_col_val,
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
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_col_val));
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
  DEFINE_SMEM_PTR(half, smem_residual_a, offset,
                  Config::SMEM_RESIDUAL_A_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(uint32_t, smem_meta, offset, Config::SMEM_META_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(uint32_t, smem_residual_meta, offset,
                  Config::SMEM_RESIDUAL_META_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(uint32_t, smem_col_val, offset,
                  Config::SMEM_COL_VAL_SIZE_PER_STAGE)
  DEFINE_SMEM_PTR(Barrier, full_barriers, offset,
                  Config::SMEM_BARRIER_SIZE_PER_STAGE / 2)
  DEFINE_SMEM_PTR(Barrier, empty_barriers, offset,
                  Config::SMEM_BARRIER_SIZE_PER_STAGE / 2)
  DEFINE_SMEM_PTR(uint32_t, smem_reserve, offset,
                  n_head * (n_follow / 4 + 1) * sizeof(uint32_t))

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
          auto _full_barrier = reinterpret_cast<uint64_t*>(&full_barrier);
          auto k_block_idx = k_iter * Config::kNumStages + s;
          auto block_idx =
              m_block_idx * Config::SHAPE_K / Config::BLOCK_K + k_block_idx;

          tma_copy_2d(&tensor_map_col_val, _full_barrier, smem_col_val[s],
                      m_block_idx * Config::BLOCK_M,
                      (k_block_idx + 1) * Config::kNumNNZPerIter);
          tma_copy_2d(&tensor_map_meta, _full_barrier, smem_meta[s],
                      k_block_idx * Config::BLOCK_K / 16,
                      m_block_idx * Config::BLOCK_M / 2);
          tma_copy_2d(&tensor_map_a, _full_barrier, smem_a[s],
                      k_block_idx * Config::BLOCK_K_HALF,
                      m_block_idx * Config::BLOCK_M);
          tma_copy_2d(&tensor_map_residual_meta, _full_barrier,
                      smem_residual_meta[s], k_block_idx * Config::BLOCK_K / 32,
                      m_block_idx * Config::BLOCK_M / 2);
          cute::SM90_BULK_COPY_G2S::copy(
              zero, _full_barrier, smem_residual_a[s],
              Config::SMEM_RESIDUAL_A_SIZE_PER_STAGE);
          tma_copy_3d<Config::kNumTMAMulticast>(
              &tensor_map_residual_b, _full_barrier, smem_residual_b[s],
              n_block_idx * Config::BLOCK_N, 2,
              k_block_idx * Config::BLOCK_K / 4);
          tma_copy_2d<Config::kNumTMAMulticast>(
              &tensor_map_b, _full_barrier, smem_b[s],
              n_block_idx * Config::BLOCK_N, k_block_idx * Config::BLOCK_K);
          cute::SM90_BULK_COPY_G2S::copy(
              reserve + block_idx * n_head * (n_follow / 4 + 1), _full_barrier,
              smem_reserve[s], n_head * (n_follow / 4 + 1) * sizeof(uint32_t));

          full_barrier.arrive_and_expect_tx(
              Config::SMEM_COL_VAL_SIZE_PER_STAGE +
              Config::SMEM_META_SIZE_PER_STAGE + Config::SMEM_A_SIZE_PER_STAGE +
              Config::SMEM_RESIDUAL_META_SIZE_PER_STAGE +
              Config::SMEM_RESIDUAL_A_SIZE_PER_STAGE +
              Config::SMEM_RESIDUAL_B_SIZE_PER_STAGE +
              Config::SMEM_B_SIZE_PER_STAGE +
              n_head * (n_follow / 4 + 1) * sizeof(uint32_t));
        }

        // Wait unaligned cases
#pragma unroll
        for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
          empty_barriers[s]->wait((k_iter + 1) & 1);
          full_barriers[s]->arrive();
        }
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
  } else {
    // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
    const auto math_wg_idx = __shfl_sync(
        0xffffffff, threadIdx.x / Config::kNumComputeThreadsPerGroup, 0);

    constexpr uint32_t ITER = ceil_div(Config::SHAPE_K, Config::BLOCK_K);

    static_assert(Config::kNumStages == 2);
    half sparse[Config::kNumStages][2][Config::kNumNNZPerIter] = {};
    half2 dense2[Config::kNumStages][2][Config::kNumNNZPerIter]
                [Config::BLOCK_N / 8] = {};

    // prefetch first block from gmem to reg
#pragma unroll
    for (int i = 0; i < 2; i++) {
      auto row_idx =
          m_block_idx * Config::BLOCK_M + warp_idx * 16 + lane_idx / 4 + i * 8;
#pragma unroll
      for (int j = 0; j < Config::kNumNNZPerIter; j++) {
        auto x = col_val[j * Config::SHAPE_M + row_idx];
        uint16_t col = x >> 16;
        sparse[0][i][j] = __ushort_as_half(x & 0xffff);
        auto _dense = reinterpret_cast<const half2*>(
            dense + col * Config::SHAPE_N + n_block_idx * Config::BLOCK_N +
            lane_idx % 4 * 2);
#pragma unroll
        for (int n_idx = 0; n_idx < Config::BLOCK_N / 8; n_idx++) {
          dense2[0][i][j][n_idx] = *(_dense + 4 * n_idx);
        }
      }
    }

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

        // load next block from gmem to reg
#pragma unroll
        for (int i = 0; i < 2; i++) {
          auto row_idx = warp_idx * 16 + lane_idx / 4 + i * 8;
#pragma unroll
          for (int j = 0; j < Config::kNumNNZPerIter; j++) {
            auto x = *(smem_col_val[s] + j * Config::BLOCK_M + row_idx);
            uint16_t col = x >> 16;
            sparse[(s + 1) & 1][i][j] = __ushort_as_half(x & 0xffff);
            auto _dense = reinterpret_cast<const half2*>(
                dense + col * Config::SHAPE_N + n_block_idx * Config::BLOCK_N +
                lane_idx % 4 * 2);
#pragma unroll
            for (int n_idx = 0; n_idx < Config::BLOCK_N / 8; n_idx++) {
              dense2[(s + 1) & 1][i][j][n_idx] = *(_dense + 4 * n_idx);
            }
          }
        }

        // compute this block
#pragma unroll
        for (int i = 0; i < 2; i++) {
#pragma unroll
          for (int j = 0; j < Config::kNumNNZPerIter; j++) {
#pragma unroll
            for (int n_idx = 0; n_idx < Config::BLOCK_N / 8; n_idx++) {
              haccum[n_idx * 4 + i * 2] +=
                  sparse[s & 1][i][j] * dense2[s & 1][i][j][n_idx].x;
              haccum[n_idx * 4 + i * 2 + 1] +=
                  sparse[s & 1][i][j] * dense2[s & 1][i][j][n_idx].y;
            }
          }
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        // reserve
        // TODO n_head = threads / 2
        // TODO n_follow -> n_reserve
        auto _reserve = smem_reserve[s] + threadIdx.x * (n_follow / 4 + 1);
        /*
         * | 15 .. 8 | 7 | 6 .. 0 |
         * | src     |   | dst    |
         */
        uint32_t zone = _reserve[0];
        if (zone) {
          uint16_t src_row = (zone >> 16) / Config::BLOCK_K_HALF;
          uint16_t src_col = (zone >> 16) % Config::BLOCK_K_HALF;
          uint16_t dst_row = (zone & 0x7fff) / (Config::BLOCK_K_HALF / 2);
          uint16_t dst_col = (zone & 0x7fff) % (Config::BLOCK_K_HALF / 2);
          // printf("%d: %x %d %d %d %d\n", threadIdx.x, zone, src_row, src_col,
          //        dst_row, dst_col);
          // if (threadIdx.x % 2 == 0) {
          auto ptr = smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_128B>(
              smem_a[s], zone >> 16);
          *smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_64B>(
              smem_residual_a[s], zone & 0x7fff) = *ptr;
          // if (m_block_idx == 0)
          //   printf("%d: (%d, %d) -> (%d, %d) %f %x\n", threadIdx.x, src_row,
          //          src_col, dst_row, dst_col, __half2float(*ptr), zone);
          *ptr = __ushort_as_half(0);  // TODO 0
          // }
          for (int i = 1; i < (n_follow / 4 + 1); i++) {
            uint32_t zone = _reserve[i];
            for (int j = 0; j < 4; j++) {
              /*
               * | 7 .. 4 | 3 | 2 .. 0 |
               * | src    | en| dst    |
               */
              uint8_t _zone = zone >> 8 * j;
              if (!_zone)
                break;
              uint8_t en = (_zone >> 3) & 1;
              uint8_t src_offset = (_zone >> 4) & 0xf;
              uint8_t dst_offset = _zone & 0x7;

              // col-major
              uint16_t src_idx =
                  src_col * Config::BLOCK_M + src_row + src_offset;
              uint16_t dst_idx =
                  dst_col * Config::BLOCK_M + dst_row + dst_offset;
              // printf("%d: (%d, %d -> %d, %d), (%d, %d -> %d, %d) %x\n",
              //        threadIdx.x, src_row, src_col, src_idx % Config::BLOCK_M,
              //        src_idx / Config::BLOCK_M, dst_row, dst_col,
              //        dst_idx % Config::BLOCK_M, dst_idx / Config::BLOCK_M,
              //        _zone);
              src_row = src_idx % Config::BLOCK_M;
              src_col = src_idx / Config::BLOCK_M;
              dst_row = dst_idx % Config::BLOCK_M;
              dst_col = dst_idx / Config::BLOCK_M;

              if (en) {
                // printf("%d: %x %d %d %d %d\n", threadIdx.x, zone, src_row,
                //        src_col, dst_row, dst_col);
                auto ptr = smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_128B>(
                    smem_a[s], src_row * Config::BLOCK_K_HALF + src_col);
                // if (m_block_idx == 0)
                //   printf("%d: (%d, %d) -> (%d, %d) %f %x\n", threadIdx.x,
                //          src_row, src_col, dst_row, dst_col,
                //          __half2float(*ptr), _zone);
                *smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_64B>(
                    smem_residual_a[s],
                    dst_row * Config::BLOCK_K_HALF / 2 + dst_col) = *ptr;
                *ptr = __ushort_as_half(0);  // TODO 0
              }
            }
          }
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        // Load sparse matrix metadata
        uint32_t meta[NUM_MMA] = {};
#pragma unroll
        for (int k = 0; k < NUM_MMA; k++) {
          if (threadIdx.x % 4 < 2) {
            meta[k] = load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                smem_meta[s], threadIdx.x / 4 * 8 + 2 * k + (threadIdx.x & 1));
          }
        }
        // MMA
#pragma unroll
        for (int i = 0; i < Config::kNumAccum; i++) {
          warpgroup_fence_operand(accum[i]);
        }
        warpgroup_arrive();
#pragma unroll
        for (int k = 0; k < NUM_MMA; k++) {
          auto desc_a = make_smem_desc(
              smem_a[s] + math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF +
                  k * Config::MMA_K / 2,
              1);
          auto desc_b = make_smem_desc(
              smem_b[s] + k * Config::MMA_K * Config::MMA_N, 2, 0, 512);
          wgmma<Config>(desc_a, desc_b, accum, meta[k]);
        }
        warpgroup_commit_batch();
#pragma unroll
        for (int i = 0; i < Config::kNumAccum; i++) {
          warpgroup_fence_operand(accum[i]);
        }
        warpgroup_wait<0>();

        // residual meta
        uint32_t residual_meta[NUM_MMA / 2] = {};
#pragma unroll
        for (int k = 0; k < NUM_MMA / 2; k++) {
          if (threadIdx.x % 4 < 2) {
            residual_meta[k] =
                load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_NONE>(
                    smem_residual_meta[s],
                    threadIdx.x / 4 * 4 + 2 * k + (threadIdx.x & 1));
          }
        }
        // residual MMA
        // TODO remove residual mma fence ?
#pragma unroll
        for (int i = 0; i < Config::kNumAccum; i++) {
          warpgroup_fence_operand(accum[i]);
        }
        warpgroup_arrive();
#pragma unroll
        for (int k = 0; k < NUM_MMA / 2; k++) {
          auto desc_a = make_smem_desc(
              smem_residual_a[s] +
                  math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF / 2 +
                  k * Config::MMA_K / 2,
              2, 0, 512);
          auto desc_b = make_smem_desc(
              smem_residual_b[s] + k * Config::MMA_K * Config::MMA_N, 2, 0,
              512);
          wgmma<Config>(desc_a, desc_b, accum, residual_meta[k]);
        }
        warpgroup_commit_batch();
#pragma unroll
        for (int i = 0; i < Config::kNumAccum; i++) {
          warpgroup_fence_operand(accum[i]);
        }
        warpgroup_wait<0>();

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
void wgspmm(half* zero, uint32_t* metas, half* values, int n_head, int n_follow,
            uint32_t* reserve, uint32_t* residual_metas, int nnz_max,
            uint32_t* col_val, half* dense, half* output) {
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
  auto tma_col_val_desc = make_2d_tma_desc(
      col_val, Layout::RowMajor, nnz_max, m, Config::kNumNNZPerIter,
      Config::BLOCK_M, CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  int smem_size =
      Config::SMEM_SIZE + Config::kNumStages * (n_head * (n_follow / 4 + 1) *
                                                sizeof(uint32_t));  // reserve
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
  CUDA_CALL(cudaLaunchKernelEx(
      &config, kernel, zero, dense, n_head, n_follow, reserve, nnz_max, col_val,
      tma_col_val_desc, tma_meta_desc, tma_a_desc, tma_residual_meta_desc,
      tma_residual_b_desc, tma_b_desc, tma_d_desc));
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
  half* zero;

  WGSpmm(SPC::SparseMatrix& a, SPC::Matrix& b, SPC::Matrix& c, int n_head,
         int n_follow, int block_m = 64 * groups, int block_k = 128)
      : output_matrix(c) {
    a.Preprocess(n_head, n_follow, block_m);
    printf("%d\n", a.nnz_max);
    sparse_matrix_gpu = new SPC::CudaSparseMatrix<float>(a);
    dense_matrix_gpu = new SPC::CudaMatrix<half>(b);
    output_matrix_gpu = new SPC::CudaMatrix<half>(output_matrix);
    auto sz = block_m * block_k / 4 * sizeof(half);
    CUDA_CALL(cudaMalloc(&zero, sz));
    CUDA_CALL(cudaMemset(zero, 0, sz));
  }
  ~WGSpmm() {
    delete sparse_matrix_gpu;
    delete dense_matrix_gpu;
    delete output_matrix_gpu;
  }
  void call() {
    wgspmm<m, n, k, n, stages, multicast, groups>(
        zero, sparse_matrix_gpu->metas, sparse_matrix_gpu->values,
        sparse_matrix_gpu->n_head, sparse_matrix_gpu->n_follow,
        sparse_matrix_gpu->reserve, sparse_matrix_gpu->residual_metas,
        sparse_matrix_gpu->nnz_max, sparse_matrix_gpu->col_val,
        dense_matrix_gpu->Values(), output_matrix_gpu->Values());
  }
  void result() { output_matrix.InitFromCudaMatrix(*output_matrix_gpu); }
};

#endif  // __WGSPMM_H__