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
          uint32_t multicast, uint32_t groups, uint32_t reserve,
          uint32_t split_k>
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

  static_assert(BLOCK_N == 8 || BLOCK_N == 16 || BLOCK_N == 32 ||
                BLOCK_N == 64);
  static constexpr CUtensorMapSwizzle B_SWIZZLE =
      BLOCK_N == 8    ? CU_TENSOR_MAP_SWIZZLE_NONE
      : BLOCK_N == 16 ? CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B
      : BLOCK_N == 32 ? CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B
                      : CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B;
  static constexpr uint32_t B_LAYOUT_TYPE =
      B_SWIZZLE == CU_TENSOR_MAP_SWIZZLE_128B  ? 1
      : B_SWIZZLE == CU_TENSOR_MAP_SWIZZLE_64B ? 2
      : B_SWIZZLE == CU_TENSOR_MAP_SWIZZLE_32B ? 3
                                               : 0;
  static constexpr uint32_t B_STRIDE_OFFSET =
      B_SWIZZLE == CU_TENSOR_MAP_SWIZZLE_128B  ? 1024
      : B_SWIZZLE == CU_TENSOR_MAP_SWIZZLE_64B ? 512
      : B_SWIZZLE == CU_TENSOR_MAP_SWIZZLE_32B ? 256
                                               : 128;

  static constexpr uint32_t kNumMMA = BLOCK_K / MMA_K;

  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = multicast;

  static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_M, BLOCK_M);
  static constexpr uint32_t GRID_DIM_Y = ceil_div(SHAPE_N, BLOCK_N);
  static constexpr uint32_t kNumTMAThreads = 128;
  static constexpr uint32_t kNumComputeThreadsPerGroup = 128;
  static constexpr uint32_t kNumComputeWarpGroups = groups;
  static constexpr uint32_t kNumComputeThreads =
      kNumComputeThreadsPerGroup * groups;

  static constexpr uint32_t SplitK = split_k;
  static constexpr uint32_t kNumKBlocks = SHAPE_K / BLOCK_K;
  // Divide `kNumKBlocks` as evenly as possible into `split_k` parts
  static constexpr uint32_t kNumKAvgBlocks2 = kNumKBlocks / split_k;
  static constexpr uint32_t kNumKAvgBlocks1 = kNumKAvgBlocks2 + 1;
  static constexpr uint32_t kNumKAvgBlocks1Cnt = kNumKBlocks % split_k;
  static constexpr uint32_t kNumKAvgBlocks2Cnt = split_k - kNumKAvgBlocks1Cnt;
  static_assert(kNumKAvgBlocks2 * kNumKAvgBlocks2Cnt +
                    kNumKAvgBlocks1 * kNumKAvgBlocks1Cnt ==
                kNumKBlocks);

  static constexpr uint32_t kNumIterations1 =
      ceil_div(kNumKAvgBlocks1, kNumStages);
  static constexpr uint32_t kNumIterations2 =
      ceil_div(kNumKAvgBlocks2, kNumStages);

  static constexpr uint32_t kNumAccum = MMA_M * MMA_N / 128;
  static constexpr uint32_t kNumNNZPerIter = 1;
  static constexpr uint32_t kNumHeads = kNumComputeThreads / 2;
  static constexpr uint32_t kNumReserve = reserve;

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
  static constexpr uint32_t SMEM_RESERVE_SIZE_PER_STAGE =
      kNumHeads * kNumReserve * sizeof(uint32_t);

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
  static constexpr uint32_t SMEM_RESERVE_SIZE =
      kNumStages * SMEM_RESERVE_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE_RAW =
      SMEM_COL_VAL_SIZE + SMEM_META_SIZE + SMEM_A_SIZE +
      SMEM_RESIDUAL_META_SIZE + SMEM_RESIDUAL_A_SIZE + SMEM_RESIDUAL_B_SIZE +
      SMEM_B_SIZE + SMEM_D_SIZE + SMEM_BARRIER_SIZE + SMEM_RESERVE_SIZE;
  static constexpr uint32_t SMEM_SIZE =
      ceil_div(SMEM_SIZE_RAW, uint32_t(16)) * 16;
  static_assert(SMEM_SIZE <= 232448);

  static_assert(SHAPE_N % 8 == 0);
  static_assert(SHAPE_M >= BLOCK_M && SHAPE_M % BLOCK_M == 0);
  static_assert(SHAPE_N >= BLOCK_N && SHAPE_N % BLOCK_N == 0);
  static_assert(SHAPE_K >= BLOCK_K && SHAPE_K % BLOCK_K == 0);
  static_assert(SHAPE_M % (BLOCK_M * kNumTMAMulticast) == 0 &&
                GRID_DIM_X * GRID_DIM_Y % kNumTMAMulticast == 0);
  static_assert(BLOCK_M >= MMA_M && BLOCK_M % MMA_M == 0);
};

template <typename Config>
__cluster_dims__(Config::kNumTMAMulticast, 1, 1) __global__ void wgspmm_kernel(
    const half* __restrict__ zero, const half* __restrict__ dense,
    const uint32_t* __restrict__ reserve, int nnz_max,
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
                  Config::SMEM_RESERVE_SIZE_PER_STAGE)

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

  // Block scheduler
  uint32_t m_block_idx = blockIdx.x, n_block_idx = blockIdx.y;
  auto scheduler = Scheduler<Config::SHAPE_M, Config::BLOCK_M, Config::BLOCK_N,
                             Config::kNumTMAMulticast>(Config::SHAPE_N);
  scheduler.get_swizzled_block_idx(m_block_idx, n_block_idx);

  uint32_t kNumIterations = 0;
  uint32_t k_block_idx_start = 0;
  uint32_t bound = 0;
  if (blockIdx.z < Config::kNumKAvgBlocks1Cnt) {
    kNumIterations = Config::kNumIterations1;
    k_block_idx_start = blockIdx.z * Config::kNumKAvgBlocks1;
    bound = Config::kNumKAvgBlocks1;
  } else {
    kNumIterations = Config::kNumIterations2;
    k_block_idx_start =
        Config::kNumKAvgBlocks1Cnt * Config::kNumKAvgBlocks1 +
        (blockIdx.z - Config::kNumKAvgBlocks1Cnt) * Config::kNumKAvgBlocks2;
    bound = Config::kNumKAvgBlocks2;
  }

  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      for (uint32_t k_iter = 0; k_iter < kNumIterations; k_iter++) {
#pragma unroll
        for (uint32_t s = 0; s < Config::kNumStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);

          uint32_t k_block_idx = k_iter * Config::kNumStages + s;
          if (k_block_idx < bound) {
            k_block_idx += k_block_idx_start;
            auto& full_barrier = *full_barriers[s];
            auto _full_barrier = reinterpret_cast<uint64_t*>(&full_barrier);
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
                        smem_residual_meta[s],
                        k_block_idx * Config::BLOCK_K / 32,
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

            static_assert(Config::kNumComputeWarpGroups == 2);
            auto block_idx1 =
                2 * m_block_idx * Config::SHAPE_K / Config::BLOCK_K +
                k_block_idx;
            auto block_idx2 =
                (2 * m_block_idx + 1) * Config::SHAPE_K / Config::BLOCK_K +
                k_block_idx;
            cute::SM90_BULK_COPY_G2S::copy(
                reserve +
                    block_idx1 * Config::kNumHeads / 2 * Config::kNumReserve,
                _full_barrier, smem_reserve[s],
                Config::SMEM_RESERVE_SIZE_PER_STAGE / 2);
            cute::SM90_BULK_COPY_G2S::copy(
                reserve +
                    block_idx2 * Config::kNumHeads / 2 * Config::kNumReserve,
                _full_barrier,
                smem_reserve[s] +
                    Config::SMEM_RESERVE_SIZE_PER_STAGE / 2 / sizeof(uint32_t),
                Config::SMEM_RESERVE_SIZE_PER_STAGE / 2);

            full_barrier.arrive_and_expect_tx(
                Config::SMEM_COL_VAL_SIZE_PER_STAGE +
                Config::SMEM_META_SIZE_PER_STAGE +
                Config::SMEM_A_SIZE_PER_STAGE +
                Config::SMEM_RESIDUAL_META_SIZE_PER_STAGE +
                Config::SMEM_RESIDUAL_A_SIZE_PER_STAGE +
                Config::SMEM_RESIDUAL_B_SIZE_PER_STAGE +
                Config::SMEM_B_SIZE_PER_STAGE +
                Config::SMEM_RESERVE_SIZE_PER_STAGE);
          } else {
            full_barriers[s]->arrive();
          }
        }
      }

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

    static_assert(Config::kNumStages > 1);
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
        auto x = col_val[(k_block_idx_start * Config::kNumNNZPerIter + j) *
                             Config::SHAPE_M +
                         row_idx];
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

    for (uint32_t k_iter = 0; k_iter < kNumIterations; k_iter++) {
#pragma unroll
      for (uint32_t s = 0; s < Config::kNumStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        if (k_iter * Config::kNumStages + s < bound) {
          // load next block from gmem to reg
#pragma unroll
          for (int i = 0; i < 2; i++) {
            auto row_idx = warp_idx * 16 + lane_idx / 4 + i * 8;
#pragma unroll
            for (int j = 0; j < Config::kNumNNZPerIter; j++) {
              auto x = *(smem_col_val[s] + j * Config::BLOCK_M + row_idx);
              uint16_t col = x >> 16;
              sparse[(s + 1) % Config::kNumStages][i][j] =
                  __ushort_as_half(x & 0xffff);
              auto _dense = reinterpret_cast<const half2*>(
                  dense + col * Config::SHAPE_N +
                  n_block_idx * Config::BLOCK_N + lane_idx % 4 * 2);
#pragma unroll
              for (int n_idx = 0; n_idx < Config::BLOCK_N / 8; n_idx++) {
                dense2[(s + 1) % Config::kNumStages][i][j][n_idx] =
                    *(_dense + 4 * n_idx);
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

          // reserve
          auto _reserve = smem_reserve[s] +
                          warp_idx / 2 * 32 * Config::kNumReserve +
                          lane_idx * Config::kNumReserve;
          auto _smem_a =
              smem_a[s] + math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF;
          auto _smem_residual_a =
              smem_residual_a[s] +
              math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF / 2;
          /*
           * | 15 .. 8 | 7 | 6 .. 0 |
           * | src     |   | dst    |
           */
          uint32_t zone = _reserve[0];
          uint16_t src_offset = zone >> 16;
          uint16_t dst_offset = zone & 0x7fff;
          if (zone) {
            if (warp_idx % 2 == 0) {
              if ((zone >> 15) & 1) {
                auto ptr = smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_128B>(
                    _smem_a, src_offset);
                *smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_64B>(
                    _smem_residual_a, dst_offset) = *ptr;
                *ptr = 0;
              }

              for (int i = 1; i < Config::kNumReserve; i++) {
                uint32_t zone = _reserve[i];
                for (int j = 0; j < 2; j++) {
                  uint16_t zone_local = (zone >> (16 * j)) & 0xffff;
                  src_offset += ((zone_local >> 4) & 0xf);
                  dst_offset += (zone_local & 0x7);

                  if ((zone_local >> 3) & 1) {
                    auto ptr =
                        smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_128B>(
                            _smem_a, src_offset);
                    *smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_64B>(
                        _smem_residual_a, dst_offset) = *ptr;
                    *ptr = 0;
                  }

                  src_offset += ((zone_local >> 12) & 0xf);
                  dst_offset += ((zone_local >> 8) & 0x7);
                }
              }
            } else {
              for (int i = 1; i < Config::kNumReserve; i++) {
                uint32_t zone = _reserve[i];
                for (int j = 0; j < 2; j++) {
                  uint16_t zone_local = (zone >> (16 * j)) & 0xffff;
                  src_offset +=
                      ((zone_local >> 4) & 0xf) + ((zone_local >> 12) & 0xf);
                  dst_offset += (zone_local & 0x7) + ((zone_local >> 8) & 0x7);

                  if ((zone_local >> 11) & 1) {
                    auto ptr =
                        smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_128B>(
                            _smem_a, src_offset);
                    *smem_ptr_swizzle<half, CU_TENSOR_MAP_SWIZZLE_64B>(
                        _smem_residual_a, dst_offset) = *ptr;
                    *ptr = 0;
                  }
                }
              }
            }
          }

          // Load sparse matrix metadata
          uint32_t meta[Config::kNumMMA] = {};
#pragma unroll
          for (int k = 0; k < Config::kNumMMA; k++) {
            if (threadIdx.x % 4 < 2) {
              meta[k] = load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                  smem_meta[s],
                  threadIdx.x / 4 * 8 + 2 * k + (threadIdx.x & 1));
            }
          }
          // MMA
#pragma unroll
          for (int i = 0; i < Config::kNumAccum; i++) {
            warpgroup_fence_operand(accum[i]);
          }
          warpgroup_arrive();
#pragma unroll
          for (int k = 0; k < Config::kNumMMA; k++) {
            auto desc_a = make_smem_desc(
                smem_a[s] + math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF +
                    k * Config::MMA_K / 2,
                1);
            auto desc_b = make_smem_desc(
                smem_b[s] + k * Config::MMA_K * Config::MMA_N,
                Config::B_LAYOUT_TYPE, 128, Config::B_STRIDE_OFFSET);
            wgmma<Config>(desc_a, desc_b, accum, meta[k]);
          }
          warpgroup_commit_batch();
#pragma unroll
          for (int i = 0; i < Config::kNumAccum; i++) {
            warpgroup_fence_operand(accum[i]);
          }
          warpgroup_wait<0>();

          // residual meta
          uint32_t residual_meta[Config::kNumMMA / 2] = {};
#pragma unroll
          for (int k = 0; k < Config::kNumMMA / 2; k++) {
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
          for (int k = 0; k < Config::kNumMMA / 2; k++) {
            auto desc_a = make_smem_desc(
                smem_residual_a[s] +
                    math_wg_idx * Config::MMA_M * Config::BLOCK_K_HALF / 2 +
                    k * Config::MMA_K / 2,
                2, 0, 512);
            auto desc_b = make_smem_desc(
                smem_residual_b[s] + k * Config::MMA_K * Config::MMA_N,
                Config::B_LAYOUT_TYPE, 128, Config::B_STRIDE_OFFSET);
            wgmma<Config>(desc_a, desc_b, accum, residual_meta[k]);
          }
          warpgroup_commit_batch();
#pragma unroll
          for (int i = 0; i < Config::kNumAccum; i++) {
            warpgroup_fence_operand(accum[i]);
          }
          warpgroup_wait<0>();
        }

        empty_barrier_arrive(s);
      }
    }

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
      cute::SM90_TMA_STORE_2D::copy(
          &tensor_map_d, smem_d, n_block_idx * Config::BLOCK_N,
          blockIdx.z * Config::SHAPE_M + m_block_idx * Config::BLOCK_M);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    __syncwarp();
  }
}

#define ELEMENT_PER_THREADBLOCK 256
#define HALF_PER_128B 8

__global__ static void reduction(half* output, half* reduction_workspace, int m,
                                 int n, int split_k) {
  half* _output = output + ELEMENT_PER_THREADBLOCK * blockIdx.x;
  half* _reduction_workspace =
      reduction_workspace + ELEMENT_PER_THREADBLOCK * blockIdx.x;

  float results[HALF_PER_128B] = {};

  for (int i = 0; i < split_k; i++) {
#pragma unroll
    for (int j = 0; j < HALF_PER_128B; j++) {
      results[j] +=
          __half2float(_reduction_workspace[threadIdx.x * HALF_PER_128B + j]);
    }
    _reduction_workspace += m * n;
  }
#pragma unroll
  for (int j = 0; j < HALF_PER_128B; j++)
    _output[threadIdx.x * HALF_PER_128B + j] = __float2half_rn(results[j]);
}

template <typename Config>
void wgspmm(half* zero, uint32_t* metas, half* values, uint32_t* reserve,
            uint32_t* residual_metas, int nnz_max, uint32_t* col_val,
            half* dense, half* output, half* reduction_workspace) {
  // tensor map
  auto tma_meta_desc = make_2d_tma_desc(
      metas, Layout::RowMajor, Config::SHAPE_M / 2, Config::SHAPE_K / 16,
      Config::BLOCK_M / 2, Config::BLOCK_K / 16,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);
  auto tma_a_desc = make_2d_tma_desc(
      values, Layout::RowMajor, Config::SHAPE_M, Config::SHAPE_K / 2,
      Config::BLOCK_M, Config::BLOCK_K_HALF,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_residual_meta_desc = make_2d_tma_desc(
      residual_metas, Layout::RowMajor, Config::SHAPE_M / 2,
      Config::SHAPE_K / 32, Config::BLOCK_M / 2, Config::BLOCK_K / 32,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);  // TODO 32B
  auto tma_residual_b_desc = make_3d_tma_desc(
      dense, Config::SHAPE_N, 4, Config::SHAPE_K / 4, Config::BLOCK_N, 2,
      Config::BLOCK_K / 4, Config::B_SWIZZLE);
  auto tma_b_desc = make_2d_tma_desc(dense, Layout::RowMajor, Config::SHAPE_K,
                                     Config::SHAPE_N, Config::BLOCK_K,
                                     Config::BLOCK_N, Config::B_SWIZZLE);
  auto tma_d_desc =
      Config::SplitK == 1
          ? make_2d_tma_desc(output, Layout::RowMajor, Config::SHAPE_M,
                             Config::SHAPE_N, Config::BLOCK_M, Config::BLOCK_N,
                             CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE)
          : make_2d_tma_desc(reduction_workspace, Layout::RowMajor,
                             Config::SHAPE_M * Config::SplitK, Config::SHAPE_N,
                             Config::BLOCK_M, Config::BLOCK_N,
                             CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);
  auto tma_col_val_desc = make_2d_tma_desc(
      col_val, Layout::RowMajor, nnz_max, Config::SHAPE_M,
      Config::kNumNNZPerIter, Config::BLOCK_M, CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y, Config::SplitK);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  CUDA_CALL(cudaFuncSetAttribute(wgspmm_kernel<Config>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 Config::SMEM_SIZE));

  // Launch
  wgspmm_kernel<Config><<<grid_dim, block_dim, Config::SMEM_SIZE>>>(
      zero, dense, reserve, nnz_max, col_val, tma_col_val_desc, tma_meta_desc,
      tma_a_desc, tma_residual_meta_desc, tma_residual_b_desc, tma_b_desc,
      tma_d_desc);

  if (Config::SplitK > 1) {
    static_assert(Config::SHAPE_M * Config::SHAPE_N % 256 == 0);
    reduction<<<(Config::SHAPE_M * Config::SHAPE_N) / 256, 32, 0>>>(
        output, reduction_workspace, Config::SHAPE_M, Config::SHAPE_N,
        Config::SplitK);
  }
  CUDA_CALL(cudaDeviceSynchronize());
}

template <uint32_t m, uint32_t n, uint32_t k, uint32_t N, uint32_t stages,
          uint32_t multicast, uint32_t groups, uint32_t reserve,
          uint32_t split_k>
class WGSpmm {
 public:
  SPC::Matrix& output_matrix;
  SPC::CudaSparseMatrix<float>* sparse_matrix_gpu;
  SPC::CudaMatrix<half>* dense_matrix_gpu;
  SPC::CudaMatrix<half>* output_matrix_gpu;
  half *zero, *reduction_workspace;

  using Config =
      WGSpMMConfig<m, n, k, N, stages, multicast, groups, reserve, split_k>;

  WGSpmm(SPC::SparseMatrix& a, SPC::Matrix& b, SPC::Matrix& c)
      : output_matrix(c) {
    a.Preprocess(Config::kNumHeads / groups, Config::kNumReserve,
                 Config::BLOCK_M / groups);
    printf("%d\n", a.nnz_max);
    sparse_matrix_gpu = new SPC::CudaSparseMatrix<float>(a);
    dense_matrix_gpu = new SPC::CudaMatrix<half>(b);
    output_matrix_gpu = new SPC::CudaMatrix<half>(output_matrix);
    auto sz = Config::BLOCK_M * Config::BLOCK_K / 4 * sizeof(half);
    CUDA_CALL(cudaMalloc(&zero, sz));
    CUDA_CALL(cudaMemset(zero, 0, sz));
    sz = Config::SHAPE_M * Config::SHAPE_N * Config::SplitK * sizeof(half);
    CUDA_CALL(cudaMalloc(&reduction_workspace, sz));

    // uint32_t _sz =
    //     sizeof(uint32_t) * sparse_matrix_gpu->compressed_len / 16  // metas
    //     + sizeof(half) * sparse_matrix_gpu->compressed_len         // values
    //     +
    //     sizeof(uint32_t) * sparse_matrix_gpu->num_blocks *
    //         sparse_matrix_gpu->n_head * sparse_matrix_gpu->n_reserve  // reserve
    //     + sizeof(uint32_t) * sparse_matrix_gpu->compressed_len /
    //           32  // residual metas
    //     + sizeof(uint32_t) * sparse_matrix_gpu->Rows() *
    //           (sparse_matrix_gpu->Columns() / Config::BLOCK_K)  // TODO col_val
    //     ;
    // printf("wgspmm total size: %u\n", _sz);
  }
  ~WGSpmm() {
    delete sparse_matrix_gpu;
    delete dense_matrix_gpu;
    delete output_matrix_gpu;
    CUDA_CALL(cudaFree(zero));
    CUDA_CALL(cudaFree(reduction_workspace));
  }
  void call() {
    wgspmm<Config>(zero, sparse_matrix_gpu->metas, sparse_matrix_gpu->values,
                   sparse_matrix_gpu->reserve,
                   sparse_matrix_gpu->residual_metas,
                   sparse_matrix_gpu->nnz_max, sparse_matrix_gpu->col_val,
                   dense_matrix_gpu->Values(), output_matrix_gpu->Values(),
                   reduction_workspace);
  }
  void result() { output_matrix.InitFromCudaMatrix(*output_matrix_gpu); }
};

#endif  // __WGSPMM_H__