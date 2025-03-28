#ifndef __SCHEDULER_H__
#define __SCHEDULER_H__

#include <cstdint>

#include "utils/basic_utils.h"

template <uint32_t SHAPE_M, uint32_t BLOCK_M, uint32_t BLOCK_N,
          uint32_t kNumTMAMulticast,
          uint32_t kNumMBlocks = ceil_div(SHAPE_M, BLOCK_M),
          uint32_t kNumMBlocksPerGroup = 16>
struct Scheduler {
  uint32_t num_aligned_n_blocks;
  uint32_t num_blocks;

  __device__ __forceinline__ explicit Scheduler(const uint32_t shape_n) {
    num_aligned_n_blocks = ceil_div(shape_n, BLOCK_N);
    num_blocks = num_aligned_n_blocks * kNumMBlocks;
  }

  __device__ __forceinline__ void get_swizzled_block_idx(
      uint32_t& m_block_idx, uint32_t& n_block_idx) {
    static_assert(kNumMBlocksPerGroup % kNumTMAMulticast == 0,
                  "Invalid group size");

    // Swizzle for better L2 usages
    auto block_idx = blockIdx.x + blockIdx.y * gridDim.x;
    auto num_blocks_per_group = num_aligned_n_blocks * kNumMBlocksPerGroup;
    auto group_idx = block_idx / num_blocks_per_group;
    auto first_m_block_idx = group_idx * kNumMBlocksPerGroup;
    auto num_m_blocks_in_group =
        min(kNumMBlocksPerGroup, kNumMBlocks - first_m_block_idx);
    auto in_group_idx = block_idx % num_blocks_per_group;
    n_block_idx = in_group_idx / num_m_blocks_in_group;
    m_block_idx = first_m_block_idx + in_group_idx % num_m_blocks_in_group;
  }
};

#endif  // __SCHEDULER_H__