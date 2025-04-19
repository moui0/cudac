/**
 * @file wgmma_utils.h
 * @brief Utility functions and structures for CUDA warp group matrix multiply-accumulate operations (WGMMA)
 * @details This file provides utilities for sparse matrix operations using NVIDIA's SM90 architecture
 */

#ifndef __MMA_UTILS__
#define __MMA_UTILS__

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cute/arch/mma_sm90.hpp>
#include <cute/layout.hpp>
#include <cute/numeric/complex.hpp>
#include <cute/numeric/numeric_types.hpp>

/**
 * @brief Performs a warp group matrix multiply-accumulate operation
 * @param desc_a Descriptor for matrix A
 * @param desc_b Descriptor for matrix B
 * @param _d Pointer to the destination matrix D
 * @param scale_d Flag indicating whether to scale matrix D
 * @param sp_meta Metadata for sparse matrix operation
 * @tparam Config Configuration struct containing MMA shape parameters
 */
template <typename Config>
__device__ __forceinline__ void wgmma(uint64_t const& desc_a,
                                      uint64_t const& desc_b, half* _d,
                                      bool scale_d, uint32_t sp_meta) {
  // Define matrix dimensions using CUTE library shapes (M rows, N columns, K inner dimension)
  using MNK = cute::Shape<typename cute::C<Config::MMA_M>::type,
                          typename cute::C<Config::MMA_N>::type,
                          typename cute::C<Config::MMA_K>::type>;
  // Select appropriate sparse matrix operation based on data types and shape
  using WGMMA = decltype(cute::SM90::GMMA::ss_op_selector_sparse<
                         cute::half_t, cute::half_t, cute::half_t, MNK>());
  // Reinterpret destination pointer as uint32_t for hardware-specific operations
  auto d = reinterpret_cast<uint32_t*>(_d);
  if constexpr (Config::MMA_N == 8) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], sp_meta);
  } else if constexpr (Config::MMA_N == 16) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], sp_meta);
  } else if constexpr (Config::MMA_N == 24) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], sp_meta);
  } else if constexpr (Config::MMA_N == 32) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               sp_meta);
  } else if constexpr (Config::MMA_N == 40) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], sp_meta);
  } else if constexpr (Config::MMA_N == 48) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], sp_meta);
  } else if constexpr (Config::MMA_N == 56) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], sp_meta);
  } else if constexpr (Config::MMA_N == 64) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], sp_meta);
  } else if constexpr (Config::MMA_N == 72) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], sp_meta);
  } else if constexpr (Config::MMA_N == 80) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], sp_meta);
  } else if constexpr (Config::MMA_N == 88) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], sp_meta);
  } else if constexpr (Config::MMA_N == 96) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], sp_meta);
  } else if constexpr (Config::MMA_N == 104) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               sp_meta);
  } else if constexpr (Config::MMA_N == 112) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], sp_meta);
  } else if constexpr (Config::MMA_N == 120) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], sp_meta);
  } else if constexpr (Config::MMA_N == 128) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], sp_meta);
  } else if constexpr (Config::MMA_N == 136) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], sp_meta);
  } else if constexpr (Config::MMA_N == 144) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], sp_meta);
  } else if constexpr (Config::MMA_N == 152) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], sp_meta);
  } else if constexpr (Config::MMA_N == 160) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], sp_meta);
  } else if constexpr (Config::MMA_N == 168) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], sp_meta);
  } else if constexpr (Config::MMA_N == 176) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               sp_meta);
  } else if constexpr (Config::MMA_N == 184) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], sp_meta);
  } else if constexpr (Config::MMA_N == 192) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], sp_meta);
  } else if constexpr (Config::MMA_N == 200) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], sp_meta);
  } else if constexpr (Config::MMA_N == 208) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], sp_meta);
  } else if constexpr (Config::MMA_N == 216) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], sp_meta);
  } else if constexpr (Config::MMA_N == 224) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], sp_meta);
  } else if constexpr (Config::MMA_N == 232) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], sp_meta);
  } else if constexpr (Config::MMA_N == 240) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], sp_meta);
  } else if constexpr (Config::MMA_N == 248) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               sp_meta);
  } else if constexpr (Config::MMA_N == 256) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], sp_meta);
  } else {
    // Trigger compile-time error for unsupported matrix dimensions
    static_assert(Config::MMA_N == -1, "Unsupported mma shape N");
  }
}

/**
 * @brief Structure for storing two uint32 values to shared memory using stmatrix instruction
 * @tparam dtype_t Data type for the source values
 */
template <typename dtype_t>
struct SM90_U32x2_STSM_N {
  /**
   * @brief Copy two values to shared memory using stmatrix instruction
   * @param src_0 First source value
   * @param src_1 Second source value
   * @param smem_dst Destination shared memory pointer
   */
  __device__ __forceinline__ static void copy(dtype_t src_0, dtype_t src_1,
                                              void* smem_dst) {
    const uint32_t src[2] = {*reinterpret_cast<uint32_t*>(&src_0),
                             *reinterpret_cast<uint32_t*>(&src_1)};
    asm volatile(
        "stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n" ::"l"(
            smem_dst),
        "r"(src[0]), "r"(src[1]));
  }
};

/**
 * @brief Structure for storing four uint32 values to shared memory using stmatrix instruction
 * @tparam dtype_t Data type for the source values
 */
template <typename dtype_t>
struct SM90_U32x4_STSM_N {
  /**
   * @brief Copy four values to shared memory using stmatrix instruction
   * @param src_0 First source value
   * @param src_1 Second source value
   * @param src_2 Third source value
   * @param src_3 Fourth source value
   * @param smem_dst Destination shared memory pointer
   */
  __device__ __forceinline__ static void copy(dtype_t src_0, dtype_t src_1,
                                              dtype_t src_2, dtype_t src_3,
                                              void* smem_dst) {
    const uint32_t src[4] = {*reinterpret_cast<uint32_t*>(&src_0),
                             *reinterpret_cast<uint32_t*>(&src_1),
                             *reinterpret_cast<uint32_t*>(&src_2),
                             *reinterpret_cast<uint32_t*>(&src_3)};
    asm volatile(
        "stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1, %2, %3, %4};\n" ::
            "l"(smem_dst),
        "r"(src[0]), "r"(src[1]), "r"(src[2]), "r"(src[3]));
  }
};

/**
 * @brief Signals that a warp has arrived at a synchronization point
 * @details Used for warp group synchronization in SM90 architecture
 */
__device__ void warpgroup_arrive() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

/**
 * @brief Commits a batch of operations in a warp group
 * @details Used in warp group synchronization for SM90 architecture
 */
__device__ void warpgroup_commit_batch() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

/**
 * @brief Creates a fence for register operands in a warp group
 * @param reg Register to be used in the fence operation
 */
__device__ void warpgroup_fence_operand(uint32_t& reg) {
  asm volatile("" : "+r"(reg)::"memory");
}

/**
 * @brief Waits for all warps in a warp group to reach a synchronization point
 * @tparam N Wait group index (must be between 0 and 7)
 * @details Used for warp group synchronization in SM90 architecture
 */
template <int N>
__device__ void warpgroup_wait() {
  static_assert(N >= 0 and N <= 7, "WGMMA wait: N must be in range [0, 7]");
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

/**
 * @brief Gets the lane ID within a warp
 * @return The lane ID (0-31) of the current thread within its warp
 */
__forceinline__ __device__ uint32_t get_lane_id() {
  uint32_t lane_id;
  asm("mov.u32 %0, %laneid;" : "=r"(lane_id));
  return lane_id;
}

/**
 * @brief Union representing a GMMA (General Matrix Multiply-Accumulate) descriptor
 * @details Used to describe matrices for WGMMA operations in SM90 architecture
 */
union GmmaDescriptor {
  /**
   * @brief Default constructor initializing descriptor to zero
   */
  __host__ __device__ constexpr GmmaDescriptor() noexcept : desc_(0) {}

  /**
   * @brief Constructor from raw descriptor value
   * @param desc Raw 64-bit descriptor value
   */
  __host__ __device__ constexpr GmmaDescriptor(uint64_t desc) noexcept
      : desc_(desc) {}

  __host__ __device__ constexpr GmmaDescriptor(GmmaDescriptor const& t) noexcept
      : desc_(t.desc_) {}

  __host__ __device__ constexpr GmmaDescriptor(GmmaDescriptor&& t) noexcept
      : desc_(t.desc_) {}

  __host__ __device__ constexpr GmmaDescriptor& operator=(
      GmmaDescriptor const& t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  __host__ __device__ constexpr GmmaDescriptor& operator=(
      GmmaDescriptor&& t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  // Raw 64-bit descriptor value
  uint64_t desc_;
  // Access as 32-bit registers
  uint32_t reg32_[2];
  // Access as 16-bit registers
  uint16_t reg16_[4];

  // Bit-level access to descriptor fields
  struct {
    uint16_t start_address_ : 14, : 2;       // Starting address (14 bits)
    uint16_t leading_byte_offset_ : 14, : 2; // Leading dimension byte offset (14 bits)
    uint16_t stride_byte_offset_ : 14, : 2;  // Stride byte offset (14 bits)
    uint8_t : 1, base_offset_ : 3, : 4;      // Base offset (3 bits)
    uint8_t : 6, layout_type_ : 2;           // Memory layout type (2 bits)
  } bitfield;

  /**
   * @brief Implicit conversion to uint64_t
   * @return The raw 64-bit descriptor value
   */
  __host__ __device__ constexpr operator uint64_t() const noexcept {
    return desc_;
  }
};

/**
 * @brief Creates a GMMA descriptor for shared memory
 * @param smem_ptr Pointer to shared memory
 * @param layout_type Type of memory layout
 * @param leading_byte_offset Offset in bytes for the leading dimension
 * @param stride_byte_offset Stride in bytes between consecutive elements
 * @return A GmmaDescriptor for the shared memory region
 */
template <class PointerType>
__device__ GmmaDescriptor make_smem_desc(PointerType smem_ptr, int layout_type,
                                         int leading_byte_offset = 0,
                                         int stride_byte_offset = 1024) {
  GmmaDescriptor desc;
  auto uint_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  desc.bitfield.start_address_ = uint_ptr >> 4;
  desc.bitfield.layout_type_ = layout_type;
  desc.bitfield.leading_byte_offset_ = leading_byte_offset >> 4;
  desc.bitfield.stride_byte_offset_ = stride_byte_offset >> 4;
  desc.bitfield.base_offset_ = 0;
  return desc;
}

#endif  // __MMA_UTILS__