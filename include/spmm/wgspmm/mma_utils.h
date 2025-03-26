#ifndef __MMA_UTILS__
#define __MMA_UTILS__

#include <cuda_fp16.h>
#include <cstdint>

struct SM90_64x8x32_F16F16F16 {
  __device__ static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b,
                               uint32_t& d00, uint32_t& d01, bool scale_d,
                               uint32_t const& sp_meta) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %5, 0;\n"
        "wgmma.mma_async.sp.sync.aligned.m64n8k32.f16.f16.f16 "
        "{%0, %1},"          // d
        " %2, "              // a-desc
        " %3, "              // b-desc
        " %4, "              // sp-meta
        " 0, "               // sp-sel
        " p, 1, 1, 0, 0;\n"  // scale-d
        "}\n"
        : "+r"(d00), "+r"(d01)
        : "l"(desc_a), "l"(desc_b), "r"(sp_meta), "r"(int32_t(scale_d)));
  }
  __device__ static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b,
                               half* d, bool scale_d, uint32_t sp_meta) {
    wgmma(desc_a, desc_b, (reinterpret_cast<uint32_t*>(d))[0],
          (reinterpret_cast<uint32_t*>(d))[1], scale_d, sp_meta);
  }

  static constexpr int M = 64;
  static constexpr int N = 8;
  static constexpr int K = 32;
  static constexpr int kNumAccum = M * N / 128;
};

struct SM90_64x32x32_F16F16F16 {
  __device__ static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b,
                               uint32_t& d00, uint32_t& d01, uint32_t& d02,
                               uint32_t& d03, uint32_t& d04, uint32_t& d05,
                               uint32_t& d06, uint32_t& d07, bool scale_d,
                               uint32_t const& sp_meta) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %11, 0;\n"
        "wgmma.mma_async.sp.sync.aligned.m64n32k32.f16.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7},"  // d
        " %8, "                              // a-desc
        " %9, "                              // b-desc
        " %10, "                             // sp-meta
        " 0, "                               // sp-sel
        " p, 1, 1, 0, 0;\n"                  // scale-d
        "}\n"
        : "+r"(d00), "+r"(d01), "+r"(d02), "+r"(d03), "+r"(d04), "+r"(d05),
          "+r"(d06), "+r"(d07)
        : "l"(desc_a), "l"(desc_b), "r"(sp_meta), "r"(int32_t(scale_d)));
  }
  __device__ static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b,
                               half* d, bool scale_d, uint32_t sp_meta) {
    wgmma(desc_a, desc_b, (reinterpret_cast<uint32_t*>(d))[0],
          (reinterpret_cast<uint32_t*>(d))[1],
          (reinterpret_cast<uint32_t*>(d))[2],
          (reinterpret_cast<uint32_t*>(d))[3],
          (reinterpret_cast<uint32_t*>(d))[4],
          (reinterpret_cast<uint32_t*>(d))[5],
          (reinterpret_cast<uint32_t*>(d))[6],
          (reinterpret_cast<uint32_t*>(d))[7], scale_d, sp_meta);
  }

  static constexpr int M = 64;
  static constexpr int N = 32;
  static constexpr int K = 32;
  static constexpr int kNumAccum = M * N / 128;
};

struct SM90_64x64x32_F16F16F16 {
  __device__ static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b,
                               uint32_t& d00, uint32_t& d01, uint32_t& d02,
                               uint32_t& d03, uint32_t& d04, uint32_t& d05,
                               uint32_t& d06, uint32_t& d07, uint32_t& d08,
                               uint32_t& d09, uint32_t& d10, uint32_t& d11,
                               uint32_t& d12, uint32_t& d13, uint32_t& d14,
                               uint32_t& d15, bool scale_d,
                               uint32_t const& sp_meta) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %19, 0;\n"
        "wgmma.mma_async.sp.sync.aligned.m64n64k32.f16.f16.f16 "
        "{ %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15 },"             // d
        " %16, "              // a-desc
        " %17, "              // b-desc
        " %18, "             // sp-meta
        " 0, "               // sp-sel
        " p, 1, 1, 0, 0;\n"  // scale-d
        "}\n"
        : "+r"(d00), "+r"(d01), "+r"(d02), "+r"(d03), "+r"(d04), "+r"(d05),
          "+r"(d06), "+r"(d07), "+r"(d08), "+r"(d09), "+r"(d10), "+r"(d11),
          "+r"(d12), "+r"(d13), "+r"(d14), "+r"(d15)
        : "l"(desc_a), "l"(desc_b), "r"(sp_meta), "r"(int32_t(scale_d)));
  }
  __device__ static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b,
                               half* d, bool scale_d, uint32_t sp_meta) {
    wgmma(desc_a, desc_b, (reinterpret_cast<uint32_t*>(d))[0],
          (reinterpret_cast<uint32_t*>(d))[1],
          (reinterpret_cast<uint32_t*>(d))[2],
          (reinterpret_cast<uint32_t*>(d))[3],
          (reinterpret_cast<uint32_t*>(d))[4],
          (reinterpret_cast<uint32_t*>(d))[5],
          (reinterpret_cast<uint32_t*>(d))[6],
          (reinterpret_cast<uint32_t*>(d))[7], 
          (reinterpret_cast<uint32_t*>(d))[8], 
          (reinterpret_cast<uint32_t*>(d))[9],
          (reinterpret_cast<uint32_t*>(d))[10],
          (reinterpret_cast<uint32_t*>(d))[11],
          (reinterpret_cast<uint32_t*>(d))[12],
          (reinterpret_cast<uint32_t*>(d))[13],
          (reinterpret_cast<uint32_t*>(d))[14],
          (reinterpret_cast<uint32_t*>(d))[15], 
          scale_d, sp_meta);
  }

  static constexpr int M = 64;
  static constexpr int N = 64;
  static constexpr int K = 32;
  static constexpr int kNumAccum = M * N / 128;
};

template <int N>
struct FP16MMASelector {
  static constexpr auto select_type() {
    if constexpr (N == 8)
      return SM90_64x8x32_F16F16F16();
    if constexpr (N == 32)
      return SM90_64x32x32_F16F16F16();
    if constexpr (N == 64)
      return SM90_64x64x32_F16F16F16();
  }

  using type = decltype(select_type());
};

template <typename dtype_t>
struct SM90_U32x2_STSM_N {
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

template <typename dtype_t>
struct SM90_U32x4_STSM_N {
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

__device__ void warpgroup_arrive() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ void warpgroup_commit_batch() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ void warpgroup_fence_operand(uint32_t& reg) {
  asm volatile("" : "+r"(reg)::"memory");
}

__forceinline__ __device__ uint32_t get_lane_id() {
  uint32_t lane_id;
  asm("mov.u32 %0, %laneid;" : "=r"(lane_id));
  return lane_id;
}

template <int N>
__device__ void warpgroup_wait() {
  static_assert(N >= 0 and N <= 7, "WGMMA wait: N must be in range [0, 7]");
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

union GmmaDescriptor {
  __host__ __device__ constexpr GmmaDescriptor() noexcept : desc_(0) {}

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

  uint64_t desc_;
  uint32_t reg32_[2];
  uint16_t reg16_[4];

  struct {
    uint16_t start_address_ : 14, : 2;
    uint16_t leading_byte_offset_ : 14, : 2;
    uint16_t stride_byte_offset_ : 14, : 2;
    uint8_t : 1, base_offset_ : 3, : 4;
    uint8_t : 6, layout_type_ : 2;
  } bitfield;

  // Decay to an `uint64_t`
  __host__ __device__ constexpr operator uint64_t() const noexcept {
    return desc_;
  }
};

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