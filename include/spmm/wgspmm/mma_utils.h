#ifndef __MMA_UTILS_H__
#define __MMA_UTILS_H__

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

// Sparse MMA wrappers
// mma.spvariant.sync.aligned.m16n8k16.row.col.dtype.f16.f16.ctype
// mma.spvariant.sync.aligned.m16n8k32.row.col.dtype.f16.f16.ctype
// where:
// .ctype     = {.f16, .f32};
// .dtype     = {.f16, .f32};
// .spvariant = {.sp, .sp::ordered_metadata};

// m16n8k16 F16F16F16 Sparse MMA
// struct SM80_16x8x16_F16F16F16_Sparse_ROWCOL {
//   using DRegisters = uint32_t[2];
//   using ARegisters = uint32_t[2];
//   using BRegisters = uint32_t[2];
//   using CRegisters = uint32_t[2];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t const& a0, uint32_t const& a1,
//       uint32_t const& b0, uint32_t const& b1, uint32_t const& c0,
//       uint32_t const& c1, uint32_t const& e, uint32_t const& f) {
//     asm volatile(
//         "mma.sp.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
//         "{%0, %1},"
//         "{%2, %3},"
//         "{%4, %5},"
//         "{%6, %7},"
//         "%8, %9;\n"
//         : "=r"(d0), "=r"(d1)
//         : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(e), "r"(f));
//   }
// };

// m16n8k16 F16F16F32 Sparse MMA
// struct SM80_16x8x16_F16F16F32_Sparse_ROWCOL {
//   using DRegisters = uint32_t[4];
//   using ARegisters = uint32_t[2];
//   using BRegisters = uint32_t[2];
//   using CRegisters = uint32_t[4];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
//       uint32_t const& a0, uint32_t const& a1, uint32_t const& b0,
//       uint32_t const& b1, uint32_t const& c0, uint32_t const& c1,
//       uint32_t const& c2, uint32_t const& c3, uint32_t const& e,
//       uint32_t const& f) {
//     asm volatile(
//         "mma.sp.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
//         "{%0, %1, %2, %3},"
//         "{%4, %5},"
//         "{%6, %7},"
//         "{%8, %9, %10, %11},"
//         "%12, 0x0;\n"
//         : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
//         : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2),
//           "r"(c3), "r"(e));
//   }
// };

// m16n8k16 F16F16F16 Sparse Ordered Metadata MMA
// struct SM80_16x8x16_F16F16F16_SparseOrdered_ROWCOL {
//   using DRegisters = uint32_t[2];
//   using ARegisters = uint32_t[2];
//   using BRegisters = uint32_t[2];
//   using CRegisters = uint32_t[2];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t const& a0, uint32_t const& a1,
//       uint32_t const& b0, uint32_t const& b1, uint32_t const& c0,
//       uint32_t const& c1, uint32_t const& e, uint32_t const& f) {
//     asm volatile(
//         "mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f16.f16.f16."
//         "f16 "
//         "{%0, %1},"
//         "{%2, %3},"
//         "{%4, %5},"
//         "{%6, %7},"
//         "%8, 0x0;\n"
//         : "=r"(d0), "=r"(d1)
//         : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(e));
//   }
// };

// m16n8k16 F16F16F32 Sparse Ordered Metadata MMA
// struct SM80_16x8x16_F16F16F32_SparseOrdered_ROWCOL {
//   using DRegisters = uint32_t[4];
//   using ARegisters = uint32_t[2];
//   using BRegisters = uint32_t[2];
//   using CRegisters = uint32_t[4];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
//       uint32_t const& a0, uint32_t const& a1, uint32_t const& b0,
//       uint32_t const& b1, uint32_t const& c0, uint32_t const& c1,
//       uint32_t const& c2, uint32_t const& c3, uint32_t const& e,
//       uint32_t const& f) {
//     asm volatile(
//         "mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16."
//         "f32 "
//         "{%0, %1, %2, %3},"
//         "{%4, %5},"
//         "{%6, %7},"
//         "{%8, %9, %10, %11},"
//         "%12, 0x0;\n"
//         : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
//         : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2),
//           "r"(c3), "r"(e));
//   }
// };

// m16n8k32 F16F16F16 Sparse MMA
// struct SM80_16x8x32_F16F16F16_Sparse_ROWCOL {
//   using DRegisters = uint32_t[2];
//   using ARegisters = uint32_t[4];
//   using BRegisters = uint32_t[4];
//   using CRegisters = uint32_t[2];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t const& a0, uint32_t const& a1,
//       uint32_t const& a2, uint32_t const& a3, uint32_t const& b0,
//       uint32_t const& b1, uint32_t const& b2, uint32_t const& b3,
//       uint32_t const& c0, uint32_t const& c1, uint32_t const& e,
//       uint32_t const& f) {
//     asm volatile(
//         "mma.sp.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 "
//         "{%0, %1},"
//         "{%2, %3, %4, %5},"
//         "{%6, %7, %8, %9},"
//         "{%10, %11},"
//         "%12, 0x0;\n"
//         : "=r"(d0), "=r"(d1)
//         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2),
//           "r"(b3), "r"(c0), "r"(c1), "r"(e));
//   }
// };

// m16n8k32 F16F16F32 Sparse MMA
// struct SM80_16x8x32_F16F16F32_Sparse_ROWCOL {
//   using DRegisters = uint32_t[4];
//   using ARegisters = uint32_t[4];
//   using BRegisters = uint32_t[4];
//   using CRegisters = uint32_t[4];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
//       uint32_t const& a0, uint32_t const& a1, uint32_t const& a2,
//       uint32_t const& a3, uint32_t const& b0, uint32_t const& b1,
//       uint32_t const& b2, uint32_t const& b3, uint32_t const& c0,
//       uint32_t const& c1, uint32_t const& c2, uint32_t const& c3,
//       uint32_t const& e, uint32_t const& f) {
//     asm volatile(
//         "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
//         "{%0, %1, %2, %3},"
//         "{%4, %5, %6, %7},"
//         "{%8, %9, %10, %11},"
//         "{%12, %13, %14, %15},"
//         "%16, 0x0;\n"
//         : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
//         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2),
//           "r"(b3), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(e));
//   }
// };

// m16n8k32 F16F16F16 Sparse Ordered Metadata MMA
struct SM80_16x8x32_F16F16F16_SparseOrdered_ROWCOL {
  using DRegisters = uint32_t[2];
  using ARegisters = uint32_t[4];
  using BRegisters = uint32_t[4];
  using CRegisters = uint32_t[2];

  __device__ __forceinline__ static void fma(
      uint32_t& d0, uint32_t& d1, uint32_t const& a0, uint32_t const& a1,
      uint32_t const& a2, uint32_t const& a3, uint32_t const& b0,
      uint32_t const& b1, uint32_t const& b2, uint32_t const& b3,
      uint32_t const& c0, uint32_t const& c1, uint32_t const& e) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f16.f16.f16."
        "f16 "
        "{%0, %1},"
        "{%2, %3, %4, %5},"
        "{%6, %7, %8, %9},"
        "{%10, %11},"
        "%12, 0x0;\n" // seems f have to be 0x0 immediate, not a register
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2),
          "r"(b3), "r"(c0), "r"(c1), "r"(e));
  }
};

struct SM80_16x8x32_S32U8U8S32_ROWCOL {
  using DRegisters = uint32_t[4];  
  using ARegisters = uint32_t[4];  
  using BRegisters = uint32_t[2]; 
  using CRegisters = uint32_t[4];  

  __device__ __forceinline__ static void fma(
      uint32_t &d0, uint32_t &d1, uint32_t &d2, uint32_t &d3,
      uint32_t const &a0, uint32_t const &a1,
      uint32_t const &a2, uint32_t const &a3,
      uint32_t const &b0, uint32_t const &b1,
      uint32_t const &c0, uint32_t const &c1,
      uint32_t const &c2, uint32_t const &c3) {

    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
  }
};


struct SM80_16x8x16_F16F16F16_ROWCOL {
  using DRegisters = uint32_t[2];  
  using ARegisters = uint32_t[4]; 
  using BRegisters = uint32_t[2];  
  using CRegisters = uint32_t[2]; 

  __device__ __forceinline__ static void fma(
      uint32_t &d0, uint32_t &d1,
      uint32_t const &a0, uint32_t const &a1,
      uint32_t const &a2, uint32_t const &a3,
      uint32_t const &b0, uint32_t const &b1,
      uint32_t const &c0, uint32_t const &c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
  }
};


// struct SM80_16x8x16_F16F16F16_ROWCOL {
//   using DRegisters = uint32_t[2];
//   using ARegisters = uint32_t[4];
//   using BRegisters = uint32_t[4];
//   using CRegisters = uint32_t[2];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t const& a0, uint32_t const& a1,
//       uint32_t const& a2, uint32_t const& a3, uint32_t const& b0,
//       uint32_t const& b1, uint32_t const& b2, uint32_t const& b3,
//       uint32_t const& c0, uint32_t const& c1, uint32_t const& e) {
//     asm volatile(
//         "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f16.f16.f16."
//         "f16 "
//         "{%0, %1},"
//         "{%2, %3, %4, %5},"
//         "{%6, %7, %8, %9},"
//         "{%10, %11},"
//         "%12, 0x0;\n" // seems f have to be 0x0 immediate, not a register
//         : "=r"(d0), "=r"(d1)
//         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2),
//           "r"(b3), "r"(c0), "r"(c1), "r"(e));
//   }
// };

// m16n8k32 F16F16F32 Sparse Ordered Metadata MMA
// struct SM80_16x8x32_F16F16F32_SparseOrdered_ROWCOL {
//   using DRegisters = uint32_t[4];
//   using ARegisters = uint32_t[4];
//   using BRegisters = uint32_t[4];
//   using CRegisters = uint32_t[4];

//   __device__ __forceinline__ static void fma(
//       uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
//       uint32_t const& a0, uint32_t const& a1, uint32_t const& a2,
//       uint32_t const& a3, uint32_t const& b0, uint32_t const& b1,
//       uint32_t const& b2, uint32_t const& b3, uint32_t const& c0,
//       uint32_t const& c1, uint32_t const& c2, uint32_t const& c3,
//       uint32_t const& e, uint32_t const& f) {
//     asm volatile(
//         "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16."
//         "f32 "
//         "{%0, %1, %2, %3},"
//         "{%4, %5, %6, %7},"
//         "{%8, %9, %10, %11},"
//         "{%12, %13, %14, %15},"
//         "%16, 0x0;\n"
//         : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
//         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2),
//           "r"(b3), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(e));
//   }
// };

#endif  // __MMA_UTILS_H__
