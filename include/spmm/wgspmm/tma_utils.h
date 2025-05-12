#ifndef __TMA_UTILS__
#define __TMA_UTILS__

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include "utils/basic_utils.h"

template <class T>
constexpr CUtensorMapDataType get_CUtensorMapDataType() {
  if constexpr (std::is_same<T, uint8_t>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_UINT8;
  } else if constexpr (std::is_same<T, __nv_fp8_e4m3>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_UINT8;
  } else if constexpr (std::is_same<T, __nv_fp8_e5m2>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_UINT8;
  } else if constexpr (std::is_same<T, uint16_t>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_UINT16;
  } else if constexpr (std::is_same<T, uint32_t>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_UINT32;
  } else if constexpr (std::is_same<T, uint64_t>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_UINT64;
  } else if constexpr (std::is_same<T, int32_t>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_INT32;
  } else if constexpr (std::is_same<T, int64_t>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_INT64;
  } else if constexpr (std::is_same<T, __half>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  } else if constexpr (std::is_same<T, float>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
  } else if constexpr (std::is_same<T, __nv_bfloat16>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  } else if constexpr (std::is_same<T, double>::value) {
    return CU_TENSOR_MAP_DATA_TYPE_FLOAT64;
  }
}

static PFN_cuTensorMapEncodeTiled get_cuTensorMapEncodeTiled() {
  // Get pointer to `cuTensorMapEncodeTiled`
  cudaDriverEntryPointQueryResult driver_status;
  void* cuTensorMapEncodeTiled_ptr = nullptr;

#if CUDA_VERSION >= 12050
  cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",
                                   &cuTensorMapEncodeTiled_ptr, 12000,
                                   cudaEnableDefault, &driver_status);
#else
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &cuTensorMapEncodeTiled_ptr,
                          cudaEnableDefault, &driver_status);
#endif

  if (driver_status != cudaDriverEntryPointSuccess)
    throw std::runtime_error("driver_status != cudaDriverEntryPointSuccess");
  return reinterpret_cast<PFN_cuTensorMapEncodeTiled>(
      cuTensorMapEncodeTiled_ptr);
}

enum class Layout { RowMajor, ColMajor };

template <typename T>
CUtensorMap make_2d_tma_copy_desc(
    T* global_address, uint64_t gmem_dim[2], uint64_t stride_in_bytes,
    uint32_t smem_dim[2], CUtensorMapSwizzle swizzle_type,
    PFN_cuTensorMapEncodeTiled encode_func = nullptr) {
  CUtensorMap tensor_map{};
  constexpr uint32_t rank = 2;
  uint64_t global_stride[rank - 1] = {stride_in_bytes};
  uint32_t elem_strides[rank] = {1, 1};

  if (encode_func == nullptr)
    encode_func = get_cuTensorMapEncodeTiled();

  CHECK(!encode_func(
      &tensor_map, get_CUtensorMapDataType<typename std::remove_cv<T>::type>(),
      rank, global_address, gmem_dim, global_stride, smem_dim, elem_strides,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_type,
      CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

template <typename T>
static CUtensorMap make_2d_tma_desc(
    T* global_address, Layout layout, uint32_t gmem_rows, uint32_t gmem_cols,
    uint32_t smem_rows, uint32_t smem_cols,
    CUtensorMapSwizzle swizzle_type =
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B) {
  if (layout == Layout::RowMajor) {
    uint64_t gmem_dim[2] = {gmem_cols, gmem_rows};
    uint32_t smem_dim[2] = {smem_cols, smem_rows};
    return make_2d_tma_copy_desc(global_address, gmem_dim,
                                 gmem_cols * sizeof(T), smem_dim, swizzle_type);
  } else {
    uint64_t gmem_dim[2] = {gmem_rows, gmem_cols};
    uint32_t smem_dim[2] = {smem_rows, smem_cols};
    return make_2d_tma_copy_desc(global_address, gmem_dim,
                                 gmem_rows * sizeof(T), smem_dim, swizzle_type);
  }
}

template <uint32_t kNumTMAMulticast = 1>
__device__ __forceinline__ void tma_copy_2d(void const* desc_ptr,
                                            uint64_t* barrier_ptr,
                                            void* smem_ptr,
                                            int32_t const& crd_0,
                                            int32_t const& crd_1) {
  constexpr auto cache_hint =
      static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  if constexpr (kNumTMAMulticast == 1) {
    cute::SM90_TMA_LOAD_2D::copy(desc_ptr, barrier_ptr, cache_hint, smem_ptr,
                                 crd_0, crd_1);
  } else if (cute::block_rank_in_cluster() == 0) {
    cute::SM90_TMA_LOAD_MULTICAST_2D::copy(desc_ptr, barrier_ptr,
                                           (1 << kNumTMAMulticast) - 1,
                                           cache_hint, smem_ptr, crd_0, crd_1);
  }
}

template <typename T>
static CUtensorMap make_3d_tma_desc(T* global_address, uint32_t gmem_x,
                                    uint32_t gmem_y, uint32_t gmem_z,
                                    uint32_t smem_x, uint32_t smem_y,
                                    uint32_t smem_z,
                                    CUtensorMapSwizzle swizzle_type) {
  CUtensorMap tensor_map{};
  constexpr uint32_t rank = 3;
  uint64_t gmem_dim[rank] = {gmem_x, gmem_y, gmem_z};
  uint32_t smem_dim[rank] = {smem_x, smem_y, smem_z};
  uint64_t global_stride[rank - 1] = {gmem_x * sizeof(T),
                                      gmem_x * gmem_y * sizeof(T)};
  uint32_t elem_strides[rank] = {1, 1, 1};
  PFN_cuTensorMapEncodeTiled encode_func = get_cuTensorMapEncodeTiled();
  CHECK(!encode_func(
      &tensor_map, get_CUtensorMapDataType<typename std::remove_cv<T>::type>(),
      rank, global_address, gmem_dim, global_stride, smem_dim, elem_strides,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_type,
      CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

template <uint32_t kNumTMAMulticast = 1>
__device__ __forceinline__ void tma_copy_3d(
    void const* desc_ptr, uint64_t* barrier_ptr, void* smem_ptr,
    int32_t const& crd_0, int32_t const& crd_1, int32_t const& crd_2) {
  constexpr auto cache_hint =
      static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  if constexpr (kNumTMAMulticast == 1) {
    cute::SM90_TMA_LOAD_3D::copy(desc_ptr, barrier_ptr, cache_hint, smem_ptr,
                                 crd_0, crd_1, crd_2);
  } else if (cute::block_rank_in_cluster() == 0) {
    cute::SM90_TMA_LOAD_MULTICAST_3D::copy(
        desc_ptr, barrier_ptr, (1 << kNumTMAMulticast) - 1, cache_hint,
        smem_ptr, crd_0, crd_1, crd_2);
  }
}

template <typename T, CUtensorMapSwizzle swizzle_mode>
__device__ __forceinline__ T load_smem_swizzle(const T* smem,
                                               int origin_offset) {
  constexpr int SWIZZLE_UNIT_SIZE = 128;
  constexpr int SWIZZLE_ATOM_SIZE = 16;
  constexpr int NUM_ELEMENTS_PER_ATOM = SWIZZLE_ATOM_SIZE / sizeof(T);
  constexpr int NUM_ATOM_PER_UNIT = SWIZZLE_UNIT_SIZE / SWIZZLE_ATOM_SIZE;
  static_assert(SWIZZLE_ATOM_SIZE >= sizeof(T));
  static_assert(SWIZZLE_ATOM_SIZE % sizeof(T) == 0);

  int offset_in_atom = origin_offset % NUM_ELEMENTS_PER_ATOM;
  int origin_atom_offset = origin_offset / NUM_ELEMENTS_PER_ATOM;
  int origin_atom_row = origin_atom_offset / NUM_ATOM_PER_UNIT;
  int origin_atom_col = origin_atom_offset % NUM_ATOM_PER_UNIT;
  int swizzle_atom_row = origin_atom_row, swizzle_atom_col;
  if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_128B) {
    swizzle_atom_col = (origin_atom_row % 8) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_64B) {
    swizzle_atom_col = (origin_atom_row % 4) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_32B) {
    swizzle_atom_col = (origin_atom_row % 2) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_NONE) {
    swizzle_atom_col = origin_atom_col;
  }

  return reinterpret_cast<const T*>(reinterpret_cast<const int4*>(smem) +
                                    swizzle_atom_row * NUM_ATOM_PER_UNIT +
                                    swizzle_atom_col)[offset_in_atom];
}

template <typename T, CUtensorMapSwizzle swizzle_mode>
__device__ __forceinline__ T* smem_ptr_swizzle(T* smem, int origin_offset) {
  constexpr int SWIZZLE_UNIT_SIZE = 128;
  constexpr int SWIZZLE_ATOM_SIZE = 16;
  constexpr int NUM_ELEMENTS_PER_ATOM = SWIZZLE_ATOM_SIZE / sizeof(T);
  constexpr int NUM_ATOM_PER_UNIT = SWIZZLE_UNIT_SIZE / SWIZZLE_ATOM_SIZE;
  static_assert(SWIZZLE_ATOM_SIZE >= sizeof(T));
  static_assert(SWIZZLE_ATOM_SIZE % sizeof(T) == 0);

  int offset_in_atom = origin_offset % NUM_ELEMENTS_PER_ATOM;
  int origin_atom_offset = origin_offset / NUM_ELEMENTS_PER_ATOM;
  int origin_atom_row = origin_atom_offset / NUM_ATOM_PER_UNIT;
  int origin_atom_col = origin_atom_offset % NUM_ATOM_PER_UNIT;
  int swizzle_atom_row = origin_atom_row, swizzle_atom_col;
  if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_128B) {
    swizzle_atom_col = (origin_atom_row % 8) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_64B) {
    swizzle_atom_col = (origin_atom_row % 4) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_32B) {
    swizzle_atom_col = (origin_atom_row % 2) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_NONE) {
    swizzle_atom_col = origin_atom_col;
  }

  return reinterpret_cast<T*>(reinterpret_cast<int4*>(smem) +
                              swizzle_atom_row * NUM_ATOM_PER_UNIT +
                              swizzle_atom_col) +
         offset_in_atom;
}

#endif  // __TMA_UTILS__