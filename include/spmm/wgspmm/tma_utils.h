#ifndef __TMA_UTILS__
#define __TMA_UTILS__

// Utility functions and helpers for CUDA Tensor Memory Access (TMA) operations
// Used for efficient data movement between global and shared memory in CUDA kernels.

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_fp8.h>
#include <stdexcept>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

// Map C++ type T to the appropriate CUtensorMapDataType enum value for CUDA TMA APIs.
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

// Retrieve a function pointer to cuTensorMapEncodeTiled from the CUDA driver.
// This is required to encode tensor map descriptors for TMA operations.
PFN_cuTensorMapEncodeTiled get_cuTensorMapEncodeTiled() {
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

// Create a 2D TMA copy descriptor for moving data between global and shared memory.
// Parameters:
//   global_address: Pointer to global memory (source/destination)
//   gmem_dim: Dimensions of the global memory tensor (2D)
//   stride_in_bytes: Stride between rows in bytes
//   smem_dim: Dimensions of the shared memory tensor (2D)
//   swizzle_type: Swizzle mode for tensor map
//   encode_func: Optional function pointer for encoding (default: queried from driver)
// Returns:
//   CUtensorMap descriptor for TMA copy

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

  auto result = encode_func(
      &tensor_map, get_CUtensorMapDataType<typename std::remove_cv<T>::type>(),
      rank, global_address, gmem_dim, global_stride, smem_dim, elem_strides,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_type,
      CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  assert(result == CUDA_SUCCESS);
  return tensor_map;
}

// Enum to specify tensor layout (row-major or column-major)
enum class Layout { RowMajor, ColMajor };

// Helper to create a 2D TMA descriptor based on tensor layout.
// Parameters:
//   global_address: Pointer to global memory
//   layout: RowMajor or ColMajor
//   gmem_rows/gmem_cols: Dimensions in global memory
//   smem_rows/smem_cols: Dimensions in shared memory
//   swizzle_type: Swizzle mode (default: 128B)
// Returns:
//   CUtensorMap descriptor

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

// Create a 1D TMA copy descriptor for moving data between global and shared memory.
// Parameters:
//   global_address: Pointer to global memory (source/destination)
//   gmem_dim: Dimension of the global memory tensor (1D)
//   stride_in_bytes: Stride between elements in bytes (not used, set to 1)
//   smem_dim: Dimension of the shared memory tensor (1D)
//   swizzle_type: Swizzle mode for tensor map
//   encode_func: Optional function pointer for encoding (default: queried from driver)
// Returns:
//   CUtensorMap descriptor for TMA copy

template <typename T>
CUtensorMap make_1d_tma_copy_desc(
    T* global_address, uint64_t gmem_dim[1], uint64_t stride_in_bytes,
    uint32_t smem_dim[1], CUtensorMapSwizzle swizzle_type,
    PFN_cuTensorMapEncodeTiled encode_func = nullptr) {
  CUtensorMap tensor_map{};
  constexpr uint32_t rank = 1;
  uint64_t global_stride[] = {1};  // {stride_in_bytes};
  uint32_t elem_strides[rank] = {1};

  if (encode_func == nullptr)
    encode_func = get_cuTensorMapEncodeTiled();

  auto result = encode_func(
      &tensor_map, get_CUtensorMapDataType<typename std::remove_cv<T>::type>(),
      rank, global_address, gmem_dim, global_stride, smem_dim, elem_strides,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_type,
      CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  assert(result == CUDA_SUCCESS);
  return tensor_map;
}

// Helper to create a 1D TMA descriptor.
// Parameters:
//   global_address: Pointer to global memory
//   gmem_size: Number of elements in global memory
//   smem_size: Number of elements in shared memory
//   swizzle_type: Swizzle mode (default: 128B)
// Returns:
//   CUtensorMap descriptor

template <typename T>
static CUtensorMap make_1d_tma_desc(
    T* global_address, uint32_t gmem_size, uint32_t smem_size,
    CUtensorMapSwizzle swizzle_type =
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B) {
  uint64_t gmem_dim[1] = {gmem_size};
  uint32_t smem_dim[1] = {smem_size};
  return make_1d_tma_copy_desc(global_address, gmem_dim, sizeof(T), smem_dim,
                               swizzle_type);
}

// Perform a TMA copy from global memory to shared memory (2D), optionally with multicast.
// Parameters:
// - desc_ptr: Pointer to TMA descriptor
// - barrier_ptr: Pointer to CUDA barrier
// - smem_ptr: Pointer to shared memory region
// - crd_0, crd_1: Coordinates for the copy
// - kNumTMAMulticast: Number of multicast destinations (default: 1, i.e., no multicast)
// This function is __device__ and __forceinline__ for use in CUDA kernels.
template <uint32_t kNumTMAMulticast = 1>
__device__ __forceinline__ void tma_copy(void const* desc_ptr,
                                         uint64_t* barrier_ptr, void* smem_ptr,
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

// Load an element from shared memory with swizzling applied.
// Parameters:
//   smem: Pointer to shared memory
//   origin_offset: **Element** offset in the logical tensor
//   swizzle_mode: Swizzle mode (compile-time constant)
// Returns:
//   The value of type T loaded from the swizzled location in shared memory
// This function is __device__ and __forceinline__ for use in CUDA kernels.
template <typename T, CUtensorMapSwizzle swizzle_mode>
__device__ __forceinline__ T load_smem_swizzle(const T* smem,
                                               int origin_offset) {
  // swizzle unit: 128 byte, the width of the shared memory
  // swizzle atom: 16 byte, the element being swapped in the width
  constexpr int SWIZZLE_UNIT_SIZE = 128;
  constexpr int SWIZZLE_ATOM_SIZE = 16;
  constexpr int NUM_ELEMENTS_PER_ATOM = SWIZZLE_ATOM_SIZE / sizeof(T);
  constexpr int NUM_ATOM_PER_UNIT = SWIZZLE_UNIT_SIZE / SWIZZLE_ATOM_SIZE;
  static_assert(SWIZZLE_ATOM_SIZE >= sizeof(T));
  static_assert(SWIZZLE_ATOM_SIZE % sizeof(T) == 0);

  int offset_in_atom = origin_offset % NUM_ELEMENTS_PER_ATOM; // sub-atom offset
  int origin_atom_offset = origin_offset / NUM_ELEMENTS_PER_ATOM; // offset in atom size
  int origin_atom_row = origin_atom_offset / NUM_ATOM_PER_UNIT; // row index of atom
  int origin_atom_col = origin_atom_offset % NUM_ATOM_PER_UNIT; // col index of atom

  int swizzle_atom_row = origin_atom_row, swizzle_atom_col; // swizzled row index = original row index
  // swizzled col index = swizzle_function(row index of atom, original col index)
  if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_128B) { 
    swizzle_atom_col = (origin_atom_row % 8) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_64B) {
    swizzle_atom_col = (origin_atom_row % 4) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_32B) {
    swizzle_atom_col = (origin_atom_row % 2) ^ origin_atom_col;
  } else if constexpr (swizzle_mode == CU_TENSOR_MAP_SWIZZLE_NONE) {
    swizzle_atom_col = origin_atom_col;
  }

  auto swizzled_ptr_to_atom = reinterpret_cast<const int4*>(smem)
    + swizzle_atom_row * NUM_ATOM_PER_UNIT
    + swizzle_atom_col;

  // swizzled ptr to T
  auto swizzled_ptr_to_t = reinterpret_cast<const T*>(swizzled_ptr_to_atom)[offset_in_atom];

  return swizzled_ptr_to_t;
}

#endif  // __TMA_UTILS__