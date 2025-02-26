#include <cuda_runtime_api.h>
#include <vector_types.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "branch.h"
#include "spmm/batch.h"
#include "utils/basic_utils.h"

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, typename ColIdxVector, IndexScalar Y,
          IndexScalar K, IndexScalar X, int NThreads>
class Batch {
  static constexpr int NScalarPerVector =
      sizeof(ValueVector) / sizeof(ValueScalar);
  static constexpr int NIterSparseY = Y / NThreads;

  static constexpr IndexScalar st_size = Y * K;
  static constexpr IndexScalar dt_size = K * X / NThreads;
  static constexpr IndexScalar ot_size = Y * X / NThreads;

  static_assert(NThreads == 32);
  // static_assert(sizeof(ValueVector) / sizeof(ValueScalar) ==
  //               sizeof(ColIdxVector) / sizeof(uint8_t));
  static_assert(X == NThreads * NScalarPerVector);

  __device__ __forceinline__ static void acc(const float4 in, float f,
                                             float4* out) {
    out->x += in.x * f;
    out->y += in.y * f;
    out->z += in.z * f;
    out->w += in.w * f;
  }

  __device__ __forceinline__ static void acc(const float2 in, float f,
                                             float2* out) {
    out->x += in.x * f;
    out->y += in.y * f;
  }

  __device__ __forceinline__ static void acc(const float in, float f,
                                             float* out) {
    *out += in * f;
  }

 public:
  class SparseTile {
    typedef float4 ValVec;
    static constexpr int N = sizeof(ValVec) / sizeof(float);

    IndexScalar m;
    IndexScalar n_parts_per_line;
    IndexScalar nnz_max;
    IndexScalar n_cols_per_branch;
    const uint16_t* row_offsets_parts;
    const uint32_t* branch_parts;
    const ValueScalar* values_parts;
    uint16_t* st_row_offsets;
    uint32_t* st_branch;
    ValVec* st_values;

   public:
    __device__ __forceinline__ SparseTile(
        IndexScalar m, IndexScalar k, IndexScalar nnz_max,
        const uint16_t* __restrict__ row_offsets_parts,
        const uint32_t* __restrict__ branch_parts,
        const ValueScalar* __restrict__ values_parts, uint16_t* st_row_offsets,
        uint32_t* st_branch, ValueScalar* st_values)
        : m(m),
          n_parts_per_line((k + K - 1) / K),
          nnz_max(nnz_max),
          n_cols_per_branch(4),
          row_offsets_parts(row_offsets_parts),
          branch_parts(branch_parts),
          values_parts(values_parts),
          st_row_offsets(st_row_offsets),
          st_branch(reinterpret_cast<uint32_t*>(st_branch)),
          st_values(reinterpret_cast<ValVec*>(st_values)) {}

    __device__ __forceinline__ void load(IndexScalar row_idx,
                                         IndexScalar col_idx) {
      IndexScalar part_idx = row_idx / Y * n_parts_per_line + col_idx / K;
      const uint16_t* row_offsets_part = row_offsets_parts + part_idx * Y;
      for (IndexScalar i = threadIdx.x; i < Y; i += NThreads) {
        st_row_offsets[i] = row_offsets_part[i];
      }

      auto branch_part = branch_parts + part_idx * nnz_max / n_cols_per_branch;
      auto values_part =
          reinterpret_cast<const ValVec*>(values_parts + part_idx * nnz_max);
      const IndexScalar NOps = nnz_max / N;
      for (IndexScalar j = threadIdx.x; j < NOps; j += NThreads) {
        st_branch[j] = branch_part[j];
        st_values[j] = values_part[j];
      }
    }
  };

  class DenseTile {
    IndexScalar k;
    IndexScalar n;
    IndexScalar col_idx;
    const ValueScalar* dense_matrix;
    ValueVector* dt;

   public:
    __device__ __forceinline__
    DenseTile(IndexScalar k, IndexScalar n,
              const ValueScalar* __restrict__ dense_matrix, ValueScalar* dt)
        : k(k),
          n(n),
          col_idx(blockIdx.x * X),
          dense_matrix(dense_matrix + col_idx),
          dt(reinterpret_cast<ValueVector*>(dt)) {}

    __device__ __forceinline__ void load(IndexScalar row_idx) {
#pragma unroll
      for (int i = 0; i < K; i++) {
        if (row_idx + i >= k) {
          return;
        }
        const ValueVector* base = reinterpret_cast<const ValueVector*>(
            dense_matrix + (row_idx + i) * n);
        if (col_idx + threadIdx.x * NScalarPerVector < n) {
          dt[i] = __ldg(base + threadIdx.x);
        }
      }
    }
  };

  class OutputTile {
    IndexScalar m;
    IndexScalar n;
    IndexScalar col_idx;
    ValueScalar* output_matrix;
    ValueVector* ot;

   public:
    __device__ __forceinline__ OutputTile(IndexScalar m, IndexScalar n,
                                          ValueScalar* output_matrix,
                                          ValueScalar* ot)
        : m(m),
          n(n),
          col_idx(blockIdx.x * X),
          output_matrix(output_matrix + col_idx),
          ot(reinterpret_cast<ValueVector*>(ot)) {}

    __device__ __forceinline__ void store(IndexScalar row_idx) {
      ValueVector* matrix =
          reinterpret_cast<ValueVector*>(output_matrix + row_idx * n);
#pragma unroll
      for (IndexScalar i = 0; i < Y; i++) {
        if (row_idx + i >= m) {
          break;
        }
        if (col_idx + threadIdx.x * NScalarPerVector < n) {
          matrix[threadIdx.x] = ot[i];
        }
        matrix = reinterpret_cast<ValueVector*>(
            reinterpret_cast<ValueScalar*>(matrix) + n);
      }
    }

    __device__ __forceinline__ void clear() {
      memset(reinterpret_cast<ValueScalar*>(ot), 0,
             sizeof(ValueScalar) * ot_size);
    }
  };

  __device__ __forceinline__ static void asm_branch(ValueScalar* ot,
                                                    uint32_t branch,
                                                    const ValueScalar* st,
                                                    const ValueScalar* dt) {
    asm volatile(SPMM_BRANCH(ot, branch, st, dt));
  }

  class Compute {
   public:
    const uint16_t* st_row_offsets;
    const uint32_t* st_branch;
    const ValueScalar* st_values;
    const ValueScalar* dt;
    ValueVector* ot;
    __device__ __forceinline__ Compute(const uint16_t* st_row_offsets,
                                       const uint32_t* st_branch,
                                       const ValueScalar* st_values,
                                       const ValueScalar* dt, ValueScalar* ot)
        : st_row_offsets(st_row_offsets),
          st_branch(st_branch),
          st_values(st_values),
          dt(dt),
          ot(reinterpret_cast<ValueVector*>(ot)) {}

    __device__ __forceinline__ void tile_mac() {
      uint16_t start = 0, end;
#pragma unroll Y
      for (IndexScalar i = 0; i < Y; i++) {
        end = st_row_offsets[i];
        ValueScalar* _ot = reinterpret_cast<ValueScalar*>(ot + i);
        for (auto j = start; j < end; j += 4) {
          const ValueScalar* val = st_values + j;
          asm_branch(_ot, st_branch[j / 4], val, dt);
        }
        start = end;
      }
    }
  };

  static __device__ __forceinline__ void spmm(
      IndexScalar m, IndexScalar k, IndexScalar n, IndexScalar n_parts,
      IndexScalar nnz_max, const uint16_t* __restrict__ row_offsets_parts,
      const uint32_t* __restrict__ branch_parts,
      const ValueScalar* __restrict__ values_parts,
      const ValueScalar* __restrict__ dense_matrix,
      ValueScalar* __restrict__ output_matrix) {

    // sparse tile
    __shared__ uint16_t st_row_offsets[Y];
    __shared__ __align__(16) uint32_t st_branch[st_size / 4];
    __shared__ __align__(16) ValueScalar st_values[st_size];
    SparseTile sparse_tile(m, k, nnz_max, row_offsets_parts, branch_parts,
                           values_parts, st_row_offsets, st_branch, st_values);

    // dense tile
    __align__(16) ValueScalar dt[dt_size] = {};
    DenseTile dense_tile(k, n, dense_matrix, dt);

    // output tile
    __align__(16) ValueScalar ot[ot_size] = {};
    OutputTile output_tile(m, n, output_matrix, ot);

    // compute
    Compute compute(st_row_offsets, st_branch, st_values, dt, ot);

    for (IndexScalar sparse_tile_row_idx = 0; sparse_tile_row_idx < m;
         sparse_tile_row_idx += Y) {
      for (IndexScalar dense_tile_row_idx = 0; dense_tile_row_idx < k;
           dense_tile_row_idx += K) {
        sparse_tile.load(sparse_tile_row_idx, dense_tile_row_idx);
        // __syncthreads();
        dense_tile.load(dense_tile_row_idx);
        compute.tile_mac();
      }
      output_tile.store(sparse_tile_row_idx);
      output_tile.clear();
    }
  }
};

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, typename ColIdxVector, IndexScalar Y,
          IndexScalar K, IndexScalar X, int NThreads>
__global__ void __launch_bounds__(NThreads)
    spmm_batch_kernel(IndexScalar m, IndexScalar k, IndexScalar n,
                      IndexScalar n_parts, IndexScalar nnz_max,
                      const uint16_t* __restrict__ row_offsets_parts,
                      const uint32_t* __restrict__ branch_parts,
                      const ValueScalar* __restrict__ values_parts,
                      const ValueScalar* __restrict__ dense_matrix,
                      ValueScalar* __restrict__ output_matrix) {
  Batch<IndexScalar, ValueScalar, IndexVector, ValueVector, ColIdxVector, Y, K,
        X, NThreads>::spmm(m, k, n, n_parts, nnz_max, row_offsets_parts,
                           branch_parts, values_parts, dense_matrix,
                           output_matrix);
}

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, typename ColIdxVector, IndexScalar Y,
          IndexScalar K, IndexScalar X, int NThreads>
cudaError_t spmm_batch(IndexScalar m, IndexScalar k, IndexScalar n,
                       IndexScalar n_parts, IndexScalar nnz_max,
                       const uint16_t* __restrict__ row_offsets_parts,
                       const uint32_t* __restrict__ branch_parts,
                       const ValueScalar* __restrict__ values_parts,
                       const ValueScalar* __restrict__ dense_matrix,
                       ValueScalar* __restrict__ output_matrix) {
  dim3 grid_dim(ceil(static_cast<float>(n) / X));
  dim3 block_dim(NThreads);
  spmm_batch_kernel<IndexScalar, ValueScalar, IndexVector, ValueVector,
                    ColIdxVector, Y, K, X, NThreads><<<grid_dim, block_dim>>>(
      m, k, n, n_parts, nnz_max, row_offsets_parts, branch_parts, values_parts,
      dense_matrix, output_matrix);
  CUDA_CALL(cudaDeviceSynchronize());
  return cudaGetLastError();
}

cudaError_t spmm_batch(int m, int k, int n, int n_parts, int nnz_max,
                       const uint16_t* __restrict__ row_offsets_parts,
                       const uint32_t* __restrict__ branch_parts,
                       const float* __restrict__ values_parts,
                       const float* __restrict__ dense_matrix,
                       float* __restrict__ output_matrix) {
  // if (n % 4 == 0) {
  return spmm_batch<int, float, int4, float4, char, 32, 16, 128, 32>(
      m, k, n, n_parts, nnz_max, row_offsets_parts, branch_parts, values_parts,
      dense_matrix, output_matrix);
  // } else if (n % 2 == 0) {
  //   return spmm_batch<int, float, int2, float2, char, 64, 32, 64, 32>(
  //       m, k, n, n_parts, nnz_max, row_offsets_parts, column_indices_parts,
  //       values_parts, dense_matrix, output_matrix);
  // } else {
  //   return spmm_batch<int, float, int, float, char, 64, 32, 32, 32>(
  //       m, k, n, n_parts, nnz_max, row_offsets_parts, column_indices_parts,
  //       values_parts, dense_matrix, output_matrix);
  // }
}