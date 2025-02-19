#include <vector_types.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "spmm/batch.h"

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          int NThreads>
class Batch {
  static constexpr int NScalarPerVector =
      sizeof(ValueVector) / sizeof(ValueScalar);
  static constexpr int NIterSparseY = Y / NThreads;
  static constexpr int NVectorOpPerThreadX = X / NThreads / NScalarPerVector;

  static constexpr IndexScalar st_size = Y * K;
  static constexpr IndexScalar dt_size = K * X / NThreads;
  static constexpr IndexScalar ot_size = Y * X / NThreads;

  static_assert(NThreads == 32);
  static_assert(Y >= NThreads && Y % NThreads == 0);
  static_assert(K == NThreads);
  static_assert(X == NThreads * NScalarPerVector);

  static_assert(std::is_same<ValueVector, ValueScalar>() &&
                std::is_same<IndexVector, IndexScalar>());
  typedef char ColIdxVector;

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
    IndexScalar m;
    IndexScalar n_parts_per_line;
    IndexScalar nnz_max;
    const uint16_t* row_offsets_parts;
    const uint8_t* column_indices_parts;
    const ValueScalar* values_parts;
    uint16_t* st_row_offsets;
    ColIdxVector* st_column_indices;
    ValueVector* st_values;

   public:
    __device__ __forceinline__ SparseTile(
        IndexScalar m, IndexScalar k, IndexScalar nnz_max,
        const uint16_t* __restrict__ row_offsets_parts,
        const uint8_t* __restrict__ column_indices_parts,
        const ValueScalar* __restrict__ values_parts, uint16_t* st_row_offsets,
        uint8_t* st_columns_indices, ValueScalar* st_values)
        : m(m),
          n_parts_per_line((k + K - 1) / K),
          nnz_max(nnz_max),
          row_offsets_parts(row_offsets_parts),
          column_indices_parts(column_indices_parts),
          values_parts(values_parts),
          st_row_offsets(st_row_offsets),
          st_column_indices(
              reinterpret_cast<ColIdxVector*>(st_columns_indices)),
          st_values(reinterpret_cast<ValueVector*>(st_values)) {}

    __device__ __forceinline__ void load(IndexScalar row_idx,
                                         IndexScalar col_idx) {
      IndexScalar part_idx = row_idx / Y * n_parts_per_line + col_idx / K;
      const uint16_t* row_offsets_part = row_offsets_parts + part_idx * (Y + 1);
      const ColIdxVector* column_indices_part =
          reinterpret_cast<const ColIdxVector*>(column_indices_parts +
                                                part_idx * nnz_max);
      const ValueVector* values_part = reinterpret_cast<const ValueVector*>(
          values_parts + part_idx * nnz_max);

#pragma unroll
      for (IndexScalar i = 0; i <= Y; i++) {
        st_row_offsets[i] = row_offsets_part[i];
      }

      assert(nnz_max % NScalarPerVector == 0);
      const IndexScalar NOps = nnz_max / NScalarPerVector;
      for (IndexScalar j = threadIdx.x; j < NOps; j += NThreads) {
        st_column_indices[j] = column_indices_part[j];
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
        ValueVector* _dt = dt + i * NVectorOpPerThreadX;
        if (col_idx + threadIdx.x * NScalarPerVector < n) {
          *_dt = __ldg(base + threadIdx.x);
          base++;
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
        ValueVector* base = matrix + threadIdx.x;
        ValueVector* _ot = ot + i * NVectorOpPerThreadX;
#pragma unroll
        for (IndexScalar j = 0; j < NVectorOpPerThreadX; j++) {
          if (col_idx + (threadIdx.x + j) * NScalarPerVector < n) {
            *base = _ot[j];
            base++;
          }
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

  class Compute {
   public:
    const uint16_t* st_row_offsets;
    const uint8_t* st_columns;
    const ValueScalar* st_values;
    const ValueVector* dt;
    ValueVector* ot;
    __device__ __forceinline__ Compute(const uint16_t* st_row_offsets,
                                       const uint8_t* st_columns,
                                       const ValueScalar* st_values,
                                       const ValueScalar* dt, ValueScalar* ot)
        : st_row_offsets(st_row_offsets),
          st_columns(st_columns),
          st_values(st_values),
          dt(reinterpret_cast<const ValueVector*>(dt)),
          ot(reinterpret_cast<ValueVector*>(ot)) {}

    __device__ __forceinline__ void tile_mac() {
#pragma unroll
      for (IndexScalar i = 0; i < Y; i++) {
        uint16_t start = st_row_offsets[i], end = st_row_offsets[i + 1];
        for (IndexScalar j = start; j < end; j++) {
#pragma unroll
          for (IndexScalar l = 0; l < NVectorOpPerThreadX; l++) {
            acc(dt[st_columns[j] * NVectorOpPerThreadX + l], st_values[j],
                ot + i * NVectorOpPerThreadX + l);
          }
        }
      }
    }
  };

  static __device__ __forceinline__ void spmm(
      IndexScalar m, IndexScalar k, IndexScalar n, IndexScalar n_parts,
      IndexScalar nnz_max, const uint16_t* __restrict__ row_offsets_parts,
      const uint8_t* __restrict__ column_indices_parts,
      const ValueScalar* __restrict__ values_parts,
      const ValueScalar* __restrict__ dense_matrix,
      ValueScalar* __restrict__ output_matrix) {

    // sparse tile
    __shared__ uint16_t st_row_offsets[Y + 1];
    __shared__ uint8_t st_column_indices[st_size];
    __shared__ ValueScalar st_values[st_size];
    SparseTile sparse_tile(m, k, nnz_max, row_offsets_parts,
                           column_indices_parts, values_parts, st_row_offsets,
                           st_column_indices, st_values);

    // dense tile
    __align__(16) ValueScalar dt[dt_size] = {};
    DenseTile dense_tile(k, n, dense_matrix, dt);

    // output tile
    __align__(16) ValueScalar ot[ot_size] = {};
    OutputTile output_tile(m, n, output_matrix, ot);

    // compute
    Compute compute(st_row_offsets, st_column_indices, st_values, dt, ot);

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
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          int NThreads>
__global__ void __launch_bounds__(NThreads)
    spmm_batch_kernel(IndexScalar m, IndexScalar k, IndexScalar n,
                      IndexScalar n_parts, IndexScalar nnz_max,
                      const uint16_t* __restrict__ row_offsets_parts,
                      const uint8_t* __restrict__ column_indices_parts,
                      const ValueScalar* __restrict__ values_parts,
                      const ValueScalar* __restrict__ dense_matrix,
                      ValueScalar* __restrict__ output_matrix) {
  Batch<IndexScalar, ValueScalar, IndexVector, ValueVector, Y, K, X,
        NThreads>::spmm(m, k, n, n_parts, nnz_max, row_offsets_parts,
                        column_indices_parts, values_parts, dense_matrix,
                        output_matrix);
}

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          int NThreads>
cudaError_t spmm_batch(IndexScalar m, IndexScalar k, IndexScalar n,
                       IndexScalar n_parts, IndexScalar nnz_max,
                       const uint16_t* __restrict__ row_offsets_parts,
                       const uint8_t* __restrict__ column_indices_parts,
                       const ValueScalar* __restrict__ values_parts,
                       const ValueScalar* __restrict__ dense_matrix,
                       ValueScalar* __restrict__ output_matrix) {
  dim3 grid_dim(ceil(static_cast<float>(n) / X));
  dim3 block_dim(NThreads);
  spmm_batch_kernel<IndexScalar, ValueScalar, IndexVector, ValueVector, Y, K, X,
                    NThreads><<<grid_dim, block_dim>>>(
      m, k, n, n_parts, nnz_max, row_offsets_parts, column_indices_parts,
      values_parts, dense_matrix, output_matrix);
  return cudaGetLastError();
}

cudaError_t spmm_batch(int m, int k, int n, int n_parts, int nnz_max,
                       const uint16_t* __restrict__ row_offsets_parts,
                       const uint8_t* __restrict__ column_indices_parts,
                       const float* __restrict__ values_parts,
                       const float* __restrict__ dense_matrix,
                       float* __restrict__ output_matrix) {
  // if (n % 4 == 0) {
  return spmm_batch<int, float, int, float, 64, 32, 32, 32>(
      m, k, n, n_parts, nnz_max, row_offsets_parts, column_indices_parts,
      values_parts, dense_matrix, output_matrix);
  // } else if (n % 2 == 0) {
  //   return spmm_batch<int, float, int2, float2, 64, 32, 32, 2, 16>(
  //       m, k, n, row_offsets, column_indices, values, dense_matrix,
  //       output_matrix);
  // } else {
  //   return spmm_batch<int, float, int, float, 64, 32, 32, 1, 32>(
  //       m, k, n, row_offsets, column_indices, values, dense_matrix,
  //       output_matrix);
  // }
}