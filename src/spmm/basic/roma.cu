#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <vector_types.h>
#include <cassert>

#include "spmm/basic.h"
#include "utils/common_utils.h"

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          IndexScalar BlockHeight, IndexScalar BlockWidth>
class ROMA {
 public:
  static constexpr int NScalarPerVector =
      sizeof(ValueVector) / sizeof(ValueScalar);
  static constexpr IndexScalar st_size = Y * K;
  static constexpr IndexScalar dt_size = K * X / BlockWidth;
  static constexpr IndexScalar ot_size = X / BlockWidth;

  static constexpr int NVectorOpPerThreadK = K / BlockWidth / NScalarPerVector;
  static constexpr int NScalarOpPerThreadK = K / BlockWidth;
  static constexpr int NVectorOpPerThreadX = X / BlockWidth / NScalarPerVector;

  static_assert(Y == BlockHeight);
  static_assert(BlockHeight * BlockWidth == 32);
  static_assert(sizeof(IndexVector) / sizeof(IndexScalar) ==
                sizeof(ValueVector) / sizeof(ValueScalar));
  // mask check
  static_assert(NScalarPerVector <= BlockWidth);

  __device__ __forceinline__ static void mul(const int4 in, int f, int4* out) {
    out->x = in.x * f;
    out->y = in.y * f;
    out->z = in.z * f;
    out->w = in.w * f;
  }

  __device__ __forceinline__ static void mul(const int2 in, int f, int2* out) {
    out->x = in.x * f;
    out->y = in.y * f;
  }

  __device__ __forceinline__ static void mul(const int in, int f, int* out) {
    *out = in * f;
  }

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

  class SparseTile {
    IndexScalar n;
    const IndexVector* column_indices;
    const ValueVector* values;
    IndexVector* st_column_indices;
    ValueVector* st_values;

   public:
    __device__ __forceinline__
    SparseTile(IndexScalar n, IndexScalar offset,
               const IndexScalar* __restrict__ column_indices,
               const ValueScalar* __restrict__ values,
               IndexScalar* st_column_indices, ValueScalar* st_values)
        : n(n),
          column_indices(
              reinterpret_cast<const IndexVector*>(column_indices + offset) +
              threadIdx.x),
          values(reinterpret_cast<const ValueVector*>(values + offset) +
                 threadIdx.x),
          st_column_indices(reinterpret_cast<IndexVector*>(st_column_indices +
                                                           K * threadIdx.y) +
                            threadIdx.x),
          st_values(
              reinterpret_cast<ValueVector*>(st_values + K * threadIdx.y) +
              threadIdx.x) {}

    __device__ __forceinline__ void load() {
      // vector load
      IndexVector* st_col = st_column_indices;
      ValueVector* st_val = st_values;

#pragma unroll
      for (int i = 0; i < NVectorOpPerThreadK; i++) {
        mul(__ldg(column_indices), n, st_col);
        *st_val = *values;

        st_col += BlockWidth;
        st_val += BlockWidth;
        column_indices += BlockWidth;
        values += BlockWidth;
      }
    }

    __device__ __forceinline__ void load_residue(int residue) {
      // scalar load
      int offset = threadIdx.x * (NScalarPerVector - 1);
      IndexScalar* st_col =
          reinterpret_cast<IndexScalar*>(st_column_indices) - offset;
      ValueScalar* st_val = reinterpret_cast<ValueScalar*>(st_values) - offset;
      const IndexScalar* col =
          reinterpret_cast<const IndexScalar*>(column_indices) - offset;
      const ValueScalar* val =
          reinterpret_cast<const ValueScalar*>(values) - offset;

#pragma unroll
      for (int i = 0; i < NScalarOpPerThreadK; i++) {
        if (residue <= static_cast<int>(threadIdx.x))
          return;

        mul(__ldg(col), n, st_col);
        *st_val = *val;

        st_col += BlockWidth;
        st_val += BlockWidth;
        col += BlockWidth;
        val += BlockWidth;
        residue -= BlockWidth;
      }
    }
  };

  class DenseTile {
    const IndexScalar n;
    const IndexScalar n_idx;
    const IndexScalar* offset;
    const ValueScalar* dense_matrix;
    ValueVector* dt;

   public:
    __device__ __forceinline__
    DenseTile(IndexScalar n, IndexScalar n_idx,
              const IndexScalar* __restrict__ st_column_indices,
              const ValueScalar* __restrict__ dense_matrix, ValueScalar* dt)
        : n(n),
          n_idx(n_idx),
          offset(st_column_indices + K * threadIdx.y),
          dense_matrix(dense_matrix + n_idx),
          dt(reinterpret_cast<ValueVector*>(dt)) {}

    __device__ __forceinline__ void load() {
#pragma unroll
      for (int i = 0; i < K; i++) {
        const ValueVector* base =
            reinterpret_cast<const ValueVector*>(dense_matrix + offset[i]);
#pragma unroll
        for (int j = 0; j < NVectorOpPerThreadX; j++) {
          if (n_idx + j * BlockWidth * NScalarPerVector < n) {
            dt[i * NVectorOpPerThreadX + j] = __ldg(base);
            base += BlockWidth;
          }
        }
      }
    }

    __device__ __forceinline__ void load_compute_residue(int residue,
                                                         const ValueScalar* st,
                                                         ValueScalar* ot) {
#pragma unroll
      for (int i = 0; i < K; i++) {
        if (i == residue)
          break;
        const ValueVector* base =
            reinterpret_cast<const ValueVector*>(dense_matrix + offset[i]);
#pragma unroll
        for (int j = 0; j < NVectorOpPerThreadX; j++) {
          if (n_idx + j * BlockWidth * NScalarPerVector < n) {
            acc(__ldg(base), st[i], reinterpret_cast<ValueVector*>(ot) + j);
            base += BlockWidth;
          }
        }
      }
    }
  };

  class OutputTile {
    const IndexScalar n;
    const IndexScalar m_idx;
    const IndexScalar n_idx;
    ValueVector* output_matrix;
    const ValueVector* ot;

   public:
    __device__ __forceinline__ OutputTile(IndexScalar n, IndexScalar m_idx,
                                          IndexScalar n_idx,
                                          ValueScalar* output_matrix,
                                          const ValueScalar* ot)
        : n(n),
          m_idx(m_idx),
          n_idx(n_idx),
          output_matrix(reinterpret_cast<ValueVector*>(output_matrix +
                                                       m_idx * n + n_idx)),
          ot(reinterpret_cast<const ValueVector*>(ot)) {}

    __device__ __forceinline__ void store() {
#pragma unroll
      for (int i = 0; i < NVectorOpPerThreadX; i++) {
        if (n_idx + i * BlockWidth * NScalarPerVector < n) {
          *output_matrix = ot[i];
          output_matrix += BlockWidth;
        }
      }
    }
  };

  class Compute {
    const ValueScalar* st;
    const ValueScalar* dt;
    ValueScalar* ot;

   public:
    __device__ __forceinline__ Compute(const ValueScalar* st,
                                       const ValueScalar* dt, ValueScalar* ot)
        : st(st + K * threadIdx.y), dt(dt), ot(ot) {}

    __device__ __forceinline__ void tile_mac() {
#pragma unroll
      for (int i = 0; i < K; i++) {
#pragma unroll
        for (int j = 0; j < X / BlockWidth; j++) {
          ot[j] += st[i] * dt[i * X / BlockWidth + j];
        }
      }
    }
  };

  static __device__ __forceinline__ void spmm(
      IndexScalar m, IndexScalar k, IndexScalar n,
      const IndexScalar* __restrict__ row_indices,
      const IndexScalar* __restrict__ row_offsets,
      const IndexScalar* __restrict__ column_indices,
      const ValueScalar* __restrict__ values,
      const ValueScalar* __restrict__ dense_matrix,
      ValueScalar* __restrict__ output_matrix) {
    IndexScalar m_idx = blockIdx.x * Y + threadIdx.y;
    IndexScalar n_idx = blockIdx.y * X + threadIdx.x * NScalarPerVector;

    if (m_idx >= m)
      return;

    m_idx = __ldg(row_indices + m_idx);

    IndexScalar start = row_offsets[m_idx];
    IndexScalar masked = start & (NScalarPerVector - 1);
    start = start & ~(NScalarPerVector - 1);  // align
    IndexScalar end = row_offsets[m_idx + 1];
    IndexScalar nnz = end - start;

    // sparse tile
    __shared__ IndexScalar st_column_indices[st_size];
    __shared__ ValueScalar st_values[st_size];
    SparseTile sparse_tile(n, start, column_indices, values, st_column_indices,
                           st_values);

    // dense tile
    __align__(16) ValueScalar dt[dt_size] = {};
    DenseTile dense_tile(n, n_idx, st_column_indices, dense_matrix, dt);

    // output tile
    __align__(16) ValueScalar ot[ot_size] = {};
    OutputTile output_tile(n, m_idx, n_idx, output_matrix, ot);

    Compute compute(st_values, dt, ot);

    SPC::Barrier<BlockHeight, BlockWidth> barrier(threadIdx.y);

    // compute
    if (nnz >= K) {
      sparse_tile.load();
      barrier.Sync();

      // mask leading elements
      if (threadIdx.x < masked) {
        st_column_indices[threadIdx.y * K + threadIdx.x] = 0;
        st_values[threadIdx.y * K + threadIdx.x] = 0;
      }
      barrier.Sync();

      dense_tile.load();

      compute.tile_mac();
      nnz -= K;
    }
    for (; nnz >= K; nnz -= K) {
      barrier.Sync();
      sparse_tile.load();
      barrier.Sync();
      dense_tile.load();
      compute.tile_mac();
    }
    barrier.Sync();
    // residue
    sparse_tile.load_residue(nnz);
    barrier.Sync();
    dense_tile.load_compute_residue(nnz, st_values + threadIdx.y * K, ot);

    output_tile.store();
  }
};

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          IndexScalar BlockHeight, IndexScalar BlockWidth>
__global__ void __launch_bounds__(BlockHeight* BlockWidth)
    spmm_roma_kernel(IndexScalar m, IndexScalar k, IndexScalar n,
                     const IndexScalar* __restrict__ row_indices,
                     const IndexScalar* __restrict__ row_offsets,
                     const IndexScalar* __restrict__ column_indices,
                     const ValueScalar* __restrict__ values,
                     const ValueScalar* __restrict__ dense_matrix,
                     ValueScalar* __restrict__ output_matrix) {
  ROMA<IndexScalar, ValueScalar, IndexVector, ValueVector, Y, K, X, BlockHeight,
       BlockWidth>::spmm(m, k, n, row_indices, row_offsets, column_indices,
                         values, dense_matrix, output_matrix);
}

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          IndexScalar BlockHeight, IndexScalar BlockWidth>
cudaError_t spmm_roma(IndexScalar m, IndexScalar k, IndexScalar n,
                      const IndexScalar* __restrict__ row_indices,
                      const IndexScalar* __restrict__ row_offsets,
                      const IndexScalar* __restrict__ column_indices,
                      const ValueScalar* __restrict__ values,
                      const ValueScalar* __restrict__ dense_matrix,
                      ValueScalar* __restrict__ output_matrix) {
  dim3 grid_dim(ceil(static_cast<float>(m) / Y),
                ceil(static_cast<float>(n) / X));
  dim3 block_dim(BlockWidth, BlockHeight);
  spmm_roma_kernel<IndexScalar, ValueScalar, IndexVector, ValueVector, Y, K, X,
                   BlockHeight, BlockWidth><<<grid_dim, block_dim>>>(
      m, k, n, row_indices, row_offsets, column_indices, values, dense_matrix,
      output_matrix);
  return cudaGetLastError();
}

template cudaError_t spmm_roma<int, float, int4, float4, 1, 32, 32, 1, 32>(
    int m, int k, int n, const int* __restrict row_indices,
    const int* __restrict row_offsets, const int* __restrict column_indices,
    const float* __restrict values, const float* __restrict dense_matrix,
    float* __restrict output_matrix);

template cudaError_t spmm_roma<int, float, int2, float2, 2, 32, 32, 2, 16>(
    int m, int k, int n, const int* __restrict row_indices,
    const int* __restrict row_offsets, const int* __restrict column_indices,
    const float* __restrict values, const float* __restrict dense_matrix,
    float* __restrict output_matrix);

cudaError_t spmm_roma(int m, int k, int n, const int* __restrict__ row_indices,
                      const int* __restrict__ row_offsets,
                      const int* __restrict__ column_indices,
                      const float* __restrict__ values,
                      const float* __restrict__ dense_matrix,
                      float* __restrict__ output_matrix) {
  if (n % 4 == 0) {
    return spmm_roma<int, float, int4, float4, 4, 32, 32, 4, 8>(
        m, k, n, row_indices, row_offsets, column_indices, values, dense_matrix,
        output_matrix);
  } else if (n % 2 == 0) {
    return spmm_roma<int, float, int2, float2, 2, 32, 32, 2, 16>(
        m, k, n, row_indices, row_offsets, column_indices, values, dense_matrix,
        output_matrix);
  } else {
    return spmm_roma<int, float, int, float, 1, 32, 32, 1, 32>(
        m, k, n, row_indices, row_offsets, column_indices, values, dense_matrix,
        output_matrix);
  }
}