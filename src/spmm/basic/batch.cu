#include <cstdio>
#include <cstring>

#include "spmm/batch.h"

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          IndexScalar BlockHeight, IndexScalar BlockWidth>
class Batch {
  static constexpr int NScalarPerVector =
      sizeof(ValueVector) / sizeof(ValueScalar);
  static constexpr IndexScalar st_size = Y * K;
  static constexpr IndexScalar dt_size = K * X / BlockWidth;
  static constexpr IndexScalar ot_size = Y / BlockHeight * X / BlockWidth;

  static constexpr int NIterSparseY = Y / (BlockWidth * BlockHeight);
  static constexpr int NIterPerThreadY = Y / BlockHeight;
  static constexpr int NVectorOpPerThreadX = X / BlockWidth / NScalarPerVector;

  static_assert(BlockWidth * BlockHeight == 32);
  static_assert(Y >= BlockWidth * BlockHeight &&
                Y % (BlockWidth * BlockHeight) == 0);
  static_assert(K >= BlockHeight && K % BlockHeight == 0);
  static_assert(X >= BlockWidth * NScalarPerVector &&
                X % (BlockWidth * NScalarPerVector) == 0);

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
    const IndexScalar* row_offsets;
    const IndexScalar* column_indices;
    const ValueScalar* values;
    IndexScalar next[NIterSparseY];
    IndexScalar* st_column_indices;
    ValueScalar* st_values;

   public:
    __device__ __forceinline__
    SparseTile(IndexScalar m, const IndexScalar* __restrict__ row_offsets,
               const IndexScalar* __restrict__ column_indices,
               const ValueScalar* __restrict__ values,
               IndexScalar* st_column_indices, ValueScalar* st_values)
        : m(m),
          row_offsets(row_offsets),
          column_indices(column_indices),
          values(values),
          next{},
          st_column_indices(st_column_indices),
          st_values(st_values) {}

    __device__ __forceinline__ void load(IndexScalar row_idx,
                                         IndexScalar col_idx) {
      IndexScalar st_row_idx = threadIdx.y * BlockWidth + threadIdx.x;
      row_idx += st_row_idx;
#pragma unroll
      for (IndexScalar i = 0; i < NIterSparseY; i++) {
        if (row_idx >= m) {
          break;
        }
        IndexScalar start = row_offsets[row_idx];
        IndexScalar end = row_offsets[row_idx + 1];
        if (col_idx == 0) {
          next[i] = start;
        }
#pragma unroll
        for (IndexScalar j = 0; j < K; j++) {
          if (next[i] == end || column_indices[next[i]] >= col_idx + K) {
            st_column_indices[st_row_idx * K + j] = -1;
            st_values[st_row_idx * K + j] = 0;
            break;
          }
          st_column_indices[st_row_idx * K + j] = column_indices[next[i]];
          st_values[st_row_idx * K + j] = values[next[i]];
          next[i]++;
        }
        st_row_idx += BlockHeight * BlockWidth;
        row_idx += BlockHeight * BlockWidth;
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
      const ValueVector* matrix =
          reinterpret_cast<const ValueVector*>(dense_matrix + row_idx * n);
#pragma unroll
      for (IndexScalar i = 0; i < K; i++) {
        if (row_idx + i >= k) {
          break;
        }
        const ValueVector* base = matrix + threadIdx.x;
#pragma unroll
        for (IndexScalar j = 0; j < NVectorOpPerThreadX; j++) {
          if (col_idx + threadIdx.x * NScalarPerVector +
                  j * BlockWidth * NScalarPerVector <
              n) {
            dt[i * NVectorOpPerThreadX + j] = __ldg(base);
            base += BlockWidth;
          }
        }
        matrix = reinterpret_cast<const ValueVector*>(
            reinterpret_cast<const ValueScalar*>(matrix) + n);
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
      row_idx += threadIdx.y;
      ValueVector* matrix =
          reinterpret_cast<ValueVector*>(output_matrix + row_idx * n);
#pragma unroll
      for (IndexScalar i = 0; i < NIterPerThreadY; i++) {
        if (row_idx >= m) {
          break;
        }
        ValueVector* base = matrix + threadIdx.x;
#pragma unroll
        for (IndexScalar j = 0; j < NVectorOpPerThreadX; j++) {
          if (col_idx + threadIdx.x * NScalarPerVector +
                  j * BlockWidth * NScalarPerVector <
              n) {
            *base = ot[i * NVectorOpPerThreadX + j];
            base += BlockWidth;
          }
        }
        row_idx += BlockHeight;
        matrix = reinterpret_cast<ValueVector*>(
            reinterpret_cast<ValueScalar*>(matrix) + n * BlockHeight);
      }
    }

    __device__ __forceinline__ void clear() {
      memset(reinterpret_cast<ValueScalar*>(ot), 0,
             sizeof(ValueScalar) * ot_size);
    }
  };

  class Compute {
   public:
    const IndexScalar* st_columns;
    const ValueScalar* st_values;
    const ValueVector* dt;
    ValueVector* ot;
    __device__ __forceinline__ Compute(const IndexScalar* st_columns,
                                       const ValueScalar* st_values,
                                       const ValueScalar* dt, ValueScalar* ot)
        : st_columns(st_columns),
          st_values(st_values),
          dt(reinterpret_cast<const ValueVector*>(dt)),
          ot(reinterpret_cast<ValueVector*>(ot)) {}

    __device__ __forceinline__ void tile_mac() {
      // #pragma unroll
      for (IndexScalar i = 0; i < NIterPerThreadY; i++) {
        IndexScalar st_row_idx = i * BlockHeight + threadIdx.y;
#pragma unroll
        for (IndexScalar j = 0; j < K; j++) {
          IndexScalar idx = st_row_idx * K + j;
          if (st_columns[idx] == -1) {
            break;
          }
#pragma unroll
          for (IndexScalar l = 0; l < NVectorOpPerThreadX; l++) {
            acc(dt[st_columns[idx] % K * NVectorOpPerThreadX + l],
                st_values[idx], ot + i * NVectorOpPerThreadX + l);
          }
        }
      }
    }
  };

  static __device__ __forceinline__ void spmm(
      IndexScalar m, IndexScalar k, IndexScalar n,
      const IndexScalar* __restrict__ row_offsets,
      const IndexScalar* __restrict__ column_indices,
      const ValueScalar* __restrict__ values,
      const ValueScalar* __restrict__ dense_matrix,
      ValueScalar* __restrict__ output_matrix) {

    // sparse tile
    __shared__ IndexScalar st_column_indices[st_size];
    __shared__ ValueScalar st_values[st_size];
    SparseTile sparse_tile(m, row_offsets, column_indices, values,
                           st_column_indices, st_values);

    // dense tile
    __align__(16) ValueScalar dt[dt_size] = {};
    DenseTile dense_tile(k, n, dense_matrix, dt);

    // output tile
    __align__(16) ValueScalar ot[ot_size] = {};
    OutputTile output_tile(m, n, output_matrix, ot);

    // compute
    Compute compute(st_column_indices, st_values, dt, ot);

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
          IndexScalar BlockHeight, IndexScalar BlockWidth>
__global__ void __launch_bounds__(BlockHeight* BlockWidth)
    spmm_batch_kernel(IndexScalar m, IndexScalar k, IndexScalar n,
                      const IndexScalar* __restrict__ row_offsets,
                      const IndexScalar* __restrict__ column_indices,
                      const ValueScalar* __restrict__ values,
                      const ValueScalar* __restrict__ dense_matrix,
                      ValueScalar* __restrict__ output_matrix) {
  Batch<IndexScalar, ValueScalar, IndexVector, ValueVector, Y, K, X,
        BlockHeight, BlockWidth>::spmm(m, k, n, row_offsets, column_indices,
                                       values, dense_matrix, output_matrix);
}

template <typename IndexScalar, typename ValueScalar, typename IndexVector,
          typename ValueVector, IndexScalar Y, IndexScalar K, IndexScalar X,
          IndexScalar BlockHeight, IndexScalar BlockWidth>
cudaError_t spmm_batch(IndexScalar m, IndexScalar k, IndexScalar n,
                       const IndexScalar* __restrict__ row_offsets,
                       const IndexScalar* __restrict__ column_indices,
                       const ValueScalar* __restrict__ values,
                       const ValueScalar* __restrict__ dense_matrix,
                       ValueScalar* __restrict__ output_matrix) {
  dim3 grid_dim(ceil(static_cast<float>(n) / X));
  dim3 block_dim(BlockWidth, BlockHeight);
  spmm_batch_kernel<IndexScalar, ValueScalar, IndexVector, ValueVector, Y, K, X,
                    BlockHeight, BlockWidth>
      <<<grid_dim, block_dim>>>(m, k, n, row_offsets, column_indices, values,
                                dense_matrix, output_matrix);
  return cudaGetLastError();
}

cudaError_t spmm_batch(int m, int k, int n, const int* __restrict__ row_offsets,
                       const int* __restrict__ column_indices,
                       const float* __restrict__ values,
                       const float* __restrict__ dense_matrix,
                       float* __restrict__ output_matrix) {
  if (n % 4 == 0) {
    return spmm_batch<int, float, int4, float4, 64, 32, 32, 4, 8>(
        m, k, n, row_offsets, column_indices, values, dense_matrix,
        output_matrix);
  } else if (n % 2 == 0) {
    return spmm_batch<int, float, int2, float2, 64, 32, 32, 2, 16>(
        m, k, n, row_offsets, column_indices, values, dense_matrix,
        output_matrix);
  } else {
    return spmm_batch<int, float, int, float, 64, 32, 32, 1, 32>(
        m, k, n, row_offsets, column_indices, values, dense_matrix,
        output_matrix);
  }
}