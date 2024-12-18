#include <vector_types.h>
#include "spmm/basic.h"

#include <concepts>

void spmm_cpu(const SPC::SparseMatrix& a, const SPC::Matrix& b,
              SPC::Matrix& c) {
  int m = a.Rows();
  int n = a.Columns();
  int k = b.Columns();
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < k; j++) {
      double ans = 0;
      for (int l = a.RowOffsets()[i]; l < a.RowOffsets()[i + 1]; l++) {
        ans += static_cast<double>(a.Values()[l]) *
               static_cast<double>(b.Values()[a.ColumnIndices()[l] * k + j]);
      }
      c.Values()[i * k + j] = ans;
    }
  }
}

__global__ void spmm0_1_kernel(int m, int n, int k, const int* row_offsets,
                               const int* column_indices, const float* values,
                               const float* dense_matrix,
                               float* output_matrix) {
  for (int i = blockIdx.x; i < m; i += gridDim.x) {
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
      float ans = 0;
      for (int l = row_offsets[i]; l < row_offsets[i + 1]; l++) {
        ans += values[l] * dense_matrix[column_indices[l] * k + j];
      }
      output_matrix[i * k + j] = ans;
    }
  }
}

void spmm0_1(int m, int n, int k, const int* row_offsets,
             const int* column_indices, const float* values,
             const float* dense_matrix, float* output_matrix) {
  spmm0_1_kernel<<<m, 128>>>(m, n, k, row_offsets, column_indices, values,
                             dense_matrix, output_matrix);
}

__global__ void spmm0_2_kernel(int m, int n, int k, const int* row_offsets,
                               const int* column_indices, const float* values,
                               const float* dense_matrix,
                               float* output_matrix) {
  for (int i = blockIdx.x; i < m; i += gridDim.x) {
    for (int l = threadIdx.x; l < k; l += blockDim.x) {
      output_matrix[i * k + l] = 0;
    }
    for (int j = row_offsets[i]; j < row_offsets[i + 1]; j++) {
      for (int l = threadIdx.x; l < k; l += blockDim.x) {
        output_matrix[i * k + l] +=
            values[j] * dense_matrix[column_indices[j] * k + l];
      }
    }
  }
}

void spmm0_2(int m, int n, int k, const int* row_offsets,
             const int* column_indices, const float* values,
             const float* dense_matrix, float* output_matrix) {
  spmm0_2_kernel<<<m, 128>>>(m, n, k, row_offsets, column_indices, values,
                             dense_matrix, output_matrix);
}

template <std::integral Index, std::floating_point Value, Index Y, Index K,
          Index X, Index BlockHeight, Index BlockWidth>
class Tile2D {
 public:
  typedef typename std::conditional<std::is_same<Value, double>::value, double4,
                                    float4>::type ValueVector;

  static constexpr int NValuePerVector = sizeof(ValueVector) / sizeof(Value);
  static constexpr Index st_size = Y * K;
  static constexpr Index dt_size = K * X / BlockWidth;
  static constexpr Index ot_size = X / BlockWidth;

  static_assert(Y == BlockHeight);
  static_assert(BlockHeight * BlockWidth == 32);
  static_assert(NValuePerVector * BlockWidth == K);

  class SparseTile {
    const Index* column_indices;
    const Value* values;
    Index* st_column_indices;
    Value* st_values;
    Index offset;

   public:
    __device__ __forceinline__
    SparseTile(Index offset, const Index* __restrict__ column_indices,
               const Value* __restrict__ values, Index* st_column_indices,
               Value* st_values)
        : column_indices(column_indices + offset +
                         NValuePerVector * threadIdx.x),
          values(values + offset + NValuePerVector * threadIdx.x),
          st_column_indices(st_column_indices + K * threadIdx.y +
                            NValuePerVector * threadIdx.x),
          st_values(st_values + K * threadIdx.y +
                    NValuePerVector * threadIdx.x) {}

    __device__ __forceinline__ void load() {
#pragma unroll
      // TODO: vector memory access
      for (int i = 0; i < NValuePerVector; i++) {
        st_column_indices[i] = column_indices[i];
        st_values[i] = values[i];
      }
      column_indices += K;
      values += K;
    }

    __device__ __forceinline__ void load_residue(int residue) {
#pragma unroll
      for (int i = 0; i < NValuePerVector; i++) {
        if (residue <= threadIdx.x * NValuePerVector + i)
          return;
        st_column_indices[i] = column_indices[i];
        st_values[i] = values[i];
      }
    }
  };

  class DenseTile {
    Index n;
    Index n_idx;
    const Index* st_column_indices;
    const Value* dense_matrix;
    Value* dt;

   public:
    __device__ __forceinline__
    DenseTile(Index n, Index n_idx, const Index* __restrict__ st_column_indices,
              const Value* __restrict__ dense_matrix, Value* dt)
        : n(n),
          n_idx(n_idx),
          st_column_indices(st_column_indices + K * threadIdx.y),
          dense_matrix(dense_matrix),
          dt(dt) {}

    __device__ __forceinline__ void load() {
#pragma unroll
      for (int i = 0; i < K; i++) {
#pragma unroll
        // TODO vector memory access
        for (int j = 0; j < NValuePerVector; j++) {
          if (n_idx + j < n) {
            dt[i * NValuePerVector + j] =
                dense_matrix[st_column_indices[i] * n + n_idx + j];
          }
        }
      }
    }

    __device__ __forceinline__ void load_residue(int residue) {
#pragma unroll
      for (int i = 0; i < K; i++) {
        if (i == residue)
          break;
#pragma unroll
        for (int j = 0; j < NValuePerVector; j++) {
          if (n_idx + j < n) {
            dt[i * NValuePerVector + j] =
                dense_matrix[st_column_indices[i] * n + n_idx + j];
          }
        }
      }
    }
  };

  class OutputTile {
    const Index n;
    Index m_idx;
    Index n_idx;
    Value* output_matrix;
    const Value* ot;

   public:
    __device__ __forceinline__ OutputTile(Index n, Index m_idx, Index n_idx,
                                          Value* __restrict__ output_matrix,
                                          const Value* ot)
        : n(n),
          m_idx(m_idx),
          n_idx(n_idx),
          output_matrix(output_matrix),
          ot(ot) {}

    __device__ __forceinline__ void save() {
#pragma unroll
      // TODO: vector memory access
      for (int i = 0; i < NValuePerVector; i++) {
        if (n_idx + i < n) {
          output_matrix[m_idx * n + n_idx + i] = ot[i];
        }
      }
    }
  };

  class Compute {
    const Value* st;
    const Value* dt;
    Value* ot;

   public:
    __device__ __forceinline__ Compute(const Value* st, const Value* dt,
                                       Value* ot)
        : st(st + K * threadIdx.y), dt(dt), ot(ot) {}

    __device__ __forceinline__ void tile_mac() {
#pragma unroll
      for (int i = 0; i < K; i++) {
#pragma unroll
        for (int j = 0; j < NValuePerVector; j++) {
          ot[j] += st[i] * dt[i * NValuePerVector + j];
        }
      }
    }

    __device__ __forceinline__ void tile_mac_residue(int residue) {
#pragma unroll
      for (int i = 0; i < K; i++) {
        if (i == residue)
          break;
#pragma unroll
        for (int j = 0; j < NValuePerVector; j++) {
          ot[j] += st[i] * dt[i * NValuePerVector + j];
        }
      }
    }
  };

  __device__ __forceinline__ static void spmm(
      Index m, Index k, Index n, const Index* __restrict__ row_offsets,
      const Index* __restrict__ column_indices,
      const Value* __restrict__ values, const Value* __restrict__ dense_matrix,
      Value* __restrict__ output_matrix) {
    Index m_idx = blockIdx.y * Y + threadIdx.y;
    Index n_idx = blockIdx.x * X + threadIdx.x * NValuePerVector;

    if (m_idx >= m)
      return;

    Index start = row_offsets[m_idx];
    Index end = row_offsets[m_idx + 1];
    Index nnz = end - start;

    // sparse tile
    __shared__ Index st_column_indices[st_size];
    __shared__ Value st_values[st_size];
    SparseTile sparse_tile(start, column_indices, values, st_column_indices,
                           st_values);

    // dense tile
    __align__(16) Value dt[dt_size] = {};
    DenseTile dense_tile(n, n_idx, st_column_indices, dense_matrix, dt);

    // output tile
    __align__(16) Value ot[ot_size] = {};
    OutputTile output_tile(n, m_idx, n_idx, output_matrix, ot);

    Compute compute(st_values, dt, ot);

    // compute
    for (; nnz >= K; nnz -= K) {
      sparse_tile.load();
      // __syncthreads();
      dense_tile.load();
      compute.tile_mac();
    }
    // residue
    sparse_tile.load_residue(nnz);
    // __syncthreads();
    dense_tile.load_residue(nnz);
    compute.tile_mac_residue(nnz);

    output_tile.save();
  }
};

template <std::integral Index, std::floating_point Value, Index Y, Index K,
          Index X, Index BlockHeight, Index BlockWidth>
__global__ void spmm_tile_kernel(Index m, Index k, Index n,
                                 const Index* row_offsets,
                                 const Index* column_indices,
                                 const Value* values, const Value* dense_matrix,
                                 Value* output_matrix) {
  Tile2D<Index, Value, Y, K, X, BlockHeight, BlockWidth>::spmm(
      m, k, n, row_offsets, column_indices, values, dense_matrix,
      output_matrix);
}

template <std::integral Index, std::floating_point Value, Index Y, Index K,
          Index X, Index BlockHeight, Index BlockWidth>
void spmm_tile(Index m, Index k, Index n, const Index* row_offsets,
               const Index* column_indices, const Value* values,
               const Value* dense_matrix, Value* output_matrix) {
  dim3 grid_dim(ceil(static_cast<float>(n) / X),
                ceil(static_cast<float>(m) / Y));
  dim3 block_dim(BlockWidth, BlockHeight);
  spmm_tile_kernel<Index, Value, Y, K, X, BlockHeight, BlockWidth>
      <<<grid_dim, block_dim>>>(m, k, n, row_offsets, column_indices, values,
                                dense_matrix, output_matrix);
}

void spmm_tile(int m, int k, int n, const int* __restrict__ row_offsets,
               const int* __restrict__ column_indices,
               const float* __restrict__ values,
               const float* __restrict__ dense_matrix,
               float* __restrict__ output_matrix) {
  spmm_tile<int, float, 4, 32, 32, 4, 8>(m, k, n, row_offsets, column_indices,
                                         values, dense_matrix, output_matrix);
}
