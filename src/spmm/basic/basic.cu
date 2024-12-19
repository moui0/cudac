#include <vector_types.h>

#include "spmm/basic.h"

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
