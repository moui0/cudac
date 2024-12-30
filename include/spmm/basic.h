#ifndef __BASIC_H__
#define __BASIC_H__

#include <driver_types.h>
#include "utils/matrix_utils.h"

void spmm_cpu(const SPC::SparseMatrix& a, const SPC::Matrix& b, SPC::Matrix& c);

void spmm0_1(int m, int n, int k, const int* row_offsets,
             const int* column_indices, const float* values,
             const float* dense_matrix, float* output_matrix);

void spmm0_2(int m, int n, int k, const int* row_offsets,
             const int* column_indices, const float* values,
             const float* dense_matrix, float* output_matrix);

void spmm_tile(int m, int k, int n, const int* __restrict__ row_offsets,
               const int* __restrict__ column_indices,
               const float* __restrict__ values,
               const float* __restrict__ dense_matrix,
               float* __restrict__ output_matrix);

cudaError_t spmm_roma(int m, int k, int n, const int* __restrict__ row_indices,
                      const int* __restrict__ row_offsets,
                      const int* __restrict__ column_indices,
                      const float* __restrict__ values,
                      const float* __restrict__ dense_matrix,
                      float* __restrict__ output_matrix);

#endif  // __BASIC_H__