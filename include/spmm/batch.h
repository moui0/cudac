#ifndef __SPMM_BATCH_H__
#define __SPMM_BATCH_H__

#include <driver_types.h>

cudaError_t spmm_batch(int m, int k, int n, const int* __restrict__ row_offsets,
                       const int* __restrict__ column_indices,
                       const float* __restrict__ values,
                       const float* __restrict__ dense_matrix,
                       float* __restrict__ output_matrix);

#endif  // __SPMM_BATCH_H__