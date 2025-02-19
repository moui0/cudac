#ifndef __SPMM_BATCH_H__
#define __SPMM_BATCH_H__

#include <driver_types.h>
#include <cstdint>

cudaError_t spmm_batch(int m, int k, int n, int n_parts, int nnz_max,
                       const uint16_t* __restrict__ row_offsets_parts,
                       const uint8_t* __restrict__ column_indices_parts,
                       const float* __restrict__ values_parts,
                       const float* __restrict__ dense_matrix,
                       float* __restrict__ output_matrix);

#endif  // __SPMM_BATCH_H__