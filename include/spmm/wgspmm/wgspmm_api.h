#ifndef __WGSPMM_API_H__
#define __WGSPMM_API_H__

#include <cuda_fp16.h>

void wgspmm(int m, int n, int k, half* zero, uint32_t* metas, half* values,
            uint32_t* reserve, uint32_t* residual_metas, int nnz_max,
            uint32_t* col_val, half* dense, half* output, half* reduction_workspace);

extern "C" void wgspmm_preprocess(char* path, int m, int k);

#endif  // __WGSPMM_API_H__