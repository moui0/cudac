#ifndef __SPMM_CUSPARSE_H__
#define __SPMM_CUSPARSE_H__

#include "utils/matrix_utils.h"

#include <cusparse.h>

class CuSparse {
 public:
  SPC::Matrix& output_matrix;
  SPC::CudaSparseMatrix<float> a;
  SPC::CudaMatrix<float> b;
  SPC::CudaMatrix<float> c;
  CuSparse(SPC::SparseMatrix& sparse, SPC::Matrix& dense,
               SPC::Matrix& output)
      : output_matrix(output), a(sparse), b(dense), c(output) {
    CUSPARSE_CALL(cusparseCreate(&handle));
    CUSPARSE_CALL(cusparseCreateCsr(
        &matA, a.Rows(), a.Columns(), a.Nonzeros(), a.RowOffsets(),
        a.ColumnIndices(), a.Values(), CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CUSPARSE_CALL(cusparseCreateDnMat(&matB, b.Rows(), b.Columns(), b.Columns(),
                                      b.Values(), CUDA_R_32F,
                                      CUSPARSE_ORDER_ROW));
    CUSPARSE_CALL(cusparseCreateDnMat(&matC, c.Rows(), c.Columns(), c.Columns(),
                                      c.Values(), CUDA_R_32F,
                                      CUSPARSE_ORDER_ROW));
    CUSPARSE_CALL(cusparseSpMM_bufferSize(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC,
        CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufferSize));
    CUDA_CALL(cudaMalloc(&dBuffer, bufferSize));
  }

  ~CuSparse() {
    CUSPARSE_CALL(cusparseDestroySpMat(matA));
    CUSPARSE_CALL(cusparseDestroyDnMat(matB));
    CUSPARSE_CALL(cusparseDestroyDnMat(matC));
    CUSPARSE_CALL(cusparseDestroy(handle));
  }

  void call() {
    CUSPARSE_CALL(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                               CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA,
                               matB, &beta, matC, CUDA_R_32F,
                               CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));
  }

  void result() { output_matrix.InitFromCudaMatrix(c); }

  cusparseHandle_t handle = nullptr;
  cusparseSpMatDescr_t matA;
  cusparseDnMatDescr_t matB, matC;
  void* dBuffer = NULL;
  size_t bufferSize = 0;
  float alpha = 1.0f;
  float beta = 0.0f;
};

inline void spmm_cusparse(SPC::SparseMatrix& a, SPC::Matrix& b,
                          SPC::Matrix& c) {
  CuSparse cusparse(a, b, c);
  cusparse.call();
  cusparse.result();
}

#endif  // __SPMM_CUSPARSE_H__
