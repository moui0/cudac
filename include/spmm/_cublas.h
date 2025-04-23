#ifndef __CUBLAS_H__
#define __CUBLAS_H__

#include <cublas_v2.h>

#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

class CuBLAS {
 public:
  cublasHandle_t handle;

  int m, n, k;
  SPC::Matrix& output_matrix;
  SPC::CudaMatrix<half>* sparse_matrix_gpu;
  SPC::CudaMatrix<half>* dense_matrix_gpu;
  SPC::CudaMatrix<half>* output_matrix_gpu;
  bool transposed;

  CuBLAS(SPC::SparseMatrix& sparse_matrix, SPC::Matrix& dense_matrix,
         SPC::Matrix& output_matrix, bool transposed = false)
      : output_matrix(output_matrix), transposed(transposed) {
    if (!transposed) {
      dense_matrix.Transpose();
      output_matrix.Transpose();
    }

    m = output_matrix.Columns();
    n = output_matrix.Rows();
    k = sparse_matrix.Columns();

    sparse_matrix_gpu = new SPC::CudaMatrix<half>(SPC::Matrix(sparse_matrix));
    dense_matrix_gpu = new SPC::CudaMatrix<half>(dense_matrix);
    output_matrix_gpu = new SPC::CudaMatrix<half>(output_matrix);

    CUBLAS_CALL(cublasCreate_v2(&handle));
    CUBLAS_CALL(cublasSetStream_v2(handle, 0));
    CUBLAS_CALL(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    CUDA_CALL(cudaDeviceSynchronize());
  }

  ~CuBLAS() {
    delete sparse_matrix_gpu;
    delete dense_matrix_gpu;
    delete output_matrix_gpu;
  }

  void call() {
    const float alpha = 1.0;
    const float beta = 0.0;
    cublasGemmAlgo_t CuBlasALG = static_cast<cublasGemmAlgo_t>(0);
    CUBLAS_CALL(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, sparse_matrix_gpu->Columns(),
        &alpha, sparse_matrix_gpu->Values(), CUDA_R_16F, k,
        dense_matrix_gpu->Values(), CUDA_R_16F, k, &beta,
        output_matrix_gpu->Values(), CUDA_R_16F, m, CUDA_R_32F, CuBlasALG));
  }

  void result() {
    output_matrix.InitFromCudaMatrix(*output_matrix_gpu);
    if (!transposed)
      output_matrix.Transpose();
  }
};

#endif  // __CUBLAS_H__