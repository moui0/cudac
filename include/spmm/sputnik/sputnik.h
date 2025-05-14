#ifndef CUDA_SPMM_H_
#define CUDA_SPMM_H_


#include <cuda_runtime_api.h>
#include <driver_types.h>
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

namespace SPC {
    cudaError_t SputnikSpmm(int m, int k, int n, int nonzeros,
                     const int* __restrict__ row_indices,
                     const float* __restrict__ values,
                     const int* __restrict__ row_offsets,
                     const int* __restrict__ column_indices,
                     const float* __restrict__ dense_matrix,
                     float* __restrict__ output_matrix,
                     cudaStream_t stream);

    cudaError_t SputnikSpmm(int m, int k, int n, int nonzeros,
                     const int* __restrict__ row_indices,
                     const double* __restrict__ values,
                     const int* __restrict__ row_offsets,
                     const int* __restrict__ column_indices,
                     const double* __restrict__ dense_matrix,
                     double* __restrict__ output_matrix,
                     cudaStream_t stream);

    cudaError_t CudaSpmmBiasRelu(int m, int k, int n, int nonzeros,
                             const int* __restrict__ row_indices,
                             const float* __restrict__ values,
                             const int* __restrict__ row_offsets,
                             const int* __restrict__ column_indices,
                             const float* __restrict__ dense_matrix,
                             const float* __restrict__ bias,
                             float* __restrict__ output_matrix,
                             cudaStream_t stream);

    cudaError_t CudaSpmm(int m, int k, int n, int nonzeros,
                     const int* __restrict__ row_indices,
                     const half2* __restrict__ values,
                     const int* __restrict__ row_offsets,
                     const short2* __restrict__ column_indices,
                     const half2* __restrict__ dense_matrix,
                     half2* __restrict__ output_matrix,
                     cudaStream_t stream);


    cudaError_t CudaSpmmBiasRelu(int m, int k, int n, int nonzeros,
                             const int* __restrict__ row_indices,
                             const half2* __restrict__ values,
                             const int* __restrict__ row_offsets,
                             const short2* __restrict__ column_indices,
                             const half2* __restrict__ dense_matrix,
                             const float* __restrict__ bias,
                             half2* __restrict__ output_matrix,
                             cudaStream_t stream);

    template <typename Config>
    cudaError_t CudaSpmmEx(
        int m, int k, int n, int nonzeros,
        const int* __restrict__ row_indices,
        const typename Config::ScalarValue* __restrict__ values,
        const int* __restrict__ row_offsets,
        const typename Config::ScalarIndex* __restrict__ column_indices,
        const typename Config::ScalarValue* __restrict__ dense_matrix,
        const float* __restrict__ bias,
        typename Config::ScalarValue* __restrict__ output_matrix,
        cudaStream_t stream);
}

class Sputnik {
public:
    SPC::Matrix &output_matrix;
    SPC::CudaSparseMatrix<half2> sparse_matrix_gpu;
    SPC::CudaMatrix<half2> dense_matrix_gpu;
    SPC::CudaMatrix<half2> output_matrix_gpu;

    Sputnik(SPC::SparseMatrix &a, SPC::Matrix &b, SPC::Matrix &c)
        : output_matrix(c),
        sparse_matrix_gpu(SPC::SparseMatrix(a.Rows(), a.Columns(), SPC::Matrix(a).Values(), SPC::SORTED, 2)),
        dense_matrix_gpu(b),
        output_matrix_gpu(c) {}
    ~Sputnik() {
    }
    void call() {
        CUDA_CALL(SPC::CudaSpmm(
            sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(), dense_matrix_gpu.Columns(),
            sparse_matrix_gpu.Nonzeros(), sparse_matrix_gpu.RowIndices(),
            sparse_matrix_gpu.Values(), sparse_matrix_gpu.RowOffsets(),
            sparse_matrix_gpu.ColumnIndices(), dense_matrix_gpu.Values(),
            output_matrix_gpu.Values(), 0));
        CUDA_CALL(cudaDeviceSynchronize());
    }
    
    void result() {
        output_matrix.InitFromCudaMatrix(output_matrix_gpu);
    }
};


#endif