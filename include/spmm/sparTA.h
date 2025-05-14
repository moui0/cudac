/***************************************************************************
 * Copyright 2023 The FLash-LLM Authors. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ***************************************************************************/

#if ENABLE_SPARTA

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cusparseLt.h>  // cusparseLt header
#include <cassert>
#include "spmm/sputnik/sputnik.h"
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

#define SPARTA_M 2
#define SPARTA_N 4

static void check_A1_h(half* A, int length) {
  assert(length % 4 == 0);
  for (int i = 0; i < length / 4; i++) {
    int nnz = 0;
    for (int j = 0; j < 4; j++) {
      if (__half2float(A[i * 4 + j]) != 0.0f)
        nnz++;
    }
    if (nnz > 2) {
      printf("Failed to meet 2:4 requirements!\n");
      exit(-1);
    }
  }
  printf("Succeeded in meeting 2:4 requirements!\n");
}

static void transform(half* A_h, half* A1_h, half* A2_h, int length) {
  // split the matrix A into A1 and A2
  // A1 is for the saprse tensor core, A2 is for the finegrained sparse kernel
  memset(A1_h, 0, sizeof(half) * length);
  memset(A2_h, 0, sizeof(half) * length);
  assert(length % SPARTA_N == 0);
  int nnz = 0;
  for (int i = 0; i < length / SPARTA_N; i++) {
    int start = i * SPARTA_N;
    int end = start + SPARTA_N;
    nnz = 0;
    for (int j = start; j < end; j++) {
      if (fabs(__half2float(A_h[j])) > 0.0000001) {
        if (nnz < SPARTA_M) {
          A1_h[j] = A_h[j];
        } else {
          A2_h[j] = A_h[j];
        }
        nnz++;
      }
    }
  }
  int NNZ_A = 0;
  int NNZ_A1 = 0;
  int NNZ_A2 = 0;
  for (int i = 0; i < length; i++)
    if (fabs(__half2float(A_h[i])) > 0.0000001)
      NNZ_A++;
  for (int i = 0; i < length; i++)
    if (fabs(__half2float(A1_h[i])) > 0.0000001)
      NNZ_A1++;
  for (int i = 0; i < length; i++)
    if (fabs(__half2float(A2_h[i])) > 0.0000001)
      NNZ_A2++;
  // printf("NZ_A: %2.3f \t NZ_A1: %2.3f \t NZ_A2: %2.3f\n", float(NNZ_A) / length,
  //        float(NNZ_A1) / length, float(NNZ_A2) / length);
}

class SparTA {
  half *A_h, *B_h, *C_h;
  int m, n, k;

  SPC::Matrix& output_matrix;
  // host matrix
  half *A1_h, *A2_h;
  // device matrix
  half *A1_d, *B_d, *C_d;
  // cuSPARSELt
  cusparseLtHandle_t handle;
  cusparseLtMatDescriptor_t matA, matB, matC;
  cusparseLtMatmulDescriptor_t matmul;
  cusparseLtMatmulAlgSelection_t alg_sel;
  cusparseLtMatmulPlan_t plan;
  float alpha_sparTA = 1.0f;
  float beta_sparTA = 1.0f;
  half* A1_d_compressed;
  void* workspace_d;
  // Sputnik
  SPC::CudaSparseMatrix<half2>* sparse_matrix_gpu;

 public:
  // SparTA(half* A_h, half* B_h, half* C_h, int m, int n, int k)
  //     : A_h(A_h), B_h(B_h), C_h(C_h), m(m), n(n), k(k) {
  SparTA(SPC::SparseMatrix& sparse_matrix, SPC::Matrix& dense_matrix,
         SPC::Matrix& output_matrix)
      : output_matrix(output_matrix) {
    m = sparse_matrix.Rows();
    n = output_matrix.Columns();
    k = sparse_matrix.Columns();

    SPC::Matrix sparse_matrix_dense_form(sparse_matrix);
    A_h = SPC::float2half(
        sparse_matrix_dense_form.Values(),
        sparse_matrix_dense_form.Rows() * sparse_matrix_dense_form.Columns());
    B_h = SPC::float2half(dense_matrix.Values(),
                          dense_matrix.Rows() * dense_matrix.Columns());
    memset(output_matrix.Values(), 0,
           sizeof(float) * output_matrix.Rows() * output_matrix.Columns());
    C_h = SPC::float2half(output_matrix.Values(),
                          output_matrix.Rows() * output_matrix.Columns());

    A1_h = (half*)malloc(sizeof(half) * m * k);
    A2_h = (half*)malloc(sizeof(half) * m * k);
    transform(A_h, A1_h, A2_h, m * k);
    CUDA_CALL(cudaMalloc((void**)&A1_d, m * k * sizeof(half)));
    CUDA_CALL(cudaMalloc((void**)&B_d, k * n * sizeof(half)));
    CUDA_CALL(cudaMalloc((void**)&C_d, m * n * sizeof(half)));
    CUDA_CALL(
        cudaMemcpy(A1_d, A1_h, m * k * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CALL(
        cudaMemcpy(B_d, B_h, k * n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(C_d, 0, m * n * sizeof(half)));

    //--------------------------------------------------------------------------
    // cuSPARSELT
    CUSPARSE_CALL(cusparseLtInit(&handle));
    // matrix descriptor initialization
    CUSPARSE_CALL(cusparseLtStructuredDescriptorInit(
        &handle, &matA, m, k, k, (unsigned int)16, CUDA_R_16F,
        CUSPARSE_ORDER_ROW, CUSPARSELT_SPARSITY_50_PERCENT));
    CUSPARSE_CALL(cusparseLtDenseDescriptorInit(&handle, &matB, k, n, n,
                                                (unsigned int)16, CUDA_R_16F,
                                                CUSPARSE_ORDER_ROW));
    CUSPARSE_CALL(cusparseLtDenseDescriptorInit(&handle, &matC, m, n, n,
                                                (unsigned int)16, CUDA_R_16F,
                                                CUSPARSE_ORDER_ROW));
    // matmul, algorithm selection, and plan initialization
    CUSPARSE_CALL(cusparseLtMatmulDescriptorInit(
        &handle, &matmul, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, &matA, &matB, &matC, &matC,
        CUSPARSE_COMPUTE_32F));
    CUSPARSE_CALL(cusparseLtMatmulAlgSelectionInit(
        &handle, &alg_sel, &matmul, CUSPARSELT_MATMUL_ALG_DEFAULT));
    CUSPARSE_CALL(cusparseLtMatmulPlanInit(&handle, &plan, &matmul, &alg_sel));
    //--------------------------------------------------------------------------
    // Prune the A matrix (in-place) and check the correcteness
    // CUSPARSE_CALL( cusparseLtSpMMAPrune(&handle, &matmul, dA, dA,
    //                                      CUSPARSELT_PRUNE_SPMMA_TILE, stream) )
    int* valid_d;
    CUDA_CALL(cudaMalloc((void**)&valid_d, sizeof(int)));
    CUSPARSE_CALL(
        cusparseLtSpMMAPruneCheck(&handle, &matmul, A1_d, valid_d, nullptr));
    int is_valid;
    CUDA_CALL(cudaMemcpyAsync(&is_valid, valid_d, sizeof(int),
                              cudaMemcpyDeviceToHost, nullptr));
    CUDA_CALL(cudaStreamSynchronize(nullptr));
    // if (is_valid != 0) {
    //   printf(
    //       "[Warning]: The matrix has been pruned in a wrong way. "
    //       "cusparseLtMatmul will not provide correct results\n");  // Maybe there is some problem within cusparseLtSpMMAPruneCheck();
    //                                                                // return -1;
    // }
    //--------------------------------------------------------------------------
    // Compress the A matrix
    half* A1_d_compressed_buffer;
    size_t compressed_size, compressBufferSize;
    CUSPARSE_CALL(cusparseLtSpMMACompressedSize(
        &handle, &plan, &compressed_size, &compressBufferSize));
    CUDA_CALL(cudaMalloc((void**)&A1_d_compressed, compressed_size));
    CUDA_CALL(cudaMalloc((void**)&A1_d_compressed_buffer, compressBufferSize));
    CUSPARSE_CALL(cusparseLtSpMMACompress(&handle, &plan, A1_d, A1_d_compressed,
                                          A1_d_compressed_buffer, nullptr));
    //~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    // Search the best kernel
    CUSPARSE_CALL(cusparseLtMatmulSearch(&handle, &plan, &alpha_sparTA,
                                         A1_d_compressed, B_d, &beta_sparTA,
                                         C_d, C_d, nullptr, nullptr, 0));
    //~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    size_t workspace_size;
    CUSPARSE_CALL(
        cusparseLtMatmulGetWorkspace(&handle, &plan, &workspace_size));
    CUDA_CALL(cudaMalloc((void**)&workspace_d, workspace_size));

    //--------------------------------------------------------------------------
    // Sputnik
    float* A_float_h = (float*)malloc(sizeof(float) * m * k);
    for (int i = 0; i < m * k; i++)
      A_float_h[i] = __half2float(A2_h[i]);
    sparse_matrix_gpu = new SPC::CudaSparseMatrix<half2>(
        SPC::SparseMatrix(m, k, A_float_h, SPC::IDENTITY, 4));
    free(A_float_h);

    uint32_t _sz =
        compressed_size +
        sparse_matrix_gpu->Rows() * sizeof(int)          // row indices
        + (sparse_matrix_gpu->Rows() + 1) * sizeof(int)  // row offsets
        + sparse_matrix_gpu->Nonzeros() * sizeof(int)    // column indices
        + sparse_matrix_gpu->Nonzeros() * sizeof(half)   // values
        ;
    printf("sparta total size: %u\n", _sz);
  }
  ~SparTA() {
    //~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    // destroy plan and handle
    CUSPARSE_CALL(cusparseLtMatDescriptorDestroy(&matA));
    CUSPARSE_CALL(cusparseLtMatDescriptorDestroy(&matB));
    CUSPARSE_CALL(cusparseLtMatDescriptorDestroy(&matC));
    CUSPARSE_CALL(cusparseLtMatmulPlanDestroy(&plan));
    CUSPARSE_CALL(cusparseLtDestroy(&handle));
    //--------------------------------------------------------------------------
    CUDA_CALL(cudaFree(A1_d));
    CUDA_CALL(cudaFree(B_d));
    CUDA_CALL(cudaFree(C_d));
    CUDA_CALL(cudaFree(A1_d_compressed));
    free(A1_h);
    free(A2_h);
  }

  void call() {
    //~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    // Perform the matrix multiplication
    CUDA_CALL(SPC::CudaSpmm(
        m, k, n, sparse_matrix_gpu->NumElementsWithPadding(),
        sparse_matrix_gpu->RowIndices(), sparse_matrix_gpu->Values(),
        sparse_matrix_gpu->RowOffsets(), sparse_matrix_gpu->ColumnIndices(),
        reinterpret_cast<half2*>(B_d), reinterpret_cast<half2*>(C_d), 0));
    CUSPARSE_CALL(cusparseLtMatmul(&handle, &plan, &alpha_sparTA,
                                   A1_d_compressed, B_d, &beta_sparTA, C_d, C_d,
                                   workspace_d, nullptr, 0));
    CUDA_CALL(cudaDeviceSynchronize());
  }

  void result() {
    CUDA_CALL(cudaMemcpy(C_h, C_d, sizeof(half) * m * n,
                         cudaMemcpyDeviceToHost));  // Row Major
    SPC::half2float(C_h, m * n, output_matrix.Values());
  }
};

#endif