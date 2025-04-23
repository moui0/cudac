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

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <iostream>
#include <vector>
#include "utils/matrix_utils.h"

template<typename TilingConfig, typename SparseKernelConfig>
static void SpMM_SplitK_Kernel_Ex(cudaStream_t stream,
                                  const half*  A,
                                  const uint4* Compressed_A,
                                  const int*   TileOffsets,
                                  const half*  B,
                                  half*        Reduction_Workspace,
                                  const int    M_Global,
                                  const int    N_Global,
                                  const int    K_Global,
                                  int          Split_K);

/*
half* Reduction_Workspace:  1. Requiring an extra memory space in device memory for un-reducted intermediate output
tensors
                            2. Reduction_Workspace_Size = max( Split_K * M_Global * N_Global ) * sizeof(fp16)
int Split_K:                Split K dimension into Split_K Parts
*/
cudaError_t SpMM_SplitK_API(cudaStream_t stream,
                            const half*  A,
                            const uint4* Compressed_A,
                            const int*   TileOffsets,
                            const half*  B,
                            half*        C,
                            const int    M_Global,
                            const int    N_Global,
                            const int    K_Global,
                            half*        Reduction_Workspace,  // Identical workspace for all SpMM kernel launches
                            int          Split_K);

// Generating Tiled-CSL format from dense format
__host__ int InitSparseMatrixA_API(half* A_h, int M, int N, int K, uint32_t** Compressed_A, int** TileOffsets);
// Generating Tiled-CSL format from dense format, without the optimization named "Ahead of Time Sparse Data Reordering"
__host__ int InitSparseMatrixA_API_NoReorder(half*      A_h,
                                             int        M,
                                             int        N,
                                             int        K,
                                             uint32_t** Compressed_A,  // CPU PTR
                                             int**      TileOffsets);       // CPU_PTR

// Used by ft-tools
extern "C" void GenSparseMatrixBinFile(char* DenseMatrixFileName,
                                       int   M,
                                       int   N,
                                       int   K,
                                       char* NZWeightsFileName,
                                       char* TileOffsetsFileName,
                                       char* OutputSizesFileName);

class FlashLLM {
    int m, n, k;
    SPC::Matrix &output_matrix;
    SPC::CudaMatrix<half> *sparse_matrix_gpu_dense_form;
    SPC::CudaMatrix<half> *dense_matrix_gpu;
    SPC::CudaMatrix<half> *output_matrix_gpu;
    uint32_t* NZWeights_GPU = NULL;
    int* TileOffsets_GPU = NULL;
    half* Reduction_Workspace = NULL;
    int Split_K;
    bool transposed;

public:
    FlashLLM(SPC::SparseMatrix &sparse_matrix, SPC::Matrix &dense_matrix, SPC::Matrix &output_matrix, int Split_K, bool transposed = false)
        : output_matrix(output_matrix), Split_K(Split_K), transposed(transposed) {
        if (!transposed) {
            dense_matrix.Transpose();
            output_matrix.Transpose();
        }

        m = output_matrix.Columns();
        n = output_matrix.Rows();
        k = sparse_matrix.Columns();

        sparse_matrix_gpu_dense_form = new SPC::CudaMatrix<half> (SPC::Matrix(sparse_matrix));
        dense_matrix_gpu = new SPC::CudaMatrix<half> (dense_matrix);
        output_matrix_gpu = new SPC::CudaMatrix<half> (output_matrix);

        auto sz = m * k;
        half* a = new half[sz];
        memset(a, 0, sizeof(half) * sz);
        CUDA_CALL(cudaMemcpy(a, sparse_matrix_gpu_dense_form->Values(),
                            sizeof(half) * sz, cudaMemcpyDeviceToHost));

        uint32_t* NZWeights_CPU = NULL;
        int* TileOffsets_CPU = NULL;
        int NumOffsets =
            InitSparseMatrixA_API(a, m, n, k, &NZWeights_CPU, &TileOffsets_CPU);
        int NNZ = TileOffsets_CPU[NumOffsets - 1] * 4;
        if (NNZ == 0)
            NNZ = 1;

        CUDA_CALL(cudaMalloc(&NZWeights_GPU, sizeof(uint32_t) * NNZ));
        CUDA_CALL(cudaMalloc(&TileOffsets_GPU, sizeof(int) * NumOffsets));

        CUDA_CALL(cudaMemcpy(NZWeights_GPU, NZWeights_CPU, sizeof(uint32_t) * NNZ,
                            cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(TileOffsets_GPU, TileOffsets_CPU,
                            sizeof(int) * NumOffsets, cudaMemcpyHostToDevice));

        CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&Reduction_Workspace),
                            sizeof(half) * m * n * Split_K));
    }
    ~FlashLLM() {
        delete sparse_matrix_gpu_dense_form;
        delete dense_matrix_gpu;
        delete output_matrix_gpu;
    }
    void call() {
        CUDA_CALL(SpMM_SplitK_API(0, sparse_matrix_gpu_dense_form->Values(),
                                reinterpret_cast<uint4*>(NZWeights_GPU),
                                TileOffsets_GPU, dense_matrix_gpu->Values(),
                                output_matrix_gpu->Values(), m, n, k,
                                Reduction_Workspace, Split_K));
        CUDA_CALL(cudaDeviceSynchronize());
    }
    void result() {
        output_matrix.InitFromCudaMatrix(*output_matrix_gpu);
        if (!transposed) output_matrix.Transpose();
    }
};
