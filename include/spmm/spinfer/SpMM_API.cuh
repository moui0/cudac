/***************************************************************************
 * Copyright 2025 The SpInfer Authors. All rights reserved.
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
#include <iostream>
#include <vector>
#include "utils.h"
#include "utils/matrix_utils.h"
cudaError_t SpMM_SplitK_API_bitmap_v3(cudaStream_t stream,
                                    const half*  A,
                                    const half*  Compressed_A,
                                    const int*   TileOffsets,
                                    const int* TileOffsets_Median,
                                    const uint64_t* bitmap,
                                    const int* max_nnz_intile,
                                    const half*  B,
                                    half*        C,
                                    const int    M_Global,
                                    const int    N_Global,
                                    const int    K_Global,
                                    half*        Reduction_Workspace,
                                    int          Split_K);
// Our sparsity_llm
__host__ int InitSparseMatrixA_bitmap(
                                        half* A_h,
                                        int M,  // 行数
                                        int K,  // 列数
                                        int tile_M,  // 8
                                        int tile_M_median,  // 16
                                        int tile_M_global,  // 64
                                        int tile_K,  // 8
                                        int tile_K_median,  // 64
                                        int tile_K_global,  // 64
                                        half** Compressed_Val,
                                        int** TileOffsets,
                                        int** TileOffsets_median,
                                        int** TileOffsets_global,
                                        uint64_t** bitmap,
                                        int& max_nnz_count);

// Used by ft-tools
// Our sparsity_llm
extern "C" void Our_GenSparseMatrixBinFile(char* DenseMatrixFileName,
                                            int   M,
                                            int   K,
                                            char* Compressed_ValFileName,
                                            char* bitmap_TileOffsets_globalFileName,
                                            char* bitmap_TileOffsets_medianFileName,
                                            char* bitmapFileName,
                                            char* max_nnz_intileFileName,
                                            char* OutputSizesFileName);

class SpInfer {
    int m, n, k;
    SPC::Matrix &output_matrix;
    SPC::CudaMatrix<half> *sparse_matrix_gpu_dense_form;
    SPC::CudaMatrix<half> *dense_matrix_gpu;
    SPC::CudaMatrix<half> *output_matrix_gpu;
    half* Compressed_Val_gpu_v3 = nullptr;
    int* bitmap_TileOffsets_global_gpu_v3 = nullptr;
    int* bitmap_TileOffsets_median_gpu_v3 = nullptr;
    int* bitmap_TileOffsets_gpu_v3 = nullptr;
    uint64_t* bitmap_gpu_v3 = nullptr;
    int* max_nnz_intilev3_gpu = nullptr;
    half* Reduction_Workspace_bitmapv3 = NULL;
    int Split_K;
    bool transposed;

public:
    SpInfer(SPC::SparseMatrix &sparse_matrix, SPC::Matrix &dense_matrix, SPC::Matrix &output_matrix, int Split_K, bool transposed = false)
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
    
        // Define the output pointer
        half* Compressed_Val_cpu_v3 = nullptr;
        int* bitmap_TileOffsets_cpu_v3 = nullptr;
        int* bitmap_TileOffsets_median_cpu_v3 = nullptr;
        int* bitmap_TileOffsets_global_cpu_v3 = nullptr;
        uint64_t* bitmap_cpu_v3 = nullptr;
        int max_nnz_intilev3 = 0;
        // Call the InitSparseMatrixA_bitmap_v6 function
        auto num_gtilesv3 = InitSparseMatrixA_bitmap_v6(a, m, k, 8, 16, 64, 8, 64, 64, &Compressed_Val_cpu_v3, &bitmap_TileOffsets_cpu_v3, &bitmap_TileOffsets_median_cpu_v3, &bitmap_TileOffsets_global_cpu_v3, &bitmap_cpu_v3, max_nnz_intilev3);
        auto local_tile_numv3 = 8*8;
        auto median_tile_numv3 = 4*1;
        auto num_ltilesv3 = num_gtilesv3*local_tile_numv3;
        auto num_mtilesv3 = num_gtilesv3*median_tile_numv3;
        // The offset of the last tile is equal to the total number of compressed non-zero values
        int val_count_v3 = bitmap_TileOffsets_global_cpu_v3[num_gtilesv3]; 
        int val_count_median_v3 = bitmap_TileOffsets_median_cpu_v3[num_mtilesv3];
        // Adjust max_nnz_intilev3 to a multiple of 64
        if (max_nnz_intilev3 % 64 != 0) {
            max_nnz_intilev3 = ((max_nnz_intilev3 / 64) + 1) * 64;
        }
        CUDA_CALL(cudaMalloc(&bitmap_TileOffsets_gpu_v3, sizeof(int) * (num_ltilesv3 + 1))); // for (16*64 tile specific)
        CUDA_CALL(cudaMalloc(&bitmap_gpu_v3, sizeof(uint64_t) * (num_ltilesv3)));
        CUDA_CALL(cudaMalloc(&bitmap_TileOffsets_median_gpu_v3, sizeof(int) * (num_mtilesv3)));
        CUDA_CALL(cudaMalloc(&bitmap_TileOffsets_global_gpu_v3, sizeof(int) * (num_gtilesv3+1)));
        if (val_count_v3 == 0)
             val_count_v3 = 1;  // For 100% sparsity, NNZ = 0, malloc will return NULL
        CUDA_CALL(cudaMalloc(&Compressed_Val_gpu_v3, sizeof(half) * val_count_v3));
        CUDA_CALL(cudaMemcpy(bitmap_TileOffsets_gpu_v3, bitmap_TileOffsets_cpu_v3, sizeof(int) * (num_ltilesv3 + 1), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(bitmap_TileOffsets_global_gpu_v3, bitmap_TileOffsets_global_cpu_v3, sizeof(int) * (num_gtilesv3 + 1), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(bitmap_TileOffsets_median_gpu_v3, bitmap_TileOffsets_median_cpu_v3, sizeof(int) * (num_mtilesv3), cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(bitmap_gpu_v3, bitmap_cpu_v3, sizeof(uint64_t) * num_ltilesv3, cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(Compressed_Val_gpu_v3, Compressed_Val_cpu_v3, sizeof(half) * val_count_v3, cudaMemcpyHostToDevice));
        free(bitmap_TileOffsets_cpu_v3);
        free(bitmap_cpu_v3);
        free(Compressed_Val_cpu_v3);
        free(bitmap_TileOffsets_global_cpu_v3);
        free(bitmap_TileOffsets_median_cpu_v3);
        
        CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&Reduction_Workspace_bitmapv3), sizeof(half) * m * n * Split_K));
        CUDA_CALL(cudaMalloc(&max_nnz_intilev3_gpu, sizeof(int)));
        CUDA_CALL(cudaMemcpy(max_nnz_intilev3_gpu, &max_nnz_intilev3, sizeof(int), cudaMemcpyHostToDevice));
    }
    ~SpInfer() {
        CUDA_CALL(cudaFree(bitmap_TileOffsets_gpu_v3));
        CUDA_CALL(cudaFree(bitmap_TileOffsets_global_gpu_v3));
        CUDA_CALL(cudaFree(bitmap_TileOffsets_median_gpu_v3));
        CUDA_CALL(cudaFree(bitmap_gpu_v3));
        CUDA_CALL(cudaFree(Compressed_Val_gpu_v3));
        CUDA_CALL(cudaFree(Reduction_Workspace_bitmapv3));
        CUDA_CALL(cudaFree(max_nnz_intilev3_gpu));

        delete sparse_matrix_gpu_dense_form;
        delete dense_matrix_gpu;
        delete output_matrix_gpu;
    }
    void call() {
        CUDA_CALL(
            SpMM_SplitK_API_bitmap_v3(
                0,
                sparse_matrix_gpu_dense_form->Values(),
                Compressed_Val_gpu_v3,
                bitmap_TileOffsets_global_gpu_v3,
                bitmap_TileOffsets_median_gpu_v3,
                bitmap_gpu_v3,
                max_nnz_intilev3_gpu,
                dense_matrix_gpu->Values(),
                output_matrix_gpu->Values(),
                m,
                n,
                k,
                Reduction_Workspace_bitmapv3,
                Split_K));
        CUDA_CALL(cudaDeviceSynchronize());
    }
    void result() {
        output_matrix.InitFromCudaMatrix(*output_matrix_gpu);
        if (!transposed) output_matrix.Transpose();
    }
};
