#ifndef __FLASHLLM_WRAPPER__
#define __FLASHLLM_WRAPPER__

#include "SpMM_API.cuh"
#include "utils/matrix_utils.h"

class FlashLLM {
  int m, n, k;
  SPC::Matrix& output_matrix;
  SPC::CudaMatrix<half>* sparse_matrix_gpu_dense_form;
  SPC::CudaMatrix<half>* dense_matrix_gpu;
  SPC::CudaMatrix<half>* output_matrix_gpu;
  uint32_t* NZWeights_GPU = NULL;
  int* TileOffsets_GPU = NULL;
  half* Reduction_Workspace = NULL;
  int Split_K;
  bool transposed;

 public:
  FlashLLM(SPC::SparseMatrix& sparse_matrix, SPC::Matrix& dense_matrix,
           SPC::Matrix& output_matrix, int Split_K, bool transposed = false)
      : output_matrix(output_matrix), Split_K(Split_K), transposed(transposed) {
    if (!transposed) {
      dense_matrix.Transpose();
      output_matrix.Transpose();
    }

    m = output_matrix.Columns();
    n = output_matrix.Rows();
    k = sparse_matrix.Columns();

    sparse_matrix_gpu_dense_form =
        new SPC::CudaMatrix<half>(SPC::Matrix(sparse_matrix));
    dense_matrix_gpu = new SPC::CudaMatrix<half>(dense_matrix);
    output_matrix_gpu = new SPC::CudaMatrix<half>(output_matrix);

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

    // uint32_t _sz = NNZ * sizeof(uint32_t)      // NZWeights
    //                + NumOffsets * sizeof(int)  // TileOffsets
    //     ;
    // printf("flashllm total size: %u\n", _sz);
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
    if (!transposed)
      output_matrix.Transpose();
  }
};

#endif  // __FLASHLLM_WRAPPER__