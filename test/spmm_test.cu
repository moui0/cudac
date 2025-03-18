#include "spmm/cusparse.h"
#include "spmm/flash_llm/SpMM_API.cuh"
#include "spmm/rode/rode.h"
#include "spmm/sputnik/sputnik.h"
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

#include <cuda_runtime_api.h>
#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstring>

using ::testing::NanSensitiveFloatNear;
using ::testing::Pointwise;

template <int m, int n, int k, int nnz>
class SpMMTest : public ::testing::Test {
 protected:
  SpMMTest()
      : generator(),
        sparse_matrix(m, n, nnz, SPC::RANDOM_UNIFORM, &generator, SPC::SORTED,
                      0),
        dense_matrix(n, k, &generator),
        output_matrix(m, k, &generator),
        sparse_matrix_gpu(sparse_matrix),
        dense_matrix_gpu(dense_matrix),
        output_matrix_gpu_ref(output_matrix),
        output_matrix_gpu(output_matrix) {}

  absl::BitGen generator;

  SPC::SparseMatrix sparse_matrix;
  SPC::Matrix dense_matrix;
  SPC::Matrix output_matrix;

  SPC::CudaSparseMatrix<float> sparse_matrix_gpu;
  SPC::CudaMatrix<float> dense_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu_ref;
};

constexpr int m = 1024;
constexpr int k = 1024;
constexpr int n = 128;
constexpr int nnz = static_cast<int>(m * k * 0.25);
typedef SpMMTest<m, k, n, nnz> SpMMTest1;

#define COMPARE_VECTOR(v1, v2) \
  EXPECT_THAT(v1, Pointwise(NanSensitiveFloatNear(1e-4), v2));

TEST_F(SpMMTest1, SputnikSpMM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  cudaStream_t stream;
  CUDA_CALL(cudaStreamCreate(&stream));
  CUDA_CALL(SPC::SputnikSpmm(
      sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
      dense_matrix_gpu.Columns(), sparse_matrix_gpu.Nonzeros(),
      sparse_matrix_gpu.RowIndices(), sparse_matrix_gpu.Values(),
      sparse_matrix_gpu.RowOffsets(), sparse_matrix_gpu.ColumnIndices(),
      dense_matrix_gpu.Values(), output_matrix_gpu.Values(), stream));
  CUDA_CALL(cudaDeviceSynchronize());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));

  CUDA_CALL(cudaStreamDestroy(stream));
}

TEST_F(SpMMTest1, RoDeSpMM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  sparse_matrix.RowDivide2Segment(512, 4, 32);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  CUDA_CALL(cudaMemset(
      output_matrix_gpu.Values(), 0,
      sizeof(float) * output_matrix_gpu.Rows() * output_matrix_gpu.Columns()));

  cudaStream_t stream1, stream2;
  CUDA_CALL(cudaStreamCreate(&stream1));
  CUDA_CALL(cudaStreamCreate(&stream2));
  RoDeSpmm_n128(sparse_matrix_gpu.n_segs, sparse_matrix_gpu.n_segs_residue,
                sparse_matrix_gpu.Columns(), dense_matrix_gpu.Columns(),
                sparse_matrix_gpu.Values(), sparse_matrix_gpu.ColumnIndices(),
                sparse_matrix_gpu.RowOffsets(),
                sparse_matrix_gpu.seg_row_indices,
                sparse_matrix_gpu.seg_row_indices_residue,
                sparse_matrix_gpu.seg_st_offsets, dense_matrix_gpu.Values(),
                output_matrix_gpu.Values(), stream1, stream2);
  CUDA_CALL(cudaGetLastError());
  CUDA_CALL(cudaDeviceSynchronize());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));

  CUDA_CALL(cudaStreamDestroy(stream1));
  CUDA_CALL(cudaStreamDestroy(stream2));
}

TEST_F(SpMMTest1, FlashLLM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  SPC::CudaMatrix<half> sparse_matrix_gpu_dense_form(
      (SPC::Matrix(sparse_matrix)));
  SPC::CudaMatrix<half> dense_matrix_gpu(dense_matrix);
  SPC::CudaMatrix<half> output_matrix_gpu(output_matrix);

  int Split_K = 5;

  auto sz = sparse_matrix.Rows() * sparse_matrix.Columns();
  __half* a = new __half[sz];
  memset(a, 0, sizeof(__half) * sz);
  CUDA_CALL(cudaMemcpy(a, sparse_matrix_gpu_dense_form.Values(),
                       sizeof(__half) * sz, cudaMemcpyDeviceToHost));

  uint32_t* NZWeights_CPU = NULL;
  int* TileOffsets_CPU = NULL;
  int NumOffsets = InitSparseMatrixA_API(
      a, sparse_matrix_gpu_dense_form.Rows(), dense_matrix_gpu.Columns(),
      sparse_matrix_gpu_dense_form.Columns(), &NZWeights_CPU, &TileOffsets_CPU);

  uint32_t* NZWeights_GPU = NULL;
  int* TileOffsets_GPU = NULL;
  CUDA_CALL(cudaMalloc(&TileOffsets_GPU, sizeof(int) * NumOffsets));
  int NNZ = TileOffsets_CPU[NumOffsets - 1] * 4;  // VectorSize = 4
  if (NNZ == 0)
    NNZ = 1;  // For 100% sparsity, NNZ = 0, malloc will return NULL
  CUDA_CALL(cudaMalloc(&NZWeights_GPU, sizeof(uint32_t) * NNZ));

  half* Reduction_Workspace = NULL;
  CUDA_CALL(cudaMalloc(reinterpret_cast<void**>(&Reduction_Workspace),
                       sizeof(half) * output_matrix_gpu.Rows() *
                           output_matrix_gpu.Columns() * Split_K));

  CUDA_CALL(SpMM_SplitK_API(
      0, sparse_matrix_gpu_dense_form.Values(),
      reinterpret_cast<uint4*>(NZWeights_GPU), TileOffsets_GPU,
      dense_matrix_gpu.Values(), output_matrix_gpu.Values(),
      sparse_matrix_gpu_dense_form.Rows(), dense_matrix_gpu.Columns(),
      sparse_matrix_gpu_dense_form.Columns(), Reduction_Workspace, Split_K));
  CUDA_CALL(cudaDeviceSynchronize());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}
