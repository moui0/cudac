#include "spmm/_cublas.h"
#include "spmm/_cusparse.h"
#include "spmm/flash_llm/SpMM_API.cuh"
#include "spmm/rode/rode.h"
#include "spmm/spinfer/SpMM_API.cuh"
#include "spmm/sputnik/sputnik.h"
#include "spmm/wgspmm/wgspmm.h"
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstring>
#include <random>

using ::testing::NanSensitiveFloatNear;
using ::testing::Pointwise;

template <int m, int k, int n, int nnz>
class SpMMTest : public ::testing::Test {
 protected:
  SpMMTest()
      : generator(std::random_device{}()),
        sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator, SPC::SORTED,
                      0),
        dense_matrix(k, n, generator),
        output_matrix(m, n, generator),
        sparse_matrix_gpu(sparse_matrix),
        dense_matrix_gpu(dense_matrix),
        output_matrix_gpu_ref(output_matrix),
        output_matrix_gpu(output_matrix) {}

  std::mt19937 generator;

  SPC::SparseMatrix sparse_matrix;
  SPC::Matrix dense_matrix;
  SPC::Matrix output_matrix;

  SPC::CudaSparseMatrix<float> sparse_matrix_gpu;
  SPC::CudaMatrix<float> dense_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu_ref;
};

constexpr int m = 64;
constexpr int k = 128;
constexpr int n = 8;
constexpr int nnz = static_cast<int>(m * k * 0.25);
typedef SpMMTest<m, k, n, nnz> SpMMTest1;

#define COMPARE_VECTOR(v1, v2) \
  EXPECT_THAT(v1, Pointwise(NanSensitiveFloatNear(0.2), v2));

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

  FlashLLM flashllm(sparse_matrix, dense_matrix, output_matrix, 4);
  flashllm.run();
  CUDA_CALL(cudaDeviceSynchronize());
  auto output = flashllm.result();

  COMPARE_VECTOR(SPC::ToVector(*output),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, Cublas) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  SpMMCuBLAS blas(sparse_matrix, dense_matrix, output_matrix);
  blas.run();
  CUDA_CALL(cudaDeviceSynchronize());
  auto output = blas.result();

  COMPARE_VECTOR(SPC::ToVector(*output),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, SpInfer) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  SpInfer spinfer(sparse_matrix, dense_matrix, output_matrix, 4);
  spinfer.run();
  CUDA_CALL(cudaDeviceSynchronize());
  auto output = spinfer.result();

  COMPARE_VECTOR(SPC::ToVector(*output),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, WGSpMM) {
  SPC::SparseMatrix sparse_matrix(m, k, int(m * k * .5), SPC::STRUCTURED_2_4,
                                  generator, SPC::IDENTITY, 0);
  sparse_matrix.Preprocess();
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  SPC::Matrix dense_matrix(k, n, generator);
  SPC::Matrix output_matrix(m, n, generator);
  SPC::CudaMatrix<float> dense_matrix_gpu(dense_matrix);
  SPC::CudaMatrix<float> output_matrix_gpu(output_matrix);
  SPC::CudaMatrix<float> output_matrix_gpu_ref(output_matrix);
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  dense_matrix.Transpose();
  auto dense = SPC::float2half(dense_matrix.Values(), n * k);
  for (int i = 0; i < n * k; i+=2) {
    printf("dense[%d] = %04x\n", i, *reinterpret_cast<uint32_t*>(&dense[i]));
  }
  half *dense_gpu, *output_gpu, *output = new half[m * n];
  CUDA_CALL(cudaMalloc(&dense_gpu, sizeof(half) * n * k));
  CUDA_CALL(cudaMalloc(&output_gpu, sizeof(half) * m * n));
  CUDA_CALL(cudaMemcpy(dense_gpu, dense, sizeof(half) * n * k,
                       cudaMemcpyHostToDevice));

  wgspmm<m, n, k, 8, 1, 1, true>(
      sparse_matrix_gpu.meta, sparse_matrix_gpu.values, dense_gpu, output_gpu);

  CUDA_CALL(cudaMemcpy(output, output_gpu, sizeof(half) * m * n,
                       cudaMemcpyDeviceToHost));
  SPC::half2float(output, m * n, output_matrix.Values());
  auto actual = SPC::ToVector(output_matrix);
  auto expected = SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref));
  for (int i = 0; i < actual.size(); i++) {
    printf("actual[%d]=%f, expected[%d]=%f\n", i, actual[i], i, expected[i]);
  }
  COMPARE_VECTOR(actual, expected);

  CUDA_CALL(cudaFree(dense_gpu));
  CUDA_CALL(cudaFree(output_gpu));
  delete[] dense;
  delete[] output;
}
