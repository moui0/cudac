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
constexpr int n = 16;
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

TEST_F(SpMMTest1, Cublas) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  SpMMCuBLAS blas(sparse_matrix, dense_matrix, output_matrix);
  blas.run();
  CUDA_CALL(cudaDeviceSynchronize());
  auto output = blas.result();

  COMPARE_VECTOR(SPC::ToVector(*output),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, WGSpMM) {

  SPC::Matrix dense1_matrix(m, k, generator);   // 创建dense matrix
  SPC::Matrix dense2_matrix(k, n, generator);
  SPC::Matrix output_matrix(m, n, generator);   // 

  SPC::CudaMatrix<float> dense1_matrix_gpu(dense1_matrix); //
  SPC::CudaMatrix<float> dense2_matrix_gpu(dense2_matrix);
  SPC::CudaMatrix<float> output_matrix_gpu(output_matrix);

  SpMMCuBLAS blas(dense1_matrix, dense2_matrix, output_matrix);
  blas.run();
  CUDA_CALL(cudaDeviceSynchronize());
  auto output_matrix_ref = blas.result();

  auto dense1 = SPC::float2half(dense1_matrix.Values(), m * k);
  dense2_matrix.Transpose();
  auto dense2 = SPC::float2half(dense2_matrix.Values(), n * k);
  half *dense1_gpu, *dense2_gpu, *output_gpu, *output = new half[m * n];

  CUDA_CALL(cudaMalloc(&dense1_gpu, sizeof(half) * m * k));
  CUDA_CALL(cudaMalloc(&dense2_gpu, sizeof(half) * n * k));
  CUDA_CALL(cudaMalloc(&output_gpu, sizeof(half) * m * n));

  CUDA_CALL(cudaMemcpy(dense1_gpu, dense1, sizeof(half) * m * k,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(dense2_gpu, dense2, sizeof(half) * n * k,
                       cudaMemcpyHostToDevice));

  // m n k 表示的是矩阵的大小
  // N 表示的是block的大小。 -- 这里是16
  // stages 表示的是pipeline的阶段数。 -- 这里是1
  // multicast -- 不需要用 - 是1就好。
  // use_mma 表示的是是否使用mma指令。 -- 这里是true
  wgspmm<m, n, k, 16, 1, 1, true>(dense1_gpu, dense2_gpu, output_gpu);

  CUDA_CALL(cudaMemcpy(output, output_gpu, sizeof(half) * m * n,
                       cudaMemcpyDeviceToHost));
  SPC::half2float(output, m * n, output_matrix.Values());

  auto actual = SPC::ToVector(*output_matrix_ref);
  auto expected = SPC::ToVector(*output_matrix_ref);
  COMPARE_VECTOR(actual, expected);
}
