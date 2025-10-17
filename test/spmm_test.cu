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



static std::string format_sig4(float x) {
    if (x == 0.0) return "0.000";             // 4 位有效数字 -> 0.000
    if (!std::isfinite(x)) return std::to_string(x);

    // e = floor(log10(|x|))
    float ax = std::fabs(x);
    int e = static_cast<int>(std::floor(std::log10(ax)));

    // 按 4 位有效数字进行四舍五入
    // factor = 10^(e - (s-1))，s=4 -> e-3
    float factor = std::pow(10.0, e - 3);
    float rounded = std::round(x / factor) * factor;

    // 需要的小数位数：decimals = max(0, (s-1) - e) = max(0, 3 - e)
    int decimals = std::max(0, 3 - e);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(decimals) << rounded;
    return oss.str();
}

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

constexpr int m = 32;
constexpr int k = 64;
constexpr int n = 32;
constexpr int nnz = static_cast<int>(m * k * 0.5);
typedef SpMMTest<m, k, n, nnz> SpMMTest1;

#define COMPARE_VECTOR(v1, v2) \
  EXPECT_THAT(v1, Pointwise(NanSensitiveFloatNear(0.2), v2));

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
  auto dense2 = SPC::float2half(dense2_matrix.Values(), k * n);
  half *dense1_gpu, *dense2_gpu, *output_gpu, *output = new half[m * n];

  CUDA_CALL(cudaMalloc(&dense1_gpu, sizeof(half) * m * k));
  CUDA_CALL(cudaMalloc(&dense2_gpu, sizeof(half) * k * n));
  CUDA_CALL(cudaMalloc(&output_gpu, sizeof(half) * m * n));

  CUDA_CALL(cudaMemcpy(dense1_gpu, dense1, sizeof(half) * m * k,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(dense2_gpu, dense2, sizeof(half) * k * n,
                       cudaMemcpyHostToDevice));

  wgspmm<m, n, k, 32, 1, 1, true>(dense1_gpu, dense2_gpu, output_gpu);

  CUDA_CALL(cudaMemcpy(output, output_gpu, sizeof(half) * m * n,
                       cudaMemcpyDeviceToHost));
  SPC::half2float(output, m * n, output_matrix.Values());

  auto actual = SPC::ToVector(output_matrix);
  auto expected = SPC::ToVector(*output_matrix_ref);
  
  // for (size_t i = 0; i < actual.size(); ++i) {
  //     std::cout << format_sig4(actual[i]);
  //     if (i + 1 < actual.size()) std::cout << ' ';
  // }
  // std::cout << '\n';

  // for (size_t i = 0; i < expected.size(); ++i) {
  //     std::cout << format_sig4(expected[i]);
  //     if (i + 1 < expected.size()) std::cout << ' ';
  // }
  // std::cout << '\n';

  COMPARE_VECTOR(actual, expected);
}
