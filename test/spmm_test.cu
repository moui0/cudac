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


void MatrixMultiply(const SPC::Matrix_S& A, const SPC::Matrix_S& B, SPC::Matrix_X& C) {
    if (A.Columns() != B.Rows()) {
        throw std::invalid_argument("Matrix dimensions mismatch for multiplication");
    }

    size_t m = A.Rows();
    size_t n = B.Columns();
    size_t k = A.Columns();

    const uint8_t* A_data = A.Values();
    const uint8_t* B_data = B.Values();
    uint32_t* C_data = C.Values();

    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            uint64_t sum = 0;  
            for (size_t p = 0; p < k; ++p) {
                sum += static_cast<uint64_t>(A_data[i * k + p]) * static_cast<uint64_t>(B_data[p * n + j]);
            }
            C_data[i * n + j] = static_cast<uint32_t>(sum);
        }
    }
}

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
        // dense1_matrix(m, k, generator),
        output_matrix(m, n, generator),
        sparse_matrix_gpu(sparse_matrix),
        dense_matrix_gpu(dense_matrix),
        output_matrix_gpu_ref(output_matrix),
        output_matrix_gpu(output_matrix) {}

  std::mt19937 generator;

  SPC::SparseMatrix sparse_matrix;
  SPC::Matrix dense_matrix;
  SPC::Matrix output_matrix;

  // SPC::Matrix_S dense1_matrix;

  SPC::CudaSparseMatrix<float> sparse_matrix_gpu;
  SPC::CudaMatrix<float> dense_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu_ref;
};

constexpr int t = 2;
constexpr int m = 32;
constexpr int k = 32 * 1024 * t;
constexpr int n = 32;
constexpr int nnz = static_cast<int>(m * k * 0.5);
typedef SpMMTest<m, k, n, nnz> SpMMTest1;

#define COMPARE_VECTOR(v1, v2) \
  EXPECT_THAT(v1, Pointwise(NanSensitiveFloatNear(0.2), v2));


TEST_F(SpMMTest1, WGSpMM) {

  // uint8_t
  SPC::Matrix_S dense1_matrix(m, k, generator);  
  SPC::Matrix_S dense2_matrix(k, n, generator);
//   // uint32_t
//   SPC::Matrix_X output_matrix_ref(m, n, generator);   //

//   MatrixMultiply(dense1_matrix, dense2_matrix, output_matrix_ref);
//   auto expected = SPC::ToVector_X(output_matrix_ref.Values(), output_matrix_ref.Rows(), output_matrix_ref.Columns());

  dense2_matrix.Transpose();
  uint8_t *dense1_gpu, *dense2_gpu;
  uint32_t *output_gpu, *output = new uint32_t[m * n * t];

  CUDA_CALL(cudaMalloc(&dense1_gpu, sizeof(uint8_t) * m * k));
  CUDA_CALL(cudaMalloc(&dense2_gpu, sizeof(uint8_t) * k * n));
  CUDA_CALL(cudaMalloc(&output_gpu, sizeof(uint32_t) * m * n * t));

  CUDA_CALL(cudaMemcpy(dense1_gpu, dense1_matrix.Values(), sizeof(uint8_t) * m * k,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(dense2_gpu, dense2_matrix.Values(), sizeof(uint8_t) * k * n,
                       cudaMemcpyHostToDevice));

  wgspmm<m, n, k, 32, 4, 1, true>(dense1_gpu, dense2_gpu, output_gpu);

  CUDA_CALL(cudaMemcpy(output, output_gpu, sizeof(uint32_t) * m * n * t,
                       cudaMemcpyDeviceToHost));

//   auto actual = SPC::ToVector_X(output, m, n);

//   COMPARE_VECTOR(actual, expected);
}
