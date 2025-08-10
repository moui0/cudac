#include "spmm/_cublas.h"
#include "spmm/_cusparse.h"
#include "spmm/flash_llm/wrapper.h"
#include "spmm/sparTA.h"
#include "spmm/spinfer/wrapper.h"
#include "spmm/sputnik/sputnik.h"
#include "spmm/wgspmm/wgspmm.h"
#include "utils/matrix_utils.h"

#include <cuda_runtime_api.h>
#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstring>
#include <random>

using ::testing::NanSensitiveFloatNear;
using ::testing::Pointwise;

#define COMPARE_VECTOR(v1, v2) \
  EXPECT_THAT(v1, Pointwise(NanSensitiveFloatNear(0.5), v2));

#define COMPARE_MATRIX(m1, m2) \
  COMPARE_VECTOR(SPC::ToVector(m1), SPC::ToVector(m2));

template <int m, int k, int n, int nnz>
class SpMMTest : public ::testing::Test {
 protected:
  SpMMTest()
      : generator(std::random_device{}()),
        sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator, SPC::IDENTITY,
                      1),
        dense_matrix(k, n, generator),
        output_matrix(m, n, generator),
        output_matrix_ref(m, n, generator) {
    spmm_cusparse(sparse_matrix, dense_matrix, output_matrix_ref);
  }

  std::mt19937 generator;
  SPC::SparseMatrix sparse_matrix;
  SPC::Matrix dense_matrix;
  SPC::Matrix output_matrix;
  SPC::Matrix output_matrix_ref;
};

constexpr int m = 1024;
constexpr int k = 10 * 1024;
constexpr int n = 32;
constexpr int nnz = static_cast<int>(m * k * 0.5);

typedef SpMMTest<m, k, n, nnz> SpMMTest1;

TEST_F(SpMMTest1, SputnikSpMM) {
  Sputnik sputnik(sparse_matrix, dense_matrix, output_matrix);
  sputnik.call();
  sputnik.result();

  COMPARE_MATRIX(output_matrix, output_matrix_ref);
}

#if ENABLE_SPARTA
TEST_F(SpMMTest1, SparTA) {
  SparTA sparta(sparse_matrix, dense_matrix, output_matrix);
  sparta.call();
  sparta.result();

  COMPARE_MATRIX(output_matrix, output_matrix_ref);
}
#endif

TEST_F(SpMMTest1, FlashLLM) {
  FlashLLM flashllm(sparse_matrix, dense_matrix, output_matrix, 1);
  flashllm.call();
  flashllm.result();

  COMPARE_MATRIX(output_matrix, output_matrix_ref);
}

TEST_F(SpMMTest1, Cublas) {
  CuBLAS blas(sparse_matrix, dense_matrix, output_matrix);
  blas.call();
  blas.result();

  COMPARE_MATRIX(output_matrix, output_matrix_ref);
}

TEST_F(SpMMTest1, SpInfer) {
  SpInfer spinfer(sparse_matrix, dense_matrix, output_matrix, 4);
  spinfer.call();
  spinfer.result();

  COMPARE_MATRIX(output_matrix, output_matrix_ref);
}

TEST_F(SpMMTest1, WGSpMM) {
  WGSpmm<m, n, k, 32, 2, 1, 2, 4, 2> wgspmm(sparse_matrix, dense_matrix,
                                            output_matrix);
  wgspmm.call();
  wgspmm.result();

  COMPARE_MATRIX(output_matrix, output_matrix_ref);
}
