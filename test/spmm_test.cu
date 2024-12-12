#include "spmm/basic.h"
#include "spmm/cusparse.h"
#include "spmm/sputnik/sputnik.h"
#include "utils/matrix_utils.h"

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
        sparse_matrix(m, n, nnz, SPC::RANDOM_UNIFORM, &generator, SPC::IDENTITY,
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

typedef SpMMTest<1024, 1024, 128, 131072> SpMMTest1;

#define COMPARE_VECTOR(v1, v2) \
  EXPECT_THAT(v1, Pointwise(NanSensitiveFloatNear(1e-4), v2));

TEST_F(SpMMTest1, CuSparseSpMM) {
  spmm_cpu(sparse_matrix, dense_matrix, output_matrix);
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)),
                 SPC::ToVector(output_matrix));
}

TEST_F(SpMMTest1, BasicSpMM1) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  dim3 grid_dim(512);
  dim3 block_dim(128);
  spmm0_1<<<grid_dim, block_dim>>>(
      sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
      dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
      sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
      dense_matrix_gpu.Values(), output_matrix_gpu.Values());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, BasicSpMM2) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  dim3 grid_dim(512);
  dim3 block_dim(128);
  spmm0_2<<<grid_dim, block_dim>>>(
      sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
      dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
      sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
      dense_matrix_gpu.Values(), output_matrix_gpu.Values());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, SputnikSpMM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  cudaStream_t stream;
  cudaStreamCreate(&stream);
  SPC::SputnikSpmm(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
                   dense_matrix_gpu.Columns(), sparse_matrix_gpu.Nonzeros(),
                   sparse_matrix_gpu.RowIndices(), sparse_matrix_gpu.Values(),
                   sparse_matrix_gpu.RowOffsets(),
                   sparse_matrix_gpu.ColumnIndices(), dense_matrix_gpu.Values(),
                   output_matrix_gpu.Values(), stream);

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}