#include "spmm/basic.h"
#include "spmm/batch.h"
#include "spmm/cusparse.h"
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

TEST_F(SpMMTest1, CuSparseSpMM) {
  spmm_cpu(sparse_matrix, dense_matrix, output_matrix);
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)),
                 SPC::ToVector(output_matrix));
}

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

TEST_F(SpMMTest1, BasicSpMM01) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  spmm0_1(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
          dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
          sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
          dense_matrix_gpu.Values(), output_matrix_gpu.Values());
  CUDA_CALL(cudaGetLastError());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, BasicSpMM02) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  spmm0_2(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
          dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
          sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
          dense_matrix_gpu.Values(), output_matrix_gpu.Values());
  CUDA_CALL(cudaGetLastError());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, Tile2DSpMM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  spmm_tile(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
            dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
            sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
            dense_matrix_gpu.Values(), output_matrix_gpu.Values());
  CUDA_CALL(cudaGetLastError());

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, ROMASpMM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  CUDA_CALL(
      spmm_roma(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
                dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowIndices(),
                sparse_matrix_gpu.RowOffsets(),
                sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
                dense_matrix_gpu.Values(), output_matrix_gpu.Values()));

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}

TEST_F(SpMMTest1, BatchSpMM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu_ref);

  sparse_matrix.Partation(64, 32);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  CUDA_CALL(spmm_batch(
      sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
      dense_matrix_gpu.Columns(), sparse_matrix_gpu.n_parts,
      sparse_matrix_gpu.nnz_max, sparse_matrix_gpu.row_offsets_parts,
      sparse_matrix_gpu.column_indices_parts, sparse_matrix_gpu.values_parts,
      dense_matrix_gpu.Values(), output_matrix_gpu.Values()));

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu_ref)));
}