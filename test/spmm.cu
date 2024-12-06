#include "absl/random/random.h"
#include "utils/matrix_utils.h"

#include <cusparse.h>
#include <glog/logging.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cstring>

using ::testing::NanSensitiveFloatNear;
using ::testing::Pointwise;

#undef CUDA_CALL
#define CUDA_CALL(code)                                     \
  do {                                                      \
    cudaError_t status = code;                              \
    std::string err = cudaGetErrorString(status);           \
    CHECK_EQ(status, cudaSuccess) << "CUDA Error: " << err; \
  } while (0)

#define CUSPARSE_CALL(code)                                        \
  do {                                                             \
    cusparseStatus_t status = code;                                \
    CHECK_EQ(status, CUSPARSE_STATUS_SUCCESS) << "CuSparse Error"; \
  } while (0)

void spmm_cpu(const SPC::SparseMatrix& a, const SPC::Matrix& b,
              SPC::Matrix& c) {
  int m = a.Rows();
  int n = a.Columns();
  int k = b.Columns();
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < k; j++) {
      double ans = 0;
      for (int l = a.RowOffsets()[i]; l < a.RowOffsets()[i + 1]; l++) {
        ans += static_cast<double>(a.Values()[l]) *
               static_cast<double>(b.Values()[a.ColumnIndices()[l] * k + j]);
      }
      c.Values()[i * k + j] = ans;
    }
  }
}

void spmm_cusparse(SPC::CudaSparseMatrix<float>& a, SPC::CudaMatrix<float>& b,
                   SPC::CudaMatrix<float>& c) {
  cusparseHandle_t handle = nullptr;
  cusparseSpMatDescr_t matA;
  cusparseDnMatDescr_t matB, matC;
  void* dBuffer = NULL;
  size_t bufferSize = 0;
  float alpha = 1.0f;
  float beta = 0.0f;

  CUSPARSE_CALL(cusparseCreate(&handle));
  CUSPARSE_CALL(cusparseCreateCsr(&matA, a.Rows(), a.Columns(), a.Nonzeros(),
                                  a.RowOffsets(), a.ColumnIndices(), a.Values(),
                                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                  CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CUSPARSE_CALL(cusparseCreateDnMat(&matB, b.Rows(), b.Columns(), b.Columns(),
                                    b.Values(), CUDA_R_32F,
                                    CUSPARSE_ORDER_ROW));
  CUSPARSE_CALL(cusparseCreateDnMat(&matC, c.Rows(), c.Columns(), c.Columns(),
                                    c.Values(), CUDA_R_32F,
                                    CUSPARSE_ORDER_ROW));
  CUSPARSE_CALL(cusparseSpMM_bufferSize(
      handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
      CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC,
      CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufferSize));
  CUDA_CALL(cudaMalloc(&dBuffer, bufferSize));
  CUSPARSE_CALL(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                             CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA,
                             matB, &beta, matC, CUDA_R_32F,
                             CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));

  CUSPARSE_CALL(cusparseDestroySpMat(matA));
  CUSPARSE_CALL(cusparseDestroyDnMat(matB));
  CUSPARSE_CALL(cusparseDestroyDnMat(matC));
  CUSPARSE_CALL(cusparseDestroy(handle));
}

__global__ void spmm0(int m, int n, int k, const int* row_offsets,
                      const int* column_indices, const float* values,
                      const float* dense_matrix, float* output_matrix) {
  for (int i = blockIdx.x; i < m; i += gridDim.x) {
    for (int l = threadIdx.x; l < k; l += blockDim.x) {
      output_matrix[i * k + l] = 0;
    }
    for (int j = row_offsets[i]; j < row_offsets[i + 1]; j++) {
      for (int l = threadIdx.x; l < k; l += blockDim.x) {
        output_matrix[i * k + l] +=
            values[j] * dense_matrix[column_indices[j] * k + l];
      }
    }
  }
}

void spmm_gpu0(const SPC::CudaSparseMatrix<float>& sparse_matrix,
               const SPC::CudaMatrix<float>& dense_matrix,
               SPC::CudaMatrix<float>& output_matrix) {
  dim3 grid_dim(512);
  dim3 block_dim(512);
  spmm0<<<grid_dim, block_dim>>>(
      sparse_matrix.Rows(), sparse_matrix.Columns(), dense_matrix.Columns(),
      sparse_matrix.RowOffsets(), sparse_matrix.ColumnIndices(),
      sparse_matrix.Values(), dense_matrix.Values(), output_matrix.Values());
}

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
        output_matrix_gpu(output_matrix),
        output_matrix_gpu1(output_matrix) {}

  absl::BitGen generator;

  SPC::SparseMatrix sparse_matrix;
  SPC::Matrix dense_matrix;
  SPC::Matrix output_matrix;

  SPC::CudaSparseMatrix<float> sparse_matrix_gpu;
  SPC::CudaMatrix<float> dense_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu;
  SPC::CudaMatrix<float> output_matrix_gpu1;
};

typedef SpMMTest<1024, 1024, 128, 131072> SpMMTest1;

#define COMPARE_VECTOR(v1, v2) \
  EXPECT_THAT(v1, Pointwise(testing::NanSensitiveFloatNear(1e-4), v2));

TEST_F(SpMMTest1, CuSparseSpMM) {
  spmm_cpu(sparse_matrix, dense_matrix, output_matrix);
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu);

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu)),
                 SPC::ToVector(output_matrix));
}

TEST_F(SpMMTest1, BasicSpMM) {
  spmm_cusparse(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu);
  spmm_gpu0(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu1);

  COMPARE_VECTOR(SPC::ToVector(SPC::Matrix(output_matrix_gpu1)),
                 SPC::ToVector(SPC::Matrix(output_matrix_gpu)));
}
