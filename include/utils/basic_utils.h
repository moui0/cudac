#ifndef __BASIC_UTILS_H__
#define __BASIC_UTILS_H__

#include <glog/logging.h>

#include <string>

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

#define CUBLAS_CALL(code)                                      \
  do {                                                         \
    cublasStatus_t status = code;                              \
    CHECK_EQ(status, CUBLAS_STATUS_SUCCESS) << "Cublas Error"; \
  } while (0)

template <typename T>
__device__ __host__ constexpr T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}

template <typename T>
__device__ __host__ constexpr T align_up(T a, T b) {
  return (a + b - 1) / b * b;
}

#endif // __BASIC_UTILS_H__