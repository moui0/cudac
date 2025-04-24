#include <cuda_fp16.h>
#include <random>
#include "spmm/wgspmm/wgspmm.h"
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

constexpr int m = 64;
constexpr int n = 32;
constexpr int k = 128;

int main() {
  std::mt19937 generator(0);
  std::uniform_real_distribution<float> dist(-1, 1);
  SPC::SparseMatrix sparse_matrix(m, k, static_cast<int>(m * k * .5),
                                  SPC::RANDOM_UNIFORM, generator, SPC::IDENTITY,
                                  0);
  SPC::Matrix sparse_matrix_dense_form(sparse_matrix);
  printf("a: (host, dense)\n");
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < k; j++) {
      printf("%f ", sparse_matrix_dense_form.Values()[i * k + j]);
    }
    puts("");
  }
  sparse_matrix.Preprocess(16);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);

  half* dense = new half[k * n];
  printf("dense form\n");
  for (int i = 0; i < k * n; i++) {
    dense[i] = __float2half(dist(generator));
  }
  printf("\n");

  half* output = new half[m * n];

  printf("meta: (host)\n");
  for (int i = 0; i < m / 2; i++) {
    if (i && i % 8 == 0)
      printf("\n");
    for (int j = 0; j < 8; j++) {
      if (j && j % 2 == 0) {
        printf("   ");
      }
      printf("%x ", sparse_matrix.metas[i * 8 + j]);
    }
    printf("\n");
  }
  printf("\n");
  printf("a: (host)\n");
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < k / 2; j++) {
      printf("%f ", sparse_matrix.values[i * k / 2 + j]);
    }
    puts("");
  }
  printf("\n");
  printf("a: (row)\n");
  for (int i = 0; i < m; i++) {
    printf("%d ", sparse_matrix.row[i]);
  }
  printf("\n");
  printf("a: (col_val)\n");
  for (int i = 0; i < m; i++) {
    printf("%x ", sparse_matrix.col_val[i]);
  }
  printf("\n");
  printf("a: (reserve)\n");
  for (int i = 0; i < m; i++) {
    printf("%lx\n", sparse_matrix.reserve[i]);
  }
  printf("a: (residual metas)\n");
  for (int i = 0; i < m / 2; i++) {
    if (i && i % 8 == 0)
      printf("\n");
    for (int j = 0; j < 4; j++) {
      if (j && j % 2 == 0) {
        printf("   ");
      }
      printf("%x ", sparse_matrix.residual_metas[i * 4 + j]);
    }
    printf("\n");
  }
  printf("\n");
  printf("a: (residual)\n");
  for (int i = 0; i < sparse_matrix.num_blocks; i++) {
    for (int j = 0; j < sparse_matrix.residual_max; j++) {
      printf("%x ", sparse_matrix.residual[i * sparse_matrix.residual_max + j]);
    }
    printf("\n");
  }
  printf("\n");

  printf("b: (host)\n");
  for (int i = 0; i < k; i++) {
    for (int j = 0; j < n; j++) {
      printf("%f ", __half2float(dense[i * n + j]));
    }
    printf("\n");
  }
  printf("\n");

  half *dense_gpu, *output_gpu;
  CUDA_CALL(cudaMalloc((void**)&dense_gpu, sizeof(half) * n * k));
  CUDA_CALL(cudaMalloc((void**)&output_gpu, sizeof(half) * m * n));
  CUDA_CALL(cudaMemcpy(dense_gpu, dense, sizeof(half) * n * k,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(output_gpu, output, sizeof(half) * m * n,
                       cudaMemcpyHostToDevice));

  wgspmm<m, n, k, 32, 1, 1, 1>(
      sparse_matrix_gpu.metas, sparse_matrix_gpu.values,
      sparse_matrix_gpu.n_reserve, sparse_matrix_gpu.reserve,
      sparse_matrix_gpu.residual_max, sparse_matrix_gpu.residual_metas,
      sparse_matrix_gpu.residual, sparse_matrix_gpu.nnz_max,
      sparse_matrix_gpu.row, sparse_matrix_gpu.col_val, dense_gpu, output_gpu);

  memset(output, 0, sizeof(half) * m * n);
  CUDA_CALL(cudaMemcpy(output, output_gpu, sizeof(half) * m * n,
                       cudaMemcpyDeviceToHost));
  printf("output (host):\n");
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      printf("%f ", __half2float(output[i * n + j]));
    }
    printf("\n");
  }
  printf("\n");

  CUDA_CALL(cudaFree(dense_gpu));
  CUDA_CALL(cudaFree(output_gpu));

  return 0;
}
