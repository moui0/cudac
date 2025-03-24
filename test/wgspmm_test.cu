
#include <absl/random/random.h>
#include <cuda_fp16.h>
#include <cassert>
#include "spmm/wgspmm/wgspmm.h"
#include "utils/matrix_utils.h"

constexpr int m = 64;
constexpr int n = 8;
constexpr int k = 128;

float gen_rand(float lo = -10., float hi = 10.) {
  return (hi - lo) * rand() / RAND_MAX + lo;
}

int main() {
  absl::BitGen generator;
  SPC::SparseMatrix sparse_matrix(m, k, static_cast<int>(m * k * .5),
                                  SPC::STRUCTURED_2_4, &generator,
                                  SPC::IDENTITY, 0);
  SPC::Matrix sparse_matrix_dense_form(sparse_matrix);
  sparse_matrix.Partation_Tensor();
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);

  half* dense = new half[k * n];
  for (int i = 0; i < k * n; i++) {
    dense[i] = __float2half(gen_rand());
  }

  half* output = new half[m * n];

  printf("meta: (host)\n");
  for (int i = 0; i < m / 2; i++) {
    if (i && i % 8 == 0)
      printf("\n");
    for (int j = 0; j < 8; j++) {
      if (j && j % 2 == 0) {
        printf("   ");
      }
      printf("%x ", sparse_matrix.meta[i * 8 + j]);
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
  printf("a: (host, dense)\n");
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < k; j++) {
      printf("%f ", sparse_matrix_dense_form.Values()[i * k + j]);
    }
    puts("");
  }
  printf("\n");
  printf("b: (host)\n");
  for (int i = 0; i < m * k / 2; i++) {
    printf("%f ", __half2float(dense[i]));
  }
  printf("\n");

  half *dense_gpu, *output_gpu;
  assert(!cudaMalloc(&dense_gpu, sizeof(half) * n * k));
  assert(!cudaMalloc(&output_gpu, sizeof(half) * m * n));
  assert(!cudaMemcpy(dense_gpu, dense, sizeof(half) * n * k,
                     cudaMemcpyHostToDevice));
  assert(!cudaMemcpy(output_gpu, output, sizeof(half) * m * n,
                     cudaMemcpyHostToDevice));

  wgspmm(m, n, k, sparse_matrix_gpu.meta, sparse_matrix_gpu.values, dense_gpu,
         output_gpu);

  memset(output, 0, sizeof(half) * m * n);
  assert(!cudaMemcpy(output, output_gpu, sizeof(half) * m * n,
                     cudaMemcpyDeviceToHost));
  printf("output (host):\n");
  for (int i = 0; i < m * n; i++) {
    printf("%f ", __half2float(output[i]));
  }
  printf("\n");

  assert(!cudaFree(dense_gpu));
  assert(!cudaFree(output_gpu));

  return 0;
}
