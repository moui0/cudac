#include "absl/random/random.h"
#include "spmm/basic.h"
#include "spmm/cusparse.h"
#include "timer.h"
#include "utils/matrix_utils.h"

#include <benchmark/benchmark.h>
#include <cstring>

static void BenchmarkArgs(benchmark::internal::Benchmark* b) {
  std::vector<int> dims = {1024, 2048, 4096};
  std::vector<float> sparsities = {.05f, .1f, .2f};

  for (const auto& d : dims) {
    for (const auto& s : sparsities) {
      b->Args({d, d, d, static_cast<int>(d * d * s)});
    }
  }
}

static void BM_SpMM_CuSparse(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, n, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::IDENTITY, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(n, k, &generator);
  SpMMCuSparse cu(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    cu.call(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu);

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
}

static void BM_SpMM_Basic(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, n, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::IDENTITY, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(n, k, &generator);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    dim3 grid_dim(512);
    dim3 block_dim(128);
    spmm0_1<<<grid_dim, block_dim>>>(
        sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
        dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
        sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
        dense_matrix_gpu.Values(), output_matrix_gpu.Values());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
}

BENCHMARK(BM_SpMM_CuSparse)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_Basic)->Apply(BenchmarkArgs)->UseManualTime();

BENCHMARK_MAIN();
