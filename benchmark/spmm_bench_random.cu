#include "spmm/_cublas.h"
#include "spmm/_cusparse.h"
#include "spmm/flash_llm/SpMM_API.cuh"
#include "spmm/rode/rode.h"
#include "spmm/spinfer/SpMM_API.cuh"
#include "spmm/sputnik/sputnik.h"
#include "spmm/wgspmm/wgspmm.h"
#include "timer.h"
#include "utils/matrix_utils.h"

#include <benchmark/benchmark.h>

#include <cstring>
#include <random>

constexpr int m = 33 * 1024 * 2;
constexpr int k = 4096 * 2;
constexpr int n = 32;

static void BenchmarkArgs(benchmark::internal::Benchmark* b) {
  // std::vector<int> dims = {7168};
  // std::vector<float> sparsities = {.7f, .8f, .9f};

  // for (const auto& d : dims) {
  //   for (const auto& s : sparsities) {
  //     b->Args({d, d, 32, static_cast<int>(d * d * (1 - s))});
  //   }
  // }
  b->Args({m, k, n, static_cast<int>(m * k * (1 - .5))});
}

static void ReportFlops(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * m * n * k *
                          2);
}

static void BM_SpMM_CuSparse(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  std::mt19937 generator(std::random_device{}());
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, k, nnz, SPC::RANDOM_UNIFORM,
                                                 generator, SPC::IDENTITY, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(k, n, generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, n, generator);
  SpMMCuSparse cu(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    cu.call();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);
}

static void BM_SpMM_Sputnik(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  std::mt19937 generator(std::random_device{}());
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, k, nnz, SPC::RANDOM_UNIFORM,
                                                 generator, SPC::SORTED, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(k, n, generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, n, generator);

  cudaStream_t stream;
  CUDA_CALL(cudaStreamCreate(&stream));

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    CUDA_CALL(SPC::SputnikSpmm(
        sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
        dense_matrix_gpu.Columns(), sparse_matrix_gpu.Nonzeros(),
        sparse_matrix_gpu.RowIndices(), sparse_matrix_gpu.Values(),
        sparse_matrix_gpu.RowOffsets(), sparse_matrix_gpu.ColumnIndices(),
        dense_matrix_gpu.Values(), output_matrix_gpu.Values(), stream));
    CUDA_CALL(cudaDeviceSynchronize());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);

  cudaStreamDestroy(stream);
}

static void BM_SpMM_RoDe(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  std::mt19937 generator(std::random_device{}());
  SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator,
                                  SPC::IDENTITY, 0);
  sparse_matrix.RowDivide2Segment(512, 4, 32);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  SPC::CudaMatrix<float> dense_matrix_gpu(k, n, generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, n, generator);

  cudaStream_t stream1, stream2;
  CUDA_CALL(cudaStreamCreate(&stream1));
  CUDA_CALL(cudaStreamCreate(&stream2));

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    RoDeSpmm_n32(sparse_matrix_gpu.n_segs, sparse_matrix_gpu.n_segs_residue,
                 sparse_matrix_gpu.Columns(), dense_matrix_gpu.Columns(),
                 sparse_matrix_gpu.Values(), sparse_matrix_gpu.ColumnIndices(),
                 sparse_matrix_gpu.RowOffsets(),
                 sparse_matrix_gpu.seg_row_indices,
                 sparse_matrix_gpu.seg_row_indices_residue,
                 sparse_matrix_gpu.seg_st_offsets, dense_matrix_gpu.Values(),
                 output_matrix_gpu.Values(), stream1, stream2);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);

  cudaStreamDestroy(stream1);
  cudaStreamDestroy(stream2);
}

static void BM_SpMM_FlashLLM(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  std::mt19937 generator(std::random_device{}());
  SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator,
                                  SPC::IDENTITY, 0);
  SPC::Matrix dense_matrix(k, n, generator);
  SPC::Matrix output_matrix(m, n, generator);

  FlashLLM flashllm(sparse_matrix, dense_matrix, output_matrix, 7);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    flashllm.run();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);
}

static void BM_SpMM_SpInfer(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  std::mt19937 generator(std::random_device{}());
  SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator,
                                  SPC::IDENTITY, 0);
  SPC::Matrix dense_matrix(k, n, generator);
  SPC::Matrix output_matrix(m, n, generator);

  SpInfer spinfer(sparse_matrix, dense_matrix, output_matrix, 4);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    spinfer.run();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);
}

static void BM_SpMM_Cublas(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  std::mt19937 generator(std::random_device{}());
  SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator,
                                  SPC::IDENTITY, 0);
  SPC::Matrix dense_matrix(k, n, generator);
  SPC::Matrix output_matrix(m, n, generator);

  SpMMCuBLAS blas(sparse_matrix, dense_matrix, output_matrix);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    blas.run();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);
}

static void BM_SpMM_WGSpMM(benchmark::State& state) {
  std::mt19937 generator(std::random_device{}());
  SPC::SparseMatrix sparse_matrix(m, k, int(m * k * .5), SPC::RANDOM_UNIFORM,
                                  generator, SPC::IDENTITY, 0);
  sparse_matrix.Preprocess(2, 128);
  printf("%d %d\n", sparse_matrix.nnz_max, sparse_matrix.residual_max);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  SPC::Matrix dense_matrix(k, n, generator);
  SPC::Matrix output_matrix(m, n, generator);

  auto dense = SPC::float2half(dense_matrix.Values(), n * k);
  half *dense_gpu, *output_gpu;
  CUDA_CALL(cudaMalloc(&dense_gpu, sizeof(half) * n * k));
  CUDA_CALL(cudaMalloc(&output_gpu, sizeof(half) * m * n));
  CUDA_CALL(cudaMemcpy(dense_gpu, dense, sizeof(half) * n * k,
                       cudaMemcpyHostToDevice));

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    wgspmm<m, n, k, n, 2, 1, 2>(
        sparse_matrix_gpu.metas, sparse_matrix_gpu.values,
        sparse_matrix_gpu.n_reserve, sparse_matrix_gpu.reserve,
        sparse_matrix_gpu.residual_max, sparse_matrix_gpu.residual_metas,
        sparse_matrix_gpu.residual, sparse_matrix_gpu.nnz_max,
        sparse_matrix_gpu.row, sparse_matrix_gpu.col_val, dense_gpu,
        output_gpu);

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);

  CUDA_CALL(cudaFree(dense_gpu));
  CUDA_CALL(cudaFree(output_gpu));
  delete[] dense;
}

// BENCHMARK(BM_SpMM_CuSparse)->Apply(BenchmarkArgs)->UseManualTime();
// BENCHMARK(BM_SpMM_Sputnik)->Apply(BenchmarkArgs)->UseManualTime();
// BENCHMARK(BM_SpMM_RoDe)->Apply(BenchmarkArgs)->UseManualTime();
// BENCHMARK(BM_SpMM_FlashLLM)->Apply(BenchmarkArgs)->UseManualTime();
// BENCHMARK(BM_SpMM_SpInfer)->Apply(BenchmarkArgs)->UseManualTime();
// BENCHMARK(BM_SpMM_Cublas)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_WGSpMM)->Apply(BenchmarkArgs)->UseManualTime();

BENCHMARK_MAIN();
