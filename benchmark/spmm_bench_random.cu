#include "spmm/cusparse.h"
#include "spmm/flash_llm/SpMM_API.cuh"
#include "spmm/rode/rode.h"
#include "spmm/sparTA.h"
#include "spmm/sputnik/sputnik.h"
#include "timer.h"
#include "utils/matrix_utils.h"

#include <absl/random/random.h>
#include <benchmark/benchmark.h>

#include <cstring>

static void BenchmarkArgs(benchmark::internal::Benchmark* b) {
  std::vector<int> dims = {1024};
  std::vector<float> sparsities = {.50f};

  for (const auto& d : dims) {
    for (const auto& s : sparsities) {
      // b->Args({d, d, d, static_cast<int>(d * d * (1 - s))});
      b->Args({21504, 7168, 64, static_cast<int>(21504 * 7168 * (1 - s))});
    }
  }
}

static void ReportFlops(benchmark::State &state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * m * n * k * 2);
}

static void BM_SpMM_CuSparse(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, k, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::IDENTITY, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(k, n, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, n, &generator);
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

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, k, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::SORTED, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(k, n, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, n, &generator);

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

  absl::BitGen generator;
  SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, &generator,
                                  SPC::IDENTITY, 0);
  sparse_matrix.RowDivide2Segment(512, 4, 32);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  SPC::CudaMatrix<float> dense_matrix_gpu(k, n, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, n, &generator);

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

  absl::BitGen generator;
  SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, &generator,
                                  SPC::IDENTITY, 0);
  SPC::Matrix dense_matrix(k, n, &generator);
  SPC::Matrix output_matrix(m, n, &generator);

  FlashLLM flashllm(sparse_matrix, dense_matrix, output_matrix, 5);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    flashllm.run();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);
}

static void BM_SpMM_SparTA(benchmark::State& state) {
  const int m = state.range(0);
  const int k = state.range(1);
  const int n = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, &generator,
                                  SPC::IDENTITY, 0);
  sparse_matrix.Partation_Tensor();
  SPC::Matrix dense_matrix(k, n, &generator);
  SPC::Matrix output_matrix(m, n, &generator);

  SparTA sparta(sparse_matrix, dense_matrix, output_matrix);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    sparta.run();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  ReportFlops(state);
}

BENCHMARK(BM_SpMM_CuSparse)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_Sputnik)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_RoDe)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_FlashLLM)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_SparTA)->Apply(BenchmarkArgs)->UseManualTime();

BENCHMARK_MAIN();
