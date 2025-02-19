#include "spmm/basic.h"
#include "spmm/batch.h"
#include "spmm/cusparse.h"
#include "spmm/rode/rode.h"
#include "spmm/sputnik/sputnik.h"
#include "timer.h"
#include "utils/matrix_utils.h"

#include <absl/random/random.h>
#include <benchmark/benchmark.h>

#include <cstring>

static void BenchmarkArgs(benchmark::internal::Benchmark* b) {
  std::vector<int> dims = {1024, 2048, 4096};
  std::vector<float> sparsities = {.05f, .1f, .2f, 0.9f};

  for (const auto& d : dims) {
    for (const auto& s : sparsities) {
      b->Args({d, d, 2688 * 12, static_cast<int>(d * d * s)});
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
  SPC::CudaMatrix<float> output_matrix_gpu(m, k, &generator);
  SpMMCuSparse cu(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    cu.call();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * nnz * k);
}

static void BM_SpMM_Sputnik(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, n, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::SORTED, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, k, &generator);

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
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * nnz * k);

  cudaStreamDestroy(stream);
}

static void BM_SpMM_RoDe(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::SparseMatrix sparse_matrix(m, n, nnz, SPC::RANDOM_UNIFORM, &generator,
                                  SPC::IDENTITY, 0);
  sparse_matrix.RowDivide2Segment(512, 4, 32);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, k, &generator);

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
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * nnz * k);

  cudaStreamDestroy(stream1);
  cudaStreamDestroy(stream2);
}

static void BM_SpMM_Basic0(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, n, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::IDENTITY, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, k, &generator);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    spmm0_1(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
            dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
            sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
            dense_matrix_gpu.Values(), output_matrix_gpu.Values());
    CUDA_CALL(cudaGetLastError());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * nnz * k);
}

static void BM_SpMM_Tile2D(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, n, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::IDENTITY, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, k, &generator);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    spmm_tile(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
              dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
              sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
              dense_matrix_gpu.Values(), output_matrix_gpu.Values());
    CUDA_CALL(cudaGetLastError());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * nnz * k);
}

static void BM_SpMM_ROMA(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(m, n, nnz, SPC::RANDOM_UNIFORM,
                                                 &generator, SPC::SORTED, 0);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, k, &generator);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    CUDA_CALL(
        spmm_roma(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
                  dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowIndices(),
                  sparse_matrix_gpu.RowOffsets(),
                  sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
                  dense_matrix_gpu.Values(), output_matrix_gpu.Values()));
    CUDA_CALL(cudaDeviceSynchronize());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * nnz * k);
}

static void BM_SpMM_Batch(benchmark::State& state) {
  const int m = state.range(0);
  const int n = state.range(1);
  const int k = state.range(2);
  const int nnz = state.range(3);

  absl::BitGen generator;
  SPC::SparseMatrix sparse_matrix(m, n, nnz, SPC::RANDOM_UNIFORM, &generator,
                                  SPC::IDENTITY, 0);
  sparse_matrix.Partation(64, 32);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  SPC::CudaMatrix<float> dense_matrix_gpu(n, k, &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(m, k, &generator);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    CUDA_CALL(spmm_batch(
        sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
        dense_matrix_gpu.Columns(), sparse_matrix_gpu.n_parts,
        sparse_matrix_gpu.nnz_max, sparse_matrix_gpu.row_offsets_parts,
        sparse_matrix_gpu.column_indices_parts, sparse_matrix_gpu.values_parts,
        dense_matrix_gpu.Values(), output_matrix_gpu.Values()));
    CUDA_CALL(cudaDeviceSynchronize());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * nnz * k);
}

BENCHMARK(BM_SpMM_CuSparse)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_Sputnik)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_RoDe)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_Basic0)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_Tile2D)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_ROMA)->Apply(BenchmarkArgs)->UseManualTime();
BENCHMARK(BM_SpMM_Batch)->Apply(BenchmarkArgs)->UseManualTime();

BENCHMARK_MAIN();
