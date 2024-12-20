#include <benchmark/benchmark.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "spmm/basic.h"
#include "spmm/cusparse.h"
#include "spmm/rode/rode.h"
#include "spmm/sputnik/sputnik.h"
#include "timer.h"
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

const int N = 1024;

static void CuSparse(benchmark::State& state, const std::string& file_path) {
  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(
      SPC::SparseMatrix(file_path, SPC::SMTX, SPC::IDENTITY, 1));
  SPC::CudaMatrix<float> dense_matrix_gpu(sparse_matrix_gpu.Columns(), N,
                                          &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(sparse_matrix_gpu.Rows(), N,
                                           &generator);

  SpMMCuSparse cu(sparse_matrix_gpu, dense_matrix_gpu, output_matrix_gpu);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    cu.call();

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          sparse_matrix_gpu.Nonzeros() * N);
}

static void Sputnik(benchmark::State& state, const std::string& file_path) {
  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(
      SPC::SparseMatrix(file_path, SPC::SMTX, SPC::SORTED, 1));
  SPC::CudaMatrix<float> dense_matrix_gpu(sparse_matrix_gpu.Columns(), N,
                                          &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(sparse_matrix_gpu.Rows(), N,
                                           &generator);

  cudaStream_t stream;
  CUDA_CALL(cudaStreamCreate(&stream));

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    SPC::SputnikSpmm(
        sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
        dense_matrix_gpu.Columns(), sparse_matrix_gpu.Nonzeros(),
        sparse_matrix_gpu.RowIndices(), sparse_matrix_gpu.Values(),
        sparse_matrix_gpu.RowOffsets(), sparse_matrix_gpu.ColumnIndices(),
        dense_matrix_gpu.Values(), output_matrix_gpu.Values(), stream);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          sparse_matrix_gpu.Nonzeros() * N);

  CUDA_CALL(cudaStreamDestroy(stream));
}

static void RoDe(benchmark::State& state, const std::string& file_path) {
  absl::BitGen generator;
  SPC::SparseMatrix sparse_matrix(file_path, SPC::SMTX, SPC::IDENTITY, 1);
  sparse_matrix.RowDivide2Segment(512, 4, 32);
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(sparse_matrix);
  SPC::CudaMatrix<float> dense_matrix_gpu(sparse_matrix_gpu.Columns(), N,
                                          &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(sparse_matrix_gpu.Rows(), N,
                                           &generator);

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
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          sparse_matrix_gpu.Nonzeros() * N);

  cudaStreamDestroy(stream1);
  cudaStreamDestroy(stream2);
}

static void Basic(benchmark::State& state, const std::string& file_path) {
  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(
      SPC::SparseMatrix(file_path, SPC::SMTX, SPC::IDENTITY, 1));
  SPC::CudaMatrix<float> dense_matrix_gpu(sparse_matrix_gpu.Columns(), N,
                                          &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(sparse_matrix_gpu.Rows(), N,
                                           &generator);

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
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          sparse_matrix_gpu.Nonzeros() * N);
}

static void Tile2D(benchmark::State& state, const std::string& file_path) {
  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(
      SPC::SparseMatrix(file_path, SPC::SMTX, SPC::IDENTITY, 1));
  SPC::CudaMatrix<float> dense_matrix_gpu(sparse_matrix_gpu.Columns(), N,
                                          &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(sparse_matrix_gpu.Rows(), N,
                                           &generator);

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
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          sparse_matrix_gpu.Nonzeros() * N);
}

static void ROMA(benchmark::State& state, const std::string& file_path) {
  absl::BitGen generator;
  SPC::CudaSparseMatrix<float> sparse_matrix_gpu(
      SPC::SparseMatrix(file_path, SPC::SMTX, SPC::SORTED, 1));
  SPC::CudaMatrix<float> dense_matrix_gpu(sparse_matrix_gpu.Columns(), N,
                                          &generator);
  SPC::CudaMatrix<float> output_matrix_gpu(sparse_matrix_gpu.Rows(), N,
                                           &generator);

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();

    spmm_roma(sparse_matrix_gpu.Rows(), sparse_matrix_gpu.Columns(),
              dense_matrix_gpu.Columns(), sparse_matrix_gpu.RowOffsets(),
              sparse_matrix_gpu.ColumnIndices(), sparse_matrix_gpu.Values(),
              dense_matrix_gpu.Values(), output_matrix_gpu.Values());
    CUDA_CALL(cudaGetLastError());

    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          sparse_matrix_gpu.Nonzeros() * N);
}

int main(int argc, char** argv) {
  if (argc < 2 || !std::filesystem::exists(argv[1])) {
    printf("Usage: %s PATH_TO_DATASET [BENCHMARK_OPTIONS]\n", argv[0]);
    exit(1);
  }

  std::vector<std::string> datasets;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(argv[1])) {
    if (entry.is_regular_file() && entry.path().extension() == ".smtx") {
      datasets.push_back(entry.path());
    }
  }

  for (auto& p : datasets)
    benchmark::RegisterBenchmark("[CuSparse] " + p, CuSparse, p)
        ->UseManualTime();

  for (auto& p : datasets)
    benchmark::RegisterBenchmark("[Sputnik] " + p, Sputnik, p)->UseManualTime();

  for (auto& p : datasets)
    benchmark::RegisterBenchmark("[RoDe] " + p, RoDe, p)->UseManualTime();

  for (auto& p : datasets)
    benchmark::RegisterBenchmark("[Basic] " + p, Basic, p)->UseManualTime();

  for (auto& p : datasets)
    benchmark::RegisterBenchmark("[Tile2D] " + p, Tile2D, p)->UseManualTime();

  for (auto& p : datasets)
    benchmark::RegisterBenchmark("[ROMA] " + p, ROMA, p)->UseManualTime();

  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}
