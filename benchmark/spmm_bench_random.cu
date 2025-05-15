#include "setting.h"
#include "spmm/_cublas.h"
#include "spmm/_cusparse.h"
#include "spmm/flash_llm/wrapper.h"
#include "spmm/sparTA.h"
#include "spmm/spinfer/wrapper.h"
#include "spmm/sputnik/sputnik.h"
#include "spmm/wgspmm/wgspmm.h"
#include "timer.h"
#include "utils/matrix_utils.h"

#include <benchmark/benchmark.h>

#include <cstring>
#include <random>

static void ReportTime(benchmark::State& state, GpuTimer& timer) {
  state.SetIterationTime(timer.elapsed_ms() / 1000);
}

static void ReportFlops(benchmark::State& state, int m, int n, int k) {
  state.SetBytesProcessed(static_cast<uint64_t>(state.iterations()) * m * n *
                          k * 2);
}

#define STATIC_OBJ_DEF(name, expr) \
  static inline auto name() {      \
    static auto name##_ = expr;    \
    return name##_;                \
  }

#define BENCHMARK_DEF(name, expr)             \
  static void name(benchmark::State& state) { \
    expr; /* Initialize static variable */    \
    for (auto _ : state) {                    \
      GpuTimer timer;                         \
      timer.start();                          \
      expr;                                   \
      timer.stop();                           \
      ReportTime(state, timer);               \
    }                                         \
    ReportFlops(state, m, n, k);              \
  }

#define BENCHMARK_CUSTOM(name, expr) \
  BENCHMARK_DEF(name, expr);         \
  BENCHMARK(name)->UseManualTime();

constexpr int m = _SHAPE_M;
constexpr int k = _SHAPE_K;
constexpr int n = _SHAPE_N;
constexpr int nnz = static_cast<int>(m * k * (1 - _SPARSITY));

std::mt19937 generator(std::random_device{}());
SPC::SparseMatrix sparse_matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator,
                                SPC::IDENTITY, 0);
SPC::Matrix dense_matrix(k, n, generator);
SPC::Matrix output_matrix(m, n, generator);
SPC::Matrix dense_matrix_transposed(n, k, generator);
SPC::Matrix output_matrix_transposed(n, m, generator);

STATIC_OBJ_DEF(cusparse,
               new CuSparse(sparse_matrix, dense_matrix, output_matrix));
STATIC_OBJ_DEF(sputnik,
               new Sputnik(sparse_matrix, dense_matrix, output_matrix));
#if ENABLE_SPARTA
STATIC_OBJ_DEF(sparta, new SparTA(sparse_matrix, dense_matrix, output_matrix));
#endif
STATIC_OBJ_DEF(flashllm,
               new FlashLLM(sparse_matrix, dense_matrix_transposed,
                            output_matrix_transposed, _FLASHLLM_SPLIT_K, true));
STATIC_OBJ_DEF(spinfer,
               new SpInfer(sparse_matrix, dense_matrix_transposed,
                           output_matrix_transposed, _FLASHLLM_SPLIT_K, true));
STATIC_OBJ_DEF(cublas, new CuBLAS(sparse_matrix, dense_matrix_transposed,
                                  output_matrix_transposed, true));
using WGSpmmBenchMark =
    WGSpmm<m, n, k, _WGSPMM_BLOCK_N, _WGSPMM_STAGES, _WGSPMM_MULTICAST,
           _WGSPMM_GROUPS, _WGSPMM_RESERVE, _WGSPMM_SPLIT_K>;
STATIC_OBJ_DEF(wgspmm,
               new WGSpmmBenchMark(sparse_matrix, dense_matrix, output_matrix));

BENCHMARK_CUSTOM(BM_CuSPARSE, cusparse()->call());
BENCHMARK_CUSTOM(BM_Sputnik, sputnik()->call());
#if ENABLE_SPARTA
BENCHMARK_CUSTOM(BM_SpMM_SparTA, sparta()->call());
#endif
BENCHMARK_CUSTOM(BM_FlashLLM, flashllm()->call());
BENCHMARK_CUSTOM(BM_SpInfer, spinfer()->call());
BENCHMARK_CUSTOM(BM_CuBLAS, cublas()->call());
BENCHMARK_CUSTOM(BM_WGSpmm, wgspmm()->call());

BENCHMARK_MAIN();
