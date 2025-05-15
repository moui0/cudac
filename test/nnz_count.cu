#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "utils/matrix_utils.h"

static int count_nnz2(SPC::SparseMatrix& matrix) {
  int ret = 0;
  for (int i = 0; i < matrix.num_blocks * matrix.n_head; i++) {
    ret += (matrix.reserve[i * matrix.n_reserve] >> 15) & 1;
    for (int j = 1; j < matrix.n_reserve; j++) {
      for (int k = 0; k < 4; k++) {
        ret += (matrix.reserve[i * matrix.n_reserve + j] >> (k * 8 + 3)) & 1;
      }
    }
  }
  return ret;
}

static int count_nnz3(SPC::SparseMatrix& matrix) {
  int ret = 0;
  for (int i = 0; i < matrix.nnz_max * matrix.Rows(); i++) {
    if (matrix.col_val[i]) {
      ret++;
    }
  }
  return ret;
}

static void count(int m, int k) {
  int nnz = m * k * (1 - .5);
  std::mt19937 generator(std::random_device{}());
  SPC::SparseMatrix matrix(m, k, nnz, SPC::RANDOM_UNIFORM, generator,
                           SPC::IDENTITY, 1);
  matrix.Preprocess(64, 4);

  int nnz2 = count_nnz2(matrix);
  int nnz3 = count_nnz3(matrix);
  int nnz1 = nnz - nnz2 - nnz3;
  printf("%dx%d: %.4f %.4f %.4f\n", m, k, float(nnz1) / nnz, float(nnz2) / nnz,
         float(nnz3) / nnz);
}

int main() {
  std::vector<std::pair<int, int>> shape({{21504, 7168},
                                          {7168, 7168},
                                          {28672, 7168},
                                          {7168, 28672},
                                          {27648, 9216},
                                          {9216, 9216},
                                          {36864, 9216},
                                          {9216, 36864},
                                          {11008, 4096},
                                          {4096, 11008},
                                          {4096, 4096}});

  std::vector<std::thread> threads;
  for (auto& [m, k] : shape) {
    threads.emplace_back(count, m, k);
  }
  for (auto &t: threads) {
    t.join();
  }
  return 0;
}