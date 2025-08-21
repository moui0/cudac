#include <algorithm>
#include <filesystem>
#include <fstream>
#include <vector>
#include "spmm/wgspmm/wgspmm.h"
#include "spmm/wgspmm/wgspmm_api.h"
#include "utils/basic_utils.h"
#include "utils/matrix_utils.h"

namespace fs = std::filesystem;

extern "C" void wgspmm_preprocess(char* path, int m, int k) {
  CHECK(fs::exists(path));

  std::vector<half> raw(m * k);
  auto sz = m * k * sizeof(half);

  std::ifstream in(path, std::ios::in | std::ios::binary);
  CHECK(in);
  in.read((char*)raw.data(), sz);
  CHECK(in.gcount() == sz);
  in.close();

  std::vector<float> dense(m * k);
  std::transform(raw.begin(), raw.end(), dense.begin(),
                 [](half& i) { return __half2float(i); });
  SPC::SparseMatrix sparse_matrix(m, k, dense.data(), SPC::IDENTITY, 1);
  int n_head = 64;
  int n_reserve = 4;
  sparse_matrix.Preprocess(64, 4);

#define BIN_WRITE_ARRAY(path, ptr, size)                           \
  do {                                                             \
    std::ofstream _file((path), std::ios::out | std::ios::binary); \
    CHECK(_file.is_open());                                        \
    _file.write((char*)(ptr), size);                               \
    _file.close();                                                 \
  } while (0)
#define OUT_PATH(p, suffix) p.parent_path() / (p.stem().string() + #suffix)

  fs::path p = path;
  auto values =
      SPC::float2half(sparse_matrix.values, sparse_matrix.compressed_len);
  BIN_WRITE_ARRAY(OUT_PATH(p, .values.bin), values, sizeof(half) * sparse_matrix.compressed_len);
  BIN_WRITE_ARRAY(OUT_PATH(p, .metas.bin), sparse_matrix.metas, sizeof(uint32_t) * sparse_matrix.compressed_len / 16);
  BIN_WRITE_ARRAY(OUT_PATH(p, .reserve.bin), sparse_matrix.reserve, sizeof(uint32_t) * sparse_matrix.num_blocks * n_head * n_reserve);
  BIN_WRITE_ARRAY(OUT_PATH(p, .residual_metas.bin), sparse_matrix.residual_metas, sizeof(uint32_t) * sparse_matrix.compressed_len / 32);
  BIN_WRITE_ARRAY(OUT_PATH(p, .col_val.bin), sparse_matrix.col_val, sizeof(uint32_t) * sparse_matrix.nnz_max * sparse_matrix.Rows());
  delete values;

  std::vector<int> out_size({
    sparse_matrix.num_blocks,
    sparse_matrix.compressed_len,
    sparse_matrix.n_head,
    sparse_matrix.n_reserve,
    sparse_matrix.nnz_max,
    sparse_matrix.Rows(),
    1 // split_k
  });
  BIN_WRITE_ARRAY(OUT_PATH(p, .out_size.bin), out_size.data(), sizeof(int) * out_size.size());

  printf("%s preprocess is over\n", path);
}

void wgspmm(int m, int n, int k, half* zero, uint32_t* metas, half* values,
            uint32_t* reserve, uint32_t* residual_metas, int nnz_max,
            uint32_t* col_val, half* dense, half* output, half* reduction_workspace) {
  if (n == 8) {
    // opt-30B 1GPU
    if (m == 21504 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504, 8, 7168, 8, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168) {
      return wgspmm<WGSpMMConfig<7168, 8, 7168, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672, 8, 7168, 8, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672) {
      return wgspmm<WGSpMMConfig<7168, 8, 28672, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-30B 2GPUs
    else if (m == 21504 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504 / 2, 8, 7168, 8, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168 / 2) {
      return wgspmm<WGSpMMConfig<7168, 8, 7168 / 2, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672 / 2, 8, 7168, 8, 2, 1, 2, 4, 2>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672 / 2) {
      return wgspmm<WGSpMMConfig<7168, 8, 28672 / 2, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 1GPU
    else if (m == 27648 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648, 8, 9216, 8, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216) {
      return wgspmm<WGSpMMConfig<9216, 8, 9216, 8, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864, 8, 9216, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864) {
      return wgspmm<WGSpMMConfig<9216, 8, 36864, 8, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 2GPUs
    else if (m == 27648 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 2, 8, 9216, 8, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 2) {
      return wgspmm<WGSpMMConfig<9216, 8, 9216 / 2, 8, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 2, 8, 9216, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 2) {
      return wgspmm<WGSpMMConfig<9216, 8, 36864 / 2, 8, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 4GPUs
    else if (m == 27648 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 4, 8, 9216, 8, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 4) {
      return wgspmm<WGSpMMConfig<9216, 8, 9216 / 4, 8, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 4, 8, 9216, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 4) {
      return wgspmm<WGSpMMConfig<9216, 8, 36864 / 4, 8, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // llama3-70b
    else if (m == 8192 && k == 8192) {
      return wgspmm<WGSpMMConfig<8192, 8, 8192, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 8192 && k == 28672) {
      return wgspmm<WGSpMMConfig<8192, 8, 28672, 8, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 28672 && k == 8192) {
      return wgspmm<WGSpMMConfig<28672, 8, 8192, 8, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
  } else if (n == 16) {
    // opt-30B 1GPU
    if (m == 21504 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504, 16, 7168, 16, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168) {
      return wgspmm<WGSpMMConfig<7168, 16, 7168, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672, 16, 7168, 16, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672) {
      return wgspmm<WGSpMMConfig<7168, 16, 28672, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-30B 2GPUs
    else if (m == 21504 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504 / 2, 16, 7168, 16, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168 / 2) {
      return wgspmm<WGSpMMConfig<7168, 16, 7168 / 2, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672 / 2, 16, 7168, 16, 2, 1, 2, 4, 2>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672 / 2) {
      return wgspmm<WGSpMMConfig<7168, 16, 28672 / 2, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 1GPU
    else if (m == 27648 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648, 16, 9216, 16, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216) {
      return wgspmm<WGSpMMConfig<9216, 16, 9216, 16, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864, 16, 9216, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864) {
      return wgspmm<WGSpMMConfig<9216, 16, 36864, 16, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 2GPUs
    else if (m == 27648 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 2, 16, 9216, 16, 2, 1, 2, 4, 2>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 2) {
      return wgspmm<WGSpMMConfig<9216, 16, 9216 / 2, 16, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 2, 16, 9216, 16, 2, 1, 2, 4, 9>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 2) {
      return wgspmm<WGSpMMConfig<9216, 16, 36864 / 2, 16, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 4GPUs
    else if (m == 27648 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 4, 16, 9216, 16, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 4) {
      return wgspmm<WGSpMMConfig<9216, 16, 9216 / 4, 16, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 4, 16, 9216, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 4) {
      return wgspmm<WGSpMMConfig<9216, 16, 36864 / 4, 16, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // llama3-70b
    else if (m == 8192 && k == 8192) {
      return wgspmm<WGSpMMConfig<8192, 16, 8192, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 8192 && k == 28672) {
      return wgspmm<WGSpMMConfig<8192, 16, 28672, 16, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 28672 && k == 8192) {
      return wgspmm<WGSpMMConfig<28672, 16, 8192, 16, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
  } else if (n == 32) {
    // opt-30B 1GPU
    if (m == 21504 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504, 32, 7168, 32, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168) {
      return wgspmm<WGSpMMConfig<7168, 32, 7168, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672, 32, 7168, 32, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672) {
      return wgspmm<WGSpMMConfig<7168, 32, 28672, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-30B 2GPUs
    else if (m == 21504 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504 / 2, 32, 7168, 32, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168 / 2) {
      return wgspmm<WGSpMMConfig<7168, 32, 7168 / 2, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672 / 2, 32, 7168, 32, 2, 1, 2, 4, 2>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672 / 2) {
      return wgspmm<WGSpMMConfig<7168, 32, 28672 / 2, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 1GPU
    else if (m == 27648 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648, 32, 9216, 32, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216) {
      return wgspmm<WGSpMMConfig<9216, 32, 9216, 32, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864, 32, 9216, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864) {
      return wgspmm<WGSpMMConfig<9216, 32, 36864, 32, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 2GPUs
    else if (m == 27648 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 2, 32, 9216, 32, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 2) {
      return wgspmm<WGSpMMConfig<9216, 32, 9216 / 2, 32, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 2, 32, 9216, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 2) {
      return wgspmm<WGSpMMConfig<9216, 32, 36864 / 2, 32, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 4GPUs
    else if (m == 27648 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 4, 32, 9216, 32, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 4) {
      return wgspmm<WGSpMMConfig<9216, 32, 9216 / 4, 32, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 4, 32, 9216, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 4) {
      return wgspmm<WGSpMMConfig<9216, 32, 36864 / 4, 32, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // llama3-70b
    else if (m == 8192 && k == 8192) {
      return wgspmm<WGSpMMConfig<8192, 32, 8192, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 8192 && k == 28672) {
      return wgspmm<WGSpMMConfig<8192, 32, 28672, 32, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 28672 && k == 8192) {
      return wgspmm<WGSpMMConfig<28672, 32, 8192, 32, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
  } else if (n == 64) {
    // opt-30B 1GPU
    if (m == 21504 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504, 64, 7168, 64, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168) {
      return wgspmm<WGSpMMConfig<7168, 64, 7168, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672, 64, 7168, 64, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672) {
      return wgspmm<WGSpMMConfig<7168, 64, 28672, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-30B 2GPUs
    else if (m == 21504 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<21504 / 2, 64, 7168, 64, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 7168 / 2) {
      return wgspmm<WGSpMMConfig<7168, 64, 7168 / 2, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if(m == 28672 / 2 && k == 7168) {
      return wgspmm<WGSpMMConfig<28672 / 2, 64, 7168, 64, 2, 1, 2, 4, 2>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 7168 && k == 28672 / 2) {
      return wgspmm<WGSpMMConfig<7168, 64, 28672 / 2, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 1GPU
    else if (m == 27648 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648, 64, 9216, 64, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216) {
      return wgspmm<WGSpMMConfig<9216, 64, 9216, 64, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864, 64, 9216, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864) {
      return wgspmm<WGSpMMConfig<9216, 64, 36864, 64, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 2GPUs
    else if (m == 27648 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 2, 64, 9216, 64, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 2) {
      return wgspmm<WGSpMMConfig<9216, 64, 9216 / 2, 64, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 2 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 2, 64, 9216, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 2) {
      return wgspmm<WGSpMMConfig<9216, 64, 36864 / 2, 64, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // opt-66B 4GPUs
    else if (m == 27648 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<27648 / 4, 64, 9216, 64, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 9216 / 4) {
      return wgspmm<WGSpMMConfig<9216, 64, 9216 / 4, 64, 2, 1, 2, 4, 3>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 36864 / 4 && k == 9216) {
      return wgspmm<WGSpMMConfig<36864 / 4, 64, 9216, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 9216 && k == 36864 / 4) {
      return wgspmm<WGSpMMConfig<9216, 64, 36864 / 4, 64, 2, 1, 2, 4, 7>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
    // llama3-70b
    else if (m == 8192 && k == 8192) {
      return wgspmm<WGSpMMConfig<8192, 64, 8192, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 8192 && k == 28672) {
      return wgspmm<WGSpMMConfig<8192, 64, 28672, 64, 2, 1, 2, 4, 4>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    } else if (m == 28672 && k == 8192) {
      return wgspmm<WGSpMMConfig<28672, 64, 8192, 64, 2, 1, 2, 4, 1>>(
          zero, metas, values, reserve, residual_metas, nnz_max, col_val, dense, output, reduction_workspace);
    }
  }
  printf("[Error] unsupport matrix size: %dx%dx%d\n", m, n, k);
  // exit(-1);
}