#ifndef __SPINFER_WRAPPER__
#define __SPINFER_WRAPPER__

#include "SpMM_API.cuh"
#include "utils/matrix_utils.h"

static int InitSparseMatrixA_bitmap_v6(half* A_h, int M, int K,
                                       int tile_M,         // 8
                                       int tile_M_median,  // 16
                                       int tile_M_global,  // 64
                                       int tile_K,         // 8
                                       int tile_K_median,  // 64
                                       int tile_K_global,  // 64
                                       half** Compressed_Val, int** TileOffsets,
                                       int** TileOffsets_median,
                                       int** TileOffsets_global,
                                       uint64_t** bitmap, int& max_nnz_count) {
  // Calc tile counts
  int num_tiles_M = M / tile_M;
  int num_tiles_K = K / tile_K;
  int num_tiles = num_tiles_M * num_tiles_K;

  int num_median_tiles_M = M / tile_M_median;
  int num_median_tiles_K = K / tile_K_median;
  int num_median_tiles = num_median_tiles_M * num_median_tiles_K;

  int num_global_tiles_M = M / tile_M_global;
  int num_global_tiles_K = K / tile_K_global;
  int num_global_tiles = num_global_tiles_M * num_global_tiles_K;

  // malloc
  *Compressed_Val = (half*)malloc(M * K * sizeof(half));
  *TileOffsets = (int*)malloc(num_tiles * sizeof(int));
  *TileOffsets_median = (int*)malloc(
      num_median_tiles * (tile_M_median / tile_M * tile_K_median / tile_K) *
      sizeof(int));
  *TileOffsets_global = (int*)malloc((num_global_tiles + 1) * sizeof(int));
  *bitmap = (uint64_t*)malloc(num_tiles * sizeof(uint64_t));

  if (*Compressed_Val == nullptr || *TileOffsets == nullptr ||
      *TileOffsets_median == nullptr || *TileOffsets_global == nullptr ||
      *bitmap == nullptr) {
    return -1;
  }

  int val_count = 0;
  int tile_idx = 0;
  int median_offset_idx = 0;
  std::vector<int> global_val_counts(num_global_tiles + 1, 0);
  max_nnz_count = 0;

  // Traverse all global tiles
  for (int global_tile_m = 0; global_tile_m < num_global_tiles_M;
       ++global_tile_m) {
    for (int global_tile_k = 0; global_tile_k < num_global_tiles_K;
         ++global_tile_k) {
      int global_row_start = global_tile_m * tile_M_global;
      int global_col_start = global_tile_k * tile_K_global;
      int global_val_count = 0;

      int median_val_count = 0;
      (*TileOffsets_median)[median_offset_idx++] =
          0;  // The starting offset of each median tile is 0
      // Traverse the median tiles within the global tile (in row order)
      for (int median_tile_m = 0; median_tile_m < tile_M_global / tile_M_median;
           ++median_tile_m) {
        for (int median_tile_k = 0;
             median_tile_k < tile_K_global / tile_K_median; ++median_tile_k) {
          int median_row_start =
              global_row_start + median_tile_m * tile_M_median;
          int median_col_start =
              global_col_start + median_tile_k * tile_K_median;
          // Process the 2x2 small tile groups within the median tile
          for (int local_tile_m_group = 0;
               local_tile_m_group < tile_M_median / tile_M;
               local_tile_m_group += 2) {
            for (int local_tile_k_group = 0;
                 local_tile_k_group < tile_K_median / tile_K;
                 local_tile_k_group += 2) {
              // Process the 2x2 small tile groups in column-major order
              for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < 2; ++i) {
                  int local_tile_k = local_tile_k_group + j;
                  int local_tile_m = local_tile_m_group + i;

                  int col_start = median_col_start + local_tile_k * tile_K;
                  int row_start = median_row_start + local_tile_m * tile_M;

                  uint64_t tile_bitmap = 0;
                  int local_val_count = 0;

                  // handle small tile
                  for (int row_offset = 0; row_offset < tile_M; ++row_offset) {
                    for (int col_offset = 0; col_offset < tile_K;
                         ++col_offset) {
                      int row = row_start + row_offset;
                      int col = col_start + col_offset;

                      if (row < M && col < K) {
                        half val = A_h[row * K + col];
                        if (__half2float(val) != 0.0f) {
                          tile_bitmap |=
                              (1ULL << (row_offset * tile_K + col_offset));
                          (*Compressed_Val)[val_count++] = val;
                          local_val_count++;
                          median_val_count++;
                          global_val_count++;
                        }
                      }
                    }
                  }

                  (*bitmap)[tile_idx] = tile_bitmap;
                  (*TileOffsets)[tile_idx] = local_val_count;
                  ++tile_idx;
                }
              }
            }
          }
          if (median_tile_m < (tile_M_global / tile_M_median - 1) or
              median_tile_k < (tile_K_global / tile_K_median - 1)) {
            // Update TileOffsets_median
            (*TileOffsets_median)[median_offset_idx] = median_val_count;
            median_offset_idx++;
          }
        }
      }

      // Additional padding for global tiles (if necessary)
      int global_padding = (8 - (global_val_count % 8)) % 8;
      for (int p = 0; p < global_padding; ++p) {
        (*Compressed_Val)[val_count++] = __float2half(0.0f);
      }
      global_val_count += global_padding;

      // Update global_val_counts and max_nnz_count
      global_val_counts[global_tile_m * num_global_tiles_K + global_tile_k +
                        1] = global_val_count;
      if (global_val_count > max_nnz_count) {
        max_nnz_count = global_val_count;
      }
    }
  }

  // Calculate offsets for global tiles
  (*TileOffsets_global)[0] = 0;
  for (int i = 1; i <= num_global_tiles; ++i) {
    global_val_counts[i] += global_val_counts[i - 1];
    (*TileOffsets_global)[i] = global_val_counts[i];
  }

  // Reduce the size of Compressed_Val to the actually required size
  *Compressed_Val = (half*)realloc(*Compressed_Val, val_count * sizeof(half));

  return num_global_tiles;
}

class SpInfer {
  int m, n, k;
  SPC::Matrix& output_matrix;
  SPC::CudaMatrix<half>* sparse_matrix_gpu_dense_form;
  SPC::CudaMatrix<half>* dense_matrix_gpu;
  SPC::CudaMatrix<half>* output_matrix_gpu;
  half* Compressed_Val_gpu_v3 = nullptr;
  int* bitmap_TileOffsets_global_gpu_v3 = nullptr;
  int* bitmap_TileOffsets_median_gpu_v3 = nullptr;
  int* bitmap_TileOffsets_gpu_v3 = nullptr;
  uint64_t* bitmap_gpu_v3 = nullptr;
  int* max_nnz_intilev3_gpu = nullptr;
  half* Reduction_Workspace_bitmapv3 = NULL;
  int Split_K;
  bool transposed;

 public:
  SpInfer(SPC::SparseMatrix& sparse_matrix, SPC::Matrix& dense_matrix,
          SPC::Matrix& output_matrix, int Split_K, bool transposed = false)
      : output_matrix(output_matrix), Split_K(Split_K), transposed(transposed) {
    if (!transposed) {
      dense_matrix.Transpose();
      output_matrix.Transpose();
    }

    m = output_matrix.Columns();
    n = output_matrix.Rows();
    k = sparse_matrix.Columns();

    sparse_matrix_gpu_dense_form =
        new SPC::CudaMatrix<half>(SPC::Matrix(sparse_matrix));
    dense_matrix_gpu = new SPC::CudaMatrix<half>(dense_matrix);
    output_matrix_gpu = new SPC::CudaMatrix<half>(output_matrix);

    auto sz = m * k;
    half* a = new half[sz];
    memset(a, 0, sizeof(half) * sz);
    CUDA_CALL(cudaMemcpy(a, sparse_matrix_gpu_dense_form->Values(),
                         sizeof(half) * sz, cudaMemcpyDeviceToHost));

    // Define the output pointer
    half* Compressed_Val_cpu_v3 = nullptr;
    int* bitmap_TileOffsets_cpu_v3 = nullptr;
    int* bitmap_TileOffsets_median_cpu_v3 = nullptr;
    int* bitmap_TileOffsets_global_cpu_v3 = nullptr;
    uint64_t* bitmap_cpu_v3 = nullptr;
    int max_nnz_intilev3 = 0;
    // Call the InitSparseMatrixA_bitmap_v6 function
    auto num_gtilesv3 = InitSparseMatrixA_bitmap_v6(
        a, m, k, 8, 16, 64, 8, 64, 64, &Compressed_Val_cpu_v3,
        &bitmap_TileOffsets_cpu_v3, &bitmap_TileOffsets_median_cpu_v3,
        &bitmap_TileOffsets_global_cpu_v3, &bitmap_cpu_v3, max_nnz_intilev3);
    auto local_tile_numv3 = 8 * 8;
    auto median_tile_numv3 = 4 * 1;
    auto num_ltilesv3 = num_gtilesv3 * local_tile_numv3;
    auto num_mtilesv3 = num_gtilesv3 * median_tile_numv3;
    // The offset of the last tile is equal to the total number of compressed non-zero values
    int val_count_v3 = bitmap_TileOffsets_global_cpu_v3[num_gtilesv3];
    int val_count_median_v3 = bitmap_TileOffsets_median_cpu_v3[num_mtilesv3];
    // Adjust max_nnz_intilev3 to a multiple of 64
    if (max_nnz_intilev3 % 64 != 0) {
      max_nnz_intilev3 = ((max_nnz_intilev3 / 64) + 1) * 64;
    }
    CUDA_CALL(cudaMalloc(
        &bitmap_TileOffsets_gpu_v3,
        sizeof(int) * (num_ltilesv3 + 1)));  // for (16*64 tile specific)
    CUDA_CALL(cudaMalloc(&bitmap_gpu_v3, sizeof(uint64_t) * (num_ltilesv3)));
    CUDA_CALL(cudaMalloc(&bitmap_TileOffsets_median_gpu_v3,
                         sizeof(int) * (num_mtilesv3)));
    CUDA_CALL(cudaMalloc(&bitmap_TileOffsets_global_gpu_v3,
                         sizeof(int) * (num_gtilesv3 + 1)));
    if (val_count_v3 == 0)
      val_count_v3 = 1;  // For 100% sparsity, NNZ = 0, malloc will return NULL
    CUDA_CALL(cudaMalloc(&Compressed_Val_gpu_v3, sizeof(half) * val_count_v3));
    CUDA_CALL(cudaMemcpy(bitmap_TileOffsets_gpu_v3, bitmap_TileOffsets_cpu_v3,
                         sizeof(int) * (num_ltilesv3 + 1),
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(
        bitmap_TileOffsets_global_gpu_v3, bitmap_TileOffsets_global_cpu_v3,
        sizeof(int) * (num_gtilesv3 + 1), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(bitmap_TileOffsets_median_gpu_v3,
                         bitmap_TileOffsets_median_cpu_v3,
                         sizeof(int) * (num_mtilesv3), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(bitmap_gpu_v3, bitmap_cpu_v3,
                         sizeof(uint64_t) * num_ltilesv3,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(Compressed_Val_gpu_v3, Compressed_Val_cpu_v3,
                         sizeof(half) * val_count_v3, cudaMemcpyHostToDevice));
    free(bitmap_TileOffsets_cpu_v3);
    free(bitmap_cpu_v3);
    free(Compressed_Val_cpu_v3);
    free(bitmap_TileOffsets_global_cpu_v3);
    free(bitmap_TileOffsets_median_cpu_v3);

    CUDA_CALL(
        cudaMalloc(reinterpret_cast<void**>(&Reduction_Workspace_bitmapv3),
                   sizeof(half) * m * n * Split_K));
    CUDA_CALL(cudaMalloc(&max_nnz_intilev3_gpu, sizeof(int)));
    CUDA_CALL(cudaMemcpy(max_nnz_intilev3_gpu, &max_nnz_intilev3, sizeof(int),
                         cudaMemcpyHostToDevice));

    // uint32_t _sz =
    //     sizeof(half) * val_count_v3          // Compressed_Val
    //     + sizeof(int) * (num_gtilesv3 + 1)   // bitmap_TileOffsets_global
    //     + sizeof(int) * (num_mtilesv3)       // bitmap_TileOffsets_median
    //     + sizeof(uint64_t) * (num_ltilesv3)  // bitmap
    //     + sizeof(int)                        // max_nnz_intile
    //     ;
    // printf("spinfer total size: %u\n", _sz);
  }
  ~SpInfer() {
    CUDA_CALL(cudaFree(bitmap_TileOffsets_gpu_v3));
    CUDA_CALL(cudaFree(bitmap_TileOffsets_global_gpu_v3));
    CUDA_CALL(cudaFree(bitmap_TileOffsets_median_gpu_v3));
    CUDA_CALL(cudaFree(bitmap_gpu_v3));
    CUDA_CALL(cudaFree(Compressed_Val_gpu_v3));
    CUDA_CALL(cudaFree(Reduction_Workspace_bitmapv3));
    CUDA_CALL(cudaFree(max_nnz_intilev3_gpu));

    delete sparse_matrix_gpu_dense_form;
    delete dense_matrix_gpu;
    delete output_matrix_gpu;
  }
  void call() {
    CUDA_CALL(SpMM_SplitK_API_bitmap_v3(
        0, sparse_matrix_gpu_dense_form->Values(), Compressed_Val_gpu_v3,
        bitmap_TileOffsets_global_gpu_v3, bitmap_TileOffsets_median_gpu_v3,
        bitmap_gpu_v3, max_nnz_intilev3_gpu, dense_matrix_gpu->Values(),
        output_matrix_gpu->Values(), m, n, k, Reduction_Workspace_bitmapv3,
        Split_K));
    CUDA_CALL(cudaDeviceSynchronize());
  }
  void result() {
    output_matrix.InitFromCudaMatrix(*output_matrix_gpu);
    if (!transposed)
      output_matrix.Transpose();
  }
};

#endif  // __SPINFER_WRAPPER__