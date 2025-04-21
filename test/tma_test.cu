#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cutlass/arch/barrier.h>
#include <driver_types.h>
#include <numeric>
#include <vector>
#include "spmm/wgspmm/tma_utils.h"
#include "utils/basic_utils.h"
constexpr int k = 32;
constexpr int n = 16;

__global__ void kernel(const __grid_constant__ CUtensorMap tensor_map) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  if (threadIdx.x == 0) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map));
  }
  __syncwarp();
  __shared__ int smem[16 * 8];
  __shared__ uint64_t smem_bar;
  auto barrier = reinterpret_cast<Barrier*>(&smem_bar);

  if (threadIdx.x == 0) {
    barrier->init(1);
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    tma_copy_3d(&tensor_map, &smem_bar, smem, 0, 0, 0);
    barrier->arrive_and_expect_tx(16 * 8 * sizeof(int));
  } else {
    barrier->wait(0);
    if (threadIdx.x == 1) {
      for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 8; j++) {
          printf("%d ", smem[i * 8 + j]);
        }
        printf("\n");
      }
    }
  }
}

int main() {
  std::vector<int> data(k * n);
  std::iota(data.begin(), data.end(), 0);
  int* data_dev;
  CUDA_CALL(cudaMalloc(&data_dev, k * n * sizeof(int)));
  CUDA_CALL(cudaMemcpy(data_dev, data.data(), k * n * sizeof(int),
                       cudaMemcpyHostToDevice));
  auto tensor_map = make_3d_tma_desc(data_dev, n, 4, k / 4, 8, 2, 8,
                                     CU_TENSOR_MAP_SWIZZLE_NONE);
  kernel<<<1, 32>>>(tensor_map);
  CUDA_CALL(cudaDeviceSynchronize());
  return 0;
}