#include <cuda_runtime.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <cute/arch/copy_sm75.hpp>
#include <cute/numeric/int.hpp>
#include <iostream>
#include <vector>
#include "utils/basic_utils.h"

// test the initialization of shared memory
// just to verify our shared memory setup
__global__ void setupSharedMemoryData(uint16_t* shared_data) {
  // Define a 8*8 shared memory array
  __shared__ uint16_t smem[64];

  // Each thread initializes two element
  smem[threadIdx.x] = static_cast<uint16_t>(threadIdx.x + 1);  // Values 1-32
  smem[threadIdx.x + 32] =
      static_cast<uint16_t>(threadIdx.x + 1 + 32);  // Values 33-64

  __syncthreads();

  if (threadIdx.x == 0) {
    for (int i = 0; i < 64; i++) {
      shared_data[i] = smem[i];
    }
  }
}

// test the ldmatrix instruction via cute::SM75_U32x4_LDSM_N::copy
__global__ void testLdmatrixInstruction(uint32_t* results) {
  // Define a 8*8 bf16 (8 uint128)
  __shared__ uint16_t smem[64];

  // Each thread initializes two element
  smem[threadIdx.x] = static_cast<uint16_t>(threadIdx.x + 1);  // Values 1-32
  smem[threadIdx.x + 32] =
      static_cast<uint16_t>(threadIdx.x + 1 + 32);  // Values 33-64

  __syncthreads();

  // First warp will perform the ldmatrix operation
  uint32_t dst0;
  cute::uint128_t& smem_addr = reinterpret_cast<cute::uint128_t&>(smem[threadIdx.x*8]);
  cute::SM75_U32x1_LDSM_N::copy(smem_addr,dst0);

  // Store results to global memory
  results[threadIdx.x] = dst0;
}

TEST(LdmatrixTest, SM75_U32x4_LDSM_N_Copy) {
  // Skip test if compute capability is less than 7.5
  int device = 0;
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, device);
  if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
    GTEST_SKIP() << "Test requires SM 7.5 or higher";
  }

  // Allocate memory for shared data verification and results
  uint16_t* d_shared_data;
  uint32_t* d_results;
  CUDA_CALL(cudaMalloc(&d_shared_data, 64 * sizeof(uint16_t)));
  CUDA_CALL(cudaMalloc(&d_results, 32 * sizeof(uint32_t)));

  // Setup shared memory data
  setupSharedMemoryData<<<1, 32>>>(d_shared_data);
  CUDA_CALL(cudaDeviceSynchronize());

  // Copy shared data back to host to verify setup
  std::vector<uint16_t> h_shared_data(64);
  CUDA_CALL(cudaMemcpy(h_shared_data.data(), d_shared_data,
                       64 * sizeof(uint16_t), cudaMemcpyDeviceToHost));

  // Verify shared memory setup
  for (int i = 0; i < 8; i++) {
    for (int j = 0; j < 8; j++) {
      EXPECT_EQ(h_shared_data[i * 8 + j], static_cast<uint16_t>(i * 8 + j + 1))
          << "Shared memory setup failed at index " << i;
    }
  }

  // Run the ldmatrix test
  testLdmatrixInstruction<<<1, 32>>>(d_results);
  CUDA_CALL(cudaDeviceSynchronize());

  // Copy results back to host
  std::vector<uint16_t> h_results(64);
  CUDA_CALL(cudaMemcpy(h_results.data(), d_results, 32 * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost));

  // Print results for debugging
  // std::cout << "ldmatrix results:" << std::endl;
  // for (int i = 0; i < 4; i++) {
  //   std::cout << "dst" << i << ": 0x" << std::hex << h_results[i] << std::dec
  //             << std::endl;
  // }

  for (int i = 0; i < 64; i++){
    EXPECT_EQ(h_results[i], i+1);
  }

  // Clean up
  CUDA_CALL(cudaFree(d_shared_data));
  CUDA_CALL(cudaFree(d_results));
}
