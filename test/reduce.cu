#include "timer.h"

#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <cassert>
#include <cstdio>
#include <numeric>

#include <gtest/gtest.h>

const int len = 1 << 24;
unsigned nums[len];

__global__ void reduce1(unsigned* gin, unsigned* gout, unsigned len) {
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

  extern __shared__ unsigned smem[];
  smem[tid] = 0;
  if (i < len)
    smem[tid] = gin[i];
  __syncthreads();

  for (unsigned s = 1; s < blockDim.x; s *= 2) {
    if (!(tid % (2 * s))) {
      smem[tid] += smem[tid + s];
    }
    __syncthreads();
  }

  if (!tid) {
    gout[blockIdx.x] = smem[0];
  }
}

__global__ void reduce2(unsigned* gin, unsigned* gout, unsigned len) {
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

  extern __shared__ unsigned smem[];
  smem[tid] = 0;
  if (i < len)
    smem[tid] = gin[i];
  __syncthreads();

  for (unsigned s = 1; s < blockDim.x; s *= 2) {
    int idx = 2 * s * tid;
    if (idx < blockDim.x) {
      smem[idx] += smem[idx + s];
    }
    __syncthreads();
  }

  if (!tid) {
    gout[blockIdx.x] = smem[0];
  }
}

__global__ void reduce3(unsigned* gin, unsigned* gout, unsigned len) {
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

  extern __shared__ unsigned smem[];
  smem[tid] = 0;
  if (i < len)
    smem[tid] = gin[i];
  __syncthreads();

  for (unsigned s = blockDim.x / 2; s > 0; s /= 2) {
    if (tid < s) {
      smem[tid] += smem[tid + s];
    }
    __syncthreads();
  }

  if (!tid) {
    gout[blockIdx.x] = smem[0];
  }
}

__global__ void reduce4(unsigned* gin, unsigned* gout, unsigned len) {
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x * 2 + threadIdx.x;

  extern __shared__ unsigned smem[];
  smem[tid] = 0;
  if (i + blockDim.x < len)
    smem[tid] = gin[i] + gin[i + blockDim.x];
  __syncthreads();

  for (unsigned s = blockDim.x / 2; s > 0; s /= 2) {
    if (tid < s) {
      smem[tid] += smem[tid + s];
    }
    __syncthreads();
  }

  if (!tid) {
    gout[blockIdx.x] = smem[0];
  }
}

__device__ void warp_reduce(volatile unsigned* smem, unsigned tid) {
  smem[tid] += smem[tid + 32];
  smem[tid] += smem[tid + 16];
  smem[tid] += smem[tid + 8];
  smem[tid] += smem[tid + 4];
  smem[tid] += smem[tid + 2];
  smem[tid] += smem[tid + 1];
}

__global__ void reduce5(unsigned* gin, unsigned* gout, unsigned len) {
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x * 2 + threadIdx.x;

  extern __shared__ unsigned smem[];
  smem[tid] = 0;
  if (i + blockDim.x < len)
    smem[tid] = gin[i] + gin[i + blockDim.x];
  __syncthreads();

  for (unsigned s = blockDim.x / 2; s > 32; s /= 2) {
    if (tid < s) {
      smem[tid] += smem[tid + s];
    }
    __syncthreads();
  }
  if (tid < 32)
    warp_reduce(smem, tid);

  if (!tid) {
    gout[blockIdx.x] = smem[0];
  }
}

template <unsigned blockSize>
__device__ void warp_reduce(volatile unsigned* smem, unsigned tid) {
  if (blockSize >= 64)
    smem[tid] += smem[tid + 32];
  if (blockSize >= 32)
    smem[tid] += smem[tid + 16];
  if (blockSize >= 16)
    smem[tid] += smem[tid + 8];
  if (blockSize >= 8)
    smem[tid] += smem[tid + 4];
  if (blockSize >= 4)
    smem[tid] += smem[tid + 2];
  if (blockSize >= 2)
    smem[tid] += smem[tid + 1];
}

template <unsigned blockSize>
__global__ void reduce6(unsigned* gin, unsigned* gout, unsigned len) {
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x * 2 + threadIdx.x;

  extern __shared__ unsigned smem[];
  smem[tid] = 0;
  if (i + blockDim.x < len)
    smem[tid] = gin[i] + gin[i + blockDim.x];
  __syncthreads();

  if (blockSize >= 1024) {
    if (tid < 512)
      smem[tid] += smem[tid + 512];
    __syncthreads();
  }
  if (blockSize >= 512) {
    if (tid < 256)
      smem[tid] += smem[tid + 256];
    __syncthreads();
  }
  if (blockSize >= 256) {
    if (tid < 128)
      smem[tid] += smem[tid + 128];
    __syncthreads();
  }
  if (blockSize >= 128) {
    if (tid < 64)
      smem[tid] += smem[tid + 64];
    __syncthreads();
  }
  if (tid < 32)
    warp_reduce<blockSize>(smem, tid);

  if (!tid) {
    gout[blockIdx.x] = smem[0];
  }
}

template <unsigned blockSize>
__global__ void reduce7(unsigned* gin, unsigned* gout, unsigned len) {
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x * 2 + threadIdx.x;
  unsigned gridSize = blockSize * 2 * gridDim.x;

  extern __shared__ unsigned smem[];
  smem[tid] = 0;
  while (i < len) {
    smem[tid] += gin[i] + gin[i + blockSize];
    i += gridSize;
  }
  __syncthreads();

  if (blockSize >= 1024) {
    if (tid < 512)
      smem[tid] += smem[tid + 512];
    __syncthreads();
  }
  if (blockSize >= 512) {
    if (tid < 256)
      smem[tid] += smem[tid + 256];
    __syncthreads();
  }
  if (blockSize >= 256) {
    if (tid < 128)
      smem[tid] += smem[tid + 128];
    __syncthreads();
  }
  if (blockSize >= 128) {
    if (tid < 64)
      smem[tid] += smem[tid + 64];
    __syncthreads();
  }
  if (tid < 32)
    warp_reduce<blockSize>(smem, tid);

  if (!tid) {
    gout[blockIdx.x] = smem[0];
  }
}

void gen_input(unsigned* nums, int len) {
  std::iota(nums, nums + len, 0);
}

unsigned cpu_reduce(unsigned* nums, int len) {
  return std::accumulate(nums, nums + len, 0);
}

unsigned gpu_reduce(unsigned* nums, int len) {
  cudaDeviceProp prop;
  assert(!cudaGetDeviceProperties(&prop, 0));

  int nthreads = prop.maxThreadsPerBlock;
  int nblocks = (len + nthreads - 1) / nthreads / 2;

  unsigned *dev_in, *dev_out;
  assert(!cudaMalloc(&dev_in, len * sizeof(unsigned)));
  assert(!cudaMalloc(&dev_out, nblocks * sizeof(unsigned)));
  assert(!cudaMemcpy(dev_in, nums, len * sizeof(unsigned),
                     cudaMemcpyHostToDevice));

  GpuTimer timer;
  timer.start();
  reduce6<1024><<<nblocks, nthreads, nthreads * sizeof(unsigned)>>>(
      dev_in, dev_out, len);
  timer.stop();
  printf("%f ms - %f GB/s\n", timer.elapsed_ms(),
         len * 4 / timer.elapsed_ms() / 1e6);

  unsigned out[nblocks];
  assert(!cudaMemcpy(out, dev_out, nblocks * sizeof(unsigned),
                     cudaMemcpyDeviceToHost));
  assert(!cudaFree(dev_in));
  assert(!cudaFree(dev_out));
  return std::accumulate(out, out + nblocks, 0);
}

TEST(ReductionTest, Reduction6) {
  EXPECT_EQ(cpu_reduce(nums, len), gpu_reduce(nums, len));
}