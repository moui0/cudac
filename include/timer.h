#ifndef __GPU_TIMER_H__
#define __GPU_TIMER_H__

struct GpuTimer {
  cudaEvent_t st;
  cudaEvent_t ed;

  GpuTimer() {
    cudaEventCreate(&st);
    cudaEventCreate(&ed);
  }

  ~GpuTimer() {
    cudaEventDestroy(st);
    cudaEventDestroy(ed);
  }

  void start() { cudaEventRecord(st, 0); }

  void stop() { cudaEventRecord(ed, 0); }

  float elapsed_ms() {
    float elapsed;
    cudaEventSynchronize(ed);
    cudaEventElapsedTime(&elapsed, st, ed);
    return elapsed;
  }
};

#endif /* __GPU_TIMER_H__ */