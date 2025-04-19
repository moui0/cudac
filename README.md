
```bash
# 编译
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
# 运行功能测试
./build/test/spmm_test
# 运行性能测试
./build/benchmark/spmm_bench_random
```


代码在 `include/spmm/wgspmm` ，目前使用的是 `wgmma`，只支持 Hopper 架构 GPU （`sm_90a`），目标是改用 `mma`，支持 `sm_90` 及以上的 GPU。
- [mma.sp](https://docs.nvidia.com/cuda/parallel-thread-execution/#matrix-multiply-accumulate-operation-using-mma-sp-instruction-with-sparse-matrix-a)
- [wgmma.mma_async.sp](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-multiply-and-accumulate-operation-using-wgmma-mma-async-sp-instruction)


注意：
- `wgmma` 只能在 Hopper GPU 上运行，直接在 5080 上跑会报错，但你可以假设最开始的代码是正确的。
- 只支持 2：4 结构性稀疏，不要修改生成稀疏矩阵时的 `weight_distribution` 参数。
- 你可能需要修改 `metadata` ，这部分代码在 `src/utils/matrix_utils.cu:Preprocess`。


其他也许会用到的信息：

- [TMA](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-data-copies-using-the-tensor-memory-accelerator-tma)：如果你修改了 `metadata`，可能也需要修改 TMA descriptor
- [GoogleTest User’s Guide](https://google.github.io/googletest/)：功能测试框架
- [benchmark/docs/user_guide.md](https://github.com/google/benchmark/blob/main/docs/user_guide.md)：性能测试框架
