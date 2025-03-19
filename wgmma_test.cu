struct WGMMA_ASYNC_M64N8K32 {
  __device__ static void wgmma(float &) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %x, 0;\n"
        "wgmma.mma_async.sp.sync.aligned.m64n8k32.f16.f16.f16"
        "{},"             // d
        "{},"             // a
        ""                // b-desc
        ""                // sp-meta
        "0"               // sp-sel
        " p, 1, 1, 0;\n"  // scale-d imm-scale-a imm-scale-b imm-trans-b
        "}\n"
        :
        :);
  }

  __device__ static void wgmma() {}
};
int main() {

  return 0;
}