#include <hip/hip_runtime.h>

// TODO: 实现 max reduction kernel
__global__ void max_kernel(const float* x, float* result, int n) {
    // __shared__ float sdata[256];
    // 使用 shared memory 归约，取最大值
}

void max_gpu(const float* d_x, float* d_result, int n) {
    // 初始化 result 为 -FLT_MAX
    // int bs = 256, gs = (n + bs - 1) / bs;
    // max_kernel<<<gs, bs>>>(d_x, d_result, n);
}
