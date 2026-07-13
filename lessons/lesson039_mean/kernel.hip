#include <hip/hip_runtime.h>

// TODO: 实现 mean reduction kernel
// 提示: 先求和再除以 n
__global__ void mean_kernel(const float* x, float* result, int n) {
    // 类似 sum，最后除以 n
}

void mean_gpu(const float* d_x, float* d_result, int n) {
    // HIP_CHECK(hipMemset(d_result, 0, sizeof(float)));
    // int bs = 256, gs = (n + bs - 1) / bs;
    // mean_kernel<<<gs, bs>>>(d_x, d_result, n);
    // 最后需要除以 n: 可以用一个额外的 kernel 或 CPU 端操作
}
