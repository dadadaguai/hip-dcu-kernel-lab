#include <hip/hip_runtime.h>

// TODO: 实现 L2Norm kernel
// 提示: 先求平方和，再开方
__global__ void l2norm_kernel(const float* x, float* result, int n) {
    // 求 sum(x[i]^2)
}

void l2norm_gpu(const float* d_x, float* d_result, int n) {
    // 1. 求平方和
    // 2. 开方 (可用额外 kernel 或 CPU 端)
}
