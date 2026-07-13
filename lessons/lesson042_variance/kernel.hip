#include <hip/hip_runtime.h>

// TODO: 实现 variance reduction kernel
// 提示: 两遍扫描 - 先求均值，再求方差
__global__ void variance_kernel(const float* x, float* result, int n, float mean) {
    // 计算 sum((x[i] - mean)^2)
}

void variance_gpu(const float* d_x, float* d_result, int n) {
    // 1. 先求均值
    // 2. 再求方差
}
