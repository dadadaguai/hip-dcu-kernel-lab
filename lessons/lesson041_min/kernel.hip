#include <hip/hip_runtime.h>

// TODO: 实现 min reduction kernel
__global__ void min_kernel(const float* x, float* result, int n) {
    // 类似 max，取最小值
}

void min_gpu(const float* d_x, float* d_result, int n) {
    // 初始化 result 为 FLT_MAX
}
