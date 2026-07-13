#include <hip/hip_runtime.h>

// TODO: 实现 argmin kernel
__global__ void argmin_kernel(const float* x, int* result, int n) {
    // 找到最小值的索引
}

void argmin_gpu(const float* d_x, int* d_result, int n) {
    // argmin_kernel<<<1, 256>>>(d_x, d_result, n);
}
