#include <hip/hip_runtime.h>

// TODO: 实现 argmax kernel
__global__ void argmax_kernel(const float* x, int* result, int n) {
    // 找到最大值的索引
}

void argmax_gpu(const float* d_x, int* d_result, int n) {
    // argmax_kernel<<<1, 256>>>(d_x, d_result, n);
}
