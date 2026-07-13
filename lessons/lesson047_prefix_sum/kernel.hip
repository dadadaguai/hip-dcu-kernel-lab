#include <hip/hip_runtime.h>

// TODO: 实现 prefix_sum (inclusive scan) kernel
// 提示: 使用 work-efficient scan 算法
__global__ void prefix_sum_kernel(const float* x, float* y, int n) {
    // 简单的 sequential scan (仅用于验证):
    // if (threadIdx.x == 0 && blockIdx.x == 0) {
    //     y[0] = x[0];
    //     for (int i = 1; i < n; i++) y[i] = y[i-1] + x[i];
    // }
}

void prefix_sum_gpu(const float* d_x, float* d_y, int n) {
    // prefix_sum_kernel<<<1, 1>>>(d_x, d_y, n);
}
