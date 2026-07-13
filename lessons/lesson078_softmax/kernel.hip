#include <hip/hip_runtime.h>

// 实现 softmax kernel
__global__ void softmax_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] /* TODO */;
}

void softmax_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // softmax_kernel<<<gs, bs>>>(d_x, d_y, n);
}
