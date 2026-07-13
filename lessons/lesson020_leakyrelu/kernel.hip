#include <hip/hip_runtime.h>

// TODO: 实现 leakyrelu kernel
__global__ void leakyrelu_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] > 0.0f ? x[idx] : 0.01f * x[idx];
}

void leakyrelu_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // leakyrelu_kernel<<<gs, bs>>>(d_x, d_y, n);
}
