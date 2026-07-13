#include <hip/hip_runtime.h>

// TODO: 实现 axpy kernel: y = alpha * x + y
__global__ void axpy_kernel(const float* x, float* y, float alpha, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = alpha * x[idx] + y[idx];
}

void axpy_gpu(const float* d_x, float* d_y, float alpha, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // axpy_kernel<<<gs, bs>>>(d_x, d_y, alpha, n);
}
