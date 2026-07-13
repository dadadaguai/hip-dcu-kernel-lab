#include <hip/hip_runtime.h>

// TODO: 实现 sigmoid kernel
__global__ void sigmoid_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = 1.0f / (1.0f + expf(-x[idx]));
}

void sigmoid_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // sigmoid_kernel<<<gs, bs>>>(d_x, d_y, n);
}
