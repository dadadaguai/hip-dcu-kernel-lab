#include <hip/hip_runtime.h>

// 实现 attention_score kernel
__global__ void attention_score_kernel(const float* x, float* y, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) y[idx] = x[idx] /* TODO */;
}

void attention_score_gpu(const float* d_x, float* d_y, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // attention_score_kernel<<<gs, bs>>>(d_x, d_y, n);
}
