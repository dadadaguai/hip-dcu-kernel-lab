#include <hip/hip_runtime.h>

// TODO: 实现 split kernel
__global__ void split_kernel(const float* src, float* a, float* b, int na, int nb) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < na) a[idx] = src[idx];
    // else if (idx < na + nb) b[idx - na] = src[idx];
}

void split_gpu(const float* d_src, float* d_a, float* d_b, int na, int nb) {
    int n = na + nb;
    int bs = 256, gs = (n + bs - 1) / bs;
    // split_kernel<<<gs, bs>>>(d_src, d_a, d_b, na, nb);
}
