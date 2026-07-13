#include <hip/hip_runtime.h>

// TODO: 实现 concat kernel
__global__ void concat_kernel(const float* a, const float* b, float* c, int na, int nb) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < na) c[idx] = a[idx];
    // else if (idx < na + nb) c[idx] = b[idx - na];
}

void concat_gpu(const float* d_a, const float* d_b, float* d_c, int na, int nb) {
    int n = na + nb;
    int bs = 256, gs = (n + bs - 1) / bs;
    // concat_kernel<<<gs, bs>>>(d_a, d_b, d_c, na, nb);
}
