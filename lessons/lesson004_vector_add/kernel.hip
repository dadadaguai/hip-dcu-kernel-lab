#include <hip/hip_runtime.h>

// TODO: 实现 vector_add kernel
__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) c[idx] = a[idx] + b[idx];
}

void vector_add_gpu(const float* d_a, const float* d_b, float* d_c, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // vector_add_kernel<<<gs, bs>>>(d_a, d_b, d_c, n);
}
