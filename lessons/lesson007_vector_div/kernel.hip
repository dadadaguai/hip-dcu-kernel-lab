#include <hip/hip_runtime.h>

// TODO: 实现 vector_div kernel
__global__ void vector_div_kernel(const float* a, const float* b, float* c, int n) {
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx < n) c[idx] = (b[i] != 0.0f) ? a[i] / b[i] : 0.0f;
}

void vector_div_gpu(const float* d_a, const float* d_b, float* d_c, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    // vector_div_kernel<<<gs, bs>>>(d_a, d_b, d_c, n);
}
