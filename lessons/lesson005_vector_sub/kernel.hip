#include <hip/hip_runtime.h>

// TODO: 实现 vector_sub kernel
__global__ void vector_sub_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n) c[idx] = a[idx] - b[idx];
}

void vector_sub_gpu(const float* d_a, const float* d_b, float* d_c, int n) {
    int bs = 256, gs = (n + bs - 1) / bs;
    hipLaunchKernelGGL(vector_sub_kernel, gs, bs, 0, 0, d_a, d_b, d_c, n);
}
